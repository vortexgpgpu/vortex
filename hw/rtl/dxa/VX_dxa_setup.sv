// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// DXA Setup: owns transfer lifecycle, issue decode, metadata latching,
// and DSP-based parameter precomputation. The setup engine runs in
// parallel with an active transfer's drain: a new request is accepted
// the cycle the DSPs are idle, the result lands in `staged_*`, and is
// promoted to the live `r_*` registers the cycle the previous transfer
// completes. Setup latency overlaps with drain, eliminating the
// pipeline bubble for streamed transfers.
//
// With CTXS = 2 (or 4) a worker keeps that many transfers in flight: the address
// generator serves the newest (agu_ctx), and a staged row-major unicast
// transfer is promoted once every line of the running one is issued, while
// that one's last lines still drain. Each context keeps the state its line
// writes read (ctx_meta); a transfer that is not row-major unicast promotes
// only into an idle worker, so the shared multicast/scatter state is never
// read by two transfers.
//
// Rank-dependent setup latency (cycles from launch_accept to staged):
//   rank 1-2: 4, rank 3: 6, rank 4: 8, rank 5: 10.
// DSP operands are registered for timing closure; this overlaps drain
// and is throughput-neutral.

`include "VX_define.vh"

module VX_dxa_setup import VX_gpu_pkg::*, VX_dxa_pkg::*; #(
    parameter CTXS = 1
) (
    input  wire                        clk,
    input  wire                        reset,

    // Launch interface (from dispatch).
    input  wire                        req_valid,
    output wire                        req_ready,
    input  wire dxa_req_data_t         req_data,
    input  wire dxa_desc_t             desc_data,

    // Transfer done (from smem_wr), and the context it completes.
    input  wire                        transfer_done,
    input  wire [`LOG2UP(CTXS)-1:0]    done_ctx,
    // The address generator still has lines of its transfer to issue.
    input  wire                        agu_busy,

    // State outputs.
    output wire                        transfer_active,
    output wire                        pipeline_start,

    // Precomputed parameters (stable during ACTIVE).
    output wire dxa_setup_params_t     setup_params,

    // Latched metadata (stable during ACTIVE).
    output wire [NC_WIDTH-1:0]         active_core_id,
    output wire [UUID_WIDTH-1:0]       active_uuid,
    output wire [NW_WIDTH-1:0]         active_wid,
    output wire [BAR_ADDR_W-1:0]       active_bar_addr,
    output wire                        active_notify_smem_done,

    // Multicast (always available; active when cta_mask names any CTA other
    // than the issuer). The mask holds absolute cluster ranks; mc_rank is the
    // issuer's rank, so receiver r is CTA slot (issuer slot + r - mc_rank).
    output wire                        active_is_multicast,
    output wire [`VX_CFG_NUM_WARPS-1:0]       active_cta_mask,
    output wire [DXA_MC_RANK_W-1:0]    active_mc_rank,
    output wire [31:0]                 active_smem_stride,
`ifdef VX_CFG_EXT_DXA_S2G_ENABLE
    // The running transfer is a tensor store; it runs alone.
    output wire                        active_is_s2g,
`endif

    // The context the address generator serves, the contexts with a
    // transfer, and each context's state.
    output wire [`LOG2UP(CTXS)-1:0]    agu_ctx,
    output wire [CTXS-1:0]             ctx_active,
    output dxa_ctx_meta_t [CTXS-1:0]   ctx_meta
);
    `STATIC_ASSERT((CTXS == 1) || (CTXS == 2) || (CTXS == 4), ("invalid parameter"))

    localparam MUL_LATENCY = 2;

    // ════════════════════════════════════════════════════════════════════
    // Transfer state: TS_IDLE / TS_ACTIVE.
    // (TS_SETUP is gone — setup is tracked separately by setup_state_r.)
    // ════════════════════════════════════════════════════════════════════
    localparam TS_IDLE   = 1'b0;
    localparam TS_ACTIVE = 1'b1;

    reg state_r;

    // ════════════════════════════════════════════════════════════════════
    // Setup engine state: SS_IDLE / SS_RUNNING / SS_STAGED.
    // ════════════════════════════════════════════════════════════════════
    localparam SS_IDLE    = 2'd0;
    localparam SS_RUNNING = 2'd1;
    localparam SS_STAGED  = 2'd2;

    reg [1:0] setup_state_r;

    // Accept a new request whenever the setup engine has capacity (i.e.,
    // not currently computing nor holding a staged result).
    assign req_ready = (setup_state_r == SS_IDLE);

    wire launch_accept = req_valid && req_ready;

    // ════════════════════════════════════════════════════════════════════
    // Issue decode (combinatorial)
    // ════════════════════════════════════════════════════════════════════

    `STATIC_ASSERT(DXA_DESC_META_TOTAL_BITS <= $bits(desc_data.meta),
        ("descriptor-meta fields overflow the 32-bit meta ABI word"))

    wire [DXA_DESC_META_ELEMSZ_BITS-1:0] esize_enc =
        desc_data.meta[DXA_DESC_META_ELEMSZ_LSB +: DXA_DESC_META_ELEMSZ_BITS];
    wire [DXA_DESC_META_DIM_BITS-1:0] rank_raw =
        desc_data.meta[DXA_DESC_META_DIM_LSB +: DXA_DESC_META_DIM_BITS];
    // LAYOUT field (meta[6:5], 2 bits): 0=row-major, 1=K-major,
    // 2=Flat (sparse), 3=BlockMajor (dense). Restricted to rank ≤ 2.
    wire [1:0] dec_dest_mode =
        desc_data.meta[DXA_DESC_META_LAYOUT_LSB +: DXA_DESC_META_LAYOUT_BITS];
    wire dec_dest_kmajor = (dec_dest_mode == DXA_DEST_KMAJOR);
    // SWIZZLE field: the shared-memory swizzle mode of a row-major
    // destination (VX_dxa_smem_wr). Without the swizzle it is ignored.
`ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    wire [1:0] dec_swizzle =
        desc_data.meta[DXA_DESC_META_SWIZZLE_LSB +: DXA_DESC_META_SWIZZLE_BITS];
`else
    wire [1:0] dec_swizzle = 2'd0;
`endif

    // Tiled (Flat/BlockMajor) geometry — log shift amounts (computed below,
    // after dec_tile0). tcN rides ESTRIDE2[15:0] and the dense B block K
    // extent ESTRIDE2[31:16]; ratio = 4 >> esize.
    function automatic [3:0] find_lg2(input [15:0] v);
        find_lg2 = '0;
        for (int i = 1; i < 16; i++) if (v[i]) find_lg2 = 4'(i);
    endfunction

    // Assume correct input: rank in [1,5], tiles/sizes nonzero for active dims.
    wire [31:0] dec_rank       = 32'(rank_raw);
    wire [31:0] dec_elem_bytes = 32'(1) << esize_enc;

    // Shared rank predicates — evaluated once, reused by every rank-gated mux
    // below (the 32-bit compare is otherwise re-synthesized ~13 times).
    wire rank_ge2 = (dec_rank >= 32'd2);
    wire rank_ge3 = (dec_rank >= 32'd3);
    wire rank_ge4 = (dec_rank >= 32'd4);
    wire rank_ge5 = (dec_rank >= 32'd5);

    wire [31:0] dec_tile0 = 32'(desc_data.tile01[15:0]);
    wire [31:0] dec_tile1 = rank_ge2 ? 32'(desc_data.tile01[31:16]) : 32'd1;
    wire [31:0] dec_tile2 = rank_ge3 ? 32'(desc_data.tile23[15:0])  : 32'd1;
    wire [31:0] dec_tile3 = rank_ge4 ? 32'(desc_data.tile23[31:16]) : 32'd1;
    wire [31:0] dec_tile4 = rank_ge5 ? desc_data.tile4              : 32'd1;

    // The host programs the multicast stride as the per-CTA LMEM size; the
    // receivers sit one slot pitch apart, so round it as the KMU rounds the pitch.
    wire [31:0] desc_smem_pitch = (desc_data.smem_stride + 32'(LMEM_SLOT_ALIGN - 1))
                                & ~32'(LMEM_SLOT_ALIGN - 1);

    wire [31:0] dec_stride0 = rank_ge2 ? desc_data.stride0 : 32'd0;
    wire [31:0] dec_stride1 = rank_ge3 ? desc_data.stride1 : 32'd0;
    wire [31:0] dec_stride2 = rank_ge4 ? desc_data.stride2 : 32'd0;
    wire [31:0] dec_stride3 = rank_ge5 ? desc_data.stride3 : 32'd0;

    wire [31:0] dec_size1 = rank_ge2 ? desc_data.size1 : 32'd1;
    wire [31:0] dec_size2 = rank_ge3 ? desc_data.size2 : 32'd1;
    wire [31:0] dec_size3 = rank_ge4 ? desc_data.size3 : 32'd1;
    wire [31:0] dec_size4 = rank_ge5 ? desc_data.size4 : 32'd1;

    // row_len_bytes = tile0 × elem_bytes and dim0 offset = coord0 × elem_bytes
    // are multiplies by a power of two (elem_bytes = 1<<esize_enc), so they are
    // variable shifts — no DSP, resolved combinationally at launch. Only the
    // coordN×strideN offsets and the wrap deltas remain genuine multiplies.
    wire [31:0] dec_row_len_bytes = dec_tile0 << esize_enc;
    wire [31:0] dec_dim0_offset   = req_data.coords[0][31:0] << esize_enc;

    // dec_elem_bytes is now only consumed as a 4-bit value (s_elem_bytes); the
    // former 32-bit multiplier use is gone (it is a shift amount now).
    `UNUSED_VAR (dec_elem_bytes[31:4])

    `RUNTIME_ASSERT(!launch_accept || (dec_rank >= 1 && dec_rank <= 5), ("invalid DXA rank: %0d", dec_rank))
    `RUNTIME_ASSERT(!launch_accept || !dec_dest_kmajor || (dec_rank <= 2),
        ("DXA K-major (LAYOUT=1) requires rank ≤ 2, got rank=%0d", dec_rank))

    // K-major per-lane SMEM stride = tile1 * elem_bytes. Since elem_bytes is
    // always a power of 2 (encoded as esize_enc), this collapses to a shift.
    // tile1 ≤ 32 and elem_bytes ≤ 8, so 16 bits is sufficient.
    wire [31:0] dec_per_lane_stride_bytes_full = dec_tile1 << esize_enc;
    wire [15:0] dec_per_lane_stride_bytes = dec_per_lane_stride_bytes_full[15:0];
    `UNUSED_VAR (dec_per_lane_stride_bytes_full[31:16])

    // Tiled-scatter log shift amounts: lg_tcN = log2(tcN), lg_nsteps =
    // log2(tile0/tcN) = log2(tile0) - log2(tcN), lg_ratio = 2 - esize.
    wire [3:0] dec_lg_tcN    = find_lg2(desc_data.estride2[15:0]);
    wire [3:0] dec_lg_bkK    = find_lg2(desc_data.estride2[31:16]);
    wire [3:0] dec_lg_tile0  = find_lg2(dec_tile0[15:0]);
    wire [3:0] dec_lg_nsteps = dec_lg_tile0 - dec_lg_tcN;
    wire [3:0] dec_lg_ratio  = (esize_enc <= 2'd2) ? (4'd2 - 4'(esize_enc)) : 4'd0;

    // ════════════════════════════════════════════════════════════════════
    // Bar address decode (from req_data.meta)
    // ════════════════════════════════════════════════════════════════════

    wire [BAR_ADDR_W-1:0] launch_bar_addr;
    `STATIC_ASSERT((4 + BAR_ID_SHIFT + NB_BITS) <= DXA_MC_RANK_LSB,
                   ("the barrier field of meta overlaps the issuer rank"))
    if (`VX_CFG_NUM_WARPS > 1) begin : g_bar_w
        assign launch_bar_addr = {req_data.meta[4 +: NW_BITS], req_data.meta[(4 + BAR_ID_SHIFT) +: NB_BITS]};
    end else begin : g_bar_wo
        assign launch_bar_addr = req_data.meta[(4 + BAR_ID_SHIFT) +: NB_BITS];
    end

    // ════════════════════════════════════════════════════════════════════
    // Active result registers (used live by downstream).
    // ════════════════════════════════════════════════════════════════════

    reg [NC_WIDTH-1:0]                     r_core_id;
    reg [UUID_WIDTH-1:0]                   r_uuid;
    reg [NW_WIDTH-1:0]                     r_wid;
    reg [BAR_ADDR_W-1:0]                   r_bar_addr;
    reg                                    r_notify_smem_done;
    reg                                    r_is_multicast;
    reg [`VX_CFG_NUM_WARPS-1:0]            r_cta_mask;
    reg [DXA_MC_RANK_W-1:0]                r_mc_rank;
    reg [31:0]                             r_smem_stride;
    reg [`VX_CFG_MEM_ADDR_WIDTH-1:0]       r_initial_gmem_base;
    reg [DXA_SMEM_ADDR_W-1:0]              r_initial_smem_base;
    reg [31:0]                             r_row_len_bytes;
    reg [DXA_MAX_OUTER_DIMS-1:0][31:0]     r_delta;
    reg [DXA_MAX_OUTER_DIMS-1:0][31:0]     r_dim_tiles;
    reg [DXA_MAX_OUTER_DIMS-1:0][31:0]     r_oob_limit;
    reg [31:0]                             r_cfill;
    reg                                    r_dest_kmajor;
    reg [15:0]                             r_per_lane_stride_bytes;
    reg [3:0]                              r_elem_bytes;
    reg [1:0]                              r_dest_mode;
    reg [1:0]                              r_swizzle;
    reg [3:0]                              r_lg_ratio;
    reg [3:0]                              r_lg_tcN;
    reg [3:0]                              r_lg_nsteps;
    reg [3:0]                              r_lg_bkK;

    // ════════════════════════════════════════════════════════════════════
    // Staged result registers (filled by the setup engine for the next
    // transfer while the current one is still draining).
    // ════════════════════════════════════════════════════════════════════

    reg [NC_WIDTH-1:0]                     s_core_id;
    reg [UUID_WIDTH-1:0]                   s_uuid;
    reg [NW_WIDTH-1:0]                     s_wid;
    reg [BAR_ADDR_W-1:0]                   s_bar_addr;
    reg                                    s_notify_smem_done;
    reg                                    s_is_multicast;
    reg [`VX_CFG_NUM_WARPS-1:0]            s_cta_mask;
    reg [DXA_MC_RANK_W-1:0]                s_mc_rank;
    reg [31:0]                             s_smem_stride;
    reg [`VX_CFG_MEM_ADDR_WIDTH-1:0]       s_initial_gmem_base;
    reg [DXA_SMEM_ADDR_W-1:0]              s_initial_smem_base;
    reg [31:0]                             s_row_len_bytes;
    reg [DXA_MAX_OUTER_DIMS-1:0][31:0]     s_delta;
    reg [DXA_MAX_OUTER_DIMS-1:0][31:0]     s_dim_tiles;
    reg [DXA_MAX_OUTER_DIMS-1:0][31:0]     s_oob_limit;
    reg [31:0]                             s_cfill;
    reg                                    s_dest_kmajor;
    reg [15:0]                             s_per_lane_stride_bytes;
    reg [3:0]                              s_elem_bytes;
    reg [1:0]                              s_dest_mode;
    reg [1:0]                              s_swizzle;
    reg [3:0]                              s_lg_ratio;
    reg [3:0]                              s_lg_tcN;
    reg [3:0]                              s_lg_nsteps;
    reg [3:0]                              s_lg_bkK;
`ifdef VX_CFG_EXT_DXA_S2G_ENABLE
    reg                                    r_is_s2g, s_is_s2g;
    reg [31:0]                             r_col_limit, s_col_limit;
    // a store's tile row bytes inside the tensor: (size0 - coord0) elements
    wire [31:0] dec_col_limit = (desc_data.size0 > req_data.coords[0])
                              ? ((desc_data.size0 - req_data.coords[0]) << esize_enc) : 32'd0;
    assign active_is_s2g = r_is_s2g;
    assign setup_params.col_limit_bytes = r_col_limit;
`endif

    assign active_core_id          = r_core_id;
    assign active_uuid             = r_uuid;
    assign active_wid              = r_wid;
    assign active_bar_addr         = r_bar_addr;
    assign active_notify_smem_done = r_notify_smem_done;
    assign active_is_multicast     = r_is_multicast;
    assign active_cta_mask         = r_cta_mask;
    assign active_mc_rank          = r_mc_rank;
    assign active_smem_stride      = r_smem_stride;

    // ════════════════════════════════════════════════════════════════════
    // Setup pipeline: 2 parallel DSP multipliers, multi-phase.
    // ════════════════════════════════════════════════════════════════════
    //
    // row_len_bytes (tile0×elem) and dim0 offset (coord0×elem) are power-of-2
    // shifts resolved at launch — no DSP. The remaining genuine products:
    //
    // Phase 0 (ctr_r=0, always):  mul_off = coord1×stride0  (→ dim1 offset)
    // Phase 1 (ctr_r=2, rank≥3):  mul_off = coord2×stride1  (→ dim2 offset)
    //                             mul_dlt = (tile1-1)×stride0 (→ delta[1])
    // Phase 2 (ctr_r=4, rank≥4):  mul_off = coord3×stride2  (→ dim3 offset)
    //                             mul_dlt = (tile2-1)×stride1 (→ delta[2])
    // Phase 3 (ctr_r=6, rank≥5):  mul_off = coord4×stride3  (→ dim4 offset)
    //                             mul_dlt = (tile3-1)×stride2 (→ delta[3])
    //
    // Captures (posedge): ctr_r ∈ {3, 5, 7, 9} (operand reg adds +1 cycle).

    reg [3:0] ctr_r;

    // Operand latches — set at launch_accept, consumed across phases.
    // 'lat_rank' is used to gate which phases run.
    reg [31:0] lat_rank;
    reg [31:0] lat_coord1, lat_stride0;
    reg [31:0] lat_coord2, lat_coord3, lat_coord4;
    reg [31:0] lat_stride1, lat_stride2, lat_stride3;

    // Two genuine 32×32 multipliers (DSP). mul_off computes the dim offsets
    // coordN×stride(N-1); mul_dlt computes the wrap deltas (tileN-1)×stride(N-1).
    // The phase-0 ×elem_bytes products are launch-time shifts (see
    // dec_row_len_bytes / dec_dim0_offset), so no third multiplier is needed.
    wire [31:0] mul_off_result, mul_dlt_result;
    reg  [31:0] mul_off_a, mul_off_b, mul_dlt_a, mul_dlt_b;
    // Registered operands: gives each DSP an input-register stage so the
    // operand-mux + (tile-1) subtract is not in the same combinational cone
    // as the multiply. Adds +1 cycle of setup latency (phase captures shift
    // by one below). Setup overlaps drain, so the extra cycle is immaterial.
    reg  [31:0] mul_off_a_r, mul_off_b_r, mul_dlt_a_r, mul_dlt_b_r;
    always @(posedge clk) begin
        mul_off_a_r <= mul_off_a; mul_off_b_r <= mul_off_b;
        mul_dlt_a_r <= mul_dlt_a; mul_dlt_b_r <= mul_dlt_b;
    end

    VX_multiplier #(
        .A_WIDTH (32),
        .B_WIDTH (32),
        .R_WIDTH (32),
        .LATENCY (MUL_LATENCY)
    ) mul_off (
        .clk    (clk),
        .enable (1'b1),
        .dataa  (mul_off_a_r),
        .datab  (mul_off_b_r),
        .result (mul_off_result)
    );

    VX_multiplier #(
        .A_WIDTH (32),
        .B_WIDTH (32),
        .R_WIDTH (32),
        .LATENCY (MUL_LATENCY)
    ) mul_dlt (
        .clk    (clk),
        .enable (1'b1),
        .dataa  (mul_dlt_a_r),
        .datab  (mul_dlt_b_r),
        .result (mul_dlt_result)
    );

    // Latched dim tiles (for wrap-delta computation).
    reg [31:0] lat_tile1, lat_tile2, lat_tile3;

    // Multiplier input mux (driven by ctr_r and lat_rank).
    //   mul_off: dim offset coordN×stride(N-1), one per phase.
    //   mul_dlt: wrap delta (tileN-1)×stride(N-1), phases 1-3 only.
    always @(*) begin
        mul_off_a = '0; mul_off_b = '0;
        mul_dlt_a = '0; mul_dlt_b = '0;

        case (ctr_r)
        4'd0: begin
            // Phase 0: dim1 offset only (row_len + dim0 offset are shifts).
            mul_off_a = lat_coord1; mul_off_b = lat_stride0;
        end
        4'd2: begin
            // Phase 1: rank ≥ 3.
            if (lat_rank >= 3) begin
                mul_off_a = lat_coord2;        mul_off_b = lat_stride1;
                mul_dlt_a = lat_tile1 - 32'd1; mul_dlt_b = lat_stride0;  // (tile1-1)*stride0
            end
        end
        4'd4: begin
            // Phase 2: rank ≥ 4.
            if (lat_rank >= 4) begin
                mul_off_a = lat_coord3;        mul_off_b = lat_stride2;
                mul_dlt_a = lat_tile2 - 32'd1; mul_dlt_b = lat_stride1;  // (tile2-1)*stride1
            end
        end
        4'd6: begin
            // Phase 3: rank ≥ 5.
            if (lat_rank >= 5) begin
                mul_off_a = lat_coord4;        mul_off_b = lat_stride3;
                mul_dlt_a = lat_tile3 - 32'd1; mul_dlt_b = lat_stride2;  // (tile3-1)*stride2
            end
        end
        default: ;
        endcase
    end

    // Cycle at which the LAST capture fires (= setup_state goes STAGED).
    //   rank 1-2: cycle 2 (Phase 0 capture only).
    //   rank 3:   cycle 4.  rank 4: cycle 6.  rank 5: cycle 8.
    wire [3:0] done_at_ctr =
        (lat_rank <= 2) ? 4'd3 :
        (lat_rank == 3) ? 4'd5 :
        (lat_rank == 4) ? 4'd7 :
                          4'd9;

    // ════════════════════════════════════════════════════════════════════
    // Promote: copy staged → active and pulse pipeline_start.
    // Fires when a staged result exists AND the active slot is free
    // (either idle, or completing this cycle via transfer_done).
    // ════════════════════════════════════════════════════════════════════

    wire promote_now;

    reg pipeline_start_r;
    assign pipeline_start = pipeline_start_r;

    // ── OOB limit helpers (subtraction, no DSP needed) ──
    function automatic [31:0] oob_sub(input [31:0] sz, input [31:0] coord);
        oob_sub = (sz > coord) ? (sz - coord) : 32'd0;
    endfunction

    // ════════════════════════════════════════════════════════════════════
    // Sequential update
    // ════════════════════════════════════════════════════════════════════
    always @(posedge clk) begin
        if (reset) begin
            state_r            <= TS_IDLE;
            setup_state_r      <= SS_IDLE;
            ctr_r              <= '0;
            pipeline_start_r   <= 1'b0;
            r_core_id          <= '0;
            r_uuid             <= '0;
            r_wid              <= '0;
            r_bar_addr         <= '0;
            r_notify_smem_done <= 1'b0;
            // dest_kmajor / elem_bytes / per_lane_stride feed mux selectors
            // in addr_gen / smem_wr. Reset them so X doesn't propagate via
            // ag_dest_kmajor before the first transfer is staged.
            r_dest_kmajor      <= 1'b0;
            r_per_lane_stride_bytes <= '0;
            r_elem_bytes       <= '0;
            r_dest_mode        <= DXA_DEST_ROWMAJOR;
            r_swizzle          <= '0;
            r_lg_ratio         <= '0;
            r_lg_tcN           <= '0;
            r_lg_nsteps        <= '0;
            r_lg_bkK           <= '0;
            s_dest_kmajor      <= 1'b0;
            s_per_lane_stride_bytes <= '0;
            s_elem_bytes       <= '0;
            s_dest_mode        <= DXA_DEST_ROWMAJOR;
            s_swizzle          <= '0;
            s_lg_ratio         <= '0;
            s_lg_tcN           <= '0;
            s_lg_nsteps        <= '0;
            s_lg_bkK           <= '0;
        `ifdef VX_CFG_EXT_DXA_S2G_ENABLE
            r_is_s2g           <= 1'b0;
            s_is_s2g           <= 1'b0;
        `endif
        end else begin
            // Default: pipeline_start is a 1-cycle pulse.
            pipeline_start_r <= 1'b0;

            // ── Transfer state ───────────────────────────────────────────
            if (promote_now) begin
                // Move staged → active and fire pipeline_start.
                r_core_id           <= s_core_id;
                r_uuid              <= s_uuid;
                r_wid               <= s_wid;
                r_bar_addr          <= s_bar_addr;
                r_notify_smem_done  <= s_notify_smem_done;
                r_is_multicast      <= s_is_multicast;
                r_cta_mask          <= s_cta_mask;
                r_mc_rank           <= s_mc_rank;
                r_smem_stride       <= s_smem_stride;
                r_initial_gmem_base <= s_initial_gmem_base;
                r_initial_smem_base <= s_initial_smem_base;
                r_row_len_bytes     <= s_row_len_bytes;
                r_delta             <= s_delta;
                r_dim_tiles         <= s_dim_tiles;
                r_oob_limit         <= s_oob_limit;
                r_cfill             <= s_cfill;
                r_dest_kmajor       <= s_dest_kmajor;
                r_per_lane_stride_bytes <= s_per_lane_stride_bytes;
                r_elem_bytes        <= s_elem_bytes;
                r_dest_mode         <= s_dest_mode;
                r_swizzle           <= s_swizzle;
                r_lg_ratio          <= s_lg_ratio;
                r_lg_tcN            <= s_lg_tcN;
                r_lg_nsteps         <= s_lg_nsteps;
                r_lg_bkK            <= s_lg_bkK;
            `ifdef VX_CFG_EXT_DXA_S2G_ENABLE
                r_is_s2g            <= s_is_s2g;
                r_col_limit         <= s_col_limit;
            `endif
                state_r             <= TS_ACTIVE;
                pipeline_start_r    <= 1'b1;
                setup_state_r       <= SS_IDLE;
            end else if (state_r == TS_ACTIVE && transfer_done) begin
                // Active drain complete, no staged result waiting.
                state_r <= TS_IDLE;
            end

            // ── Setup engine ─────────────────────────────────────────────
            case (setup_state_r)
            SS_IDLE: begin
                if (launch_accept) begin
                    // Latch metadata directly into staged_*.
                    s_core_id           <= req_data.core_id;
                    s_uuid              <= req_data.uuid;
                    s_wid               <= req_data.wid;
                    s_bar_addr          <= launch_bar_addr;
                `ifdef VX_CFG_EXT_DXA_ENABLE
                    s_notify_smem_done  <= 1'b1;
                `else
                    s_notify_smem_done  <= 1'b0;
                `endif
                    s_is_multicast      <= ((req_data.cta_mask
                                            & ~(`VX_CFG_NUM_WARPS'(1) << req_data.mc_rank)) != '0);
                    s_cta_mask          <= req_data.cta_mask;
                    s_mc_rank           <= req_data.mc_rank;
                    s_smem_stride       <= desc_smem_pitch;
                    s_initial_smem_base <= req_data.smem_addr;
                    s_cfill             <= desc_data.cfill;
                    s_dest_kmajor       <= dec_dest_kmajor;
                    s_per_lane_stride_bytes <= dec_per_lane_stride_bytes;
                    s_elem_bytes        <= 4'(dec_elem_bytes);
                    s_dest_mode         <= dec_dest_mode;
                    s_swizzle           <= dec_swizzle;
                    s_lg_ratio          <= dec_lg_ratio;
                    s_lg_tcN            <= dec_lg_tcN;
                    s_lg_nsteps         <= dec_lg_nsteps;
                    s_lg_bkK            <= dec_lg_bkK;
                `ifdef VX_CFG_EXT_DXA_S2G_ENABLE
                    s_is_s2g            <= req_data.is_s2g;
                    s_col_limit         <= dec_col_limit;
                `endif
                    // Rolling-cursor deltas: delta[0] is the inner-dim step.
                    // Higher deltas are precomputed below (Phase 1-3 captures).
                    s_delta[0]          <= dec_stride0;
                    s_delta[1]          <= '0;
                    s_delta[2]          <= '0;
                    s_delta[3]          <= '0;
                    s_dim_tiles[0]      <= dec_tile1;
                    s_dim_tiles[1]      <= dec_tile2;
                    s_dim_tiles[2]      <= dec_tile3;
                    s_dim_tiles[3]      <= dec_tile4;
                    // OOB limits.
                    s_oob_limit[0]      <= oob_sub(dec_size1, rank_ge2 ? req_data.coords[1][31:0] : 32'd0);
                    s_oob_limit[1]      <= oob_sub(dec_size2, rank_ge3 ? req_data.coords[2][31:0] : 32'd0);
                    s_oob_limit[2]      <= oob_sub(dec_size3, rank_ge4 ? req_data.coords[3][31:0] : 32'd0);
                    s_oob_limit[3]      <= oob_sub(dec_size4, rank_ge5 ? req_data.coords[4][31:0] : 32'd0);
                    // Operand latches (DSP inputs across phases).
                    lat_rank            <= dec_rank;
                    lat_tile1           <= dec_tile1;
                    lat_tile2           <= dec_tile2;
                    lat_tile3           <= dec_tile3;
                    lat_coord1          <= rank_ge2 ? req_data.coords[1][31:0] : 32'd0;
                    lat_coord2          <= rank_ge3 ? req_data.coords[2][31:0] : 32'd0;
                    lat_coord3          <= rank_ge4 ? req_data.coords[3][31:0] : 32'd0;
                    lat_coord4          <= rank_ge5 ? req_data.coords[4][31:0] : 32'd0;
                    lat_stride0         <= dec_stride0;
                    lat_stride1         <= dec_stride1;
                    lat_stride2         <= dec_stride2;
                    lat_stride3         <= dec_stride3;
                    // row_len = tile0×elem and dim0 offset = coord0×elem are
                    // power-of-2 shifts, resolved here (no DSP, no phase).
                    s_row_len_bytes     <= dec_row_len_bytes;
                    // Seed staged base = desc.base + dim0 offset; phases add the
                    // remaining coordN×stride(N-1) products.
                    s_initial_gmem_base <= desc_data.base_addr
                                         + `VX_CFG_MEM_ADDR_WIDTH'(dec_dim0_offset);
                    ctr_r               <= '0;
                    setup_state_r       <= SS_RUNNING;
                end
            end
            SS_RUNNING: begin
                ctr_r <= ctr_r + 4'd1;

                // ── Phase 0 capture at ctr=3 (operand reg adds +1 cycle) ──
                //   dim1 offset (coord1×stride0). row_len + dim0 offset were
                //   resolved as shifts at launch.
                if (ctr_r == 4'd3) begin
                    s_initial_gmem_base <= s_initial_gmem_base
                                         + `VX_CFG_MEM_ADDR_WIDTH'(mul_off_result);
                end

                // ── Phase 1 capture at ctr=5 (rank≥3) ──
                if (ctr_r == 4'd5 && lat_rank >= 3) begin
                    s_initial_gmem_base <= s_initial_gmem_base
                                         + `VX_CFG_MEM_ADDR_WIDTH'(mul_off_result);
                    // delta[1] = stride1 - (tile1-1)*stride0
                    s_delta[1] <= lat_stride1 - mul_dlt_result;
                end

                // ── Phase 2 capture at ctr=7 (rank≥4) ──
                if (ctr_r == 4'd7 && lat_rank >= 4) begin
                    s_initial_gmem_base <= s_initial_gmem_base
                                         + `VX_CFG_MEM_ADDR_WIDTH'(mul_off_result);
                    // delta[2] = stride2 - (tile2-1)*stride1
                    s_delta[2] <= lat_stride2 - mul_dlt_result;
                end

                // ── Phase 3 capture at ctr=9 (rank=5) ──
                if (ctr_r == 4'd9 && lat_rank >= 5) begin
                    s_initial_gmem_base <= s_initial_gmem_base
                                         + `VX_CFG_MEM_ADDR_WIDTH'(mul_off_result);
                    // delta[3] = stride3 - (tile3-1)*stride2
                    s_delta[3] <= lat_stride3 - mul_dlt_result;
                end

                // Transition to STAGED at the last capture cycle.
                if (ctr_r == done_at_ctr) begin
                    setup_state_r <= SS_STAGED;
                    ctr_r         <= '0;
                end
            end
            SS_STAGED: begin
                // Wait for promote_now to consume the staged result.
                // Handled in the promote block above.
            end
            default: setup_state_r <= SS_IDLE;
            endcase
        end
    end

    // ════════════════════════════════════════════════════════════════════
    // Output assignments
    // ════════════════════════════════════════════════════════════════════
    assign setup_params.initial_gmem_base  = r_initial_gmem_base;
    assign setup_params.initial_smem_base  = r_initial_smem_base;
    assign setup_params.row_len_bytes      = r_row_len_bytes;
    assign setup_params.delta              = r_delta;
    assign setup_params.dim_tiles          = r_dim_tiles;
    assign setup_params.oob_limit          = r_oob_limit;
    assign setup_params.cfill              = r_cfill;
    assign setup_params.dest_kmajor        = r_dest_kmajor;
    assign setup_params.per_lane_stride_bytes = r_per_lane_stride_bytes;
    assign setup_params.elem_bytes         = r_elem_bytes;
    assign setup_params.dest_mode          = r_dest_mode;
    assign setup_params.swizzle            = r_swizzle;
    assign setup_params.lg_ratio           = r_lg_ratio;
    assign setup_params.lg_tcN             = r_lg_tcN;
    assign setup_params.lg_nsteps          = r_lg_nsteps;
    assign setup_params.lg_bkK             = r_lg_bkK;

    // ════════════════════════════════════════════════════════════════════
    // Transfer contexts
    // ════════════════════════════════════════════════════════════════════
    if (CTXS == 1) begin : g_ctx1
        assign transfer_active = (state_r == TS_ACTIVE);
        assign promote_now = (setup_state_r == SS_STAGED)
                          && (state_r == TS_IDLE || transfer_done);
        assign agu_ctx = '0;
        assign ctx_active = transfer_active;
        assign ctx_meta[0] = '{core_id: r_core_id, uuid: r_uuid, bar_addr: r_bar_addr,
                               notify: r_notify_smem_done, swizzle: r_swizzle, cfill: r_cfill};
        `UNUSED_VAR (done_ctx)
        `UNUSED_VAR (agu_busy)
    end else begin : g_ctxn
        localparam CTX_W = `LOG2UP(CTXS);
        reg [CTXS-1:0]  ctx_active_r;
        reg [CTX_W-1:0] agu_ctx_r;
        dxa_ctx_meta_t  ctx_meta_r [CTXS];

        // A context is free next cycle when idle or completing now; a new
        // transfer takes the lowest free one.
        wire [CTXS-1:0]  done_mask = transfer_done ? (CTXS'(1) << done_ctx) : '0;
        wire [CTXS-1:0]  free_next = ~ctx_active_r | done_mask;
        wire [CTX_W-1:0] new_ctx;
        wire [CTXS-1:0]  new_oh;
        if (CTXS == 2) begin : g_new2
            assign new_ctx = ~free_next[0];
            assign new_oh  = CTXS'(1) << new_ctx;
        end else begin : g_newn
            // the lowest free context, one-hot: whether a lower context is
            // idle comes from the register, and the completing one (late)
            // only gates it
            assign new_oh[0] = free_next[0];
            for (genvar c = 1; c < CTXS; ++c) begin : g_oh
                wire idle_lo = (| (~ctx_active_r[c-1:0]));
                wire done_lo = transfer_done && (done_ctx < CTX_W'(c));
                assign new_oh[c] = free_next[c] && ~idle_lo && ~done_lo;
            end
            VX_onehot_encoder #(
                .N (CTXS)
            ) new_ctx_enc (
                .data_in  (new_oh),
                .data_out (new_ctx),
                `UNUSED_PIN (valid_out)
            );
        end
        // Transfers overlap only when all write row-major unicast lines; the
        // running one is the newest, the one the r_* registers hold, and every
        // older one still active was plain when the newer one started.
    `ifdef VX_CFG_EXT_DXA_S2G_ENABLE
        // a tensor store holds the worker alone
        wire r_plain = (r_dest_mode == DXA_DEST_ROWMAJOR) && ~r_is_multicast && ~r_is_s2g;
        wire s_plain = (s_dest_mode == DXA_DEST_ROWMAJOR) && ~s_is_multicast && ~s_is_s2g;
    `else
        wire r_plain = (r_dest_mode == DXA_DEST_ROWMAJOR) && ~r_is_multicast;
        wire s_plain = (s_dest_mode == DXA_DEST_ROWMAJOR) && ~s_is_multicast;
    `endif
        assign promote_now = (setup_state_r == SS_STAGED)
                          && ((& free_next) || ((| free_next) && ~agu_busy && r_plain && s_plain));
        assign transfer_active = (| ctx_active_r);

        always @(posedge clk) begin
            if (reset) begin
                ctx_active_r <= '0;
                agu_ctx_r    <= '0;
            end else begin
                ctx_active_r <= (ctx_active_r & ~done_mask)
                              | (promote_now ? new_oh : '0);
                if (promote_now) begin
                    agu_ctx_r <= new_ctx;
                end
            end
            if (promote_now) begin
                ctx_meta_r[new_ctx] <= '{core_id: s_core_id, uuid: s_uuid, bar_addr: s_bar_addr,
                                         notify: s_notify_smem_done, swizzle: s_swizzle, cfill: s_cfill};
            end
        end
        assign agu_ctx = agu_ctx_r;
        assign ctx_active = ctx_active_r;
        for (genvar c = 0; c < CTXS; ++c) begin : g_meta
            assign ctx_meta[c] = ctx_meta_r[c];
        end
        // the contexts replace the single transfer state
        `UNUSED_VAR (state_r)
        `RUNTIME_ASSERT(~transfer_done || ctx_active_r[done_ctx],
            ("%t: *** DXA setup: completion of an idle transfer context", $time))
    end

`ifndef VX_CFG_EXT_DXA_S2G_ENABLE
    `UNUSED_VAR (desc_data.size0)
`endif
    `UNUSED_VAR (req_data.meta)

endmodule
