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

`include "VX_define.vh"

// Dispatches warps for incoming CTAs from the KMU. Warps launch on NUM_LANES
// lanes in parallel: lane l owns the warps with wid % NUM_LANES == l, and each
// lane launches one of its free warps per cycle until the CTA is fully launched.
// A CTA's consecutive warps take consecutive issue slices (wid % ISSUE_WIDTH).
module VX_cta_dispatch import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_LANES = 1
) (
    input wire                      clk,
    input wire                      reset,

    // from KMU
    VX_kmu_bus_if.slave             kmu_bus_if,

    // from scheduler
    input wire [`VX_CFG_NUM_WARPS-1:0] active_warps,
    input wire                      warp_done,
    input wire [NW_WIDTH-1:0]       warp_done_wid,

    // to scheduler (one warp per lane per cycle)
    output wire [NUM_LANES-1:0]     cta_fire,
    output wire [NUM_LANES-1:0][NW_WIDTH-1:0] cta_wid,
    output wire [PC_BITS-1:0]       cta_PC,
    output wire [NUM_LANES-1:0][`VX_CFG_NUM_THREADS-1:0] cta_tmask,
    output wire [`VX_CFG_MEM_ADDR_WIDTH-1:0] cta_param,
    output wire [NUM_LANES-1:0]     cta_init,

    // CTA state for the CTA-CSR stores (see VX_csr_cta): the CTA context,
    // and each lane's warp records
    output cta_bcast_t              cta_bcast,
    output cta_lane_bcast_t [NUM_LANES-1:0] cta_lane_bcast,

    // register-file layout of the running kernel, to the operand collectors
    output gpr_layout_t             gpr_layout,
    // warp slots whose register sets fit the running kernel: a mask (bit w)
    // for wspawn, and their count for VX_CSR_RESIDENT_WARPS
    output wire [`VX_CFG_NUM_WARPS-1:0] resident_mask,
    output wire [NW_WIDTH:0]        resident_warps,

    output wire                     busy
);
    `UNUSED_SPARAM (INSTANCE_ID)
    `STATIC_ASSERT ((`VX_CFG_NUM_WARPS % NUM_LANES) == 0, ("invalid parameter"))
    localparam NUM_CTA_SLOTS= `VX_CFG_NUM_WARPS;
    localparam LANE_WIDTH   = `LOG2UP(NUM_LANES);
    localparam LCNT_WIDTH   = `CLOG2(NUM_LANES+1);
    localparam CS_BITS      = NW_WIDTH; // UP(NW_BITS): at least 1 to avoid zero-width when NUM_WARPS=1
    localparam LMEM_SIZE    = `VX_CFG_LMEM_SIZE;

    // -------------------------------------------------------------------------
    // CTA table — fixed-stride slots (no in-order reclaim).
    // Per-slot remaining-warp counts live in rem_warps_ram; occupancy is mirrored
    // in slot_valid_r to keep it off the table read path. A CTA takes the lowest
    // free slot, a cluster a window of consecutive slots from a round-robin
    // pointer; slots free immediately (out of order) when a CTA's last warp
    // retires.
    // -------------------------------------------------------------------------

    wire                    rem_warps_read;
    wire                    rem_warps_write;
    wire [CS_BITS-1:0]      rem_warps_waddr;
    wire [NW_WIDTH:0]       rem_warps_wdata;
    wire [CS_BITS-1:0]      rem_warps_raddr;
    wire [NW_WIDTH:0]       rem_warps_rdata;

    VX_dp_ram #(
        .DATAW (NW_WIDTH+1),
        .SIZE  (NUM_CTA_SLOTS),
        .RDW_MODE ("R"),
        .OUT_REG (1)
    ) rem_warps_ram (
        .clk   (clk),
        .reset (reset),
        .wren  (1'b1),
        .read  (rem_warps_read),
        .write (rem_warps_write),
        .waddr (rem_warps_waddr),
        .wdata (rem_warps_wdata),
        .raddr (rem_warps_raddr),
        .rdata (rem_warps_rdata)
    );

    reg [NUM_CTA_SLOTS-1:0] slot_valid_r;          // per-slot occupancy mirror
    reg [CS_BITS-1:0]       tail_r;                // round-robin cluster window pointer
    reg [NW_WIDTH:0]        win_k_r;               // last window's size, 0 if it was clamped

    // Fixed-stride LMEM partition: resident CTA in slot i gets LMEM base
    // i * stride, where stride = aligned_lmem_size (uniform within a kernel).
    // The product is formed from the slot and stride latched at accept, a cycle
    // later; its first reader, the context write of the first launched warp,
    // comes at least two cycles after accept.
    reg [`VX_CFG_LMEM_LOG_SIZE:0]   cur_stride_r;
    reg [`VX_CFG_LMEM_LOG_SIZE-1:0] cur_lmem_base_r;

    // Reverse lookup: warp-ID → CTA slot index. A flop array indexed by wid,
    // updated on each warp dispatch. Combinational read on warp_done lets the
    // retirement path skip the registered raddr that a DP-RAM would require.
    reg [`VX_CFG_NUM_WARPS-1:0][CS_BITS-1:0] cta_slot_per_warp_r;
    wire [CS_BITS-1:0] done_slot = cta_slot_per_warp_r[warp_done_wid];

    // Registered retirement signals. The pipeline holds two stages: warp_done_r
    // captures the retirement event, then warp_done_r_dly aligns with the
    // rem_warps_ram rdata (OUT_REG=1) for cta_done evaluation.
    reg                 warp_done_r;
    reg                 warp_done_r_dly;
    reg [CS_BITS-1:0]   done_slot_r;
    reg [CS_BITS-1:0]   done_slot_r_dly;

    // Per-lane startup record: the stub derives each lane's stack from its hart id,
    // so a slot relaunched with lanes it has not run before must run it again.
    reg [KMU_CTX_ID_BITS-1:0] cur_ctx_id_r;
    reg [`VX_CFG_NUM_WARPS-1:0][`VX_CFG_NUM_THREADS-1:0] warp_init_lanes_r;

    // -------------------------------------------------------------------------
    // FSM + per-dispatch registers
    // -------------------------------------------------------------------------
    typedef enum logic { IDLE = 0, DISPATCH = 1 } state_t;
    state_t state;

    reg [PC_BITS-1:0]               warp_PC;
    reg [PC_BITS-1:0]               entry_r;
    reg [2:0][31:0]                 block_idx_r;
    reg [2:0][CTA_TID_WIDTH:0]      block_dim_r;
    reg [1:0][CTA_TID_WIDTH-1:0]    block_last_r;
    reg [2:0][31:0]                 grid_dim_r;
    reg [`VX_CFG_MEM_ADDR_WIDTH-1:0] param_r;
    reg [CTA_TID_WIDTH:0]           block_size_r;
    reg [2:0][CTA_TID_WIDTH-1:0]    warp_step_r;
    reg [NW_WIDTH:0]                cluster_size_r;
    reg [NW_WIDTH-1:0]              cta_rank_r;
    reg [CS_BITS-1:0]               cur_slot_r;

    // Warps launched last cycle, one per lane; `order` is the warp's position
    // among them, so its CTA rank is cta_rank_r + order.
    reg [NUM_LANES-1:0]                     warp_fire_r;
    reg [NUM_LANES-1:0][NW_WIDTH-1:0]       warp_id_r;
    reg [NUM_LANES-1:0][`VX_CFG_NUM_THREADS-1:0] warp_tmask_r;
    reg [NUM_LANES-1:0][LANE_WIDTH-1:0]     warp_order_r;
    reg [NUM_LANES-1:0]                     warp_skip_init_r;
    reg [LCNT_WIDTH-1:0]                    nfired_r;
    wire                                    fire_any_r = (| warp_fire_r);

    // Thread-index window: thread_idx_r[k] is the base thread index of the warp
    // ranked cta_rank_r + k. Launching n warps shifts the window by n; the entries
    // shifted in advance by group_step_r (NUM_LANES warps), so no two advances
    // chain within a cycle.
    reg [NUM_LANES-1:0][2:0][CTA_TID_WIDTH-1:0] thread_idx_r;
    reg [2:0][CTA_TID_WIDTH-1:0]            group_step_r;

    // -------------------------------------------------------------------------
    // Free-warp selection: one candidate per issue slice
    // -------------------------------------------------------------------------
    // A warp's issue slice is wid % NUM_SLICES, and a lane's warps span
    // NUM_SLICES / NUM_LANES slices. Each slice offers its lowest free warp.
    localparam NUM_SLICES  = `VX_CFG_ISSUE_WIDTH;
    localparam SLICE_WIDTH = `LOG2UP(NUM_SLICES);
    localparam SLICE_WARPS = `VX_CFG_NUM_WARPS / NUM_SLICES;
    `STATIC_ASSERT (`IS_POW2(NUM_SLICES) && ((NUM_SLICES % NUM_LANES) == 0)
                 && ((`VX_CFG_NUM_WARPS % NUM_SLICES) == 0), ("invalid parameter"))

    // A launched warp shows in active_warps two cycles after it is picked;
    // dispatched_warps covers it until then, so no warp is offered twice. Its
    // bit drops once the warp is active, so a CTA can reuse a slot its own
    // earlier warp has exited.
    reg  [`VX_CFG_NUM_WARPS-1:0] dispatched_warps;
    reg  [`VX_CFG_NUM_WARPS-1:0] warp_fits_r;
    wire [`VX_CFG_NUM_WARPS-1:0] free_warps = ~(active_warps | dispatched_warps) & warp_fits_r;
    wire [NUM_SLICES-1:0]                  slice_ready;
    wire [NUM_SLICES-1:0][NW_WIDTH-1:0]    slice_wid;
    wire [NUM_SLICES-1:0][SLICE_WARPS-1:0] slice_oh;
    for (genvar s = 0; s < NUM_SLICES; ++s) begin : g_slice_select
        wire [SLICE_WARPS-1:0] slice_free;
        for (genvar j = 0; j < SLICE_WARPS; ++j) begin : g_free
            assign slice_free[j] = free_warps[j * NUM_SLICES + s];
        end
        wire [`LOG2UP(SLICE_WARPS)-1:0] slice_idx;
        VX_priority_encoder #(
            .N       (SLICE_WARPS),
            .REVERSE (0)
        ) priority_enc (
            .data_in   (slice_free),
            .onehot_out(slice_oh[s]),
            .index_out (slice_idx),
            .valid_out (slice_ready[s])
        );
        assign slice_wid[s] = NW_WIDTH'(slice_idx) * NW_WIDTH'(NUM_SLICES) + NW_WIDTH'(s);
    end

    wire kmu_bus_if_fire = kmu_bus_if.valid && kmu_bus_if.ready;
    // A header with a lane payload was accepted and its payload beat is next:
    // the launch's warp fires with it.
`ifdef KMU_LANE_PAYLOAD_ENABLE
    reg payload_beat;
`else
    wire payload_beat = 1'b0;
`endif
    // a launch header is accepted
    wire hdr_fire = kmu_bus_if_fire && ~payload_beat;

    // A launch is a header beat, and a payload beat when it has a lane payload.
    // The routing sidebands (kind/eop/dest) are consumed by the fan-out arbiters.
    kmu_req_t kmu_req;
    assign kmu_req = kmu_req_t'(kmu_bus_if.data[$bits(kmu_req_t)-1:0]);
    `UNUSED_VAR (kmu_bus_if.kind)
    `UNUSED_VAR (kmu_bus_if.dest)
    `UNUSED_VAR (kmu_bus_if.tail)
    `UNUSED_VAR (kmu_bus_if.eop)

    wire [2:0][31:0]       kmu_grid_dim     = kmu_req.args.grid_dim;
    wire [2:0][31:0]       kmu_block_idx    = kmu_req.args.block_idx;
    wire [CTA_TID_WIDTH:0] kmu_block_size   = kmu_req.args.block_size;
    wire [NW_WIDTH:0]      kmu_cluster_size = kmu_req.args.cluster_size;
    wire                   kmu_is_first     = kmu_req.args.is_first_of_cluster;

    // A launch with a lane payload supplies its warp's lane launch words, which
    // its lanes start with in place of computed thread indices. `payload_inflight`
    // holds the next header off while a payload warp's record is still in the
    // thread-index pipeline; `is_payload_warp`/`payload_sel` pick the
    // lane-record view being written.
    wire kmu_has_payload;
    wire payload_inflight;
    wire [`VX_CFG_NUM_THREADS-1:0][LANE_LAUNCH_BITS-1:0] payload_sel;

`ifdef KMU_LANE_PAYLOAD_ENABLE
    assign kmu_has_payload = kmu_req.has_lane_payload;
    // Held from the payload beat until the next one; the record of the warp
    // being written says whether it applies.
    reg [`VX_CFG_NUM_THREADS-1:0][KMU_LANE_PAYLOAD_BITS-1:0] payload_r;
    reg has_payload_r;

    always @(posedge clk) begin
        if (reset) begin
            payload_beat <= 1'b0;
        end else if (hdr_fire) begin
            payload_beat <= kmu_has_payload;
        end else if (kmu_bus_if_fire) begin
            payload_beat <= 1'b0;
        end
        if (hdr_fire) begin
            has_payload_r <= kmu_has_payload;
        end
        if (kmu_bus_if_fire && payload_beat) begin
            payload_r <= kmu_bus_if.data[KMU_LANE_PAYLOAD_DATAW-1:0];
        end
    end
`else
    assign kmu_has_payload = 1'b0;
`endif

    // -------------------------------------------------------------------------
    // Power-of-two NUM_THREADS arithmetic — all combinational, zero adders
    // -------------------------------------------------------------------------
    wire [NW_WIDTH:0]      kmu_num_warps;
    wire [CTA_TID_WIDTH:0] block_size_next;
    wire [`VX_CFG_NUM_THREADS-1:0] partial_tmask;
    wire                   part_warp_r;

    if (NT_BITS > 0) begin : g_nt_nonzero
        // Ceiling division block_size / NUM_THREADS: upper bits + OR of lower bits.
        // From KMU data at accept time (used to initialise table + cta_size output)
        assign kmu_num_warps = (NW_WIDTH+1)'(kmu_block_size[CTA_TID_WIDTH:NT_BITS]) + (NW_WIDTH+1)'(|kmu_block_size[NT_BITS-1:0]);
        // Shared block_size decrement: low NT_BITS bits unchanged; upper bits drop by
        // the warps launched.
        assign block_size_next = {block_size_r[CTA_TID_WIDTH:NT_BITS] - (CTA_TID_WIDTH+1-NT_BITS)'(nfired_r), block_size_r[NT_BITS-1:0]};
        // Partial-warp mask: (1 << count) - 1 where count = block_size_r[NT_BITS-1:0],
        // which launches never change.
        assign partial_tmask = (`VX_CFG_NUM_THREADS'(1) << block_size_r[NT_BITS-1:0]) - `VX_CFG_NUM_THREADS'(1);
        assign part_warp_r = (| block_size_r[NT_BITS-1:0]);
    end else begin : g_nt_zero
        // NT_BITS=0: NUM_THREADS=1, each warp has exactly 1 thread, no partial warps.
        assign kmu_num_warps = (NW_WIDTH+1)'(kmu_block_size);
        assign block_size_next = (CTA_TID_WIDTH+1)'(block_size_r - (CTA_TID_WIDTH+1)'(nfired_r));
        assign partial_tmask = `VX_CFG_NUM_THREADS'(0);
        assign part_warp_r = 1'b0;
    end

    // -------------------------------------------------------------------------
    // Register-file occupancy. Warps interleave across the GPR_NC operand
    // collectors, so warp w takes register set w / GPR_NC of its collector and
    // fits iff (w / GPR_NC + 1) * R <= GPR_ROWS, tested against a constant per w.
    // Latched at accept: it holds while the CTA's warps launch, whatever the
    // bus carries then. A CTA, and a cluster's CTAs together, must fit: their
    // warps are resident at once, so a launch past the fit could never finish.
    // The runtime refuses one; here it is an assertion, never a placement past
    // the fit, where a warp's registers would overlap another's.
    // -------------------------------------------------------------------------
    localparam GPR_NC   = `VX_CFG_ISSUE_WIDTH * `VX_CFG_NUM_OPCS;
    localparam GPR_ROWS = `VX_CFG_GPR_ROWS;
    `STATIC_ASSERT ((GPR_ROWS >= GPR_SET_REGS) && ((GPR_ROWS % 4) == 0), ("invalid VX_CFG_GPR_ROWS"))
    // R, 1..GPR_SET_REGS: the KMU and the raster launch take a DCR count of 0,
    // or one above the set, as the whole set (kmu_num_regs). A warp takes R
    // rounded up to a multiple of GPR_ALIGN (whole rows of every bank), so it
    // fits iff R <= the rows of its set rounded down to that multiple.
    `STATIC_ASSERT (((GPR_ROWS % GPR_ALIGN) == 0) && ((GPR_SET_REGS % GPR_ALIGN) == 0), ("invalid VX_CFG_GPR_ROWS"))
    localparam KREQ_W = KMU_NUM_REGS_BITS;
    wire [KREQ_W-1:0] kreq_r = kmu_req.num_regs;
    wire [`VX_CFG_NUM_WARPS-1:0] warp_fits;
    for (genvar w = 0; w < `VX_CFG_NUM_WARPS; ++w) begin : g_warp_fits
        assign warp_fits[w] = (32'(kreq_r) <= 32'((GPR_ROWS / (w / GPR_NC + 1)) & ~(GPR_ALIGN - 1)));
    end

    gpr_layout_t gpr_layout_r;
    wire layout_load = (state == IDLE) && hdr_fire;
    always_ff @(posedge clk) begin
        if (reset) begin
            warp_fits_r          <= '1;
            gpr_layout_r.size4   <= GPR_SET_W'(GPR_SET_REGS / 4);
        end else if (layout_load) begin
            warp_fits_r          <= warp_fits;
            gpr_layout_r.size4   <= GPR_SET_W'(((32'(kreq_r) + 32'(GPR_ALIGN - 1)) & ~32'(GPR_ALIGN - 1)) >> 2);
        end
    end
    assign gpr_layout = gpr_layout_r;
    `RUNTIME_ASSERT(~layout_load || ((kreq_r != '0) && (32'(kreq_r) <= 32'(GPR_SET_REGS))),
        ("%t: %s: a register count of %0d is outside 1..%0d", $time, INSTANCE_ID, kreq_r, GPR_SET_REGS))

    // The fitting slots are a prefix of the warp slots. wspawn activates none
    // past them (resident_mask), and VX_CSR_RESIDENT_WARPS reads their count,
    // so a program that spawns its own warps sizes its work to them. The count
    // is a cycle behind the mask: the launched warps read it many cycles after
    // their CTA was accepted.
    reg [NW_WIDTH:0] resident_warps_r;
    always_ff @(posedge clk) begin
        if (reset) begin
            resident_warps_r <= (NW_WIDTH+1)'(`VX_CFG_NUM_WARPS);
        end else begin
            resident_warps_r <= (NW_WIDTH+1)'($countones(warp_fits_r));
        end
    end
    assign resident_mask  = warp_fits_r;
    assign resident_warps = resident_warps_r;

    // warp_fits is a prefix of the slots, so n warps fit iff slot n-1 does
    function automatic logic warps_fit(input logic [`VX_CFG_NUM_WARPS-1:0] fits, input logic [31:0] n);
        return (n == 0) || ((n <= 32'(`VX_CFG_NUM_WARPS)) && fits[n - 1]);
    endfunction
    `IGNORE_UNUSED_BEGIN
    wire [31:0] launch_warps = 32'(kmu_num_warps) * ((kmu_cluster_size > (NW_WIDTH+1)'(1)) ? 32'(kmu_cluster_size) : 32'd1);
    `IGNORE_UNUSED_END
    `RUNTIME_ASSERT(~layout_load || warps_fit(warp_fits, launch_warps),
        ("%t: %s a launch of %0d warps (CTA of %0d, cluster of %0d) at %0d registers exceeds the %b register fit",
         $time, INSTANCE_ID, launch_warps, kmu_num_warps, kmu_cluster_size, kreq_r, warp_fits))

    // Warps still to launch, after those latched last cycle, compared with each
    // launch position k as thermometers: block_size_r retires the warps latched
    // last cycle a cycle late, so excluding them shifts the thermometers of its
    // own counts by nfired_r. full_gt[k]: more than k full warps are left;
    // rem_gt[k]: more than k warps are left.
    localparam FULL_W = CTA_TID_WIDTH + 1 - NT_BITS;
    wire [FULL_W-1:0]        full_warps_r = block_size_r[CTA_TID_WIDTH:NT_BITS];
    wire [2*NUM_LANES-1:0]   full_r_gt, rem_r_gt;
    for (genvar j = 0; j < 2*NUM_LANES; ++j) begin : g_rem_therm
        // a block holds at most 2^FULL_W-1 full warps
        if (j < (1 << FULL_W) - 1) begin : g_full_cmp
            assign full_r_gt[j] = (full_warps_r > FULL_W'(j));
        end else begin : g_full_never
            assign full_r_gt[j] = 1'b0;
        end
        if (j == 0) begin : g_first
            assign rem_r_gt[j] = full_r_gt[j] | part_warp_r;
        end else begin : g_rest
            assign rem_r_gt[j] = full_r_gt[j] | (part_warp_r & full_r_gt[j-1]);
        end
    end
    wire [LCNT_WIDTH-1:0] nfired_cur = fire_any_r ? nfired_r : '0;
    wire [NUM_LANES-1:0]  full_gt = NUM_LANES'(full_r_gt >> nfired_cur);
    wire [NUM_LANES-1:0]  rem_gt  = NUM_LANES'(rem_r_gt >> nfired_cur);

    // Launch selection. Warp rank r of a CTA runs on slice (s0 + r) mod
    // NUM_SLICES, s0 the slice of its rank 0, so any NUM_SLICES consecutive
    // ranks, a WGMMA warpgroup among them, sit on distinct slices. Rank 0 takes
    // the first slice with a free warp in round-robin order from slice_rr_r;
    // each later rank waits for a free warp on its own slice rather than take
    // one on another. Ranks launch in order, at most one per lane per cycle:
    // a cycle's run starts at the slice of its first rank, its rank k lands on
    // the next k-th slice and that slice's lane, and it stops before the first
    // rank whose slice has no free warp or past the warps left. Every start is
    // evaluated in parallel and the run's start, one-hot, picks among them.
    // A cluster's later members start exactly at slice_rr_r, waiting for it,
    // so a cluster's warps take consecutive slices from its first member's.
    // A waiting rank is released by a warp of its slice retiring. A launched
    // warp never waits on a CTA still being launched, except a cluster member
    // at a cluster barrier. W consecutive warps of a cluster hold at most
    // ceil(W / NUM_SLICES) warps of a slice, so a cluster that fits the core
    // by warp count fits it by slice, and its waiting ranks are released by
    // warps of earlier CTAs, which never wait on it. Stressed by clusters of
    // multi-warp CTAs that fill the core at ISSUE_WIDTH > FETCH_WIDTH
    // (sgemm_tcu_wg-mcast-iw4).
    reg [NW_WIDTH:0] cta_size_r;
    reg              cta_follow_r;  // a cluster member after the first
    always @(posedge clk) begin
        if (reset) begin
            cta_size_r   <= '0;
            cta_follow_r <= 1'b0;
        end else if (hdr_fire) begin
            cta_size_r   <= (NW_WIDTH+1)'(kmu_num_warps);
            cta_follow_r <= (kmu_cluster_size > (NW_WIDTH+1)'(1)) && !kmu_is_first;
        end
    end

    `STATIC_ASSERT (`IS_POW2(NUM_LANES), ("invalid parameter"))
    reg  [SLICE_WIDTH-1:0] slice_rr_r;   // where the next CTA's rank 0 looks first
    reg  [SLICE_WIDTH-1:0] cta_slice_r;  // the slice of this CTA's rank 0
    wire                   launch_en;

    // Rank 0: the ready slice with no ready slice ahead of it in the rotation,
    // or slice_rr_r for a later cluster member.
    wire first_launch = (cta_rank_r == '0) && !fire_any_r;
    wire [NUM_SLICES-1:0]  first_oh;
    wire [SLICE_WIDTH-1:0] first_slice;
    if (NUM_SLICES > 1) begin : g_first_rr
        for (genvar s = 0; s < NUM_SLICES; ++s) begin : g_first
            wire [NUM_SLICES-1:0] ahead;
            for (genvar m = 0; m < NUM_SLICES; ++m) begin : g_ahead
                assign ahead[m] = (SLICE_WIDTH'(m) - slice_rr_r) < (SLICE_WIDTH'(s) - slice_rr_r);
            end
            assign first_oh[s] = cta_follow_r ? (SLICE_WIDTH'(s) == slice_rr_r)
                                              : (slice_ready[s] && ((slice_ready & ahead) == '0));
        end
        logic [SLICE_WIDTH-1:0] first_idx;
        always @(*) begin
            first_idx = '0;
            for (integer s = 0; s < NUM_SLICES; ++s) begin
                first_idx |= first_oh[s] ? SLICE_WIDTH'(s) : '0;
            end
        end
        assign first_slice = first_idx;
    end else begin : g_first_one
        assign first_oh    = 1'b1;
        assign first_slice = '0;
        `UNUSED_VAR (slice_rr_r)
        `UNUSED_VAR (cta_follow_r)
    end

    // A later rank: the slice after the ranks already launched.
    wire [SLICE_WIDTH-1:0] next_slice = (NUM_SLICES == 1) ? '0
        : (cta_slice_r + SLICE_WIDTH'(cta_rank_r) + SLICE_WIDTH'(nfired_cur));
    wire [NUM_SLICES-1:0] start_oh = first_launch ? first_oh
                                                  : (NUM_SLICES'(1) << next_slice);

    // Per start s: rank k of the run is ready while every rank up to it is.
    wire [NUM_SLICES-1:0][NUM_LANES-1:0] run_ok;
    for (genvar s = 0; s < NUM_SLICES; ++s) begin : g_run
        for (genvar k = 0; k < NUM_LANES; ++k) begin : g_rank
            wire this_ok = slice_ready[(s + k) % NUM_SLICES] && rem_gt[k];
            if (k == 0) begin : g_first
                assign run_ok[s][k] = this_ok;
            end else begin : g_rest
                assign run_ok[s][k] = this_ok && run_ok[s][k-1];
            end
        end
    end

    // Does slot w still owe the startup for any lane a full launch activates? A
    // partial last warp re-runs the check on its own mask. Both answers are
    // taken per slice from its free warp's one-hot, and per lane the run's
    // start and the rank's full/partial decision only select between them.
    wire [`VX_CFG_NUM_WARPS-1:0] slot_owes_full, slot_owes_part;
    for (genvar w = 0; w < `VX_CFG_NUM_WARPS; ++w) begin : g_needs_init
        assign slot_owes_full[w] = ~(&warp_init_lanes_r[w]);
        assign slot_owes_part[w] = |(partial_tmask & ~warp_init_lanes_r[w]);
    end
    wire [NUM_SLICES-1:0] slice_owes_full, slice_owes_part;
    for (genvar s = 0; s < NUM_SLICES; ++s) begin : g_slice_owes
        wire [SLICE_WARPS-1:0] owes_full, owes_part;
        for (genvar j = 0; j < SLICE_WARPS; ++j) begin : g_w
            assign owes_full[j] = slot_owes_full[j * NUM_SLICES + s];
            assign owes_part[j] = slot_owes_part[j * NUM_SLICES + s];
        end
        assign slice_owes_full[s] = |(slice_oh[s] & owes_full);
        assign slice_owes_part[s] = |(slice_oh[s] & owes_part);
    end

    // Lane l takes rank (l - s) mod NUM_LANES of a run started at slice s.
    wire [NUM_LANES-1:0]                 lane_sel;
    wire [NUM_LANES-1:0][LANE_WIDTH-1:0] lane_order;
    wire [NUM_LANES-1:0][NW_WIDTH-1:0]   lane_wid;
    wire [NUM_LANES-1:0]                 lane_full;
    wire [NUM_LANES-1:0]                 lane_needs_init;
    wire [LCNT_WIDTH-1:0]                lane_cnt;
    for (genvar l = 0; l < NUM_LANES; ++l) begin : g_lane_sel
        logic                  sel, full, needs_init;
        logic [LANE_WIDTH-1:0] order;
        logic [NW_WIDTH-1:0]   wid;
        always @(*) begin
            sel        = 1'b0;
            full       = 1'b0;
            needs_init = 1'b0;
            order      = '0;
            wid        = '0;
            for (integer s = 0; s < NUM_SLICES; ++s) begin
                if (start_oh[s]) begin
                    sel        |= run_ok[s][(l - s + NUM_SLICES) % NUM_LANES];
                    full       |= full_gt[(l - s + NUM_SLICES) % NUM_LANES];
                    needs_init |= full_gt[(l - s + NUM_SLICES) % NUM_LANES]
                                ? slice_owes_full[(s + ((l - s + NUM_SLICES) % NUM_LANES)) % NUM_SLICES]
                                : slice_owes_part[(s + ((l - s + NUM_SLICES) % NUM_LANES)) % NUM_SLICES];
                    order      |= LANE_WIDTH'((l - s + NUM_SLICES) % NUM_LANES);
                    wid        |= slice_wid[(s + ((l - s + NUM_SLICES) % NUM_LANES)) % NUM_SLICES];
                end
            end
        end
        assign lane_order[l]      = order;
        assign lane_wid[l]        = wid;
        assign lane_full[l]       = full;
        assign lane_needs_init[l] = needs_init;
        assign lane_sel[l]        = launch_en && sel;
    end

    // Slice s launches its free warp when the run reaches it: rank
    // (s - t) mod NUM_SLICES of a run started at slice t, if a lane carries it.
    wire [NUM_SLICES-1:0] slice_launch;
    for (genvar s = 0; s < NUM_SLICES; ++s) begin : g_slice_launch
        logic hit;
        always @(*) begin
            hit = 1'b0;
            for (integer t = 0; t < NUM_SLICES; ++t) begin
                if (((s - t + NUM_SLICES) % NUM_SLICES) < NUM_LANES) begin
                    hit |= start_oh[t] && run_ok[t][((s - t + NUM_SLICES) % NUM_SLICES) % NUM_LANES];
                end
            end
        end
        assign slice_launch[s] = launch_en && hit;
    end
    VX_popcount #(
        .N (NUM_LANES)
    ) lane_count (
        .data_in  (lane_sel),
        .data_out (lane_cnt)
    );

    // A warp is full unless it is the CTA's last and the block size is not a
    // multiple of the warp width.
    wire [NUM_LANES-1:0][`VX_CFG_NUM_THREADS-1:0] lane_tmask;
    for (genvar l = 0; l < NUM_LANES; ++l) begin : g_lane_tmask
        assign lane_tmask[l] = lane_full[l] ? {`VX_CFG_NUM_THREADS{1'b1}} : partial_tmask;
    end

    // One thread-index advance by `step`, with a single wrap per dimension: every
    // step is normalized below the block dimensions. Y and Z are formed for both
    // carries in parallel, so the lower dimension's wrap only selects.
    function automatic logic [2:0][CTA_TID_WIDTH-1:0] tid_advance (
        input logic [2:0][CTA_TID_WIDTH-1:0] base,
        input logic [2:0][CTA_TID_WIDTH-1:0] step,
        input logic [CTA_TID_WIDTH:0]        bdim_x,
        input logic [CTA_TID_WIDTH:0]        bdim_y
    );
        logic [CTA_TID_WIDTH:0] nx, ny0, ny1;
        logic wx, wy0, wy1;
        logic [CTA_TID_WIDTH-1:0] y0, y1, z0, z1;
        nx  = {1'b0, base[0]} + {1'b0, step[0]};
        wx  = (nx >= bdim_x);
        ny0 = {1'b0, base[1]} + {1'b0, step[1]};
        ny1 = {1'b0, base[1]} + {1'b0, step[1]} + (CTA_TID_WIDTH+1)'(1);
        wy0 = (ny0 >= bdim_y);
        wy1 = (ny1 >= bdim_y);
        y0  = wy0 ? CTA_TID_WIDTH'(ny0 - bdim_y) : CTA_TID_WIDTH'(ny0);
        y1  = wy1 ? CTA_TID_WIDTH'(ny1 - bdim_y) : CTA_TID_WIDTH'(ny1);
        z0  = base[2] + step[2];
        z1  = base[2] + step[2] + CTA_TID_WIDTH'(1);
        tid_advance[0] = wx ? CTA_TID_WIDTH'(nx - bdim_x) : CTA_TID_WIDTH'(nx);
        tid_advance[1] = wx ? y1 : y0;
        tid_advance[2] = (wx ? wy1 : wy0) ? z1 : z0;
    endfunction

    // The window after the warps latched last cycle launch: entries shift down by
    // nfired_r, and the ones shifted in are the entries they replace advanced by
    // one group step.
    wire [NUM_LANES-1:0][2:0][CTA_TID_WIDTH-1:0] thread_idx_grp;
    wire [NUM_LANES-1:0][2:0][CTA_TID_WIDTH-1:0] thread_idx_adv;
    for (genvar k = 0; k < NUM_LANES; ++k) begin : g_tid_window
        assign thread_idx_grp[k] = tid_advance(thread_idx_r[k], group_step_r, block_dim_r[0], block_dim_r[1]);
        reg [2:0][CTA_TID_WIDTH-1:0] shifted;
        always @(*) begin
            shifted = thread_idx_r[k];
            for (integer n = 1; n <= NUM_LANES; ++n) begin
                if (int'(nfired_r) == n) begin
                    shifted = ((k + n) < NUM_LANES) ? thread_idx_r[(k + n) % NUM_LANES]
                                                    : thread_idx_grp[(k + n) % NUM_LANES];
                end
            end
        end
        assign thread_idx_adv[k] = shifted;
    end

    // Kernel constants of the window: the base thread indices of ranks 0..NUM_LANES-1
    // and the NUM_LANES-warp step, built by stepping warp_step_r once per cycle
    // whenever a launch's block shape differs from the last one's.
    reg [NUM_LANES-1:0][2:0][CTA_TID_WIDTH-1:0] thread_idx_init_r;
    reg [2:0][CTA_TID_WIDTH-1:0] shape_step_r;
    reg [2:0][CTA_TID_WIDTH:0]   shape_dim_r;
    reg [LCNT_WIDTH-1:0]         init_cnt_r;
    reg [2:0][CTA_TID_WIDTH-1:0] init_acc_r;
    wire                         init_busy = (init_cnt_r != '0);
    wire [2:0][CTA_TID_WIDTH-1:0] init_next = tid_advance(init_acc_r, warp_step_r, block_dim_r[0], block_dim_r[1]);
    wire shape_new = (NUM_LANES > 1) && !kmu_has_payload
                  && ((kmu_req.args.warp_step != shape_step_r)
                   || (kmu_req.args.block_dim != shape_dim_r));

    // The window: a launch header reloads it (cleared for a new shape), the
    // window build writes one entry per cycle, and launches shift it. No warp
    // launches while the window is built, so the three writes are exclusive and
    // the shift, the deepest input, takes the last select.
    `RUNTIME_ASSERT(reset || ~(init_busy && fire_any_r), ("%t: %s window shifted while being built", $time, INSTANCE_ID))
    always @(posedge clk) begin
        if (~reset) begin
            for (integer k = 0; k < NUM_LANES; ++k) begin
                if ((state == DISPATCH) && fire_any_r) begin
                    thread_idx_r[k] <= thread_idx_adv[k];
                end else if ((state == IDLE) && kmu_bus_if_fire) begin
                    thread_idx_r[k] <= shape_new ? '0 : thread_idx_init_r[k];
                end else if ((state == DISPATCH) && init_busy && (int'(init_cnt_r) == k)) begin
                    thread_idx_r[k] <= init_next;
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // Retirement decode — pipeline:
    //   T0: warp_done arrives; done_slot = cta_slot_per_warp_r[warp_done_wid].
    //   T1: warp_done_r/done_slot_r latched; rem_warps_ram read issued.
    //   T2: rem_warps_rdata available; cta_done evaluated using
    //       warp_done_r_dly + done_slot_r_dly. Two-cycle write forwarding
    //       handles back-to-back retirements to the same slot:
    //         _r  covers 1-cycle gap (write set last cycle, still asserted)
    //         _rr covers 2-cycle gap (write asserted but not yet visible to a
    //                                  read sampled at the same RAM cycle —
    //                                  RDW_MODE="R" + OUT_REG=1 gives the read
    //                                  the pre-write value)
    // -------------------------------------------------------------------------
    reg rem_warps_write_r;
    reg [CS_BITS-1:0] rem_warps_waddr_r;
    reg [NW_WIDTH:0]  rem_warps_wdata_r;
    reg rem_warps_write_rr;
    reg [CS_BITS-1:0] rem_warps_waddr_rr;
    reg [NW_WIDTH:0]  rem_warps_wdata_rr;

    wire [NW_WIDTH:0] rem_warps_rdata_fwd =
        (rem_warps_write_r  && (rem_warps_waddr_r  == done_slot_r_dly)) ? rem_warps_wdata_r  :
        (rem_warps_write_rr && (rem_warps_waddr_rr == done_slot_r_dly)) ? rem_warps_wdata_rr :
        rem_warps_rdata;
    wire cta_done = warp_done_r_dly
                 && slot_valid_r[done_slot_r_dly]
                 && (rem_warps_rdata_fwd == (NW_WIDTH+1)'(1));

    // -------------------------------------------------------------------------
    // Admission control — fixed-stride LMEM slots
    // -------------------------------------------------------------------------
    //
    // Within one kernel every CTA has the same aligned LMEM footprint, so LMEM
    // is partitioned into equal slots of pitch `stride = aligned_lmem_size`.
    // Resident CTA in slot i owns LMEM bytes [i*stride, (i+1)*stride). The
    // occupancy bound `usable = min(NUM_WARPS, floor(LMEM/stride))` is a
    // kernel constant that arrives with each CTA as a flop-driven thermometer,
    // so the per-CTA admission/ready path sees only a free-slot test, never the
    // divide/encode.
    //
    // A CTA alone in its cluster has no placement constraint: it takes the lowest
    // free usable slot, so it waits only for capacity, never for one particular
    // CTA to retire.
    //
    // Cluster co-residency: the first CTA of a cluster (is_first_of_cluster)
    // reserves K = cluster_size CONSECUTIVE usable slots at the round-robin
    // pointer, pre-wrapping the slot window to 0 if it would overrun the usable
    // range. Members 2..K then take the following slots, so member r lands at
    // issuer_base + r*stride — exactly what DXA multicast resolves. Slots free
    // immediately (out of order) on retire.

    localparam LMEM_LOG = `VX_CFG_LMEM_LOG_SIZE;

    // Per-CTA LMEM footprint, aligned to LMEM_SLOT_ALIGN by the KMU, so every
    // slot base is too (DXA multicast resolves receiver addresses as
    // issuer_addr + r*smem_stride; a non-aligned stride would target the wrong
    // block).
    wire [LMEM_LOG:0] stride = kmu_req.aligned_lmem_size;
    wire is_first_of_cluster = kmu_is_first;

    // Occupancy bound as a thermometer, a kernel constant the KMU computes once
    // and every launch beat carries: usable_therm[m-1] is set iff m slots fit.
    // Each CTA is admitted against its own kernel's map, from a flop-driven bus
    // field, so the ready path sees only a free-slot test.
    localparam PROD_W = LMEM_LOG + NW_WIDTH + 2;
    wire [NUM_CTA_SLOTS-1:0] usable_therm = kmu_req.lmem_slots;

    // `data` is a launch descriptor only while `valid` is high: the launch buffers
    // reset the valid bit alone, so an idle beat carries arbitrary bits.
    `RUNTIME_ASSERT(~kmu_bus_if.valid || payload_beat || (stride == 0) || (PROD_W'(stride) <= PROD_W'(LMEM_SIZE)),
        ("%t: %s CTA shared-memory footprint %0d exceeds the %0d-byte capacity; the CTA overruns its slot", $time, INSTANCE_ID, stride, LMEM_SIZE))
    `RUNTIME_ASSERT(~kmu_bus_if.valid || payload_beat || kmu_slots_valid(kmu_req),
        ("%t: %s slot map %b does not match the %0d-byte CTA footprint", $time, INSTANCE_ID, usable_therm, stride))

    // A cluster member's slot base is either the round-robin tail or slot 0: the
    // tail is normalized to 0 when a kernel transition shrank the usable range
    // below it, and a window that would overrun the usable range pre-wraps to 0.
    // Every test is a bit of the registered maps shifted by the tail:
    // tail_room[j] is set iff slot tail+j is usable.
    wire [NUM_CTA_SLOTS:0]   usable_room = {1'b0, usable_therm};
    wire [NUM_CTA_SLOTS:0]   tail_room = usable_room >> tail_r;
    wire [NUM_CTA_SLOTS-1:0] tail_busy = slot_valid_r >> tail_r;
    if (NUM_CTA_SLOTS > 1) begin : g_room_top
        `UNUSED_VAR (tail_room[NUM_CTA_SLOTS])
    end

    // Window of K = max(cluster_size, 1) slots. The fit test may take K unclamped:
    // a K above the usable count never fits past slot 0, and at tail 0 both bases
    // agree. The window mask is clamped to the usable count, as a cluster larger
    // than co-residency degenerates to a clamp.
    wire [NUM_CTA_SLOTS-1:0] cluster_therm;
    for (genvar j = 0; j < NUM_CTA_SLOTS; ++j) begin : g_cluster_therm
        assign cluster_therm[j] = (j == 0) || (kmu_cluster_size > (NW_WIDTH+1)'(j));
    end
    wire [NUM_CTA_SLOTS-1:0] window_ones = cluster_therm & usable_therm;
    wire window_fits_tail = ((cluster_therm & ~tail_room[NUM_CTA_SLOTS-1:0]) == '0);
    wire window_free_tail = ((tail_busy & window_ones) == '0);
    wire window_free_zero = ((slot_valid_r & window_ones) == '0);

    // The tail is a multiple of the last window's size, so a window of another
    // size, or one after a clamped window, restarts at slot 0: every window
    // stays aligned to its size across launches.
    wire win_k_new   = (kmu_cluster_size != win_k_r);
    wire win_clamped = ((cluster_therm & ~usable_therm) != '0)
                    || (kmu_cluster_size > (NW_WIDTH+1)'(NUM_CTA_SLOTS));
    wire tail_usable = tail_room[0];
    wire base_zero   = is_first_of_cluster ? (~window_fits_tail | win_k_new) : ~tail_usable;

    // Lowest free usable slot, from registered maps only.
    wire [NUM_CTA_SLOTS-1:0] slot_free = usable_therm & ~slot_valid_r;
    wire [NUM_CTA_SLOTS-1:0] free_onehot;
    wire [CS_BITS-1:0]       free_slot;
    wire                     free_any;
    VX_priority_encoder #(
        .N (NUM_CTA_SLOTS)
    ) free_slot_enc (
        .data_in   (slot_free),
        .onehot_out(free_onehot),
        .index_out (free_slot),
        .valid_out (free_any)
    );

    wire is_single = (kmu_cluster_size <= (NW_WIDTH+1)'(1));
    wire [CS_BITS-1:0] base_slot = is_single ? free_slot
                                 : (base_zero ? CS_BITS'(0) : tail_r);

    // The same slot as a mask for slot_valid_r. The tail is decoded from its
    // register, so the late base_zero only selects between decoded masks.
    wire [NUM_CTA_SLOTS-1:0] tail_onehot = NUM_CTA_SLOTS'(1) << tail_r;
    wire [NUM_CTA_SLOTS-1:0] base_onehot = is_single ? free_onehot
                                         : (base_zero ? NUM_CTA_SLOTS'(1) : tail_onehot);

    // Occupancy updates: an admitted CTA sets its slot, a finished one clears
    // its own; the two never meet, as an admitted slot was free.
    wire [NUM_CTA_SLOTS-1:0] slot_set   = hdr_fire ? base_onehot : '0;
    wire [NUM_CTA_SLOTS-1:0] slot_clear = NUM_CTA_SLOTS'(cta_done) << done_slot_r_dly;

    // Round-robin advance: next slot wraps to 0 at the usable count.
    wire [CS_BITS-1:0] tail_inc = tail_r + CS_BITS'(1);
    wire [CS_BITS-1:0] next_tail = base_zero ? CS_BITS'(usable_room[1])
                                 : (tail_room[1] ? tail_inc : CS_BITS'(0));

    // Admission: a single CTA needs any free slot; a following cluster member
    // needs its slot free; a first-of-cluster needs all K window slots free. The
    // window [base_slot, base_slot+K) never overruns the usable range, so the
    // mask is built at NUM_CTA_SLOTS width directly.
    wire cluster_window_free = (window_fits_tail && !win_k_new) ? window_free_tail : window_free_zero;
    wire single_slot_free = tail_usable ? ~tail_busy[0] : ~slot_valid_r[0];
    wire admit_ok = is_single ? free_any
                  : (is_first_of_cluster ? cluster_window_free : single_slot_free);

    // A member's cluster rank is its slot modulo the cluster size, so a window
    // starts at a multiple of it; and an admitted slot lies within the current
    // kernel's capacity (slot 0 is always granted).
    `RUNTIME_ASSERT(~(kmu_bus_if_fire && (state == IDLE) && !is_single && is_first_of_cluster)
                 || ((32'(base_slot) % 32'(kmu_cluster_size)) == 0),
        ("%t: %s cluster window at slot %0d is not aligned to its size %0d", $time, INSTANCE_ID, base_slot, kmu_cluster_size))
    `RUNTIME_ASSERT(~(kmu_bus_if_fire && (state == IDLE)) || (base_slot == '0) || (stride == 0)
                 || ((32'(base_slot) + 32'd1) * 32'(stride) <= 32'(LMEM_SIZE)),
        ("%t: %s slot %0d is outside the capacity for a %0d-byte CTA", $time, INSTANCE_ID, base_slot, stride))
    // A launch's lane payload lands in the warp record TID_STAGES cycles after the
    // warp fires (the thread-index ripple), but payload_r is a single bank. So a
    // payload beat must not overwrite it while an earlier payload warp is still in
    // that pipeline, or the earlier warp's record is written from the later
    // launch's words. The header is held off for that window, as is every header
    // (its payload kind not decoded into the ready path), so the payload beat that
    // follows is always taken and its warp fires the cycle after the header;
    // pipelining the words instead would cost NUM_THREADS x LANE_LAUNCH_BITS per
    // stage.
    // With no launch presented, ready says whether a CTA alone in its cluster
    // would be admitted now, against the slot map of the last admitted launch:
    // the launch routers bind a CTA to this core only then (late binding). It
    // reads registers only, as the idle data carries arbitrary bits.
    // Admitted means started: besides a free slot, the core has a free warp
    // whose registers fit for every warp of the CTA, sized as the last admitted
    // one. A slot alone is not enough: slots are counted by LMEM, and a core
    // whose warps are all taken would hold a bound CTA until one of its own
    // CTAs retires while another core could start it now. The count is
    // registered off the ready path, so it is a cycle old. That is exact for
    // picks: the dispatcher returns to IDLE a cycle after its last pick, when
    // the count already holds it (dispatched_warps); an exit shows a cycle late.
    reg [NUM_CTA_SLOTS-1:0] idle_usable_r;
    always @(posedge clk) begin
        if (reset) begin
            idle_usable_r <= '1;
        end else if (hdr_fire) begin
            idle_usable_r <= usable_therm;
        end
    end
    wire [`CLOG2(`VX_CFG_NUM_WARPS+1)-1:0] free_warp_cnt;
    VX_popcount #(
        .N (`VX_CFG_NUM_WARPS)
    ) free_warp_count (
        .data_in  (free_warps),
        .data_out (free_warp_cnt)
    );
    reg idle_warps_r;
    always @(posedge clk) begin
        if (reset) begin
            idle_warps_r <= 1'b1;
        end else begin
            idle_warps_r <= ((NW_WIDTH+1)'(free_warp_cnt) >= cta_size_r);
        end
    end
    wire idle_ready = (state == IDLE) && ((idle_usable_r & ~slot_valid_r) != '0) && !rem_warps_write_r
                   && idle_warps_r;
`ifdef KMU_LANE_PAYLOAD_ENABLE
    assign kmu_bus_if.ready = kmu_bus_if.valid
        ? (((state == IDLE) && admit_ok && !rem_warps_write_r && !payload_inflight) || payload_beat)
        : (idle_ready && !payload_inflight);
`else
    assign kmu_bus_if.ready = kmu_bus_if.valid
        ? ((state == IDLE) && admit_ok && !rem_warps_write_r)
        : idle_ready;
    `UNUSED_VAR (payload_inflight)
`endif
    // A payload launch is one warp: its words are one warp's lanes.
    `RUNTIME_ASSERT(~(hdr_fire && kmu_has_payload) || (kmu_num_warps == (NW_WIDTH+1)'(1)),
        ("%t: %s a launch with a lane payload spans %0d warps", $time, INSTANCE_ID, kmu_num_warps))
    `RUNTIME_ASSERT(~(kmu_bus_if_fire && payload_beat) || !payload_inflight,
        ("%t: %s a payload beat overwrites the words of a warp still in the thread-index pipeline", $time, INSTANCE_ID))

    // -------------------------------------------------------------------------
    // BRAM access
    // -------------------------------------------------------------------------

    // rem_warps_ram access — retirement exclusively owns the read port.
    // cta_size_r is captured at accept time (kmu_num_warps) to avoid contention.
    assign rem_warps_read  = warp_done_r;
    assign rem_warps_raddr = done_slot_r;

    // A pending retirement write holds admission off, so the two writers never
    // meet and the address and data select on it alone, off the ready path.
    assign rem_warps_write = (kmu_bus_if_fire && state == IDLE) || rem_warps_write_r;
    assign rem_warps_waddr = rem_warps_write_r ? rem_warps_waddr_r : base_slot;
    assign rem_warps_wdata = rem_warps_write_r ? rem_warps_wdata_r : (NW_WIDTH+1)'(kmu_num_warps);

    // -------------------------------------------------------------------------
    // Sequential
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (reset) begin
            state           <= IDLE;
            warp_fire_r     <= '0;
            warp_id_r       <= '0;
            warp_tmask_r    <= '0;
            warp_order_r    <= '0;
            nfired_r        <= '0;
            slice_rr_r      <= '0;
            cta_slice_r     <= '0;
            init_cnt_r      <= '0;
            shape_step_r    <= '0;
            shape_dim_r     <= '0;
            thread_idx_init_r <= '0;
            group_step_r    <= '0;
            init_acc_r      <= '0;
            cur_ctx_id_r    <= '0;
            warp_init_lanes_r <= '0;
            warp_skip_init_r <= '0;
            tail_r          <= '0;
            win_k_r         <= '0;
            cur_stride_r    <= '0;
            slot_valid_r    <= '0;
            dispatched_warps<= '0;
            warp_done_r     <= 0;
            warp_done_r_dly <= 0;
            done_slot_r     <= '0;
            done_slot_r_dly <= '0;
            cur_slot_r      <= '0;
            cluster_size_r <= (NW_WIDTH+1)'(1);  // default: no grouping
            rem_warps_waddr_r <= '0;
            rem_warps_wdata_r <= '0;
            rem_warps_write_r <= 0;
            rem_warps_waddr_rr <= '0;
            rem_warps_wdata_rr <= '0;
            rem_warps_write_rr <= 0;
            cta_slot_per_warp_r <= '0;

        end else begin

            // ---- Register retirement signals (1-stage pipeline aligned with
            //      rem_warps_ram OUT_REG=1 latency) ---------------------------
            warp_done_r     <= warp_done;
            warp_done_r_dly <= warp_done_r;
            if (warp_done) done_slot_r <= done_slot;
            done_slot_r_dly <= done_slot_r;

            // ---- wid → cta-slot map: latch on warp dispatch ----------------
            // (Read by the retirement path to recover the slot index of a
            // finishing warp.)
            for (integer l = 0; l < NUM_LANES; ++l) begin
                if (lane_sel[l]) begin
                    cta_slot_per_warp_r[lane_wid[l]] <= cur_slot_r;
                end
            end

            // ---- Warp retirement -------------------------------------------
            // Snapshot _r into _rr so 2-cycle forwarding can cover the
            // window where the rem_warps_ram read started concurrently with
            // a pending write (RDW_MODE="R" returns the pre-write value).
            rem_warps_write_rr <= rem_warps_write_r;
            rem_warps_waddr_rr <= rem_warps_waddr_r;
            rem_warps_wdata_rr <= rem_warps_wdata_r;
            if (warp_done_r_dly && slot_valid_r[done_slot_r_dly]) begin
                rem_warps_waddr_r <= done_slot_r_dly;
                rem_warps_wdata_r <= rem_warps_rdata_fwd - 1;
                rem_warps_write_r <= 1;
            end else begin
                rem_warps_write_r <= 0;
            end

            slot_valid_r <= (slot_valid_r & ~slot_clear) | slot_set;

            // ---- FSM -------------------------------------------------------
            case (state)
                IDLE: begin
                    // The last CTA's last warps turn active after the launch
                    // ends; the idle free-warp count must not keep them taken.
                    dispatched_warps <= dispatched_warps & ~active_warps;
                    if (kmu_bus_if_fire) begin
                        if (kmu_req.ctx_id != cur_ctx_id_r) begin
                            cur_ctx_id_r <= kmu_req.ctx_id;
                            warp_init_lanes_r <= '0;
                        end
                        warp_PC      <= kmu_req.PC;
                        entry_r      <= kmu_req.entry;
                        block_idx_r  <= kmu_block_idx;
                        block_dim_r  <= kmu_req.args.block_dim;
                        for (integer d = 0; d < 2; ++d) begin
                            block_last_r[d] <= CTA_TID_WIDTH'(kmu_req.args.block_dim[d] - (CTA_TID_WIDTH+1)'(1));
                        end
                        grid_dim_r   <= kmu_grid_dim;
                        param_r      <= kmu_req.param;
                        block_size_r <= kmu_block_size;
                        warp_step_r  <= kmu_req.args.warp_step;
                        cluster_size_r <= kmu_cluster_size;
                        cta_rank_r   <= '0;
                        group_step_r <= (NUM_LANES == 1) ? kmu_req.args.warp_step : group_step_r;
                        // A new block shape rebuilds the window constants before launching.
                        if (shape_new) begin
                            shape_step_r <= kmu_req.args.warp_step;
                            shape_dim_r  <= kmu_req.args.block_dim;
                            init_cnt_r   <= LCNT_WIDTH'(1);
                            init_acc_r   <= '0;
                        end

                        // Fixed-stride placement: this CTA lands in slot base_slot
                        // at LMEM base base_slot * stride. Only a cluster member
                        // advances the round-robin pointer, to next_tail (wraps at
                        // the usable count). Slots free out of order on retirement,
                        // so a cluster's window is checked free up front (admit_ok)
                        // rather than reclaimed in order.
                        cur_stride_r <= stride;
                        if (!is_single) begin
                            tail_r <= (`VX_CFG_NUM_WARPS > 1) ? next_tail : CS_BITS'(0);
                            if (is_first_of_cluster) begin
                                win_k_r <= win_clamped ? '0 : kmu_cluster_size;
                            end
                        end
                        cur_slot_r <= base_slot;
                        dispatched_warps <= '0;
                        state <= DISPATCH;
                    end
                end

                DISPATCH: begin
                    for (integer l = 0; l < NUM_LANES; ++l) begin
                        warp_fire_r[l]  <= lane_sel[l];
                        if (lane_sel[l]) begin
                            warp_id_r[l]    <= lane_wid[l];
                            warp_tmask_r[l] <= lane_tmask[l];
                            warp_order_r[l] <= lane_order[l];
                            warp_skip_init_r[l] <= ~lane_needs_init[l];
                        end
                    end
                    for (integer w = 0; w < `VX_CFG_NUM_WARPS; ++w) begin
                        dispatched_warps[w] <= (dispatched_warps[w] && !active_warps[w])
                            || (slice_launch[w % NUM_SLICES] && slice_oh[w % NUM_SLICES][w / NUM_SLICES]);
                    end
                    nfired_r  <= lane_cnt;
                    // rank 0's slice is the one it launches on; the next CTA
                    // looks first past this CTA's last rank
                    if (first_launch) begin
                        cta_slice_r <= first_slice;
                    end
                    if (fire_any_r && (cta_rank_r == '0)) begin
                        slice_rr_r <= cta_slice_r + SLICE_WIDTH'(cta_size_r);
                    end

                    if (fire_any_r) begin
                        cta_rank_r   <= cta_rank_r + NW_WIDTH'(nfired_r);
                        block_size_r <= block_size_next;
                        for (integer l = 0; l < NUM_LANES; ++l) begin
                            if (warp_fire_r[l]) begin
                                warp_init_lanes_r[warp_id_r[l]] <= warp_init_lanes_r[warp_id_r[l]] | warp_tmask_r[l];
                            end
                        end
                        if (~rem_gt[0]) begin
                            state <= IDLE;
                        end
                    end

                    // window constants: step warp_step_r once per cycle
                    if (init_busy) begin
                        if (int'(init_cnt_r) < NUM_LANES) begin
                            for (integer k = 0; k < NUM_LANES; ++k) begin
                                if (int'(init_cnt_r) == k) begin
                                    thread_idx_init_r[k] <= init_next;
                                end
                            end
                            init_cnt_r <= init_cnt_r + LCNT_WIDTH'(1);
                        end else begin
                            group_step_r <= init_next;
                            init_cnt_r   <= '0;
                        end
                        init_acc_r <= init_next;
                    end
                end
                default:;
            endcase
        end
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            cur_lmem_base_r <= '0;
        end else begin
            cur_lmem_base_r <= (LMEM_LOG)'((LMEM_LOG+NW_WIDTH+1)'(cur_slot_r) * (LMEM_LOG+NW_WIDTH+1)'(cur_stride_r));
        end
    end

    // -------------------------------------------------------------------------
    // Outputs — all driven combinationally from registered state
    // -------------------------------------------------------------------------
    // Launch-time CTA CSRs assembled from FSM state; feed the context tables
    // and cta_param.
    cta_csrs_t cta_csrs;

    // A payload launch's warp fires in the cycle its payload beat is accepted:
    // the words land in payload_r with it, and the record reads them TID_STAGES
    // cycles later.
    assign launch_en = (state == DISPATCH) && !init_busy
                    && (!payload_beat || kmu_bus_if.valid);

    assign cta_fire  = warp_fire_r;
    assign cta_wid   = warp_id_r;
    assign cta_PC    = warp_PC;
    assign cta_tmask = warp_tmask_r;
    assign cta_param = cta_csrs.param;
    assign cta_init  = ~warp_skip_init_r;

    assign cta_csrs.cta_id     = cur_slot_r;
    assign cta_csrs.cta_rank   = cta_rank_r;
    assign cta_csrs.cta_size   = cta_size_r;
    assign cta_csrs.block_idx  = block_idx_r;
    assign cta_csrs.block_dim  = block_dim_r;
    assign cta_csrs.grid_dim   = grid_dim_r;
    assign cta_csrs.entry      = entry_r;
    assign cta_csrs.param      = param_r;
    assign cta_csrs.lmem_addr  = `VX_CFG_MEM_ADDR_WIDTH'(`VX_MEM_LMEM_BASE_ADDR)
                               | `VX_CFG_MEM_ADDR_WIDTH'(cur_lmem_base_r);
    assign cta_csrs.cluster_size = 32'(cluster_size_r);

    // The accept cycle (hdr_fire) is covered by the issuer of the launch,
    // the socket, so busy has no path from this unit's inputs. Without it, a
    // registered busy aggregation would leave a 1-cycle device-busy gap on the
    // final CTA, which the host's edge-sensitive idle-wait latches as premature
    // completion.
    assign busy = (state == DISPATCH);

    // -------------------------------------------------------------------------
    // CTA context storage + per-thread coordinate expansion
    // -------------------------------------------------------------------------
    // Per-CTA context and per-warp residue, broadcast at launch to the CTA-CSR
    // stores, which resolve CTA CSRs in one cycle with no divider.

    // Per-CTA context write port, shared by every lane.
    wire                  cta_ctx_write;
    wire [NCTA_WIDTH-1:0] cta_ctx_waddr;
    cta_ctx_t             cta_ctx_wdata;

    // Per-lane CTA thread coordinates, expanded divide-free from the warp base
    // (lane 0 = base; each later lane steps +1 along X with a single wrap into Y
    // then Z) and stored in cta_warp_ram so CTA_THREAD_ID reads cost one cycle
    // with no divider. The expansion is a serial ripple, so it is pipelined
    // TID_STEP lanes/cycle to meet timing; each launch lane has its own pipeline.
    // cta_warp_ram is read many cycles after a warp launches (fetch/decode/issue
    // latency >> TID_STAGES), so the added write latency is hidden.
    // one step per stage once the ripple across many threads is the long path
    localparam TID_STEP   = (`VX_CFG_NUM_THREADS > 8) ? 1 : 2;
    localparam TID_STAGES = (`VX_CFG_NUM_THREADS - 1 + TID_STEP - 1) / TID_STEP;

    function automatic logic [2:0][CTA_TID_WIDTH-1:0] tid_next (
        input logic [2:0][CTA_TID_WIDTH-1:0] prev,
        input logic [CTA_TID_WIDTH-1:0]      last_x,
        input logic [CTA_TID_WIDTH-1:0]      last_y
    );
        // prev is a reduced coordinate (prev[0] <= last_x, prev[1] <= last_y:
        // the warp bases come from tid_advance), so a +1 step wraps exactly
        // when it leaves the last index, and wraps to 0. The wraps are equality
        // tests on prev itself, beside the increments rather than after them.
        logic wx, wy;
        wx = (prev[0] == last_x);
        wy = wx && (prev[1] == last_y);
        tid_next[0] = wx ? '0 : (prev[0] + CTA_TID_WIDTH'(1));
        tid_next[1] = wy ? '0 : (wx ? (prev[1] + CTA_TID_WIDTH'(1)) : prev[1]);
        tid_next[2] = wy ? (prev[2] + CTA_TID_WIDTH'(1)) : prev[2];
    endfunction

    typedef logic [`VX_CFG_NUM_THREADS-1:0][2:0][CTA_TID_WIDTH-1:0] cta_tid_arr_t;

    wire [NUM_LANES-1:0] lane_payload_inflight;

    for (genvar l = 0; l < NUM_LANES; ++l) begin : g_lanes
        cta_tid_arr_t                          tidp_tid [TID_STAGES+1];
        wire [TID_STAGES:0]                    tidp_valid;
        wire [TID_STAGES:0][NW_WIDTH-1:0]      tidp_wid;
        wire [TID_STAGES:0][NW_WIDTH-1:0]      tidp_rank;
        // The last index of each dimension, block_dim - 1: block_dim spans
        // 1..NUM_WARPS*NUM_THREADS, so its last index is a thread index.
        wire [TID_STAGES:0][CTA_TID_WIDTH-1:0] tidp_last_x;
        wire [TID_STAGES:0][CTA_TID_WIDTH-1:0] tidp_last_y;

        // stage 0: combinational inputs; seed lane 0 with the warp base.
        cta_tid_arr_t tidp_tid0;
        always @(*) begin
            tidp_tid0 = '0;
            tidp_tid0[0] = thread_idx_r[warp_order_r[l]];
        end
        assign tidp_tid[0]   = tidp_tid0;
        assign tidp_valid[0] = warp_fire_r[l];
        assign tidp_wid[0]   = warp_id_r[l];
        assign tidp_rank[0]  = cta_csrs.cta_rank + NW_WIDTH'(warp_order_r[l]);
        assign tidp_last_x[0] = block_last_r[0];
        assign tidp_last_y[0] = block_last_r[1];

        for (genvar s = 1; s <= TID_STAGES; ++s) begin : g_tid_pipe
            cta_tid_arr_t nxt;
            always @(*) begin
                nxt = tidp_tid[s-1];
                for (integer k = 0; k < TID_STEP; k = k + 1) begin
                    if (((s-1)*TID_STEP + k + 1) < `VX_CFG_NUM_THREADS) begin
                        nxt[(s-1)*TID_STEP + k + 1] = tid_next(nxt[(s-1)*TID_STEP + k], tidp_last_x[s-1], tidp_last_y[s-1]);
                    end
                end
            end
            reg                    v_r;
            reg [NW_WIDTH-1:0]     wid_r, rank_r;
            reg [CTA_TID_WIDTH-1:0] last_x_r, last_y_r;
            cta_tid_arr_t          tid_r;
            always @(posedge clk) begin
                if (reset) begin
                    v_r <= 1'b0;
                end else begin
                    v_r <= tidp_valid[s-1];
                end
                tid_r  <= nxt;
                wid_r  <= tidp_wid[s-1];
                rank_r <= tidp_rank[s-1];
                last_x_r <= tidp_last_x[s-1];
                last_y_r <= tidp_last_y[s-1];
            end
            assign tidp_tid[s]   = tid_r;
            assign tidp_valid[s] = v_r;
            assign tidp_wid[s]   = wid_r;
            assign tidp_rank[s]  = rank_r;
            assign tidp_last_x[s] = last_x_r;
            assign tidp_last_y[s] = last_y_r;
        end

        wire is_payload_warp;
    `ifdef KMU_LANE_PAYLOAD_ENABLE
        // Which in-flight warps came from a payload launch: one bit per stage,
        // shaped exactly like tidp_valid, so the bit and the warp it describes
        // stay in step.
        wire [TID_STAGES:0] tidp_payload;
        assign tidp_payload[0] = warp_fire_r[l] && has_payload_r;
        for (genvar s = 1; s <= TID_STAGES; ++s) begin : g_payload_pipe
            reg p_r;
            always @(posedge clk) begin
                if (reset) begin
                    p_r <= 1'b0;
                end else begin
                    p_r <= tidp_payload[s-1];
                end
            end
            assign tidp_payload[s] = p_r;
        end
        assign lane_payload_inflight[l] = |tidp_payload;
        assign is_payload_warp = tidp_payload[TID_STAGES];
    `else
        assign lane_payload_inflight[l] = 1'b0;
        assign is_payload_warp = 1'b0;
        `UNUSED_VAR (is_payload_warp)
    `endif

        // last_x/last_y are consumed only by stages still rippling; the final
        // stage's forwarded copies are unused.
        `UNUSED_VAR (tidp_last_x[TID_STAGES])
        `UNUSED_VAR (tidp_last_y[TID_STAGES])

        cta_warp_t cta_warp_wdata;
        assign cta_warp_wdata.cta_rank = tidp_rank[TID_STAGES];

        // The lane record is an overlay: a payload launch lands its lane words, and
        // any other launch the expanded thread index. Which of the two applies is a
        // property of the WARP being written, not of whatever launch the header stage
        // happens to be holding now, so it rides the pipeline with it.
        for (genvar i = 0; i < `VX_CFG_NUM_THREADS; ++i) begin : g_lane_launch
            cta_lane_t lane_tid;
            assign lane_tid = LANE_LAUNCH_BITS'(tidp_tid[TID_STAGES][i]);
        `ifdef KMU_LANE_PAYLOAD_ENABLE
            assign cta_warp_wdata.lane_launch[i] = is_payload_warp ? payload_sel[i] : lane_tid;
        `else
            assign cta_warp_wdata.lane_launch[i] = lane_tid;
        `endif
        end

        assign cta_lane_bcast[l].warp_write = tidp_valid[TID_STAGES];
        assign cta_lane_bcast[l].warp_waddr = tidp_wid[TID_STAGES];
        assign cta_lane_bcast[l].warp_wdata = cta_warp_wdata;
        assign cta_lane_bcast[l].id_write   = warp_fire_r[l];
        assign cta_lane_bcast[l].id_wid     = warp_id_r[l];
        assign cta_lane_bcast[l].id_cta     = cta_csrs.cta_id;
    end

`ifdef KMU_LANE_PAYLOAD_ENABLE
    assign payload_inflight = |lane_payload_inflight;
    for (genvar i = 0; i < `VX_CFG_NUM_THREADS; ++i) begin : g_payload_sel
        assign payload_sel[i] = LANE_LAUNCH_BITS'(payload_r[i]);
    end
`else
    assign payload_inflight = 1'b0;
    assign payload_sel      = '0;
    `UNUSED_VAR (lane_payload_inflight)
    `UNUSED_VAR (payload_sel)
`endif

    assign cta_ctx_write = fire_any_r;
    assign cta_ctx_waddr = cta_csrs.cta_id;
    assign cta_ctx_wdata.cta_size  = cta_csrs.cta_size;
    assign cta_ctx_wdata.block_idx = cta_csrs.block_idx;
    assign cta_ctx_wdata.block_dim = cta_csrs.block_dim;
    assign cta_ctx_wdata.grid_dim  = cta_csrs.grid_dim;
    assign cta_ctx_wdata.param     = cta_csrs.param;
    assign cta_ctx_wdata.lmem_addr = cta_csrs.lmem_addr;
    assign cta_ctx_wdata.cluster_size = cta_csrs.cluster_size;
    assign cta_ctx_wdata.entry     = cta_csrs.entry;

    assign cta_bcast.ctx_write  = cta_ctx_write;
    assign cta_bcast.ctx_waddr  = cta_ctx_waddr;
    assign cta_bcast.ctx_wdata  = cta_ctx_wdata;

`ifdef DBG_TRACE_PIPELINE
    // Pipeline warp_done_wid alongside the retirement chain for trace logging.
    reg [NW_WIDTH-1:0] warp_done_wid_r, warp_done_wid_r_dly;
    always @(posedge clk) begin
        if (reset) begin
            warp_done_wid_r     <= '0;
            warp_done_wid_r_dly <= '0;
        end else begin
            if (warp_done) warp_done_wid_r <= warp_done_wid;
            warp_done_wid_r_dly <= warp_done_wid_r;
        end
    end

    always @(posedge clk) begin
        // CTA accepted from KMU. cta_id is the dispatcher slot (= VX_CSR_CTA_ID
        // value seen by the kernel).
        if (hdr_fire) begin
            `TRACE(1, ("%t: %s kmu-accept: cta_id=%0d, PC=0x%0h, param=0x%0h, stride=%0d, num_warps=%0d, usable_slots=%0d\n",
                $time, INSTANCE_ID, base_slot, to_fullPC(kmu_req.PC),
                kmu_req.param,
                stride, kmu_num_warps, $countones(usable_therm)))
        end
        // Warps dispatched to the schedulers
        for (integer l = 0; l < NUM_LANES; ++l) begin
            if (warp_fire_r[l]) begin
                `TRACE(1, ("%t: %s dispatch: wid=%0d, cta_id=%0d, rank=%0d, PC=0x%0h, tmask=%b, param=0x%0h, lmem_addr=0x%0h, init=%b\n",
                    $time, INSTANCE_ID, warp_id_r[l], cur_slot_r, cta_rank_r + NW_WIDTH'(warp_order_r[l]), to_fullPC(warp_PC),
                    warp_tmask_r[l], param_r,
                    (`VX_CFG_MEM_ADDR_WIDTH'(`VX_MEM_LMEM_BASE_ADDR) | `VX_CFG_MEM_ADDR_WIDTH'(cur_lmem_base_r)),
                    ~warp_skip_init_r[l]))
            end
        end
        // Warp retirement / CTA done
        if (warp_done_r_dly && slot_valid_r[done_slot_r_dly]) begin
            `TRACE(1, ("%t: %s warp-done: wid=%0d, cta_id=%0d, rem_warps=%0d, cta_done=%b\n",
                $time, INSTANCE_ID, warp_done_wid_r_dly, done_slot_r_dly,
                rem_warps_rdata - (NW_WIDTH+1)'(1), cta_done))
        end
        // Admission gate status when KMU presents a CTA but is stalled
        if (kmu_bus_if.valid && !kmu_bus_if.ready && state == IDLE) begin
            `TRACE(4, ("%t: %s stall: admit_ok=%b, base_slot=%0d, stride=%0d, usable_slots=%0d\n",
                $time, INSTANCE_ID, admit_ok, base_slot, stride, $countones(usable_therm)))
        end
    end
`endif

endmodule
