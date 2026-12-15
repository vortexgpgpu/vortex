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

// DXA Address Generator: CL-aware address + narrow metadata tokens.
// Supports 1D-5D tiles via nested odometer counters for outer dimensions.
// Inner loop: CL within a row (dim 0). Outer dims 1..4: odometer advance.
//
// Two-loop structure. The inner loop (CL within a row) advances every beat
// and is pure counters/flags — no 32-bit compares, no DSP on the path:
//   cl_addr_r   : GMEM CL address, ++1 / beat
//   lines_left_r: CLs remaining in the row, --1 / beat; is_last_line == (==1)
//   is_first_r  : current CL is the row's first
//   smem_byte_addr_r += a registered step
// The outer odometer (gmem_cursor, dim counters, num_lines, deltas) changes
// only at a row wrap, so its adds/compares sit on once-per-row paths.
//
// Single rolling-cursor scheme: gmem_cursor_r is updated by per-wrap
// deltas precomputed in setup (delta[0]=stride[0], delta[d>0]=stride[d]-
// (tile[d-1]-1)*stride[d-1]).

`include "VX_define.vh"

module VX_dxa_addr_gen import VX_gpu_pkg::*, VX_dxa_pkg::*; #(
    parameter GMEM_LINE_SIZE  = `VX_CFG_L1_LINE_SIZE,
    parameter GMEM_ADDR_WIDTH = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(GMEM_LINE_SIZE),
    parameter LANES           = 1, // out_mate_next and the out1 line are built (2), else 0
    parameter TAGLESS         = 0, // out_dense is built (else 0)
    localparam CL_OFF_BITS    = `CLOG2(GMEM_LINE_SIZE)
) (
    input  wire                        clk,
    input  wire                        reset,

    // Start + setup params (latched on start).
    input  wire                        start,
    input  dxa_setup_params_t          setup_params,

    // CL request output (valid/ready).
    output wire                        out_valid,
    input  wire                        out_ready,
    output wire [GMEM_ADDR_WIDTH-1:0]  out_cl_addr,
    output wire [DXA_SMEM_ADDR_W-1:0]  out_smem_byte_addr,
    output wire [CL_OFF_BITS-1:0]      out_byte_offset,
    output wire [CL_OFF_BITS:0]        out_valid_length,
    output wire                        out_oob,
    output wire                        out_last,
    // The transfer is a dense row-major copy: every line is whole and lands
    // 64 bytes after the one before it in LMEM (line n at the LMEM base + 64 n).
    output wire                        out_dense,
    // The next line is this line's 128-byte LMEM row's other half: this line
    // fills the row's first 64-byte half, row-major, its tensor row goes on,
    // and the next line is whole.
    output wire                        out_mate_next,
    // The next line, for the second channel; out_ready2 (with out_ready,
    // when out_mate_next) takes it too.
    input  wire                        out_ready2,
    output wire [GMEM_ADDR_WIDTH-1:0]  out1_cl_addr,
    output wire                        out1_last,
`ifdef VX_CFG_EXT_DXA_S2G_ENABLE
    // the line reaches its end (valid_end == GMEM_LINE_SIZE)
    output wire                        out_line_end,
    // the line is its tile row's last
    output wire                        out_row_cl_last,
`endif

    // Pass-through params for downstream (stable during transfer).
    output wire [31:0]                 out_cfill,
    output wire                        out_dest_kmajor,
    output wire [15:0]                 out_per_lane_stride_bytes,
    output wire [3:0]                  out_elem_bytes,
    // Tiled (Flat/BlockMajor) scatter: stable geometry + per-CL (k_row, n_base).
    output wire [1:0]                  out_dest_mode,
    output wire [1:0]                  out_swizzle,
    output wire [3:0]                  out_lg_ratio,
    output wire [3:0]                  out_lg_tcN,
    output wire [3:0]                  out_lg_nsteps,
    output wire [3:0]                  out_lg_bkK,
    output wire [15:0]                 out_k_row,    // dim1 index (K-row) of this CL
    output wire [15:0]                 out_n_base,   // N index of this CL's element 0
    output wire [DXA_SMEM_ADDR_W-1:0]  out_smem_base // tile SMEM byte base (for tiled dest)
);
`ifdef VX_CFG_EXT_DXA_S2G_ENABLE
    // the store's column limit is VX_dxa_s2g's
    `UNUSED_VAR (setup_params.col_limit_bytes)
`endif
    localparam VLEN_W      = CL_OFF_BITS + 1;

    `STATIC_ASSERT(`IS_POW2(GMEM_LINE_SIZE), ("GMEM_LINE_SIZE must be power of 2"))

    // ---- Registered state ----
    reg                        active_r;
    reg [`VX_CFG_MEM_ADDR_WIDTH-1:0] gmem_cursor_r;  // Current row's GMEM byte base
    reg [CL_OFF_BITS-1:0]      row_len_off_r;        // row_len_bytes within a CL (constant)
    reg [31:0]                 row_len_ceil_r;       // row_len_bytes + LINE - 1

    // Inner-loop counters/flags (advance every beat).
    reg [GMEM_ADDR_WIDTH-1:0]  cl_addr_r;            // Current CL address (GMEM)
    reg [31:0]                 lines_left_r;         // CLs remaining in current row
    reg                        is_first_r;           // current CL is the row's first
    reg [VLEN_W-1:0]           last_vend_r;          // valid_end for the row's last CL

    // Outer-dim odometer.
    reg [DXA_MAX_OUTER_DIMS-1:0][31:0] dim_count_r;   // Current index per dim
    reg [DXA_MAX_OUTER_DIMS-1:0][31:0] dim_penult_r;  // Index before the last (tile-2)
    reg [DXA_MAX_OUTER_DIMS-1:0]       dim_single_r;  // tile == 1: index 0 is the last
    reg [DXA_MAX_OUTER_DIMS-1:0]       dim_at_last_r; // dim_count_r == tile-1
    reg [DXA_MAX_OUTER_DIMS-1:0][31:0] delta_r;       // Wrap delta per dim
    reg [DXA_MAX_OUTER_DIMS-1:0][31:0] oob_limit_r;   // OOB limit per dim

    // SMEM byte address tracking.
    reg [DXA_SMEM_ADDR_W-1:0]  smem_byte_addr_r;
    // K-major scatter-mode state.
    //   km_row_base_r: SMEM base for the current outer-dim row (= initial +
    //                  dim_count[0] * elem_bytes). Updates only at row wrap.
    //   km_dest_kmajor_r / km_per_lane_stride / km_elem_bytes: stable params.
    reg                        km_dest_kmajor_r;
    reg [15:0]                 km_per_lane_stride_r;
    reg [3:0]                  km_elem_bytes_r;
    // per_lane_stride / elem_bytes, held stable per transfer. elem_bytes is a
    // power of 2 (per_lane_stride = tile1 * elem_bytes), so the divide is an
    // exact right shift by log2(elem_bytes) — no runtime divider on the path.
    reg [31:0]                 km_tile1_r;
    wire [1:0] start_km_esize = (setup_params.elem_bytes == 4'd8) ? 2'd3
                              : (setup_params.elem_bytes == 4'd4) ? 2'd2
                              : (setup_params.elem_bytes == 4'd2) ? 2'd1 : 2'd0;
    reg [DXA_SMEM_ADDR_W-1:0]  km_row_base_r;

    // Tiled (Flat/BlockMajor) scatter: stable geometry + per-CL token state.
    reg [1:0]                  tiled_mode_r;
    reg [1:0]                  swizzle_r;
    reg [3:0]                  tiled_lg_ratio_r, tiled_lg_tcN_r, tiled_lg_nsteps_r;
    reg [3:0]                  tiled_lg_bkK_r;
    reg [3:0]                  km_esize_r;       // log2(elem_bytes)
    reg [15:0]                 n_base_r;         // N index of current CL's element 0
    reg [DXA_SMEM_ADDR_W-1:0]  tiled_base_r;     // tile SMEM byte base (stable)

    // Pass-through latched params.
    reg [31:0]                 cfill_r;

    assign out_cfill = cfill_r;
    assign out_dest_kmajor = km_dest_kmajor_r;
    assign out_per_lane_stride_bytes = km_per_lane_stride_r;
    assign out_elem_bytes = km_elem_bytes_r;
    assign out_dest_mode  = tiled_mode_r;
    assign out_swizzle    = swizzle_r;
    assign out_lg_ratio   = tiled_lg_ratio_r;
    assign out_lg_tcN     = tiled_lg_tcN_r;
    assign out_lg_nsteps  = tiled_lg_nsteps_r;
    assign out_lg_bkK     = tiled_lg_bkK_r;
    assign out_k_row      = dim_count_r[0][15:0];
    assign out_n_base     = n_base_r;
    assign out_smem_base  = tiled_base_r;

    wire [CL_OFF_BITS-1:0] first_off = gmem_cursor_r[CL_OFF_BITS-1:0];

    // ---- Narrow token: byte_offset + valid_length ----
    // is_last_line is a decremented trip-count reaching 1 — a register-fed
    // equality, so only a small mux/subtract precedes the SMEM-step add/DSP.
    wire is_last_line = (lines_left_r == 32'd1);

    wire [CL_OFF_BITS-1:0] cur_byte_offset = is_first_r ? first_off : '0;

    wire [VLEN_W-1:0] valid_end   = is_last_line ? last_vend_r : VLEN_W'(GMEM_LINE_SIZE);
    wire [VLEN_W-1:0] valid_start = is_first_r ? {1'b0, first_off} : '0;
    wire [VLEN_W-1:0] cur_valid_length = valid_end - valid_start;

    // ---- OOB detection: any outer dim exceeds its limit ----
    wire is_oob = (dim_count_r[0] >= oob_limit_r[0])
               || (dim_count_r[1] >= oob_limit_r[1])
               || (dim_count_r[2] >= oob_limit_r[2])
               || (dim_count_r[3] >= oob_limit_r[3]);

    // ---- Last-row detection: all outer dims at their last index ----
    // Registered alongside the odometer, so the once-per-row step_delta /
    // num_lines wrap path starts at a flop instead of a 32-bit compare.
    wire dim0_last = dim_at_last_r[0];
    wire dim1_last = dim_at_last_r[1];
    wire dim2_last = dim_at_last_r[2];
    wire dim3_last = dim_at_last_r[3];
    wire is_last_outer = dim0_last && dim1_last && dim2_last && dim3_last;

    // ---- Output ----
    assign out_valid          = active_r;
    assign out_cl_addr        = cl_addr_r;
    assign out_smem_byte_addr = smem_byte_addr_r;
    assign out_byte_offset    = cur_byte_offset;
    assign out_valid_length   = cur_valid_length;
    assign out_oob            = is_oob;
    assign out_last           = is_last_line && is_last_outer;
`ifdef VX_CFG_EXT_DXA_S2G_ENABLE
    assign out_line_end       = valid_end[VLEN_W-1];
    assign out_row_cl_last    = is_last_line;
`endif

    // ---- Advance logic ----
    // Row mate: a full line at the start of a 128-byte LMEM row with more of
    // its tensor row to come; the next line is then the row's second half.
    // The lane-1 line is that next line (used only with out_mate_next).
    wire next_is_last;
    wire [VLEN_W-1:0] next_vlen;
    if (LANES == 2) begin : g_mate
        localparam ROW_BYTES = 2 * GMEM_LINE_SIZE;
        wire rowmajor = ~km_dest_kmajor_r && (tiled_mode_r == DXA_DEST_ROWMAJOR);
        assign next_is_last = (lines_left_r == 32'd2);
        assign next_vlen = next_is_last ? last_vend_r : VLEN_W'(GMEM_LINE_SIZE);
        // ... and the next line is full too (a row the two lines fill)
        assign out_mate_next = rowmajor && ~is_last_line && (cur_byte_offset == '0)
                            && (smem_byte_addr_r[`CLOG2(ROW_BYTES)-1:0] == '0)
                            && (next_vlen == VLEN_W'(GMEM_LINE_SIZE));
    end else begin : g_no_mate
        assign next_is_last  = 1'b0;
        assign next_vlen     = '0;
        assign out_mate_next = 1'b0;
    end
    if (LANES == 2) begin : g_out1
        assign out1_cl_addr = cl_addr_r + GMEM_ADDR_WIDTH'(1);
        assign out1_last    = next_is_last && is_last_outer;
    end else begin : g_no_out1
        assign out1_cl_addr = '0;
        assign out1_last    = 1'b0;
    end

    // Dense copy: row-major, and the global base, the row length, every
    // outer-dim step and the LMEM base are whole lines; latched at start.
    if (TAGLESS) begin : g_dense
        localparam LINE_W = CL_OFF_BITS;
        reg dense_r;
        wire start_rowmajor = ~setup_params.dest_kmajor && (setup_params.dest_mode == DXA_DEST_ROWMAJOR);
        wire start_steps_al = (setup_params.delta[0][LINE_W-1:0] == '0) && (setup_params.delta[1][LINE_W-1:0] == '0)
                           && (setup_params.delta[2][LINE_W-1:0] == '0) && (setup_params.delta[3][LINE_W-1:0] == '0);
        wire start_dense = start_rowmajor && start_steps_al
                        && (setup_params.initial_gmem_base[LINE_W-1:0] == '0)
                        && (setup_params.row_len_bytes[LINE_W-1:0] == '0)
                        && (setup_params.initial_smem_base[LINE_W-1:0] == '0);
        always @(posedge clk) begin
            if (reset) begin
                dense_r <= 1'b0;
            end else if (start) begin
                dense_r <= start_dense;
            end
        end
        assign out_dense = dense_r;
    end else begin : g_no_dense
        assign out_dense = 1'b0;
    end

    wire advance = out_valid && out_ready;
    // two lines at once: the second ends the tensor row when it is its last
    // (one lane: the single-line steps, as built without the feature)
    // The next addresses of a one- and a two-line step are computed apart
    // from the accept, which only selects between them.
    wire adv2;
    wire row_end;
    wire [DXA_SMEM_ADDR_W-1:0] smem_rm_next;
    wire [GMEM_ADDR_WIDTH-1:0] cl_addr_next;
    wire [31:0]                lines_left_next;
    if (LANES == 2) begin : g_adv2
        assign adv2         = advance && out_ready2;
        assign row_end      = is_last_line || (adv2 && next_is_last);
        // a two-line step is a row mate pair: two whole lines
        wire [DXA_SMEM_ADDR_W-1:0] smem_p1 = smem_byte_addr_r + DXA_SMEM_ADDR_W'(cur_valid_length);
        wire [DXA_SMEM_ADDR_W-1:0] smem_p2 = smem_byte_addr_r + DXA_SMEM_ADDR_W'(2 * GMEM_LINE_SIZE);
        wire [GMEM_ADDR_WIDTH-1:0] cl_p1   = cl_addr_r + GMEM_ADDR_WIDTH'(1);
        wire [GMEM_ADDR_WIDTH-1:0] cl_p2   = cl_addr_r + GMEM_ADDR_WIDTH'(2);
        wire [31:0]                ll_m1   = lines_left_r - 32'd1;
        wire [31:0]                ll_m2   = lines_left_r - 32'd2;
        assign smem_rm_next    = adv2 ? smem_p2 : smem_p1;
        assign cl_addr_next    = adv2 ? cl_p2 : cl_p1;
        assign lines_left_next = adv2 ? ll_m2 : ll_m1;
        `UNUSED_VAR (next_vlen)
    end else begin : g_adv1
        assign adv2            = 1'b0;
        assign row_end         = is_last_line;
        assign smem_rm_next    = smem_byte_addr_r + DXA_SMEM_ADDR_W'(cur_valid_length);
        assign cl_addr_next    = cl_addr_r + 1;
        assign lines_left_next = lines_left_r - 1;
        `UNUSED_VAR (out_ready2)
        `UNUSED_VAR (next_is_last)
        `UNUSED_VAR (next_vlen)
    end
    `RUNTIME_ASSERT(~(adv2 && ~out_mate_next), ("%t: *** DXA addr_gen: second line without a row mate", $time))

    // Which delta to apply on a row-boundary step. Selects delta[0..3]
    // based on which outer dim wraps (the first not yet at its last index).
    wire dim0_steps = ~dim0_last;
    wire dim1_steps = ~dim1_last;
    wire dim2_steps = ~dim2_last;
    // dim3 must step otherwise (we already checked is_last_outer).

    wire [`VX_CFG_MEM_ADDR_WIDTH-1:0] step_delta =
        dim0_steps ? `VX_CFG_MEM_ADDR_WIDTH'(delta_r[0]) :
        dim1_steps ? `VX_CFG_MEM_ADDR_WIDTH'(delta_r[1]) :
        dim2_steps ? `VX_CFG_MEM_ADDR_WIDTH'(delta_r[2]) :
                     `VX_CFG_MEM_ADDR_WIDTH'(delta_r[3]);

    // K-major SMEM step = (elements in this CL) * per_lane_stride/esize.
    //   Interior CL: valid_length == LINE, so step == tile1 << log2(LINE) — a
    //                shift, no multiply.
    //   First CL:    (LINE - first_off) * tile1 — one multiply, fed directly by
    //                registers (first_off, km_tile1_r), both row-stable.
    //   Last CL:     don't-care; the row wrap overrides smem_byte_addr_r below.
    // The per-beat path is therefore a 2:1 mux of these, never the long
    // valid_length cone in front of the multiply.
    wire [VLEN_W-1:0] cl0_len      = VLEN_W'(GMEM_LINE_SIZE) - {1'b0, first_off};
    wire [31:0] km_step_full  = km_tile1_r << CL_OFF_BITS;
    wire [31:0] km_step_first = 32'(cl0_len) * km_tile1_r;
    wire [31:0] km_step       = is_first_r ? km_step_first : km_step_full;

    // Span (first_off + row_len) for the row about to be entered, and its CL
    // count. At start it comes from setup params; at a row wrap from the
    // post-step cursor (reusing the gmem_cursor_r adder).
    wire [`VX_CFG_MEM_ADDR_WIDTH-1:0] next_cursor = gmem_cursor_r + step_delta;
    wire [31:0] start_span = 32'(setup_params.initial_gmem_base[CL_OFF_BITS-1:0])
                           + setup_params.row_len_bytes;
    wire [CL_OFF_BITS-1:0] wrap_end_off = next_cursor[CL_OFF_BITS-1:0] + row_len_off_r;
    wire [31:0] wrap_lines = (32'(next_cursor[CL_OFF_BITS-1:0]) + row_len_ceil_r) >> CL_OFF_BITS;

    function automatic logic [31:0] calc_num_lines(input logic [31:0] span);
        calc_num_lines = (span + GMEM_LINE_SIZE - 1) >> CL_OFF_BITS;
    endfunction
    function automatic logic [VLEN_W-1:0] calc_last_vend(input logic [CL_OFF_BITS-1:0] off);
        calc_last_vend = (off == '0) ? VLEN_W'(GMEM_LINE_SIZE) : {1'b0, off};
    endfunction

    always @(posedge clk) begin
        if (reset) begin
            active_r         <= 1'b0;
            gmem_cursor_r    <= '0;
            cl_addr_r        <= '0;
            lines_left_r     <= '0;
            is_first_r       <= 1'b0;
            last_vend_r      <= '0;
            smem_byte_addr_r <= '0;
            // Reset K-major params so out_dest_kmajor (a mux selector
            // downstream in smem_wr) doesn't carry X before the first
            // pipeline_start. Without this, fb_word_data / fb_word_byteen
            // muxes propagate X into the bus even though transfer_active=0.
            km_dest_kmajor_r <= 1'b0;
            km_per_lane_stride_r <= '0;
            km_elem_bytes_r  <= '0;
            km_tile1_r       <= '0;
            km_row_base_r    <= '0;
            tiled_mode_r     <= DXA_DEST_ROWMAJOR;
            swizzle_r        <= '0;
            tiled_lg_ratio_r <= '0;
            tiled_lg_tcN_r   <= '0;
            tiled_lg_nsteps_r<= '0;
            tiled_lg_bkK_r   <= '0;
            km_esize_r       <= '0;
            n_base_r         <= '0;
            tiled_base_r     <= '0;
            for (int d = 0; d < DXA_MAX_OUTER_DIMS; d++) begin
                dim_count_r[d] <= '0;
            end
        end else if (start) begin
            active_r         <= 1'b1;
            gmem_cursor_r    <= setup_params.initial_gmem_base;
            row_len_off_r    <= setup_params.row_len_bytes[CL_OFF_BITS-1:0];
            row_len_ceil_r   <= setup_params.row_len_bytes + GMEM_LINE_SIZE - 1;
            cl_addr_r       <= setup_params.initial_gmem_base[`VX_CFG_MEM_ADDR_WIDTH-1:CL_OFF_BITS];
            lines_left_r     <= calc_num_lines(start_span);
            is_first_r       <= 1'b1;
            last_vend_r      <= calc_last_vend(start_span[CL_OFF_BITS-1:0]);
            cfill_r          <= setup_params.cfill;
            smem_byte_addr_r <= setup_params.initial_smem_base;
            km_dest_kmajor_r <= setup_params.dest_kmajor;
            km_per_lane_stride_r <= setup_params.per_lane_stride_bytes;
            km_elem_bytes_r  <= setup_params.elem_bytes;
            km_tile1_r       <= (setup_params.elem_bytes == 4'd0) ? 32'd0
                              : (32'(setup_params.per_lane_stride_bytes) >> start_km_esize);
            km_row_base_r    <= setup_params.initial_smem_base;
            tiled_mode_r     <= setup_params.dest_mode;
            swizzle_r        <= setup_params.swizzle;
            tiled_lg_ratio_r <= setup_params.lg_ratio;
            tiled_lg_tcN_r   <= setup_params.lg_tcN;
            tiled_lg_nsteps_r<= setup_params.lg_nsteps;
            tiled_lg_bkK_r   <= setup_params.lg_bkK;
            km_esize_r       <= 4'(start_km_esize);
            n_base_r         <= '0;
            tiled_base_r     <= setup_params.initial_smem_base;
            for (int d = 0; d < DXA_MAX_OUTER_DIMS; d++) begin
                dim_count_r[d]   <= '0;
                dim_penult_r[d]  <= setup_params.dim_tiles[d] - 32'd2;
                dim_single_r[d]  <= (setup_params.dim_tiles[d] == 32'd1);
                dim_at_last_r[d] <= (setup_params.dim_tiles[d] == 32'd1);
                delta_r[d]     <= setup_params.delta[d];
                oob_limit_r[d] <= setup_params.oob_limit[d];
            end
        end else if (advance) begin
            // the next CL is a row's first after the row's last; after the
            // transfer's last CL nothing reads it until the next start
            is_first_r <= row_end;
            // SMEM byte address advance:
            //   Row-major: linear += valid_length.
            //   K-major:   per-CL += km_step (scatter each element to its column
            //              position). On a row wrap the address is overridden
            //              below to the next column's row base.
            if (km_dest_kmajor_r) begin
                smem_byte_addr_r <= smem_byte_addr_r + DXA_SMEM_ADDR_W'(km_step);
            end else begin
                smem_byte_addr_r <= smem_rm_next;
            end

            if (row_end && is_last_outer) begin
                // All done.
                active_r <= 1'b0;
            end else if (row_end) begin
                // Last CL of current row → advance odometer + cursor. The new
                // row's geometry is recomputed from the post-step cursor; the
                // next beat is the new row's CL0.
                gmem_cursor_r <= next_cursor;
                cl_addr_r     <= next_cursor[`VX_CFG_MEM_ADDR_WIDTH-1:CL_OFF_BITS];
                lines_left_r  <= wrap_lines;
                last_vend_r   <= calc_last_vend(wrap_end_off);
                // K-major: SMEM jumps back to the next row base (initial +
                // (i1+1) * esize). Maintained via km_row_base_r which we bump
                // by esize at each row wrap. Row-major path keeps its linear
                // cursor — the override above is unconditional, so it would
                // step PAST the row base; we restore it here for K-major.
                if (km_dest_kmajor_r) begin
                    smem_byte_addr_r <= km_row_base_r + DXA_SMEM_ADDR_W'(km_elem_bytes_r);
                    km_row_base_r    <= km_row_base_r + DXA_SMEM_ADDR_W'(km_elem_bytes_r);
                end
                // Tiled scatter: each new row restarts at N=0 (tile-relative).
                n_base_r <= '0;
                if (dim0_steps) begin
                    dim_count_r[0]   <= dim_count_r[0] + 1;
                    dim_at_last_r[0] <= (dim_count_r[0] == dim_penult_r[0]);
                end else begin
                    dim_count_r[0]   <= '0;
                    dim_at_last_r[0] <= dim_single_r[0];
                    if (dim1_steps) begin
                        dim_count_r[1]   <= dim_count_r[1] + 1;
                        dim_at_last_r[1] <= (dim_count_r[1] == dim_penult_r[1]);
                    end else begin
                        dim_count_r[1]   <= '0;
                        dim_at_last_r[1] <= dim_single_r[1];
                        if (dim2_steps) begin
                            dim_count_r[2]   <= dim_count_r[2] + 1;
                            dim_at_last_r[2] <= (dim_count_r[2] == dim_penult_r[2]);
                        end else begin
                            dim_count_r[2]   <= '0;
                            dim_at_last_r[2] <= dim_single_r[2];
                            dim_count_r[3]   <= dim_count_r[3] + 1;
                            dim_at_last_r[3] <= (dim_count_r[3] == dim_penult_r[3]);
                        end
                    end
                end
            end else begin
                // Next CL of the same row.
                cl_addr_r    <= cl_addr_next;
                lines_left_r <= lines_left_next;
                // Tiled scatter: advance N by the elements drained from this CL.
                n_base_r     <= n_base_r + 16'(cur_valid_length >> km_esize_r);
            end
        end
    end

    // km_step is LMEM-bounded; only the low DXA_SMEM_ADDR_W bits feed smem_byte_addr_r.
    `UNUSED_VAR (km_step[31:DXA_SMEM_ADDR_W])
    // the outermost dim only steps (all-last ends the transfer), never wraps to 0
    `UNUSED_VAR (dim_single_r[DXA_MAX_OUTER_DIMS-1])

`ifdef DBG_TRACE_DXA
    always @(posedge clk) begin
        if (~reset && advance) begin
            $write("DXA_PIPE,%0d,AG_OUT,addr=0x%0h,off=%0d,len=%0d,oob=%0d,last=%0d,dim={%0d,%0d,%0d,%0d},left=%0d,smem=0x%0h\n",
                $time, cl_addr_r, cur_byte_offset, cur_valid_length, is_oob, out_last,
                dim_count_r[0], dim_count_r[1], dim_count_r[2], dim_count_r[3],
                lines_left_r, smem_byte_addr_r);
        end
    end
`endif

endmodule
