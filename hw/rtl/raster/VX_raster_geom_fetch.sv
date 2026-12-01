// Copyright © 2019-2026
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

// Pass descriptor and per-primitive fetch of the geometry front end: the
// pass's pipe_arg_t, the input assembly's counts, the device-side primitive
// count, the viewport table, the stipple run a previous pass left; then per
// primitive its vertex records (an indexed list, or the implicit records of
// lists, adjacency groups, instances and polygons), the strip head, the VS
// record positions and point size, the viewport and the cull distances.
//
// Words are read through a LINE_BUF-line buffer (LRU) on the front end's line
// port, one word per cycle on a hit within the line of the last word (one more
// cycle after a jump or a line edge: the hit is registered), one line miss
// outstanding. Divisions by
// the instance's primitive count and by 3 are made once per pass (serial
// divider); per primitive the quotients and remainders step.
//
// Timing (one cycle per word at the unit's clock):
//   - the word address is a register (ra), set with every step from addresses
//     prepared ahead: the list entry, strip head and restart-map entry of the
//     next primitive step with it, and a primitive's vertex, point-size,
//     viewport/layer and cull-distance addresses are made in F_ADDR, three
//     cycles after its records are known (VX_raster_geom_amul: record x stride;
//     the records settle in F_REC, so its operands are taken in F_HEAD);
//   - the replacement victim is picked from registered ages a cycle ahead (one
//     miss outstanding: nothing ages while it is pending);
//   - a word that is compared (the point-size clamp, the viewport index and
//     layer bounds, a restart-map head) is captured raw and settled in the
//     next state;
//   - a fetched primitive waits in a look-ahead register (the output) while the
//     next one is fetched.
//
// Not covered: the setup_vertex_t stream of the native path (verts_addr; a
// draw without VS records keeps the SIMT front end).
module VX_raster_geom_fetch import VX_gpu_pkg::*; #(
    parameter LINE_SIZE     = 64,
    parameter ADDR_WIDTH    = `VX_CFG_MEM_ADDR_WIDTH,
    parameter LINE_BUF      = 8,
    parameter MAX_VIEWPORTS = 16,
    parameter USE_DSP       = 0
) (
    input  wire clk,
    input  wire reset,

    input  wire                     start,
    input  wire [ADDR_WIDTH-1:0]    arg_addr,
    output wire                     desc_valid,    // the draw state below is valid
    output wire                     done,          // every primitive handed on

    // line reads
    output wire                     rd_valid,
    output wire [ADDR_WIDTH-`CLOG2(LINE_SIZE)-1:0] rd_addr,
    input  wire                     rd_ready,
    input  wire                     rsp_valid,
    input  wire [LINE_SIZE*8-1:0]   rsp_data,

    // the pass's draw state
    output wire [15:0]              width,
    output wire [15:0]              height,
    output wire [15:0]              bin_cols,      // bins across the target (the walk's bin index)
    output wire [1:0]               prim_type,
    output wire [1:0]               cull_mode,
    output wire                     front_neg,
    output wire                     bias_en,
    output wire                     bias_float,
    output wire [31:0]              bias_constant,
    output wire [31:0]              bias_slope,
    output wire [31:0]              bias_clamp,
    output wire [1:0]               line_mode,
    output wire [31:0]              line_width,
    output wire [1:0]               poly_front,
    output wire [1:0]               poly_back,
    output wire                     provoke_last,
    output wire                     near_clip_off,
    output wire                     stipple_strip,
    output wire [31:0]              stipple_run0,
    output wire [ADDR_WIDTH-1:0]    prim_addr,
    output wire [ADDR_WIDTH-1:0]    vary_addr,
    output wire [ADDR_WIDTH-1:0]    meta_addr,
    output wire [31:0]              num_prims,     // primitives this pass sets up

    // primitives
    output wire                     out_valid,
    input  wire                     out_ready,
    output wire [2:0][3:0][31:0]    out_pos,
    output wire [2:0][31:0]         out_rec,
    output wire [1:0]               out_sub,
    output wire [31:0]              out_psize,
    output wire                     out_vp_en,
    output wire                     out_vp_halfz,
    output wire [5:0][31:0]         out_vp,
    output wire [31:0]              out_scissor_x,
    output wire [31:0]              out_scissor_y,
    output wire [31:0]              out_vp_layer,
    output wire [31:0]              out_prim_id,
    output wire                     out_head,
    output wire                     out_skip,
    output wire                     out_drop
);
    localparam LA_BITS = `CLOG2(LINE_SIZE);
    localparam LN_W    = ADDR_WIDTH - LA_BITS;
    localparam LB_BITS = `CLOG2(LINE_BUF);
    localparam VPS_BITS = `CLOG2(MAX_VIEWPORTS);
    localparam AW = ADDR_WIDTH;

    // pipe_arg_t byte offsets (sizeof 384; hw/unittest/raster_geom_fetch checks them)
    localparam ARG_num_tris = 0, ARG_prim_base = 4, ARG_width = 12, ARG_height = 16, ARG_bin_cols = 24, ARG_cull_mode = 32;
    localparam ARG_vp_sx = 36, ARG_vp_halfz = 60, ARG_front_face = 64;
    localparam ARG_bias_enable = 68, ARG_near_clip_off = 88, ARG_cull_dist = 92, ARG_prim_type = 96;
    localparam ARG_line_mode = 100, ARG_poly_front = 104, ARG_poly_back = 108, ARG_provoke_last = 112;
    localparam ARG_psize_off = 116, ARG_line_width = 120, ARG_point_size = 124, ARG_point_size_max = 128;
    localparam ARG_stipple_strip = 132, ARG_inst_prims = 136, ARG_vp_count = 140, ARG_vpi_off = 144;
    localparam ARG_layer_off = 148, ARG_layer_max = 152, ARG_vp_table_addr = 160, ARG_vsrec_addr = 176;
    localparam ARG_vstride = 184, ARG_inst_verts = 188, ARG_ia_addr = 192, ARG_prim_addr = 248;
    localparam ARG_meta_addr = 328, ARG_vary_addr = 336, ARG_prim_index_addr = 344, ARG_num_tris_addr = 352;
    localparam ARG_list_aux = 360, ARG_adjacency = 364, ARG_view_rec_addr = 368, ARG_view_rec_stride = 376;
    localparam ARG_view_by_id = 380;
    // gfx_ia_t
    localparam IA_map_addr = 8, IA_instances = 44, IA_per = 56, IA_prims = 68;
    localparam VP_SLOT_BYTES = 36;   // setup_vp_slot_t: the table's slots are contiguous 9-word runs
    `UNUSED_PARAM (VP_SLOT_BYTES)

    // the descriptor words read, in order (word offsets into pipe_arg_t)
    localparam NDESC = 62;
    localparam logic [NDESC-1:0][6:0] DESC_WORDS = {
        7'(ARG_view_by_id/4), 7'(ARG_view_rec_stride/4), 7'(ARG_view_rec_addr/4+1), 7'(ARG_view_rec_addr/4),
        7'(ARG_adjacency/4), 7'(ARG_list_aux/4), 7'(ARG_num_tris_addr/4+1), 7'(ARG_num_tris_addr/4),
        7'(ARG_prim_index_addr/4+1), 7'(ARG_prim_index_addr/4), 7'(ARG_vary_addr/4+1), 7'(ARG_vary_addr/4),
        7'(ARG_meta_addr/4+1), 7'(ARG_meta_addr/4), 7'(ARG_prim_addr/4+1), 7'(ARG_prim_addr/4),
        7'(ARG_ia_addr/4+1), 7'(ARG_ia_addr/4), 7'(ARG_inst_verts/4), 7'(ARG_vstride/4),
        7'(ARG_vsrec_addr/4+1), 7'(ARG_vsrec_addr/4), 7'(ARG_vp_table_addr/4+1), 7'(ARG_vp_table_addr/4),
        7'(ARG_layer_max/4), 7'(ARG_layer_off/4), 7'(ARG_vpi_off/4), 7'(ARG_vp_count/4),
        7'(ARG_inst_prims/4), 7'(ARG_stipple_strip/4), 7'(ARG_point_size_max/4), 7'(ARG_point_size/4),
        7'(ARG_line_width/4), 7'(ARG_psize_off/4), 7'(ARG_provoke_last/4), 7'(ARG_poly_back/4),
        7'(ARG_poly_front/4), 7'(ARG_line_mode/4), 7'(ARG_prim_type/4), 7'(ARG_cull_dist/4),
        7'(ARG_near_clip_off/4), 7'(ARG_bias_enable/4+4), 7'(ARG_bias_enable/4+3), 7'(ARG_bias_enable/4+2),
        7'(ARG_bias_enable/4+1), 7'(ARG_bias_enable/4), 7'(ARG_front_face/4), 7'(ARG_vp_halfz/4),
        7'(ARG_vp_sx/4+5), 7'(ARG_vp_sx/4+4), 7'(ARG_vp_sx/4+3), 7'(ARG_vp_sx/4+2),
        7'(ARG_vp_sx/4+1), 7'(ARG_vp_sx/4), 7'(ARG_cull_mode/4), 7'(ARG_height/4),
        7'(ARG_width/4), 7'(ARG_prim_base/4), 7'(ARG_num_tris/4), 7'(0), 7'(0), 7'(ARG_bin_cols/4) };
    // (entries 1-2 re-read word 0: the list is padded to NDESC)

    // ── the line buffer ───────────────────────────────────────────────
    logic [LINE_BUF-1:0]            lb_valid;
    logic [LINE_BUF-1:0][LN_W-1:0]  lb_tag;
    logic [LINE_BUF-1:0][7:0]       lb_age;       // larger = older
    logic                           need;         // the FSM wants the word at `ra`
    logic [AW-1:0]                  ra;           // the word address (a register)
    logic                           ra_mv;        // ra was set to another line (or jumped) last cycle
    wire  [LN_W-1:0]                ra_line = ra[AW-1:LA_BITS];
    logic [LINE_BUF-1:0]            lb_hit_vec;
    for (genvar i = 0; i < LINE_BUF; ++i) begin : g_hit
        assign lb_hit_vec[i] = lb_valid[i] && (lb_tag[i] == ra_line);
    end
    // The hit is registered: the tag compares of `ra` as it was a cycle ago,
    // valid while `ra` keeps its line (every jump and every step across a line
    // edge sets ra_mv) and no fill or start changed the lines (fill_q). A word
    // then costs one cycle in a run of the same line and two after a jump; a
    // miss is seen one cycle later. The compares stay off the FSM's enables
    // (U55C: ra -> tag compare -> st/data CE was the unit's worst path, -0.56 ns
    // over 2,180 endpoints).
    logic [LINE_BUF-1:0] hv_r;
    logic                fill_q;
    always_ff @(posedge clk) begin
        hv_r <= lb_hit_vec;
    end
    wire hv_ok = ~ra_mv && ~fill_q;
    wire hit   = hv_ok && (| hv_r);
    wire known = hv_ok;                            // hit/miss is known this cycle
    // the lines' data: a RAM read at the hit line (LUTRAM on FPGA; a flop array on ASIC
    // at this depth), written by a fill at the victim. The hit line's index is
    // encoded ahead of its register (it equals the encode of hv_r), so the RAM
    // address comes straight from a register.
    logic [LB_BITS-1:0] hit_idx_w, hit_idx;
    always_comb begin
        hit_idx_w = '0;
        for (integer i = 0; i < LINE_BUF; ++i) begin
            hit_idx_w = hit_idx_w | (lb_hit_vec[i] ? LB_BITS'(i) : '0);
        end
    end
    always_ff @(posedge clk) begin
        hit_idx <= hit_idx_w;
    end
    wire [LINE_SIZE*8-1:0] hit_line;
    wire [LB_BITS-1:0] fill_idx;
    wire fill_w;
    VX_dp_ram #(
        .DATAW    (LINE_SIZE * 8),
        .SIZE     (LINE_BUF),
        .OUT_REG  (0),
        .LUTRAM   (1),
        .RDW_MODE ("R")
    ) lb_data (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (fill_w),
        .wren  (1'b1),
        .waddr (fill_idx),
        .wdata (rsp_data),
        .raddr (hit_idx),
        .rdata (hit_line)
    );
    wire [31:0] rdata = hit_line[ra[LA_BITS-1:2]*32 +: 32];
    wire got = need && hit;                        // the word is here this cycle
    `UNUSED_VAR (ra[1:0])

    // miss handling: one line read at a time
    logic miss_pend, miss_sent;
    logic [LN_W-1:0] miss_line;
    // the LRU victim, from registered state: the lowest invalid line, else the
    // oldest (the highest index among equals), by a balanced tree; registered,
    // it is stable from the cycle after a miss is taken to its fill
    logic [LB_BITS-1:0] victim_r;
    logic [LB_BITS+8:0] vtree [0:2*LINE_BUF-2];
    always_comb begin
        for (integer i = 0; i < LINE_BUF; ++i) begin
            // invalid lines win, the lowest index first; valid ones by age, the highest index first
            vtree[LINE_BUF - 1 + i] = lb_valid[i] ? {1'b0, lb_age[i], LB_BITS'(i)}
                                                  : {1'b1, 8'hff, ~LB_BITS'(i)};
        end
        for (integer n = LINE_BUF - 2; n >= 0; --n) begin
            vtree[n] = (vtree[2*n+2] >= vtree[2*n+1]) ? vtree[2*n+2] : vtree[2*n+1];
        end
    end
    wire [LB_BITS-1:0] victim_w = vtree[0][LB_BITS+8] ? ~vtree[0][LB_BITS-1:0] : vtree[0][LB_BITS-1:0];
    assign rd_valid = miss_pend && ~miss_sent;
    assign rd_addr  = miss_line;
    wire fill = miss_pend && miss_sent && rsp_valid;
    assign fill_w   = fill && ~(reset || start);
    assign fill_idx = victim_r;

    always_ff @(posedge clk) begin
        victim_r <= victim_w;
        fill_q   <= fill_w || reset || start;
        if (reset || start) begin
            lb_valid  <= '0;
            miss_pend <= 1'b0;
            miss_sent <= 1'b0;
        end else begin
            if (need && known && ~hit && ~miss_pend) begin
                miss_pend <= 1'b1;
                miss_sent <= 1'b0;
                miss_line <= ra_line;
            end
            if (rd_valid && rd_ready) begin
                miss_sent <= 1'b1;
            end
            if (fill) begin
                lb_valid[victim_r] <= 1'b1;
                lb_tag[victim_r]   <= miss_line;
                miss_pend          <= 1'b0;
            end
        end
        // LRU ages: a hit (or fill) makes a line the youngest
        if (reset || start) begin
            lb_age <= '0;
        end else if (got || fill) begin
            for (integer i = 0; i < LINE_BUF; ++i) begin
                if ((got && hv_r[i]) || (~got && LB_BITS'(i) == victim_r)) begin
                    lb_age[i] <= 8'd0;
                end else if (lb_age[i] != 8'hff) begin
                    lb_age[i] <= lb_age[i] + 8'd1;
                end
            end
        end
    end

    // ── IEEE compares ─────────────────────────────────────────────────
    function automatic logic f_lt(input logic [31:0] a, input logic [31:0] b);
        logic na, nb;
        na = (a[30:23] == 8'hff) && (a[22:0] != 0);
        nb = (b[30:23] == 8'hff) && (b[22:0] != 0);
        if (na || nb || ((a[30:0] == 0) && (b[30:0] == 0))) begin
            f_lt = 1'b0;
        end else if (a[31] != b[31]) begin
            f_lt = a[31];
        end else if (a[31] == 0) begin
            f_lt = (a[30:0] < b[30:0]);
        end else begin
            f_lt = (a[30:0] > b[30:0]);
        end
    endfunction
    // a < 0 (a negative non-zero number, not a NaN)
    function automatic logic f_neg(input logic [31:0] a);
        f_neg = a[31] && (a[30:0] != 0) && !((a[30:23] == 8'hff) && (a[22:0] != 0));
    endfunction

    // f_neg of every word of a line, taken at its fill and read beside the line,
    // so the cull-distance test that ends a primitive's F_CULL run does not
    // follow the word's read with f_neg's compares on the way to the FSM.
    localparam LB_WORDS = LINE_SIZE / 4;
    logic [LB_WORDS-1:0] fill_neg;
    for (genvar w = 0; w < LB_WORDS; ++w) begin : g_fill_neg
        assign fill_neg[w] = f_neg(rsp_data[w * 32 +: 32]);
    end
    wire [LB_WORDS-1:0] hit_neg;
    VX_dp_ram #(
        .DATAW    (LB_WORDS),
        .SIZE     (LINE_BUF),
        .OUT_REG  (0),
        .LUTRAM   (1),
        .RDW_MODE ("R")
    ) lb_neg (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (fill_w),
        .wren  (1'b1),
        .waddr (fill_idx),
        .wdata (fill_neg),
        .raddr (hit_idx),
        .rdata (hit_neg)
    );
    wire rneg = hit_neg[ra[LA_BITS-1:2]];   // = f_neg(rdata)

    // ── the descriptor ────────────────────────────────────────────────
    logic [31:0] a_num_tris, a_prim_base, a_width, a_height, a_bin_cols, a_cull, a_vp_halfz, a_front;
    logic [5:0][31:0] a_vp;
    logic [4:0][31:0] a_bias;
    logic [31:0] a_near_off, a_cull_dist, a_prim_type, a_line_mode, a_poly_front, a_poly_back, a_provoke;
    logic [31:0] a_psize_off, a_line_width, a_point_size, a_point_size_max, a_stipple_strip, a_inst_prims;
    logic [31:0] a_vp_count, a_vpi_off, a_layer_off, a_layer_max, a_vstride, a_inst_verts;
    logic [31:0] a_list_aux, a_adjacency, a_view_rec_stride, a_view_by_id;
    logic [63:0] a_vp_table, a_vsrec, a_ia, a_prim, a_meta, a_vary, a_list, a_ntaddr, a_view_rec;

    // pass state
    logic [31:0] c_prims, c_inst_prims, c_inst_verts, c_per, ntri, srun0;
    logic [63:0] c_map;
    logic [31:0] ia_prims, ia_inst, ntcount, nt_raw, nt_left;
    // per-pass derived (made in the F_INIT steps)
    logic [AW-1:0] vsrec_ps, vsrec_cd, vrec_vpi, vrec_lay;   // vsrec + psize_off / cull offset, view_rec + offsets
    logic          max_pos;                                  // 0 < point_size_max
    logic [31:0]   cper_m1;                                  // c_per - 1
    logic [31:0]   cip_m1;                                   // c_inst_prims - 1

    wire is_poly  = (a_prim_type[1:0] == 2'd3);
    wire is_line  = (a_prim_type[1:0] == 2'd1);
    wire is_point = (a_prim_type[1:0] == 2'd2);
    wire have_vp  = (a_vp[0][30:0] != 0) || (a_vp[1][30:0] != 0) || (a_vp[2][30:0] != 0) || (a_vp[3][30:0] != 0)
                 || (a_vp_halfz != 0);

    // ── the FSM ───────────────────────────────────────────────────────
    typedef enum logic [4:0] {
        F_IDLE, F_DESC, F_VPT, F_IA, F_IA2, F_IA3, F_NT, F_NT2, F_NT3, F_NT4, F_SRUN, F_DIV1, F_DIV1B, F_DIV2,
        F_DIV3, F_INIT, F_REC, F_HEAD, F_HEAD2, F_HEAD3, F_ADDR, F_POS, F_PSIZE, F_VIEW, F_LAYER, F_CULL,
        F_OUT, F_DONE
    } fstate_t;
    fstate_t st;
    logic [6:0]  k;          // word index within a step
    logic [4:0]  slot;       // viewport slot being read
    logic [31:0] t;          // pass-local primitive
    logic [31:0] t1;         // t + 1
    logic [31:0] g;          // draw primitive (prim_base + t)
    logic [31:0] g1;         // g + 1
    logic [31:0] inst_rem;   // g within its instance (g when not instanced)
    logic [31:0] inst_base;  // the instance's first VS record
    logic [31:0] tri3, sub3; // inst_rem / 3, % 3 (implicit polygons)
    logic [31:0] e3, s3;     // g / 3, % 3 (an indexed polygon list)
    logic [31:0] ib;         // the implicit records' base: inst_base + (3|6|2|4|1) x (tri3 | inst_rem)
    logic [AW-1:0] list_ent, head_ent, map_ent;   // this primitive's list entry, strip head word, map entry
    logic [2:0][31:0] rec;
    logic [31:0] pid, aux, mlast, mword;
    logic [2:0][3:0][31:0] pos;
    logic [31:0] psize, vindex, layer;
    logic skip, head, drop;
    logic [1:0] cneg;        // vertices 0, 1: this cull distance is negative
    logic [1:0] ac;          // F_ADDR cycle
    logic [2:0] fix;         // raw words to settle: psize, vindex, layer
    logic [2:0][AW-1:0] vaddr, cbase;              // vertex records; their cull distances
    logic [AW-1:0] psize_addr, view_addr, layer_addr;
    logic [4:0] ci;          // cull distance index
    logic [1:0] cv;          // cull distance vertex

    // The draw state's tests that pick the FSM's words and steps, registered, so
    // the requests and enables start from flops. A descriptor word lands two
    // cycles or more after the one before it and the last one tested is followed
    // by two more, so each test has settled before F_VPT; a pass count is set two
    // states before its first reader, and a primitive's place in its instance
    // changes in F_OUT, a state before F_REC and two before F_HEAD.
    logic vpt_nz, kia, nt_nz, srun_on, list_nz, stip_nz, psz_on, view_on, layer_on, cull_on;
    logic cip_nz;            // c_inst_prims != 0
    logic head_i0, head_map; // F_HEAD: the instance's first primitive; a restart-map entry to read
    always_ff @(posedge clk) begin
        vpt_nz   <= (a_vp_table != 0);
        kia      <= (a_ia != 0);
        nt_nz    <= (a_ntaddr != 0);
        srun_on  <= (a_stipple_strip != 0) && (a_prim_base != 0);
        list_nz  <= (a_list != 0);
        stip_nz  <= (a_stipple_strip != 0);
        psz_on   <= (a_psize_off != 0) && (is_point || is_poly);
        view_on  <= (a_view_rec != 0) && (a_vp_table != 0) && (a_vpi_off != 0);
        layer_on <= (a_view_rec != 0) && (a_layer_off != 0);
        cull_on  <= ~(a_cull_dist[23:16] == 0 || a_vsrec == 0);
        cip_nz   <= (c_inst_prims != 0);
        head_i0  <= (c_inst_prims != 0) && (inst_rem == 0);
        head_map <= (c_map != 0) && (((c_inst_prims != 0) ? inst_rem : g) < c_prims);
    end
    `RUNTIME_ASSERT((st == F_IDLE) || (st == F_DESC)
        || ({vpt_nz, kia, nt_nz, srun_on, list_nz, stip_nz, psz_on, view_on, layer_on, cull_on}
         == {(a_vp_table != 0), (a_ia != 0), (a_ntaddr != 0), (a_stipple_strip != 0) && (a_prim_base != 0),
             (a_list != 0), (a_stipple_strip != 0), (a_psize_off != 0) && (is_point || is_poly),
             (a_view_rec != 0) && (a_vp_table != 0) && (a_vpi_off != 0), (a_view_rec != 0) && (a_layer_off != 0),
             ~(a_cull_dist[23:16] == 0 || a_vsrec == 0)}),
        ("%t: *** geom fetch: a registered descriptor test is stale in state %0d", $time, st))
    `RUNTIME_ASSERT((st < F_SRUN) || (cip_nz == (c_inst_prims != 0)),
        ("%t: *** geom fetch: the registered instance-count test is stale in state %0d", $time, st))
    `RUNTIME_ASSERT((st != F_HEAD) || ({head_i0, head_map} == {(c_inst_prims != 0) && (inst_rem == 0),
                     (c_map != 0) && (((c_inst_prims != 0) ? inst_rem : g) < c_prims)}),
        ("%t: *** geom fetch: a registered strip-head test is stale", $time))

    // serial divider for the pass's initial quotients
    logic div_strobe;
    logic [31:0] div_n, div_d;
    wire div_busy;
    wire [31:0] div_q, div_r;
    VX_serial_div #(
        .WIDTHN (32),
        .WIDTHD (32),
        .WIDTHQ (32),
        .WIDTHR (32),
        .LANES  (1)
    ) divider (
        .clk       (clk),
        .reset     (reset),
        .strobe    (div_strobe),
        .busy      (div_busy),
        .is_signed (1'b0),
        .numer     (div_n),
        .denom     (div_d),
        .quotient  (div_q),
        .remainder (div_r)
    );

    // record x stride, the view record x its stride, and the pass's products (three cycles)
    logic [3:0][31:0] am_a, am_b;
    wire  [3:0][AW-1:0] am_r;
    for (genvar i = 0; i < 4; ++i) begin : g_amul
        VX_raster_geom_amul #(
            .R       (AW),
            .USE_DSP (USE_DSP)
        ) amul (
            .clk    (clk),
            .dataa  (am_a[i]),
            .datab  (am_b[i]),
            .result (am_r[i])
        );
    end

    wire [31:0] sub3_or_s3 = list_nz ? s3 : sub3;
    wire [31:0] list_e = is_poly ? e3 : g;
    wire [31:0] view_i = (a_view_by_id != 0) ? pid : rec[(a_provoke != 0) ? 2 : 0];
    wire [7:0] ncull = a_cull_dist[23:16];

    wire [31:0] nt3_w   = is_poly ? nt_raw + (nt_raw << 1) : nt_raw;
    wire [31:0] ip_w    = is_poly ? ia_prims + (ia_prims << 1) : ia_prims;   // primitives per instance
    // the implicit base's first offset: (3|6|2|4|1) x (tri3 | inst_rem), by shifts
    wire [31:0] ix      = is_poly ? tri3 : inst_rem;
    wire [31:0] ixs_w   = is_line ? ((a_adjacency != 0) ? (ix << 2) : (ix << 1))
                        : (is_point ? ix : ((a_adjacency != 0) ? ((ix << 1) + (ix << 2)) : (ix + (ix << 1))));
    logic [31:0] ixs;
    logic [AW-1:0] hoff;

    // the product inputs: in F_ADDR the records and the view index; per pass the counts
    always_comb begin
        am_a = '0; am_b = '0;
        case (st)
        F_IA2: begin
            am_a[0] = ip_w; am_b[0] = ia_inst;                                     // ip x instances
            am_a[1] = ia_prims; am_b[1] = c_per;                                   // prims x per
        end
        F_DIV1B: begin
            am_a[0] = div_q; am_b[0] = c_inst_verts;
        end
        default: begin
            for (integer v = 0; v < 3; ++v) begin am_a[v] = rec[v]; am_b[v] = a_vstride; end
            am_a[3] = view_i; am_b[3] = a_view_rec_stride;
        end
        endcase
    end

    always_comb begin
        need = 1'b0;
        case (st)
        F_DESC:  need = 1'b1;
        F_VPT:   need = vpt_nz;
        F_IA:    need = kia;
        F_NT:    need = nt_nz;
        F_SRUN:  need = srun_on;
        F_REC:   need = list_nz && ~skip;
        F_HEAD:  need = stip_nz && list_nz;
        F_HEAD2: need = 1'b1;
        F_POS:   need = 1'b1;
        F_PSIZE: need = psz_on;
        F_VIEW:  need = view_on;
        F_LAYER: need = layer_on;
        F_CULL:  need = cull_on && ~({1'b0, ci} >= 6'(ncull));
        default:;
        endcase
    end

    // implicit records of the primitive (pipe_prim_records), from the base ib
    logic [2:0][31:0] irec;
    always_comb begin
        case (a_prim_type[1:0])
        2'd1:    irec = (a_adjacency != 0) ? {ib + 32'd2, ib + 32'd2, ib + 32'd1} : {ib + 32'd1, ib + 32'd1, ib};
        2'd2:    irec = {ib, ib, ib};
        default: irec = (a_adjacency != 0) ? {ib + 32'd4, ib + 32'd2, ib} : {ib + 32'd2, ib + 32'd1, ib};
        endcase
    end
    wire [31:0] iid = is_poly ? tri3 : inst_rem;
    // the implicit base's step per primitive (a polygon steps once its three sub-primitives are done)
    wire [31:0] ib_step = is_line ? ((a_adjacency != 0) ? 32'd4 : 32'd2) : (is_point ? 32'd1 : ((a_adjacency != 0) ? 32'd6 : 32'd3));

    // the look-ahead register: the fetched primitive, while the next one is fetched
    logic la_valid;
    wire  la_free = ~la_valid || out_ready;
    logic [2:0][3:0][31:0] la_pos;
    logic [2:0][31:0] la_rec;
    logic [1:0]  la_sub;
    logic [31:0] la_psize, la_scx, la_scy, la_vp_layer, la_pid;
    logic        la_vp_en, la_vp_halfz, la_head, la_skip, la_drop;
    logic [5:0][31:0] la_vp;
    wire use_slot = vpt_nz;
    // A word read for the descriptor, the pass counts, the viewport table or a
    // vertex position is written a cycle after its read, from a register beside
    // the line buffer: those registers sit by their readers across the unit, and
    // the first state reading one comes two cycles or more after its word.
    logic        dw_q, iw_q, pw_q;
    logic [6:0]  wk_q;
    logic [31:0] wd_q;
    always_ff @(posedge clk) begin
        dw_q <= ~reset && ~start && got && (st == F_DESC);
        iw_q <= ~reset && ~start && got && (st == F_IA);
        pw_q <= ~reset && ~start && got && (st == F_POS);
        wk_q <= (st == F_DESC) ? DESC_WORDS[k] : k;
        wd_q <= rdata;
    end

    // the viewport table, setup_vp_slot_t[]: a RAM of slots written a word at a time
    // (LUTRAM on FPGA; a flop array on ASIC at this depth), read at the primitive's slot
    wire [8:0][31:0] vs;
    // need's F_VPT arm is vpt_nz, so hit alone completes got here: the
    // other states' need terms stay off the write enable. The word is written a
    // cycle later, from wd_q (the table is read in F_OUT, many states on), so
    // the RAM's nine write-data copies leave the read word's fan-out.
    logic vpt_w, vpt_w_q;
    logic [VPS_BITS-1:0] slot_q;
    always_ff @(posedge clk) begin
        vpt_w_q <= (st == F_VPT) && vpt_nz && hit;
        slot_q  <= slot[VPS_BITS-1:0];
    end
    assign vpt_w = vpt_w_q;
    VX_dp_ram #(
        .DATAW    (9 * 32),
        .SIZE     (MAX_VIEWPORTS),
        .WRENW    (9),
        .OUT_REG  (0),
        .LUTRAM   (1),
        .RDW_MODE ("R")
    ) vpt (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (vpt_w),
        .wren  (9'(1) << wk_q[3:0]),
        .waddr (slot_q),
        .wdata ({9{wd_q}}),
        .raddr (vindex[VPS_BITS-1:0]),
        .rdata (vs)
    );

    // per-pass and per-primitive arithmetic
    wire inst_wrap      = cip_nz && (inst_rem == cip_m1);   // inst_rem + 1 == c_inst_prims
    wire [31:0] nrem_w  = inst_rem + 32'd1;
    `UNUSED_VAR (ncull[7:6])
    wire [31:0] ntri3_w = (sub3 == 32'd2) ? tri3 + 32'd1 : tri3;
    wire [31:0] nsub3_w = (sub3 == 32'd2) ? 32'd0 : sub3 + 32'd1;
    // skip: g + 1 >= c_prims, stepping (g only grows by one; c_prims == 0 skips every primitive)
    wire skip_n = kia && ((g1 == c_prims) || (skip && ((g1 != 0) || (c_prims == 0))));

    always_ff @(posedge clk) begin
        div_strobe <= 1'b0;
        ra_mv      <= 1'b0;
        // the words read a cycle ago (see wd_q)
        if (dw_q) begin
            case (wk_q)
            7'(ARG_num_tris/4):      a_num_tris <= wd_q;
            7'(ARG_prim_base/4):     a_prim_base <= wd_q;
            7'(ARG_width/4):         a_width <= wd_q;
            7'(ARG_height/4):        a_height <= wd_q;
            7'(ARG_bin_cols/4):      a_bin_cols <= wd_q;
            7'(ARG_cull_mode/4):     a_cull <= wd_q;
            7'(ARG_vp_sx/4):         a_vp[0] <= wd_q;
            7'(ARG_vp_sx/4+1):       a_vp[1] <= wd_q;
            7'(ARG_vp_sx/4+2):       a_vp[2] <= wd_q;
            7'(ARG_vp_sx/4+3):       a_vp[3] <= wd_q;
            7'(ARG_vp_sx/4+4):       a_vp[4] <= wd_q;
            7'(ARG_vp_sx/4+5):       a_vp[5] <= wd_q;
            7'(ARG_vp_halfz/4):      a_vp_halfz <= wd_q;
            7'(ARG_front_face/4):    a_front <= wd_q;
            7'(ARG_bias_enable/4):   a_bias[0] <= wd_q;
            7'(ARG_bias_enable/4+1): a_bias[1] <= wd_q;
            7'(ARG_bias_enable/4+2): a_bias[2] <= wd_q;
            7'(ARG_bias_enable/4+3): a_bias[3] <= wd_q;
            7'(ARG_bias_enable/4+4): a_bias[4] <= wd_q;
            7'(ARG_near_clip_off/4): a_near_off <= wd_q;
            7'(ARG_cull_dist/4):     a_cull_dist <= wd_q;
            7'(ARG_prim_type/4):     a_prim_type <= wd_q;
            7'(ARG_line_mode/4):     a_line_mode <= wd_q;
            7'(ARG_poly_front/4):    a_poly_front <= wd_q;
            7'(ARG_poly_back/4):     a_poly_back <= wd_q;
            7'(ARG_provoke_last/4):  a_provoke <= wd_q;
            7'(ARG_psize_off/4):     a_psize_off <= wd_q;
            7'(ARG_line_width/4):    a_line_width <= wd_q;
            7'(ARG_point_size/4):    a_point_size <= wd_q;
            7'(ARG_point_size_max/4): a_point_size_max <= wd_q;
            7'(ARG_stipple_strip/4): a_stipple_strip <= wd_q;
            7'(ARG_inst_prims/4):    a_inst_prims <= wd_q;
            7'(ARG_vp_count/4):      a_vp_count <= wd_q;
            7'(ARG_vpi_off/4):       a_vpi_off <= wd_q;
            7'(ARG_layer_off/4):     a_layer_off <= wd_q;
            7'(ARG_layer_max/4):     a_layer_max <= wd_q;
            7'(ARG_vp_table_addr/4): a_vp_table[31:0] <= wd_q;
            7'(ARG_vp_table_addr/4+1): a_vp_table[63:32] <= wd_q;
            7'(ARG_vsrec_addr/4):    a_vsrec[31:0] <= wd_q;
            7'(ARG_vsrec_addr/4+1):  a_vsrec[63:32] <= wd_q;
            7'(ARG_vstride/4):       a_vstride <= wd_q;
            7'(ARG_inst_verts/4):    a_inst_verts <= wd_q;
            7'(ARG_ia_addr/4):       a_ia[31:0] <= wd_q;
            7'(ARG_ia_addr/4+1):     a_ia[63:32] <= wd_q;
            7'(ARG_prim_addr/4):     a_prim[31:0] <= wd_q;
            7'(ARG_prim_addr/4+1):   a_prim[63:32] <= wd_q;
            7'(ARG_meta_addr/4):     a_meta[31:0] <= wd_q;
            7'(ARG_meta_addr/4+1):   a_meta[63:32] <= wd_q;
            7'(ARG_vary_addr/4):     a_vary[31:0] <= wd_q;
            7'(ARG_vary_addr/4+1):   a_vary[63:32] <= wd_q;
            7'(ARG_prim_index_addr/4): a_list[31:0] <= wd_q;
            7'(ARG_prim_index_addr/4+1): a_list[63:32] <= wd_q;
            7'(ARG_num_tris_addr/4): a_ntaddr[31:0] <= wd_q;
            7'(ARG_num_tris_addr/4+1): a_ntaddr[63:32] <= wd_q;
            7'(ARG_list_aux/4):      a_list_aux <= wd_q;
            7'(ARG_adjacency/4):     a_adjacency <= wd_q;
            7'(ARG_view_rec_addr/4): a_view_rec[31:0] <= wd_q;
            7'(ARG_view_rec_addr/4+1): a_view_rec[63:32] <= wd_q;
            7'(ARG_view_rec_stride/4): a_view_rec_stride <= wd_q;
            7'(ARG_view_by_id/4):    a_view_by_id <= wd_q;
            default:;
            endcase
        end
        if (iw_q) begin
            case (wk_q[2:0])
            3'd0:    ia_prims     <= wd_q;
            3'd1:    ia_inst      <= wd_q;
            3'd2:    c_per        <= wd_q;
            3'd3:    c_map[31:0]  <= wd_q;
            default: c_map[63:32] <= wd_q;
            endcase
        end
        if (pw_q) begin
            pos[wk_q[3:2]][wk_q[1:0]] <= wd_q;
        end
        if (reset) begin
            ra_mv <= 1'b1;
            st <= F_IDLE;
            la_valid <= 1'b0;
        end else if (start) begin
            st <= F_DESC;
            k  <= '0;
            ra <= arg_addr + AW'({DESC_WORDS[0], 2'b0}); ra_mv <= 1'b1;
            la_valid <= 1'b0;
        end else begin
            if (out_valid && out_ready) begin
                la_valid <= 1'b0;
            end
            case (st)
            F_DESC: if (got) begin
                if (k == 7'(NDESC - 1)) begin
                    k <= '0; slot <= '0;
                    st <= F_VPT;
                    ra <= AW'(a_vp_table); ra_mv <= 1'b1;
                end else begin
                    k <= k + 7'd1;
                    ra <= arg_addr + AW'({DESC_WORDS[k + 7'd1], 2'b0}); ra_mv <= 1'b1;
                end
            end
            // the viewport table: max(vp_count, 1) slots of 9 contiguous words
            F_VPT: begin
                if (~vpt_nz) begin
                    st <= F_IA; k <= '0; ra <= AW'(a_ia) + AW'(IA_prims); ra_mv <= 1'b1;
                end else if (got) begin
                    ra <= ra + AW'(4); ra_mv <= &ra[LA_BITS-1:2];
                    if (k == 7'd8) begin
                        k <= '0;
                        if (32'(slot) + 1 >= ((a_vp_count > 1) ? a_vp_count : 32'd1) || slot == 5'(MAX_VIEWPORTS - 1)) begin
                            st <= F_IA; ra <= AW'(a_ia) + AW'(IA_prims); ra_mv <= 1'b1;
                        end else begin
                            slot <= slot + 5'd1;
                        end
                    end else begin
                        k <= k + 7'd1;
                    end
                end
            end
            // pipe_counts / pipe_arg_counts
            F_IA: begin
                if (~kia) begin
                    c_prims <= 32'hffffffff; c_inst_prims <= a_inst_prims; c_inst_verts <= a_inst_verts;
                    c_per <= 0; c_map <= 0;
                    st <= F_NT; ra <= AW'(a_ntaddr); ra_mv <= 1'b1;
                end else if (got) begin
                    case (k[2:0])
                    3'd0: begin ra <= AW'(a_ia) + AW'(IA_instances); ra_mv <= 1'b1; end
                    3'd1: begin ra <= AW'(a_ia) + AW'(IA_per); ra_mv <= 1'b1; end
                    3'd2: begin ra <= AW'(a_ia) + AW'(IA_map_addr); ra_mv <= 1'b1; end
                    3'd3: begin ra <= AW'(a_ia) + AW'(IA_map_addr + 4); ra_mv <= 1'b1; end
                    default:;
                    endcase
                    if (k == 7'd4) begin st <= F_IA2; k <= '0; end else k <= k + 7'd1;
                end
            end
            // ip = prims * (polygon ? 3 : 1); c.prims = ip * instances (the products land three cycles later)
            F_IA2: begin
                st <= F_IA3; k <= '0;
            end
            F_IA3: begin
                if (k == 7'd2) begin
                    c_prims <= 32'(am_r[0]);
                    c_inst_prims <= (a_inst_prims != 0) ? ip_w : a_inst_prims;
                    c_inst_verts <= (a_inst_prims != 0) ? 32'(am_r[1]) : a_inst_verts;
                    st <= F_NT; ra <= AW'(a_ntaddr); ra_mv <= 1'b1;
                end else begin
                    k <= k + 7'd1;
                end
            end
            // pipe_prim_count
            F_NT: begin
                if (~nt_nz) begin
                    ntri <= a_num_tris;
                    st <= F_SRUN; ra <= AW'(a_meta) + AW'(12); ra_mv <= 1'b1;
                end else if (got) begin
                    nt_raw <= rdata;
                    st <= F_NT2;
                end
            end
            F_NT2: begin ntcount <= nt3_w; st <= F_NT3; end
            F_NT3: begin nt_left <= (ntcount > a_prim_base) ? ntcount - a_prim_base : 32'd0; st <= F_NT4; end
            F_NT4: begin
                ntri <= (nt_left < a_num_tris) ? nt_left : a_num_tris;
                st <= F_SRUN; ra <= AW'(a_meta) + AW'(12); ra_mv <= 1'b1;
            end
            F_SRUN: begin
                if (~srun_on) begin
                    srun0 <= '0;
                    st <= F_DIV1;
                    div_n <= a_prim_base; div_d <= cip_nz ? c_inst_prims : 32'hffffffff;
                    div_strobe <= 1'b1;
                end else if (got) begin
                    srun0 <= rdata;
                    st <= F_DIV1;
                    div_n <= a_prim_base; div_d <= cip_nz ? c_inst_prims : 32'hffffffff;
                    div_strobe <= 1'b1;
                end
            end
            // g = prim_base: instance and remainder; then rem / 3 and g / 3
            F_DIV1: if (~div_strobe && ~div_busy) begin
                if (cip_nz) begin
                    inst_rem  <= div_r;
                    div_n     <= div_r;
                    st <= F_DIV1B; k <= '0;           // inst_base = q x inst_verts (three cycles)
                end else begin
                    inst_rem  <= a_prim_base;
                    inst_base <= '0;
                    div_n     <= a_prim_base;
                    div_d <= 32'd3;
                    div_strobe <= 1'b1;
                    st <= F_DIV2;
                end
            end
            F_DIV1B: begin
                k <= k + 7'd1;
                if (k == 7'd3) begin
                    inst_base <= 32'(am_r[0]);
                    div_d <= 32'd3;
                    div_strobe <= 1'b1;
                    st <= F_DIV2;
                end
            end
            F_DIV2: if (~div_strobe && ~div_busy) begin
                tri3 <= div_q; sub3 <= div_r;
                div_n <= a_prim_base; div_d <= 32'd3;
                div_strobe <= 1'b1;
                st <= F_DIV3;
            end
            F_DIV3: if (~div_strobe && ~div_busy) begin
                e3 <= div_q; s3 <= div_r;
                t <= '0; t1 <= 32'd1; g <= a_prim_base; g1 <= a_prim_base + 32'd1; k <= '0;
                skip <= kia && (a_prim_base >= c_prims);
                st <= F_INIT;
            end
            // the per-pass derived values and the first primitive's addresses
            F_INIT: begin
                if (k == 7'd0) begin
                    vsrec_ps <= AW'(a_vsrec) + AW'(a_psize_off);
                    vsrec_cd <= AW'(a_vsrec) + AW'(a_cull_dist[15:0]);
                    vrec_vpi <= AW'(a_view_rec) + AW'(a_vpi_off);
                    vrec_lay <= AW'(a_view_rec) + AW'(a_layer_off);
                    max_pos  <= f_lt(32'h0, a_point_size_max);
                    cper_m1  <= c_per - 32'd1;
                    cip_m1   <= c_inst_prims - 32'd1;
                    list_ent <= AW'(a_list) + AW'({list_e, 4'b0});
                    hoff     <= AW'({g, 4'b0}) + AW'(12);
                    map_ent  <= AW'(c_map) + AW'({(cip_nz ? inst_rem : g), 3'b0});
                    ixs      <= ixs_w;
                    k <= 7'd1;
                end else begin
                    ib       <= inst_base + ixs;
                    head_ent <= AW'(a_list) + hoff;
                    k <= '0;
                    st <= (ntri == 0) ? F_DONE : F_REC;
                    ra <= list_ent; ra_mv <= 1'b1;
                end
            end
            // pipe_prim_records
            F_REC: begin
                if (skip) begin
                    st <= F_HEAD; k <= '0; ra <= head_ent; ra_mv <= 1'b1;
                end else if (~list_nz) begin
                    rec <= irec; pid <= iid;
                    st <= F_HEAD; k <= '0; ra <= head_ent; ra_mv <= 1'b1;
                end else if (got) begin
                    case (k[1:0])
                    2'd0: rec[0] <= rdata;
                    2'd1: rec[1] <= rdata;
                    2'd2: rec[2] <= rdata;
                    default: aux <= rdata;
                    endcase
                    if (k == 7'd3) begin
                        // by primitive type; the id is the entry's aux or its index
                        pid <= (a_list_aux != 0) ? {1'b0, rdata[30:0]} : list_e;
                        if (is_line) begin
                            rec[2] <= rec[1];
                        end
                        if (is_point) begin rec[1] <= rec[0]; rec[2] <= rec[0]; end
                        st <= F_HEAD; k <= '0; ra <= head_ent; ra_mv <= 1'b1;
                    end else begin
                        k <= k + 7'd1;
                        ra <= ra + AW'(4); ra_mv <= &ra[LA_BITS-1:2];
                    end
                end
            end
            // pipe_strip_head (read even for a skipped primitive)
            F_HEAD: begin
                if (~stip_nz) begin
                    head <= 1'b0;
                    st <= skip ? F_OUT : F_ADDR; k <= '0; ac <= '0;
                end else if (list_nz) begin
                    if (got) begin
                        head <= rdata[31];
                        st <= skip ? F_OUT : F_ADDR; k <= '0; ac <= '0;
                    end
                end else if (head_i0) begin
                    head <= 1'b1;
                    st <= skip ? F_OUT : F_ADDR; k <= '0; ac <= '0;
                end else if (head_map) begin
                    st <= F_HEAD2; k <= '0; ra <= map_ent; ra_mv <= 1'b1;
                end else begin
                    head <= 1'b0;
                    st <= skip ? F_OUT : F_ADDR; k <= '0; ac <= '0;
                end
            end
            F_HEAD2: if (got) begin
                if (k == 0) begin
                    mlast <= rdata; k <= 7'd1; ra <= ra + AW'(4); ra_mv <= &ra[LA_BITS-1:2];
                end else begin
                    mword <= rdata;
                    st <= F_HEAD3;
                end
            end
            F_HEAD3: begin
                head <= (mlast == mword + cper_m1);
                st <= skip ? F_OUT : F_ADDR; k <= '0; ac <= '0;
            end
            // the primitive's addresses: record x stride (three cycles from F_HEAD), then the bases
            F_ADDR: begin
                ac <= ac + 2'd1;
                if (ac == 2'd2) begin
                    for (integer v = 0; v < 3; ++v) begin
                        vaddr[v] <= AW'(a_vsrec) + am_r[v];
                        cbase[v] <= vsrec_cd + am_r[v];
                    end
                    psize_addr <= vsrec_ps + am_r[is_poly ? sub3_or_s3[1:0] : 2'd0];
                    view_addr  <= vrec_vpi + am_r[3];
                    layer_addr <= vrec_lay + am_r[3];
                    ra <= AW'(a_vsrec) + am_r[0]; ra_mv <= 1'b1;
                    st <= F_POS; k <= '0;
                end
            end
            // pipe_load_prim: positions
            F_POS: if (got) begin
                if (k == 7'd11) begin
                    st <= F_PSIZE; k <= '0;
                    psize <= a_point_size;
                    ra <= psize_addr; ra_mv <= 1'b1;
                end else begin
                    k <= k + 7'd1;
                    ra <= (k[1:0] == 2'd3) ? vaddr[k[3:2] + 2'd1] : ra + AW'(4); ra_mv <= (k[1:0] == 2'd3) || (&ra[LA_BITS-1:2]);
                end
            end
            // the point size: the word as read, clamped in F_VIEW
            F_PSIZE: begin
                if (~psz_on) begin
                    st <= F_VIEW; vindex <= '0; layer <= '0; fix <= 3'b001; ra <= view_addr; ra_mv <= 1'b1;
                end else if (got) begin
                    psize <= rdata;
                    st <= F_VIEW; vindex <= '0; layer <= '0; fix <= 3'b001; ra <= view_addr; ra_mv <= 1'b1;
                end
            end
            // pipe_prim_viewport
            F_VIEW: begin
                if (fix[0]) begin
                    if (max_pos && f_lt(a_point_size_max, psize)) begin
                        psize <= a_point_size_max;
                    end
                    fix[0] <= 1'b0;
                end
                if (~view_on) begin
                    st <= F_LAYER; ra <= layer_addr; ra_mv <= 1'b1;
                end else if (got) begin
                    vindex <= rdata; fix[1] <= 1'b1;
                    st <= F_LAYER; ra <= layer_addr; ra_mv <= 1'b1;
                end
            end
            F_LAYER: begin
                if (fix[1]) begin
                    if (~(vindex < a_vp_count)) begin
                        vindex <= 32'd0;
                    end
                    fix[1] <= 1'b0;
                end
                if (~layer_on) begin
                    st <= F_CULL; ci <= '0; cv <= '0; drop <= 1'b0; cneg <= '0; ra <= cbase[0]; ra_mv <= 1'b1;
                end else if (got) begin
                    layer <= rdata; fix[2] <= 1'b1;
                    st <= F_CULL; ci <= '0; cv <= '0; drop <= 1'b0; cneg <= '0; ra <= cbase[0]; ra_mv <= 1'b1;
                end
            end
            // pipe_cull_distance: distance ci of the three records, in turn
            F_CULL: begin
                if (fix[2]) begin
                    if (~(layer < a_layer_max)) begin
                        layer <= a_layer_max;
                    end
                    fix[2] <= 1'b0;
                end
                if (~(cull_on && ~({1'b0, ci} >= 6'(ncull)))) begin
                    st <= F_OUT;
                end else if (got) begin
                    if (cv == 2'd2) begin
                        if (cneg[0] && cneg[1] && rneg) begin
                            drop <= 1'b1;
                            st <= F_OUT;
                        end
                        ci <= ci + 5'd1; cv <= 2'd0;
                        cneg <= '0;
                        ra <= cbase[0] + AW'({ci + 5'd1, 2'b0}); ra_mv <= 1'b1;
                    end else begin
                        cneg[cv[0]] <= rneg;
                        cv <= cv + 2'd1;
                        ra <= cbase[cv + 2'd1] + AW'({ci, 2'b0}); ra_mv <= 1'b1;
                    end
                end
            end
            F_OUT: if (la_free) begin
                // into the look-ahead register
                la_valid    <= 1'b1;
                la_pos      <= pos;
                la_rec      <= rec;
                la_sub      <= is_poly ? sub3_or_s3[1:0] : 2'd0;
                la_psize    <= psize;
                la_vp_en    <= use_slot || have_vp;
                // setup_vp_slot_t: vp {sx, tx, sy, ty, minz, maxz, halfz}, scissor_x, scissor_y
                la_vp_halfz <= use_slot ? (vs[6] != 0) : (a_vp_halfz != 0);
                la_vp       <= use_slot ? {vs[5], vs[4], vs[3], vs[2], vs[1], vs[0]} : a_vp;
                la_scx      <= use_slot ? vs[7] : 32'hffff0000;
                la_scy      <= use_slot ? vs[8] : 32'hffff0000;
                la_vp_layer <= {layer[15:0], vindex[15:0]};
                la_pid      <= pid;
                la_head     <= head;
                la_skip     <= skip;
                la_drop     <= drop;
                // the next primitive
                if (inst_wrap) begin
                    inst_rem  <= '0;
                    inst_base <= inst_base + c_inst_verts;
                    ib        <= inst_base + c_inst_verts;
                    tri3 <= '0; sub3 <= '0;
                    map_ent   <= AW'(c_map);
                end else begin
                    inst_rem <= nrem_w;
                    tri3 <= ntri3_w; sub3 <= nsub3_w;
                    if (~is_poly || sub3 == 32'd2) begin
                        ib <= ib + ib_step;
                    end
                    map_ent  <= map_ent + AW'(8);
                end
                e3 <= (s3 == 32'd2) ? e3 + 32'd1 : e3;
                s3 <= (s3 == 32'd2) ? 32'd0 : s3 + 32'd1;
                if (~is_poly || s3 == 32'd2) begin
                    list_ent <= list_ent + AW'(16);
                    ra       <= list_ent + AW'(16); ra_mv <= 1'b1;
                end else begin
                    ra       <= list_ent; ra_mv <= 1'b1;
                end
                head_ent <= head_ent + AW'(16);
                t <= t1; t1 <= t1 + 32'd1;
                g <= g1; g1 <= g1 + 32'd1;
                skip <= skip_n;
                k <= '0;
                st <= (t1 == ntri) ? F_DONE : F_REC;
            end
            default:;
            endcase
        end
    end

    // ── outputs ───────────────────────────────────────────────────────
    assign desc_valid = (st != F_IDLE) && (st != F_DESC) && (st != F_VPT) && (st != F_IA) && (st != F_IA2)
                     && (st != F_IA3) && (st != F_NT) && (st != F_NT2) && (st != F_NT3) && (st != F_NT4)
                     && (st != F_SRUN);
    assign done = (st == F_DONE) && ~la_valid;

    assign width = a_width[15:0];   assign height = a_height[15:0];   assign bin_cols = a_bin_cols[15:0];
    assign prim_type = a_prim_type[1:0]; assign cull_mode = a_cull[1:0];
    assign front_neg = (a_front != 0);
    assign bias_en = (a_bias[0] != 0); assign bias_float = (a_bias[1] != 0);
    assign bias_constant = a_bias[2]; assign bias_slope = a_bias[3]; assign bias_clamp = a_bias[4];
    assign line_mode = a_line_mode[1:0]; assign line_width = a_line_width;
    assign poly_front = a_poly_front[1:0]; assign poly_back = a_poly_back[1:0];
    assign provoke_last = (a_provoke != 0); assign near_clip_off = (a_near_off != 0);
    assign stipple_strip = (a_stipple_strip != 0); assign stipple_run0 = srun0;
    assign prim_addr = AW'(a_prim); assign vary_addr = AW'(a_vary); assign meta_addr = AW'(a_meta);
    assign num_prims = ntri;

    assign out_valid     = la_valid;
    assign out_pos       = la_pos;
    assign out_rec       = la_rec;
    assign out_sub       = la_sub;
    assign out_psize     = la_psize;
    assign out_vp_en     = la_vp_en;
    assign out_vp_halfz  = la_vp_halfz;
    assign out_vp        = la_vp;
    assign out_scissor_x = la_scx;
    assign out_scissor_y = la_scy;
    assign out_vp_layer  = la_vp_layer;
    assign out_prim_id   = la_pid;
    assign out_head      = la_head;
    assign out_skip      = la_skip;
    assign out_drop      = la_drop;
    `UNUSED_VAR ({a_width[31:16], a_height[31:16], a_bin_cols[31:16], a_prim_type[31:2], a_cull[31:2], a_line_mode[31:2],
                  a_poly_front[31:2], a_poly_back[31:2], a_cull_dist[31:24], aux, layer[31:16], vindex[31:16],
                  a_vp_table[63:AW], a_vsrec[63:AW], a_ia[63:AW], a_prim[63:AW], a_meta[63:AW], a_vary[63:AW],
                  a_list[63:AW], a_ntaddr[63:AW], a_view_rec[63:AW], c_map[63:AW], t, sub3_or_s3[31:2], k[6:4]})

endmodule
