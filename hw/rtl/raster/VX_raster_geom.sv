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

// The fixed-function geometry front end (VX_CFG_EXT_GEOM_ENABLE): a pass's
// primitives fetched, set up and written as records, handed to the walk in
// primitive order.
//
//   VX_raster_geom_fetch   pass descriptor, per-primitive records and vertices
//   VX_raster_geom_core    preparation (II 64) + setup (II 64) + record assembly
//   VX_raster_geom_cull    small-primitive cull
//   VX_raster_geom_writer  read-set line writes, acknowledged; the release window
//
// One line-wide memory port, loads first (setup waits on them; a store only
// delays a release). Its writes ask for an acknowledgement from where they are
// performed (mem_req_wrsp): the L2, or memory without one. Tags: bit
// TAG_WIDTH-1 set for a store, whose response is that acknowledgement.
module VX_raster_geom import VX_gpu_pkg::*; #(
    parameter LINE_SIZE     = 64,
    parameter ADDR_WIDTH    = `VX_CFG_MEM_ADDR_WIDTH,
    parameter TAG_WIDTH     = 8,
    parameter OUT_FIFO      = 4,
    parameter STORE_QUEUE   = 4,
    parameter RELEASE_AHEAD = 2,
    parameter LINE_BUF      = 8,
    // multipliers on DSP48E2 (FPGA synthesis), Wallace trees otherwise (ASIC, simulation)
    parameter USE_DSP       = `VX_CFG_FPU_USE_DSP
) (
    input  wire clk,
    input  wire reset,

    // pass
    input  wire                     start,
    input  wire [ADDR_WIDTH-1:0]    arg_addr,
    input  wire                     msaa,
    input  wire                     small_cull,
    input  wire [15:0]              sc_left,
    input  wire [15:0]              sc_right,
    input  wire [15:0]              sc_top,
    input  wire [15:0]              sc_bottom,
    output wire                     busy,
    output wire [15:0]              bin_cols,      // the pass's bins across the target

    // memory (line-wide)
    output wire                     mem_req_valid,
    output wire                     mem_req_rw,
    output wire [ADDR_WIDTH-`CLOG2(LINE_SIZE)-1:0] mem_req_addr,
    output wire [LINE_SIZE*8-1:0]   mem_req_data,
    output wire [LINE_SIZE-1:0]     mem_req_byteen,
    output wire                     mem_req_wrsp,
    output wire [TAG_WIDTH-1:0]     mem_req_tag,
    input  wire                     mem_req_ready,
    input  wire                     mem_rsp_valid,
    input  wire [LINE_SIZE*8-1:0]   mem_rsp_data,
    input  wire [TAG_WIDTH-1:0]     mem_rsp_tag,
    output wire                     mem_rsp_ready,

    // records to the walk
    output wire                     out_valid,
    output wire [`VX_RASTER_PID_BITS-1:0] out_pid,
    output wire [13:0][31:0]        out_head,
    output wire [3:0][15:0]         out_bbox,
    input  wire                     out_ready,

    // perf
    output wire                     perf_record,
    output wire                     perf_culled
);
    localparam LN_W = ADDR_WIDTH - `CLOG2(LINE_SIZE);

    // pass control: the descriptor first, then the datapath and the writer start
    logic active, desc_seen;
    wire  desc_valid, fetch_done, core_busy, pass_done;
    wire  dstart = active && desc_valid && ~desc_seen;      // the draw state is known
    always_ff @(posedge clk) begin
        if (reset) begin
            active <= 1'b0;
            desc_seen <= 1'b0;
        end else if (start) begin
            active <= 1'b1;
            desc_seen <= 1'b0;
        end else begin
            if (dstart) begin
                desc_seen <= 1'b1;
            end
            if (desc_seen && pass_done) begin
                active <= 1'b0;
            end
        end
    end
    assign busy = active;

    // ── fetch ─────────────────────────────────────────────────────────
    wire f_rd_valid, f_rd_ready, f_rsp_valid;
    wire [LN_W-1:0] f_rd_addr;
    wire [15:0] width, height;
    wire [15:0] bin_cols_w;
    wire [1:0]  prim_type, cull_mode, line_mode, poly_front, poly_back;
    wire front_neg, bias_en, bias_float, provoke_last, near_clip_off, stipple_strip;
    wire [31:0] bias_constant, bias_slope, bias_clamp, line_width, stipple_run0, num_prims;
    wire [ADDR_WIDTH-1:0] prim_addr, vary_addr, meta_addr;
    wire p_valid, p_ready;
    wire [2:0][3:0][31:0] p_pos;
    wire [2:0][31:0] p_rec;
    wire [1:0] p_sub;
    wire [31:0] p_psize, p_scx, p_scy, p_vp_layer, p_prim_id;
    wire p_vp_en, p_vp_halfz, p_head, p_skip, p_drop;
    wire [5:0][31:0] p_vp;

    VX_raster_geom_fetch #(
        .LINE_SIZE  (LINE_SIZE),
        .ADDR_WIDTH (ADDR_WIDTH),
        .LINE_BUF   (LINE_BUF),
        .USE_DSP    (USE_DSP)
    ) fetch (
        .clk   (clk),
        .reset (reset),
        .start      (start),
        .arg_addr   (arg_addr),
        .desc_valid (desc_valid),
        .done       (fetch_done),
        .rd_valid (f_rd_valid),
        .rd_addr  (f_rd_addr),
        .rd_ready (f_rd_ready),
        .rsp_valid (f_rsp_valid),
        .rsp_data  (mem_rsp_data),
        .width     (width),
        .height    (height),
        .bin_cols  (bin_cols_w),
        .prim_type (prim_type),
        .cull_mode (cull_mode),
        .front_neg (front_neg),
        .bias_en       (bias_en),
        .bias_float    (bias_float),
        .bias_constant (bias_constant),
        .bias_slope    (bias_slope),
        .bias_clamp (bias_clamp),
        .line_mode  (line_mode),
        .line_width (line_width),
        .poly_front   (poly_front),
        .poly_back    (poly_back),
        .provoke_last (provoke_last),
        .near_clip_off (near_clip_off),
        .stipple_strip (stipple_strip),
        .stipple_run0  (stipple_run0),
        .prim_addr (prim_addr),
        .vary_addr (vary_addr),
        .meta_addr (meta_addr),
        .num_prims (num_prims),
        .out_valid (p_valid),
        .out_ready (p_ready),
        .out_pos   (p_pos),
        .out_rec   (p_rec),
        .out_sub   (p_sub),
        .out_psize (p_psize),
        .out_vp_en    (p_vp_en),
        .out_vp_halfz (p_vp_halfz),
        .out_vp       (p_vp),
        .out_scissor_x (p_scx),
        .out_scissor_y (p_scy),
        .out_vp_layer  (p_vp_layer),
        .out_prim_id   (p_prim_id),
        .out_head (p_head),
        .out_skip (p_skip),
        .out_drop (p_drop)
    );
    `UNUSED_VAR (num_prims)
    assign bin_cols = bin_cols_w;

    // ── datapath ──────────────────────────────────────────────────────
    wire r_valid, r_ready;
    wire [54:0][31:0] r_prim;
    wire [13:0][31:0] r_vary;
    wire [3:0][15:0]  r_bbox;
    wire [31:0] stipple_run;

    VX_raster_geom_core #(
        .USE_DSP (USE_DSP)
    ) core (
        .clk   (clk),
        .reset (reset),
        .width     (width),
        .height    (height),
        .prim_type (prim_type),
        .cull_mode (cull_mode),
        .front_neg (front_neg),
        .bias_en       (bias_en),
        .bias_float    (bias_float),
        .bias_constant (bias_constant),
        .bias_slope    (bias_slope),
        .bias_clamp (bias_clamp),
        .line_mode  (line_mode),
        .line_width (line_width),
        .poly_front   (poly_front),
        .poly_back    (poly_back),
        .provoke_last (provoke_last),
        .near_clip_off (near_clip_off),
        .stipple_strip (stipple_strip),
        .start        (dstart),
        .stipple_run0 (stipple_run0),
        .stipple_run  (stipple_run),
        .in_valid (p_valid && desc_seen),
        .in_ready (p_ready),
        .in_pos   (p_pos),
        .in_rec   (p_rec),
        .in_sub   (p_sub),
        .in_psize (p_psize),
        .in_vp_en    (p_vp_en),
        .in_vp_halfz (p_vp_halfz),
        .in_vp       (p_vp),
        .in_scissor_x (p_scx),
        .in_scissor_y (p_scy),
        .in_vp_layer  (p_vp_layer),
        .in_prim_id   (p_prim_id),
        .in_head (p_head),
        .in_skip (p_skip),
        .in_drop (p_drop),
        .rec_valid (r_valid),
        .rec_ready (r_ready),
        .rec_prim (r_prim),
        .rec_vary (r_vary),
        .rec_bbox (r_bbox),
        .busy (core_busy)
    );

    // ── small-primitive cull ──────────────────────────────────────────
    localparam REC_W = 55*32 + 14*32 + 4*16;
    wire c_valid, c_ready, c_culled, c_busy;
    wire [REC_W-1:0] c_data;
    wire [2:0][2:0][31:0] r_edges = r_prim[10:2];
    VX_raster_geom_cull #(
        .DATAW (REC_W)
    ) cull (
        .clk   (clk),
        .reset (reset),
        .enable (small_cull),
        .msaa   (msaa),
        .sc_left   (sc_left),
        .sc_right  (sc_right),
        .sc_top    (sc_top),
        .sc_bottom (sc_bottom),
        .in_valid (r_valid),
        .in_ready (r_ready),
        .in_scissor_x (r_prim[0]),
        .in_scissor_y (r_prim[1]),
        .in_edges     (r_edges),
        .in_data ({r_prim, r_vary, r_bbox}),
        .out_valid (c_valid),
        .out_ready (c_ready),
        .out_data  (c_data),
        .culled (c_culled),
        .busy   (c_busy)
    );
    wire [54:0][31:0] w_prim;
    wire [13:0][31:0] w_vary;
    wire [3:0][15:0]  w_bbox;
    assign {w_prim, w_vary, w_bbox} = c_data;

    // ── writer ────────────────────────────────────────────────────────
    // the producer is done once fetch is, and nothing is left in the datapath or the cull
    wire producer_done = desc_seen && fetch_done && ~core_busy && ~r_valid && ~c_busy;
`ifdef VX_DBG_GEOM_RELEASE_AHEAD
    // known-bad control: a record released with fewer of its successors written
    localparam W_RELEASE_AHEAD = `VX_DBG_GEOM_RELEASE_AHEAD;
    localparam W_UNSAFE = 1;
    `UNUSED_PARAM (RELEASE_AHEAD)
`else
    localparam W_RELEASE_AHEAD = RELEASE_AHEAD;
    localparam W_UNSAFE = 0;
`endif
    wire st_valid, st_ready, ack_valid;
    wire wo_valid, wo_ready, wo_pass_done;
    wire [`VX_RASTER_PID_BITS-1:0] wo_pid;
    wire [13:0][31:0] wo_head;
    wire [3:0][15:0]  wo_bbox;
    wire [LN_W-1:0] st_addr;
    wire [LINE_SIZE*8-1:0] st_data;
    wire [LINE_SIZE-1:0] st_byteen;
    wire [TAG_WIDTH-2:0] st_tag;

    VX_raster_geom_writer #(
        .LINE_SIZE     (LINE_SIZE),
        .ADDR_WIDTH    (ADDR_WIDTH),
        .OUT_FIFO      (OUT_FIFO),
        .STORE_QUEUE   (STORE_QUEUE),
        .RELEASE_AHEAD (W_RELEASE_AHEAD),
        .TAG_WIDTH     (TAG_WIDTH - 1),
        .BBOX_BITS     (64),
        .DBG_UNSAFE_RELEASE (W_UNSAFE)
    ) writer (
        .clk   (clk),
        .reset (reset),
        .start     (dstart),
        .prim_addr (prim_addr),
        .vary_addr (vary_addr),
        .meta_addr (meta_addr),
        .stipple_strip (stipple_strip),
        .stipple_run   (stipple_run),
        .producer_done (producer_done),
        .pass_done     (wo_pass_done),
        .rec_valid (c_valid),
        .rec_ready (c_ready),
        .rec_prim  (w_prim),
        .rec_vary  (w_vary),
        .rec_bbox  (w_bbox),
        .st_valid  (st_valid),
        .st_addr   (st_addr),
        .st_data   (st_data),
        .st_byteen (st_byteen),
        .st_tag    (st_tag),
        .st_ready (st_ready),
        .ack_valid (ack_valid),
        .ack_tag   (mem_rsp_tag[TAG_WIDTH-2:0]),
        .out_valid (wo_valid),
        .out_pid   (wo_pid),
        .out_head  (wo_head),
        .out_bbox  (wo_bbox),
        .out_ready (wo_ready)
    );

`ifdef VX_DBG_GEOM_SWAP_PAIRS
    // Known-bad control for primitive order: each record pair (2k, 2k+1) goes to
    // the walk odd first (an even record waits for its pair unless the pass ends).
    logic h_valid, h_out;
    logic [`VX_RASTER_PID_BITS-1:0] h_pid;
    logic [13:0][31:0] h_head;
    logic [3:0][15:0]  h_bbox;
    wire take_even = ~h_valid && wo_valid && ~wo_pid[0];
    wire pair      = h_valid && ~h_out && wo_valid && (wo_pid == h_pid + 1'b1);
    wire flush     = h_valid && ~h_out && ~pair && wo_pass_done;
    wire from_hold = h_out || flush;
    wire pass_odd  = ~h_valid && wo_valid && wo_pid[0];
    assign out_valid = from_hold || pair || pass_odd;
    assign out_pid   = from_hold ? h_pid  : wo_pid;
    assign out_head  = from_hold ? h_head : wo_head;
    assign out_bbox  = from_hold ? h_bbox : wo_bbox;
    assign wo_ready   = take_even || ((pair || pass_odd) && out_ready);
    always_ff @(posedge clk) begin
        if (reset || start) begin
            h_valid <= 1'b0;
            h_out   <= 1'b0;
        end else begin
            if (take_even) begin
                h_valid <= 1'b1; h_pid <= wo_pid; h_head <= wo_head; h_bbox <= wo_bbox;
            end
            if (pair && out_ready) begin
                h_out <= 1'b1;
            end
            if (from_hold && out_ready) begin h_valid <= 1'b0; h_out <= 1'b0; end
        end
    end
    assign pass_done = wo_pass_done && ~h_valid;
`else
    assign out_valid = wo_valid;
    assign out_pid   = wo_pid;
    assign out_head  = wo_head;
    assign out_bbox  = wo_bbox;
    assign wo_ready   = out_ready;
    assign pass_done = wo_pass_done;
`endif

    // ── the memory port: a load first ─────────────────────────────────
    // A store the port has shown and not yet sent stays selected until it
    // fires, so a load arriving meanwhile cannot replace it under valid.
    reg st_hold_q;
    wire sel_ld = f_rd_valid && ~st_hold_q;
    always_ff @(posedge clk) begin
        if (reset) begin
            st_hold_q <= 1'b0;
        end else begin
            st_hold_q <= st_valid && ~sel_ld && ~mem_req_ready;
        end
    end
    assign mem_req_valid  = f_rd_valid || st_valid;
    assign mem_req_rw     = ~sel_ld;
    assign mem_req_addr   = sel_ld ? f_rd_addr : st_addr;
    assign mem_req_data   = st_data;
    assign mem_req_byteen = sel_ld ? '1 : st_byteen;
    assign mem_req_wrsp   = ~sel_ld;
    assign mem_req_tag    = sel_ld ? TAG_WIDTH'(0) : {1'b1, st_tag};
    assign f_rd_ready     = mem_req_ready && sel_ld;
    assign st_ready       = mem_req_ready && ~sel_ld;

    wire rsp_st = mem_rsp_tag[TAG_WIDTH-1];
    assign f_rsp_valid   = mem_rsp_valid && ~rsp_st;
    assign ack_valid     = mem_rsp_valid && rsp_st;
    assign mem_rsp_ready = 1'b1;

    assign perf_record = wo_valid && wo_ready;
    assign perf_culled = c_culled;

`ifdef SIMULATION
    // the pass's busy cycles, record and small-cull counts, printed at its end
    logic [31:0] sim_records, sim_culled, sim_busy;
    always_ff @(posedge clk) begin
        if (reset || start) begin
            sim_records <= '0;
            sim_culled  <= '0;
            sim_busy    <= 32'(start);
        end else begin
            sim_records <= sim_records + 32'(perf_record);
            sim_culled  <= sim_culled + 32'(perf_culled);
            sim_busy    <= sim_busy + 32'(active);
            if (active && desc_seen && pass_done) begin
                $display("[VXGEOM] pass done: geom_busy=%0d geom_records=%0d geom_small_culled=%0d", sim_busy, sim_records, sim_culled);
            end
        end
    end
`endif

endmodule
