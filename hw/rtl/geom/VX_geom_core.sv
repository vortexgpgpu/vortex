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

`include "VX_raster_define.vh"

// The cluster's geometry front end (VX_CFG_EXT_GEOM_ENABLE): one unit for all
// the cluster's raster engines. On a frame kick with VX_DCR_GEOM_ARG non-zero it
// runs the pass (VX_geom_pipe: fetch, engine, small cull, writer) and hands each
// released record, in primitive order, to every engine; each engine walks the
// bins it owns. The records' writes go through the cluster's L2 port, where the
// engines' fragment cores miss, so the release window holds for every engine.
//
// With one engine the record goes to it straight from the writer. With more,
// the record leaves the writer once every engine's queue has room, so an engine
// runs at most REC_QUEUE records ahead of the slowest. Two is enough: at four
// engines, four and eight records are no faster than two (rtlsim, 2,048 random
// 6-pixel triangles: +0.01 % and +0.13 % cycles), so the queue is two registers.
module VX_geom_core import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_OUTPUTS = 1,      // raster engines fed
    parameter REC_QUEUE   = 2,      // records queued per engine, with more than one
    parameter LINE_SIZE   = `VX_CFG_L2_WORD_SIZE,
    parameter OUT_FIFO    = `VX_CFG_GEOM_OUT_FIFO,
    parameter STORE_QUEUE = `VX_CFG_GEOM_STORE_QUEUE,
    parameter LINE_BUF    = `VX_CFG_GEOM_LINE_BUF
) (
    input wire clk,
    input wire reset,

    // GEOM_ARG and the draw state the small cull mirrors (RASTER DCRs)
    VX_dcr_bus_if.slave       dcr_bus_if,

    // the frame kick
    VX_raster_launch_if.slave launch_if,

    // line-wide port to the L2: loads, and record writes it acknowledges
    VX_mem_bus_if.master      mem_bus_if,

    // records, one stream per raster engine
    VX_geom_rec_if.master     rec_if [NUM_OUTPUTS],

    // a pass in flight or a record not yet taken
    output wire               busy
);
    `UNUSED_SPARAM (INSTANCE_ID)
    `STATIC_ASSERT (NUM_OUTPUTS == 1 || REC_QUEUE >= 1, ("invalid parameter: REC_QUEUE=%0d", REC_QUEUE))

    // ── DCRs ──────────────────────────────────────────────────────────
    wire dcr_wr = dcr_bus_if.req_valid && dcr_bus_if.req_data.rw;
    wire [VX_DCR_ADDR_WIDTH-1:0] dcr_addr = dcr_bus_if.req_data.addr;
    wire [VX_DCR_DATA_WIDTH-1:0] dcr_data = dcr_bus_if.req_data.data;
    assign dcr_bus_if.rsp_valid = 1'b0;
    assign dcr_bus_if.rsp_data  = '0;

    logic [63:0] geom_arg;
    logic        msaa;
    logic [`VX_RASTER_DIM_BITS-1:0] dst_xmin, dst_xmax, dst_ymin, dst_ymax;
    always_ff @(posedge clk) begin
        if (reset) begin
            geom_arg <= '0;
            msaa     <= 1'b0;
        end else if (dcr_wr) begin
            if (dcr_addr == `VX_DCR_GEOM_ARG_LO) begin
                geom_arg[31:0] <= dcr_data;
            end
            if (dcr_addr == `VX_DCR_GEOM_ARG_HI) begin
                geom_arg[63:32] <= dcr_data;
            end
            if (dcr_addr == `VX_DCR_RASTER_SAMPLES) begin
                msaa <= (dcr_data == VX_DCR_DATA_WIDTH'(VX_raster_pkg::RASTER_SAMPLES));
            end
        end
    end
    always_ff @(posedge clk) begin
        if (dcr_wr && dcr_addr == `VX_DCR_RASTER_SCISSOR_X) begin
            dst_xmin <= dcr_data[0 +: `VX_RASTER_DIM_BITS];
            dst_xmax <= dcr_data[16 +: `VX_RASTER_DIM_BITS];
        end
        if (dcr_wr && dcr_addr == `VX_DCR_RASTER_SCISSOR_Y) begin
            dst_ymin <= dcr_data[0 +: `VX_RASTER_DIM_BITS];
            dst_ymax <= dcr_data[16 +: `VX_RASTER_DIM_BITS];
        end
    end
    `UNUSED_VAR (dcr_data)

    // ── pass control ──────────────────────────────────────────────────
    // The kick is taken while no pass is in flight; the pass starts the cycle
    // after it, as the raster engines start their own walk.
    wire pipe_busy, pipe_out_valid, pipe_out_ready;
    wire [NUM_OUTPUTS-1:0] q_pending;
    reg  start_r;
    wire unit_busy = start_r || pipe_busy || (| q_pending);

    assign launch_if.ready = ~unit_busy;
    wire kick = launch_if.valid && launch_if.ready;
    `UNUSED_VAR (launch_if.ctx_id)

    always_ff @(posedge clk) begin
        if (reset) begin
            start_r <= 1'b0;
        end else begin
            start_r <= kick && (geom_arg != '0);
        end
    end
    assign busy = unit_busy;

    // ── the pipeline ──────────────────────────────────────────────────
    localparam TAG_WIDTH = 8;
    wire         req_rw, req_wrsp;
    wire [`VX_CFG_MEM_ADDR_WIDTH-`CLOG2(LINE_SIZE)-1:0] req_addr;
    wire [LINE_SIZE*8-1:0] req_data;
    wire [LINE_SIZE-1:0]   req_byteen;
    wire [TAG_WIDTH-1:0]   req_tag;
    wire [`VX_RASTER_PID_BITS-1:0] out_pid;
    wire [13:0][31:0] out_head;
    wire [3:0][15:0]  out_bbox;
    wire [15:0]       bin_cols;
    wire perf_record, perf_culled;

    VX_geom_pipe #(
        .LINE_SIZE   (LINE_SIZE),
        .ADDR_WIDTH  (`VX_CFG_MEM_ADDR_WIDTH),
        .TAG_WIDTH   (TAG_WIDTH),
        .OUT_FIFO    (OUT_FIFO),
        .STORE_QUEUE (STORE_QUEUE),
        .LINE_BUF    (LINE_BUF)
    ) pipe (
        .clk   (clk),
        .reset (reset),
        .start    (start_r),
        .arg_addr (`VX_CFG_MEM_ADDR_WIDTH'(geom_arg)),
        .msaa        (msaa),
        .small_cull  (`VX_CFG_GEOM_SMALL_CULL != 0),
        .sc_left   (16'(dst_xmin)),
        .sc_right  (16'(dst_xmax)),
        .sc_top    (16'(dst_ymin)),
        .sc_bottom (16'(dst_ymax)),
        .busy     (pipe_busy),
        .bin_cols (bin_cols),
        .mem_req_valid  (mem_bus_if.req_valid),
        .mem_req_rw     (req_rw),
        .mem_req_addr   (req_addr),
        .mem_req_data   (req_data),
        .mem_req_byteen (req_byteen),
        .mem_req_wrsp   (req_wrsp),
        .mem_req_tag    (req_tag),
        .mem_req_ready  (mem_bus_if.req_ready),
        .mem_rsp_valid  (mem_bus_if.rsp_valid),
        .mem_rsp_data   (mem_bus_if.rsp_data.data),
        .mem_rsp_tag    (mem_bus_if.rsp_data.tag.value),
        .mem_rsp_ready  (mem_bus_if.rsp_ready),
        .out_valid (pipe_out_valid),
        .out_pid   (out_pid),
        .out_head  (out_head),
        .out_bbox  (out_bbox),
        .out_ready (pipe_out_ready),
        .perf_record (perf_record),
        .perf_culled (perf_culled)
    );
    // a write asks the L2 for its acknowledgement (mem_bus_attr_t::is_wrsp);
    // one process writes the whole request: CIRCT keeps a struct driven field by
    // field from several as an LLHD signal
    always_comb begin
        mem_bus_if.req_data = '0;
        mem_bus_if.req_data.rw        = req_rw;
        mem_bus_if.req_data.addr      = req_addr;
        mem_bus_if.req_data.data      = req_data;
        mem_bus_if.req_data.byteen    = req_byteen;
        mem_bus_if.req_data.attr[MEM_ATTR_WRSP_OFFS] = req_wrsp;
        mem_bus_if.req_data.tag.value = req_tag;
    end
    `UNUSED_VAR ({mem_bus_if.rsp_data.tag.uuid, perf_record, perf_culled})

    // ── records to the engines ────────────────────────────────────────
    // VX_geom_rec_if's data_t, packed in its field order
    localparam REC_W = `VX_RASTER_PID_BITS + 14 * 32 + 4 * 16;
    wire [REC_W-1:0] pipe_rec = {out_pid, out_head, out_bbox};

    if (NUM_OUTPUTS == 1) begin : g_direct
        // the writer's out FIFO is the engine's queue
        assign rec_if[0].valid = pipe_out_valid;
        assign rec_if[0].data  = pipe_rec;
        assign pipe_out_ready  = rec_if[0].ready;
        assign q_pending       = 1'b0;
    end else begin : g_fork
        // lockstep: the record enters every engine's queue in the same cycle
        wire [NUM_OUTPUTS-1:0] q_ready_in;
        wire all_ready = (& q_ready_in);
        assign pipe_out_ready = all_ready;
        localparam CNT_W = `CLOG2(REC_QUEUE + 2);
        for (genvar i = 0; i < NUM_OUTPUTS; ++i) begin : g_out
            VX_elastic_buffer #(
                .DATAW   (REC_W),
                .SIZE    (REC_QUEUE),
                .OUT_REG (1),
                .LUTRAM  (REC_QUEUE > 2)
            ) queue (
                .clk       (clk),
                .reset     (reset),
                .valid_in  (pipe_out_valid && all_ready),
                .data_in   (pipe_rec),
                .ready_in  (q_ready_in[i]),
                .valid_out (rec_if[i].valid),
                .data_out  (rec_if[i].data),
                .ready_out (rec_if[i].ready)
            );
            // records pushed and not yet taken, so busy covers one in the queue's
            // output register before its valid rises
            reg [CNT_W-1:0] q_cnt;
            wire q_push = pipe_out_valid && all_ready;
            wire q_pop  = rec_if[i].valid && rec_if[i].ready;
            always_ff @(posedge clk) begin
                if (reset) begin
                    q_cnt <= '0;
                end else begin
                    q_cnt <= q_cnt + CNT_W'(q_push) - CNT_W'(q_pop);
                end
            end
            assign q_pending[i] = (q_cnt != '0);
        end
    end

    for (genvar i = 0; i < NUM_OUTPUTS; ++i) begin : g_levels
        assign rec_if[i].bin_cols = bin_cols;
        assign rec_if[i].busy     = start_r || pipe_busy || q_pending[i];
    end

endmodule
