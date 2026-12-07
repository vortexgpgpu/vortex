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

`include "VX_cache_define.vh"

// VX_cache_init beside VX_cache_init_ref under the same random stimulus:
// requests and flush tokens held at each input until accepted, random
// downstream readies, bank walks, crossbar and memory handshakes. differ is
// set in any cycle in which an output of the two differs.
module VX_cache_init_eq_top import VX_gpu_pkg::*; #(
    parameter NUM_REQS      = 4,
    parameter NUM_BANKS     = 2,
    parameter MEM_PORTS     = 2,
    parameter XBAR_SIZE     = 0,
    parameter SHARED_LLC    = 0,
    parameter WRITEBACK     = 0,
    parameter NEXT_IS_POC   = 1,
    parameter TAG_WIDTH     = UUID_WIDTH + 1,
    parameter REQ_SEL_WIDTH = `UP(`CLOG2(NUM_REQS))
) (
    input wire        clk,
    input wire        reset,
    input wire [1:0]  phase,       // 0: many tokens, 1: few, 2: mostly requests
    output wire       differ,
    output wire       responding,  // the reference answers a token now
    output wire [2:0] state_ref,
    output wire [7:0] npending     // the reference's tokens still to answer
);
    localparam DATA_SIZE = 4;

    // ---- stimulus ----------------------------------------------------------

    reg [NUM_REQS-1:0]                in_valid_r, in_flush_r, in_rw_r;
    reg [NUM_REQS-1:0][3:0]           in_op_r;
    reg [NUM_REQS-1:0][TAG_WIDTH-1:0] in_tag_r;
    reg [NUM_REQS-1:0]                out_ready_r, out_rsp_valid_r, in_rsp_ready_r;
    reg [NUM_REQS-1:0][TAG_WIDTH-1:0] out_rsp_tag_r;
    reg [NUM_BANKS-1:0]               bank_cand_r, bank_held_r, flush_end_r;
    reg [MEM_PORTS-1:0]               mem_flush_ready_r, mem_flush_rsp_valid_r;
    reg                               mem_req_empty_r, nc_req_empty_r, flush_rsp_ready_r;

    wire [NUM_REQS-1:0] ref_in_ready;

    function automatic logic [TAG_WIDTH-1:0] rand_tag();
        logic [TAG_WIDTH-1:0] t;
        for (integer b = 0; b < TAG_WIDTH; ++b) begin
            t[b] = 1'($urandom);
        end
        return t;
    endfunction

    always @(posedge clk) begin
        if (reset) begin
            in_valid_r <= '0;
        end else begin
            for (integer i = 0; i < NUM_REQS; ++i) begin
                // an input holds its request until it is accepted
                if (~in_valid_r[i] || ref_in_ready[i]) begin
                    in_valid_r[i] <= ($urandom % 100) < 60;
                    in_flush_r[i] <= ($urandom % 100) < ((phase == 0) ? 40 : ((phase == 1) ? 4 : 1));
                    in_rw_r[i]    <= 1'($urandom);
                    in_op_r[i]    <= 4'($urandom);
                    in_tag_r[i]   <= rand_tag();
                end
            end
        end
        for (integer i = 0; i < NUM_REQS; ++i) begin
            out_ready_r[i]     <= ($urandom % 100) < 70;
            out_rsp_valid_r[i] <= ($urandom % 100) < 30;
            in_rsp_ready_r[i]  <= ($urandom % 100) < 70;
            out_rsp_tag_r[i]   <= rand_tag();
        end
        for (integer i = 0; i < NUM_BANKS; ++i) begin
            bank_cand_r[i] <= ($urandom % 100) < 40;
            bank_held_r[i] <= ($urandom % 100) < 10;
            flush_end_r[i] <= ($urandom % 100) < 40;
        end
        for (integer i = 0; i < MEM_PORTS; ++i) begin
            mem_flush_ready_r[i]     <= ($urandom % 100) < 60;
            mem_flush_rsp_valid_r[i] <= ($urandom % 100) < 30;
        end
        mem_req_empty_r   <= ($urandom % 4) != 0;
        nc_req_empty_r    <= ($urandom % 4) != 0;
        flush_rsp_ready_r <= ($urandom % 3) != 0;
    end

    // A request enters the crossbar when it leaves its input; the crossbar
    // never holds more than XBAR_SIZE and its banks take only what it holds.
    wire [NUM_REQS-1:0]  xbar_cand;
    wire [NUM_REQS-1:0]  xbar_req_fire;
    wire [NUM_BANKS-1:0] bank_req_fire;
    if (XBAR_SIZE != 0) begin : g_xbar
        localparam CNTW = `CLOG2(XBAR_SIZE+1);
        reg [CNTW-1:0] xbar_cnt_r;
        reg [NUM_REQS-1:0]  xbar_fire_w;
        reg [NUM_BANKS-1:0] bank_fire_w;
        reg [CNTW:0] room, avail;
        always @(*) begin
            avail = (CNTW+1)'(xbar_cnt_r);
            for (integer i = 0; i < NUM_BANKS; ++i) begin
                bank_fire_w[i] = bank_cand_r[i] && (avail != 0);
                avail = avail - (CNTW+1)'(bank_fire_w[i]);
            end
            room = (CNTW+1)'(XBAR_SIZE) - (CNTW+1)'(xbar_cnt_r);
            for (integer i = 0; i < NUM_REQS; ++i) begin
                xbar_fire_w[i] = xbar_cand[i] && (room != 0);
                room = room - (CNTW+1)'(xbar_fire_w[i]);
            end
        end
        always @(posedge clk) begin
            if (reset) begin
                xbar_cnt_r <= '0;
            end else begin
                xbar_cnt_r <= CNTW'((CNTW+1)'(xbar_cnt_r) + (CNTW+1)'($countones(xbar_fire_w)) - (CNTW+1)'($countones(bank_fire_w)));
            end
        end
        assign xbar_req_fire = xbar_fire_w;
        assign bank_req_fire = bank_fire_w;
    end else begin : g_no_xbar
        assign xbar_req_fire = xbar_cand;
        assign bank_req_fire = bank_cand_r;
    end

    wire [NUM_REQS-1:0][MEM_ATTR_WIDTH-1:0] in_attr;
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_in_attr
        mem_bus_attr_t a;
        always @(*) begin
            a = '0;
            a.is_flush   = in_flush_r[i];
            a.amo.amo_op = amo_op_e'(in_flush_r[i] ? in_op_r[i] : 4'd0);
        end
        assign in_attr[i] = a;
    end

    // ---- the two modules ---------------------------------------------------

    VX_mem_bus_if #(
        .DATA_SIZE (DATA_SIZE),
        .TAG_WIDTH (TAG_WIDTH)
    ) in0_if[NUM_REQS]();

    VX_mem_bus_if #(
        .DATA_SIZE (DATA_SIZE),
        .TAG_WIDTH (TAG_WIDTH)
    ) in1_if[NUM_REQS]();

    VX_mem_bus_if #(
        .DATA_SIZE (DATA_SIZE),
        .TAG_WIDTH (TAG_WIDTH)
    ) out0_if[NUM_REQS]();

    VX_mem_bus_if #(
        .DATA_SIZE (DATA_SIZE),
        .TAG_WIDTH (TAG_WIDTH)
    ) out1_if[NUM_REQS]();

    wire [1:0][NUM_BANKS-1:0]       flush_begin;
    wire [1:0]                      flush_skip;
    wire [1:0][`UP(UUID_WIDTH)-1:0] flush_uuid;
    wire [1:0][MEM_PORTS-1:0]       mem_flush_valid;
    fence_op_t [1:0]                mem_flush_op;
    wire [1:0]                      mem_flush_rsp_phase;
    wire [1:0]                      flush_rsp_valid;
    wire [1:0][REQ_SEL_WIDTH-1:0]   flush_rsp_idx;
    wire [1:0][TAG_WIDTH-1:0]       flush_rsp_tag;

    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_bus0
        assign in0_if[i].req_valid       = in_valid_r[i];
        assign in0_if[i].req_data.rw     = in_rw_r[i];
        assign in0_if[i].req_data.addr   = '0;
        assign in0_if[i].req_data.data   = '0;
        assign in0_if[i].req_data.byteen = '1;
        assign in0_if[i].req_data.attr   = in_attr[i];
        assign in0_if[i].req_data.tag    = in_tag_r[i];
        assign in0_if[i].rsp_ready       = in_rsp_ready_r[i];
        assign out0_if[i].req_ready      = out_ready_r[i];
        assign out0_if[i].rsp_valid      = out_rsp_valid_r[i];
        assign out0_if[i].rsp_data.data  = '0;
        assign out0_if[i].rsp_data.tag   = out_rsp_tag_r[i];
    end
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_bus1
        assign in1_if[i].req_valid       = in_valid_r[i];
        assign in1_if[i].req_data.rw     = in_rw_r[i];
        assign in1_if[i].req_data.addr   = '0;
        assign in1_if[i].req_data.data   = '0;
        assign in1_if[i].req_data.byteen = '1;
        assign in1_if[i].req_data.attr   = in_attr[i];
        assign in1_if[i].req_data.tag    = in_tag_r[i];
        assign in1_if[i].rsp_ready       = in_rsp_ready_r[i];
        assign out1_if[i].req_ready      = out_ready_r[i];
        assign out1_if[i].rsp_valid      = out_rsp_valid_r[i];
        assign out1_if[i].rsp_data.data  = '0;
        assign out1_if[i].rsp_data.tag   = out_rsp_tag_r[i];
    end

    // The DUT takes the core requests as flat vectors and gates only their
    // valid and ready; the request data and the responses pass around it, as
    // in VX_cache.
    wire [NUM_REQS-1:0]                          dut_in_valid, dut_in_ready;
    wire [NUM_REQS-1:0][`UP(MEM_ATTR_WIDTH)-1:0] dut_in_attr;
    wire [NUM_REQS-1:0][TAG_WIDTH-1:0]           dut_in_tag;
    wire [NUM_REQS-1:0]                          dut_out_valid, dut_out_ready;
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_dut_bus
        assign dut_in_valid[i]        = in0_if[i].req_valid;
        assign dut_in_attr[i]         = `UP(MEM_ATTR_WIDTH)'(in0_if[i].req_data.attr);
        assign dut_in_tag[i]          = in0_if[i].req_data.tag;
        assign in0_if[i].req_ready    = dut_in_ready[i];
        assign out0_if[i].req_valid   = dut_out_valid[i];
        assign out0_if[i].req_data    = in0_if[i].req_data;
        assign dut_out_ready[i]       = out0_if[i].req_ready;
        assign in0_if[i].rsp_valid    = out0_if[i].rsp_valid;
        assign in0_if[i].rsp_data     = out0_if[i].rsp_data;
        assign out0_if[i].rsp_ready   = in0_if[i].rsp_ready;
    end

    VX_cache_init #(
        .NUM_REQS      (NUM_REQS),
        .NUM_BANKS     (NUM_BANKS),
        .MEM_PORTS     (MEM_PORTS),
        .FLUSH_FORWARD (1),
        .SHARED_LLC    (SHARED_LLC),
        .NEXT_IS_POC   (NEXT_IS_POC),
        .WRITEBACK     (WRITEBACK),
        .TAG_WIDTH     (TAG_WIDTH),
        .XBAR_SIZE     (XBAR_SIZE),
        .REQ_SEL_WIDTH (REQ_SEL_WIDTH)
    ) dut (
        .clk                 (clk),
        .reset               (reset),
        .core_req_in_valid   (dut_in_valid),
        .core_req_in_attr    (dut_in_attr),
        .core_req_in_tag     (dut_in_tag),
        .core_req_in_ready   (dut_in_ready),
        .core_req_out_valid  (dut_out_valid),
        .core_req_out_ready  (dut_out_ready),
        .xbar_req_fire       (xbar_req_fire),
        .bank_req_fire       (bank_req_fire),
        .bank_req_held       (bank_held_r),
        .flush_begin         (flush_begin[0]),
        .flush_skip          (flush_skip[0]),
        .flush_uuid          (flush_uuid[0]),
        .flush_end           (flush_end_r),
        .mem_req_empty       (mem_req_empty_r),
        .nc_req_empty        (nc_req_empty_r),
        .mem_flush_valid     (mem_flush_valid[0]),
        .mem_flush_op        (mem_flush_op[0]),
        .mem_flush_ready     (mem_flush_ready_r),
        .mem_flush_rsp_phase (mem_flush_rsp_phase[0]),
        .mem_flush_rsp_valid (mem_flush_rsp_valid_r),
        .flush_rsp_valid     (flush_rsp_valid[0]),
        .flush_rsp_idx       (flush_rsp_idx[0]),
        .flush_rsp_tag       (flush_rsp_tag[0]),
        .flush_rsp_ready     (flush_rsp_ready_r)
    );

    VX_cache_init_ref #(
        .NUM_REQS      (NUM_REQS),
        .NUM_BANKS     (NUM_BANKS),
        .MEM_PORTS     (MEM_PORTS),
        .FLUSH_FORWARD (1),
        .SHARED_LLC    (SHARED_LLC),
        .NEXT_IS_POC   (NEXT_IS_POC),
        .WRITEBACK     (WRITEBACK),
        .TAG_WIDTH     (TAG_WIDTH),
        .XBAR_SIZE     (XBAR_SIZE),
        .REQ_SEL_WIDTH (REQ_SEL_WIDTH)
    ) ref_i (
        .clk                 (clk),
        .reset               (reset),
        .core_bus_in_if      (in1_if),
        .core_bus_out_if     (out1_if),
        .xbar_req_fire       (xbar_req_fire),
        .bank_req_fire       (bank_req_fire),
        .bank_req_held       (bank_held_r),
        .flush_begin         (flush_begin[1]),
        .flush_skip          (flush_skip[1]),
        .flush_uuid          (flush_uuid[1]),
        .flush_end           (flush_end_r),
        .mem_req_empty       (mem_req_empty_r),
        .nc_req_empty        (nc_req_empty_r),
        .mem_flush_valid     (mem_flush_valid[1]),
        .mem_flush_op        (mem_flush_op[1]),
        .mem_flush_ready     (mem_flush_ready_r),
        .mem_flush_rsp_phase (mem_flush_rsp_phase[1]),
        .mem_flush_rsp_valid (mem_flush_rsp_valid_r),
        .flush_rsp_valid     (flush_rsp_valid[1]),
        .flush_rsp_idx       (flush_rsp_idx[1]),
        .flush_rsp_tag       (flush_rsp_tag[1]),
        .flush_rsp_ready     (flush_rsp_ready_r)
    );

    // ---- comparison --------------------------------------------------------

    wire [NUM_REQS-1:0] req_differ;
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_cmp
        assign ref_in_ready[i] = in1_if[i].req_ready;
        assign xbar_cand[i]    = out1_if[i].req_valid && out1_if[i].req_ready;
        assign req_differ[i] = (in0_if[i].req_ready   != in1_if[i].req_ready)
                            || (out0_if[i].req_valid != out1_if[i].req_valid)
                            || (out0_if[i].req_data  != out1_if[i].req_data)
                            || (in0_if[i].rsp_valid   != in1_if[i].rsp_valid)
                            || (in0_if[i].rsp_data    != in1_if[i].rsp_data)
                            || (out0_if[i].rsp_ready != out1_if[i].rsp_ready);
    end

    assign differ = (| req_differ)
                 || (flush_begin[0]         != flush_begin[1])
                 || (flush_skip[0]          != flush_skip[1])
                 || (flush_uuid[0]          != flush_uuid[1])
                 || (mem_flush_valid[0]     != mem_flush_valid[1])
                 || (mem_flush_op[0]        != mem_flush_op[1])
                 || (mem_flush_rsp_phase[0] != mem_flush_rsp_phase[1])
                 || (flush_rsp_valid[0]     != flush_rsp_valid[1])
                 || (flush_rsp_idx[0]       != flush_rsp_idx[1])
                 || (flush_rsp_tag[0]       != flush_rsp_tag[1]);

    assign responding = flush_rsp_valid[1];
    assign state_ref  = ref_i.state;
    assign npending   = 8'($countones(ref_i.rsp_pending));

endmodule
