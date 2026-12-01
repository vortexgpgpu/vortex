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

`include "VX_cache_define.vh"

// VX_cache_init beside its previous implementation (VX_cache_init_ref: the
// answers' end as (rsp_pending & ~rsp_take) == 0 after the priority encoder):
// the same inputs to both, every output compared by main.cpp in every cycle.
module VX_cache_init_eq_top import VX_gpu_pkg::*; #(
    parameter NUM_REQS  = 4,
    parameter NUM_BANKS = 2,
    parameter MEM_PORTS = 2,
    parameter TAG_WIDTH = UUID_WIDTH + 1,
    parameter NEXT_IS_POC = 1,
    parameter REQ_STAGE = 0,
    parameter XBAR_SIZE = 0,
    parameter REQ_SEL_WIDTH = `UP(`CLOG2(NUM_REQS)),
    parameter OUTW = 1 + 3 * NUM_REQS + NUM_BANKS + 1 + `UP(UUID_WIDTH) + 3 * MEM_PORTS + 3 + `VX_FENCE_OP_BITS + REQ_SEL_WIDTH + TAG_WIDTH
) (
    input wire                        clk,
    input wire                        reset,
    input wire [NUM_REQS-1:0]         flush_req_mask,
    input wire [NUM_REQS-1:0]         flush_walk_mask,
    input wire [NUM_REQS-1:0]         flush_work_mask,
    input wire [NUM_REQS-1:0][`VX_FENCE_OP_BITS-1:0] flush_req_op,
    input wire [NUM_REQS-1:0][TAG_WIDTH-1:0] req_tag,
    input wire [NUM_REQS-1:0]         tokens,          // the inputs' pending bits when the module loads them
    input wire                        req_stage_empty,
    input wire [NUM_REQS-1:0]         xbar_req_fire,
    input wire [NUM_BANKS-1:0]        bank_req_fire,
    input wire [NUM_BANKS-1:0]        bank_req_held,
    input wire [NUM_BANKS-1:0]        flush_end,
    input wire                        mem_req_empty,
    input wire                        nc_req_empty,
    input wire [MEM_PORTS-1:0]        mem_flush_ready,
    input wire [MEM_PORTS-1:0]        mem_flush_rsp_valid,
    input wire                        flush_rsp_ready,
    output wire [OUTW-1:0]            out,
    output wire [OUTW-1:0]            out_ref,
    output wire                       responding,   // coverage: the reference answers now
    output wire [2:0]                 state_ref,
    output wire [`CLOG2(NUM_REQS+1)-1:0] npending   // coverage: its pending inputs
);
    // The inputs' pending bits as VX_cache_req_port keeps them: loaded when
    // the reference asks, its answered one cleared.
    reg [NUM_REQS-1:0] rsp_pending;
    wire ref_load = g_dut[1].pending_load;
    wire [NUM_REQS-1:0] ref_take = g_dut[1].rsp_take;
    assign responding = g_dut[1].flush_rsp_valid;
    wire [2:0] dbg_state = g_dut[1].g_ref.dut.state;
    assign state_ref = dbg_state;
    assign npending = $countones(rsp_pending);
    always @(posedge clk) begin
        if (reset) begin
            rsp_pending <= '0;
        end else begin
            rsp_pending <= ref_load ? tokens : (rsp_pending & ~ref_take);
        end
    end
    for (genvar m = 0; m < 2; ++m) begin : g_dut
        wire flush_hold, pending_load, pending_owed, flush_skip, mem_flush_rsp_phase, flush_rsp_valid;
        fence_op_t mem_flush_op;
        wire [NUM_REQS-1:0] dbg_stall, rsp_take, flush_rsp_onehot;
        wire [NUM_BANKS-1:0] flush_begin;
        wire [`UP(UUID_WIDTH)-1:0] flush_uuid;
        wire [MEM_PORTS-1:0] mem_flush_valid;
        wire [REQ_SEL_WIDTH-1:0] flush_rsp_idx;
        wire [TAG_WIDTH-1:0] flush_rsp_tag;
        if (m == 0) begin : g_new
            VX_cache_init #(
                .NUM_REQS (NUM_REQS), .NUM_BANKS (NUM_BANKS), .MEM_PORTS (MEM_PORTS), .FLUSH_FORWARD (1),
                .NEXT_IS_POC (NEXT_IS_POC), .TAG_WIDTH (TAG_WIDTH), .REQ_STAGE (REQ_STAGE),
                .XBAR_SIZE (XBAR_SIZE)
            ) dut (.*);
        end else begin : g_ref
            VX_cache_init_ref #(
                .NUM_REQS (NUM_REQS), .NUM_BANKS (NUM_BANKS), .MEM_PORTS (MEM_PORTS), .FLUSH_FORWARD (1),
                .NEXT_IS_POC (NEXT_IS_POC), .TAG_WIDTH (TAG_WIDTH), .REQ_STAGE (REQ_STAGE),
                .XBAR_SIZE (XBAR_SIZE)
            ) dut (.*);
        end
        wire [OUTW-1:0] o /*verilator split_var*/;
        assign o = {flush_hold, dbg_stall, rsp_take, flush_rsp_onehot, flush_begin, flush_skip, flush_uuid,
                             mem_flush_valid, {MEM_PORTS{1'b0}}, {MEM_PORTS{1'b0}}, pending_load, pending_owed,
                             mem_flush_op, mem_flush_rsp_phase, flush_rsp_valid ? flush_rsp_idx : REQ_SEL_WIDTH'(0),
                             flush_rsp_tag};
        if (m == 0) begin : g_o0
            assign out = o;
        end else begin : g_o1
            assign out_ref = o;
        end
    end
endmodule
