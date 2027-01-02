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

// The DXA row arbiter and its behavioural reference (dxa_lmem_arb_ref), fed
// the same random inputs every cycle: which inputs are valid or hold a beat,
// the parts each beat covers, its tag value and completion, and the output's
// ready. Every cycle each input's ready, the output valid and, when valid, the
// write must agree. Each input offers a new random beat every cycle, so the
// round-robins and the output buffer see every pattern, held and not.
// The stimulus alternates every 4096 cycles between a sparse mix and a dense
// one (one tag value, single parts, rare completions), which pairs most beats.
module VX_dxa_lmem_arb_eq_top import VX_gpu_pkg::*; #(
    parameter NUM_INPUTS  = 16,
    parameter PARTS       = 2,
    parameter DATA_SIZE   = 8,
    parameter ADDR_WIDTH  = 8,
    parameter VALUE_W     = 2,
    parameter DONE_WIDTH  = 2
) (
    input  wire        clk,
    input  wire        reset,
    output reg  [63:0] mismatches,
    output reg  [63:0] first_bad,
    output reg  [63:0] writes,
    output reg  [63:0] pairs
);
    localparam TAG_WIDTH  = UUID_WIDTH + VALUE_W;
    localparam ATTR_WIDTH = DONE_WIDTH + (PARTS - 1) * ADDR_WIDTH;
    localparam SEL_W      = arb_sel_bits(NUM_INPUTS, 1);
    localparam PART_SIZE  = DATA_SIZE / PARTS;
    localparam OUT_TAG_W  = TAG_WIDTH + SEL_W;

    VX_mem_bus_if #(
        .DATA_SIZE  (DATA_SIZE),
        .TAG_WIDTH  (TAG_WIDTH),
        .ATTR_WIDTH (ATTR_WIDTH),
        .ADDR_WIDTH (ADDR_WIDTH)
    ) in_if[NUM_INPUTS]();

    VX_mem_bus_if #(
        .DATA_SIZE  (DATA_SIZE),
        .TAG_WIDTH  (OUT_TAG_W),
        .ATTR_WIDTH (ATTR_WIDTH),
        .ADDR_WIDTH (ADDR_WIDTH)
    ) out_if[1]();

    reg  [63:0]                           cycles;
    reg  [NUM_INPUTS-1:0]                 r_valid, r_hold;
    reg  [NUM_INPUTS-1:0][ADDR_WIDTH-1:0] r_addr;
    reg  [NUM_INPUTS-1:0][DATA_SIZE*8-1:0] r_data;
    reg  [NUM_INPUTS-1:0][DATA_SIZE-1:0]  r_byteen;
    reg  [NUM_INPUTS-1:0][ATTR_WIDTH-1:0] r_attr;
    reg  [NUM_INPUTS-1:0][TAG_WIDTH-1:0]  r_tag;
    reg                                   r_out_ready;

    // a held beat shows a head but no valid; a valid beat is a head too
    wire [NUM_INPUTS-1:0] head = r_valid | r_hold;

    wire [NUM_INPUTS-1:0] dut_ready;
    for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_in
        assign in_if[i].req_valid       = r_valid[i];
        assign in_if[i].req_data.rw     = 1'b1;
        assign in_if[i].req_data.addr   = r_addr[i];
        assign in_if[i].req_data.data   = r_data[i];
        assign in_if[i].req_data.byteen = r_byteen[i];
        assign in_if[i].req_data.attr   = r_attr[i];
        assign in_if[i].req_data.tag    = r_tag[i];
        assign in_if[i].rsp_ready       = 1'b0;
        assign dut_ready[i]             = in_if[i].req_ready;
        `UNUSED_VAR (in_if[i].rsp_valid)
        `UNUSED_VAR (in_if[i].rsp_data)
    end
    assign out_if[0].req_ready = r_out_ready;
    assign out_if[0].rsp_valid = 1'b0;
    assign out_if[0].rsp_data  = '0;
    `UNUSED_VAR (out_if[0].rsp_ready)
    `UNUSED_VAR (out_if[0].req_data.rw)

    VX_dxa_lmem_arb #(
        .NUM_INPUTS  (NUM_INPUTS),
        .PARTS       (PARTS),
        .DATA_SIZE   (DATA_SIZE),
        .ADDR_WIDTH  (ADDR_WIDTH),
        .TAG_WIDTH   (TAG_WIDTH),
        .TAG_SEL_IDX (VALUE_W),
        .DONE_WIDTH  (DONE_WIDTH),
        .ATTR_WIDTH  (ATTR_WIDTH),
        .REQ_OUT_BUF (3)
    ) dut (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (in_if),
        .head_in    (head),
        .bus_out_if (out_if)
    );

    wire [NUM_INPUTS-1:0]  ref_ready;
    wire                   ref_valid;
    wire [ADDR_WIDTH-1:0]  ref_addr;
    wire [DATA_SIZE*8-1:0] ref_data;
    wire [DATA_SIZE-1:0]   ref_byteen;
    wire [ATTR_WIDTH-1:0]  ref_attr;
    wire [OUT_TAG_W-1:0]   ref_tag;

    dxa_lmem_arb_ref #(
        .NUM_INPUTS  (NUM_INPUTS),
        .PARTS       (PARTS),
        .DATA_SIZE   (DATA_SIZE),
        .ADDR_WIDTH  (ADDR_WIDTH),
        .TAG_WIDTH   (TAG_WIDTH),
        .TAG_SEL_IDX (VALUE_W),
        .DONE_WIDTH  (DONE_WIDTH)
    ) ref_arb (
        .clk        (clk),
        .reset      (reset),
        .valid_in   (r_valid),
        .head_in    (head),
        .addr_in    (r_addr),
        .data_in    (r_data),
        .byteen_in  (r_byteen),
        .attr_in    (r_attr),
        .tag_in     (r_tag),
        .ready_in   (ref_ready),
        .valid_out  (ref_valid),
        .addr_out   (ref_addr),
        .data_out   (ref_data),
        .byteen_out (ref_byteen),
        .attr_out   (ref_attr),
        .tag_out    (ref_tag),
        .ready_out  (r_out_ready)
    );

    wire write_eq = (out_if[0].req_data.addr == ref_addr)
                 && (out_if[0].req_data.data == ref_data)
                 && (out_if[0].req_data.byteen == ref_byteen)
                 && (out_if[0].req_data.attr == ref_attr)
                 && (out_if[0].req_data.tag == ref_tag);
    wire bad = (dut_ready != ref_ready) || (out_if[0].req_valid != ref_valid)
            || (ref_valid && ~write_eq);

    function automatic logic chance(input integer percent);
        return ($urandom % 100) < percent;
    endfunction

    wire dense = cycles[12];

    always @(posedge clk) begin
        if (reset) begin
            cycles      <= '0;
            mismatches  <= '0;
            first_bad   <= '0;
            writes      <= '0;
            pairs       <= '0;
            r_valid     <= '0;
            r_hold      <= '0;
            r_out_ready <= 1'b0;
        end else begin
            cycles <= cycles + 64'd1;
            if (bad) begin
                if (mismatches == 0) begin
                    first_bad <= cycles;
                end
                mismatches <= mismatches + 64'd1;
            end
            if (| ref_ready) begin
                writes <= writes + 64'd1;
            end
            if ($countones(ref_ready) == 2) begin
                pairs <= pairs + 64'd1;
            end
            for (integer i = 0; i < NUM_INPUTS; ++i) begin
                automatic integer one_part = $urandom % PARTS;
                r_valid[i] <= chance(dense ? 80 : 60);
                r_hold[i]  <= chance(50);
                r_addr[i]  <= ADDR_WIDTH'($urandom);
                for (integer w = 0; w < DATA_SIZE * 8; w += 32) begin
                    r_data[i][w +: 32] <= $urandom;
                end
                for (integer p = 0; p < PARTS; ++p) begin
                    if (dense ? (p == one_part) : chance(50)) begin
                        r_byteen[i][p * PART_SIZE +: PART_SIZE] <= PART_SIZE'($urandom | 1);
                    end else begin
                        r_byteen[i][p * PART_SIZE +: PART_SIZE] <= '0;
                    end
                end
                r_attr[i] <= ATTR_WIDTH'({$urandom, $urandom});
                r_attr[i][DONE_WIDTH-1] <= chance(dense ? 3 : 15);
                r_tag[i]  <= dense ? TAG_WIDTH'('0) : TAG_WIDTH'($urandom);
            end
            r_out_ready <= chance(dense ? 50 : 70);
        end
    end

endmodule
