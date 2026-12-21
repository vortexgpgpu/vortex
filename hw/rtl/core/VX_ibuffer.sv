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

module VX_ibuffer import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    input wire          clk,
    input wire          reset,

`ifdef PERF_ENABLE
    output wire [PERF_CTR_BITS-1:0] perf_stalls,
`endif

    // inputs
    VX_decode_if.slave  decode_if,

    // outputs
    VX_ibuffer_if.master ibuffer_if [PER_ISSUE_WARPS]
);

    localparam OUT_DATAW = $bits(ibuffer_t);

    wire [ISSUE_WIS_W-1:0] decode_wis = wid_to_wis(decode_if.data.wid);

    wire [PER_ISSUE_WARPS-1:0] ibuf_ready_in;
    assign decode_if.ready = ibuf_ready_in[decode_wis];

    `RUNTIME_ASSERT(~(FETCH_AHEAD && decode_if.valid && ~decode_if.ready),
        ("%t: %s an instruction waits for its warp's buffer, wid=%0d", $time, INSTANCE_ID, decode_if.data.wid))

    for (genvar w = 0; w < PER_ISSUE_WARPS; ++w) begin : g_bufs
        VX_ibuffer_if ibuffer_tmp_if();
        VX_elastic_buffer #(
            .DATAW   (OUT_DATAW),
            .SIZE    (`VX_CFG_IBUF_SIZE),
            .OUT_REG (1)
        ) instr_buf (
            .clk      (clk),
            .reset    (reset),
            .valid_in (decode_if.valid && decode_wis == ISSUE_WIS_W'(w)),
            .data_in  ({
                decode_if.data.uuid,
                decode_if.data.wid,
                decode_if.data.cta_id,
                decode_if.data.tmask,
                decode_if.data.PC,
                decode_if.data.ex_type,
                decode_if.data.op_type,
                decode_if.data.op_args,
                decode_if.data.wb,
                decode_if.data.rd_xregs,
                decode_if.data.wr_xregs,
                decode_if.data.used_rs,
                decode_if.data.rd,
                decode_if.data.bytesel,
                decode_if.data.rs1,
                decode_if.data.rs2,
                decode_if.data.rs3,
                1'b1, // fu_lock
                1'b1  // fu_unlock
            }),
            .ready_in (ibuf_ready_in[w]),
            .valid_out(ibuffer_tmp_if.valid),
            .data_out (ibuffer_tmp_if.data),
            .ready_out(ibuffer_tmp_if.ready)
        );
        assign decode_if.ibuf_pop[w] = ibuffer_tmp_if.valid && ibuffer_tmp_if.ready;
        if (UOP_MAX > 0) begin : g_uop
            VX_uop_sequencer #(
                .INSTANCE_ID (`SFORMATF(("%s-uop", INSTANCE_ID)))
            ) uop_sequencer (
                .clk       (clk),
                .reset     (reset),
                .input_if  (ibuffer_tmp_if),
                .output_if (ibuffer_if[w])
            );
        end else begin : g_passthru
            assign ibuffer_if[w].valid = ibuffer_tmp_if.valid;
            assign ibuffer_if[w].data  = ibuffer_tmp_if.data;
            assign ibuffer_tmp_if.ready = ibuffer_if[w].ready;
        end
    end

`ifdef PERF_ENABLE
    reg [PERF_CTR_BITS-1:0] perf_ibf_stalls;

    wire decode_if_stall = decode_if.valid && ~decode_if.ready;

    always @(posedge clk) begin
        if (reset) begin
            perf_ibf_stalls <= '0;
        end else begin
            perf_ibf_stalls <= perf_ibf_stalls + PERF_CTR_BITS'(decode_if_stall);
        end
    end

    assign perf_stalls = perf_ibf_stalls;
`endif

endmodule
