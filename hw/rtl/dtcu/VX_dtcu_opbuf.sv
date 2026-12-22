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

// DTCU streaming-operand buffer.
//
// Two buffers (ping-pong), each made of two single-port banks. The array reads
// one buffer while the fill path writes the other, so a bank never sees a read
// and a write in the same cycle. A bank serves one word per cycle: this is the
// "two words per cycle" operand port of the SimX model (DTCU_SMEM_BANKS = 2).
// Which word goes to which bank is decided by the callers through
// VX_dtcu_pkg::dtcu_strm_bank / dtcu_strm_addr (the swizzle).

module VX_dtcu_opbuf #(
    parameter DEPTH = 128, // words per bank
    parameter ADDRW = `CLOG2(DEPTH)
) (
    input wire clk,
    input wire reset,

    // fill port: one word per bank per cycle
    input wire [1:0]            wr_en,
    input wire                  wr_buf,
    input wire [1:0][ADDRW-1:0] wr_addr,
    input wire [1:0][31:0]      wr_data,

    // array port: one word per bank per cycle, data valid one cycle later
    input wire [1:0]            rd_en,
    input wire                  rd_buf,
    input wire [1:0][ADDRW-1:0] rd_addr,
    output wire [1:0][31:0]     rd_data
);
    wire [1:0][1:0][31:0] ram_rdata; // [buffer][bank]

    for (genvar i = 0; i < 2; ++i) begin : g_buf
        for (genvar b = 0; b < 2; ++b) begin : g_bank
            wire ram_write = wr_en[b] && (wr_buf == 1'(i));
            wire ram_read  = rd_en[b] && (rd_buf == 1'(i));

            `RUNTIME_ASSERT (~(ram_write && ram_read), ("%t: operand buffer %0d bank %0d: fill and array on the same buffer", $time, i, b))

            VX_sp_ram #(
                .DATAW    (32),
                .SIZE     (DEPTH),
                .OUT_REG  (1),
                .RDW_MODE ("R")
            ) bank_ram (
                .clk   (clk),
                .reset (reset),
                .read  (ram_read),
                .write (ram_write),
                .wren  (1'b1),
                .addr  (ram_write ? wr_addr[b] : rd_addr[b]),
                .wdata (wr_data[b]),
                .rdata (ram_rdata[i][b])
            );
        end
    end

    // the read data belongs to the buffer selected one cycle earlier
    reg rd_buf_r;
    always @(posedge clk) begin
        rd_buf_r <= rd_buf;
    end

    assign rd_data = ram_rdata[rd_buf_r];

endmodule
