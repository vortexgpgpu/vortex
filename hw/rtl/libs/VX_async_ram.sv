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

`include "VX_platform.vh"

// Simple dual-port RAM with independent write and read clocks: one write port
// on wclk, one registered read port on rclk. rdata holds ram[raddr] as of the
// last rclk edge with read high. Block RAM when the size calls for it, or
// distributed RAM with LUTRAM.
`TRACING_OFF
module VX_async_ram #(
    parameter DATAW  = 1,
    parameter SIZE   = 1,
    parameter LUTRAM = 0,
    parameter ADDRW  = `LOG2UP(SIZE)
) (
    input  wire             wclk,
    input  wire             write,
    input  wire [ADDRW-1:0] waddr,
    input  wire [DATAW-1:0] wdata,

    input  wire             rclk,
    input  wire             read,
    input  wire [ADDRW-1:0] raddr,
    output wire [DATAW-1:0] rdata
);
    reg [DATAW-1:0] rdata_r;

    if (!LUTRAM && `FORCE_BRAM(SIZE, DATAW)) begin : g_bram
        `USE_BLOCK_BRAM reg [DATAW-1:0] ram [0:SIZE-1];
        always @(posedge wclk) begin
            if (write) begin
                ram[waddr] <= wdata;
            end
        end
        always @(posedge rclk) begin
            if (read) begin
                rdata_r <= ram[raddr];
            end
        end
    end else begin : g_lutram
        `USE_FAST_BRAM reg [DATAW-1:0] ram [0:SIZE-1];
        always @(posedge wclk) begin
            if (write) begin
                ram[waddr] <= wdata;
            end
        end
        always @(posedge rclk) begin
            if (read) begin
                rdata_r <= ram[raddr];
            end
        end
    end

    assign rdata = rdata_r;

endmodule
`TRACING_ON
