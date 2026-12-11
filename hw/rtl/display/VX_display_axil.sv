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

// AXI4-Lite window onto the display engine's registers: the 32-bit word at
// byte offset 4*i is DCR VX_DCR_DISP_STATE_BEGIN + i. One transaction at a
// time; a write completes once the register has taken it. Byte strobes are
// ignored, as on the CP's window.
module VX_display_axil import VX_gpu_pkg::*; #(
    parameter ADDR_WIDTH = 16,
    parameter DATA_WIDTH = 32
) (
    input  wire                         clk,
    input  wire                         reset,

    input  wire                         s_awvalid,
    output wire                         s_awready,
    input  wire [ADDR_WIDTH-1:0]        s_awaddr,
    input  wire                         s_wvalid,
    output wire                         s_wready,
    input  wire [DATA_WIDTH-1:0]        s_wdata,
    input  wire [DATA_WIDTH/8-1:0]      s_wstrb,
    output wire                         s_bvalid,
    input  wire                         s_bready,
    output wire [1:0]                   s_bresp,
    input  wire                         s_arvalid,
    output wire                         s_arready,
    input  wire [ADDR_WIDTH-1:0]        s_araddr,
    output wire                         s_rvalid,
    input  wire                         s_rready,
    output wire [DATA_WIDTH-1:0]        s_rdata,
    output wire [1:0]                   s_rresp,

    output wire                         req_valid,
    input  wire                         req_ready,
    output wire                         req_rw,
    output wire [VX_DCR_ADDR_WIDTH-1:0] req_addr,
    output wire [VX_DCR_DATA_WIDTH-1:0] req_data,
    input  wire                         rsp_valid,
    input  wire [VX_DCR_DATA_WIDTH-1:0] rsp_data
);
    localparam INDEX_BITS = 6;

    `STATIC_ASSERT(DATA_WIDTH == VX_DCR_DATA_WIDTH, ("invalid parameter: DATA_WIDTH=%0d", DATA_WIDTH))

    localparam STATE_IDLE  = 3'd0;
    localparam STATE_REQ   = 3'd1;
    localparam STATE_WAIT  = 3'd2;
    localparam STATE_BRESP = 3'd3;
    localparam STATE_RRESP = 3'd4;

    reg [2:0]                   state_r;
    reg                         aw_r;
    reg                         w_r;
    reg                         rw_r;
    reg [INDEX_BITS-1:0]        index_r;
    reg [DATA_WIDTH-1:0]        data_r;

    wire idle    = (state_r == STATE_IDLE);
    wire aw_fire = s_awvalid && s_awready;
    wire w_fire  = s_wvalid && s_wready;
    wire ar_fire = s_arvalid && s_arready;

    // A write's address and data may arrive in either order; a read starts
    // only when no write is under way.
    assign s_awready = idle && !aw_r;
    assign s_wready  = idle && !w_r;
    assign s_arready = idle && !aw_r && !w_r && !s_awvalid && !s_wvalid;

    always @(posedge clk) begin
        if (reset) begin
            state_r <= STATE_IDLE;
            aw_r    <= 1'b0;
            w_r     <= 1'b0;
            rw_r    <= 1'b0;
            index_r <= '0;
            data_r  <= '0;
        end else begin
            case (state_r)
            STATE_IDLE: begin
                if (aw_fire) begin
                    aw_r    <= 1'b1;
                    index_r <= s_awaddr[2 +: INDEX_BITS];
                end
                if (w_fire) begin
                    w_r    <= 1'b1;
                    data_r <= s_wdata;
                end
                if ((aw_r || aw_fire) && (w_r || w_fire)) begin
                    rw_r    <= 1'b1;
                    state_r <= STATE_REQ;
                end else if (ar_fire) begin
                    rw_r    <= 1'b0;
                    index_r <= s_araddr[2 +: INDEX_BITS];
                    state_r <= STATE_REQ;
                end
            end
            STATE_REQ: begin
                if (req_ready) begin
                    state_r <= STATE_WAIT;
                end
            end
            STATE_WAIT: begin
                if (rsp_valid) begin
                    aw_r    <= 1'b0;
                    w_r     <= 1'b0;
                    data_r  <= rsp_data;
                    state_r <= rw_r ? STATE_BRESP : STATE_RRESP;
                end
            end
            STATE_BRESP: begin
                if (s_bready) begin
                    state_r <= STATE_IDLE;
                end
            end
            STATE_RRESP: begin
                if (s_rready) begin
                    state_r <= STATE_IDLE;
                end
            end
            default: begin
                state_r <= STATE_IDLE;
            end
            endcase
        end
    end

    assign req_valid = (state_r == STATE_REQ);
    assign req_rw    = rw_r;
    assign req_addr  = VX_DCR_ADDR_WIDTH'(`VX_DCR_DISP_STATE_BEGIN) + VX_DCR_ADDR_WIDTH'(index_r);
    assign req_data  = data_r;

    assign s_bvalid  = (state_r == STATE_BRESP);
    assign s_bresp   = 2'b00;
    assign s_rvalid  = (state_r == STATE_RRESP);
    assign s_rdata   = data_r;
    assign s_rresp   = 2'b00;

    `UNUSED_VAR (s_wstrb)
    `UNUSED_VAR (s_awaddr[ADDR_WIDTH-1:2+INDEX_BITS])
    `UNUSED_VAR (s_awaddr[1:0])
    `UNUSED_VAR (s_araddr[ADDR_WIDTH-1:2+INDEX_BITS])
    `UNUSED_VAR (s_araddr[1:0])

endmodule
