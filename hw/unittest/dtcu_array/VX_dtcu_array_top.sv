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

// Unit-test top for the DTCU compute core: array + streaming-operand buffer +
// accumulator, with word-serial test ports, and one stand-alone FEDP the
// testbench drives to compute the expected values with the same arithmetic.

module VX_dtcu_array_top import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; #(
    parameter ENGINE = DTCU_ENGINE_SOCKET
) (
    input wire clk,
    input wire reset,

    // K-tile kick
    input  wire        start_valid,
    output wire        start_ready,
    input  wire        start_buf,
    input  wire        start_half,
    input  wire        start_first_k,
    input  wire        start_zero_acc,
    input  wire [4:0]  start_fmt_s,
    input  wire [7:0]  start_tile_n,
    input  wire [6:0]  start_m_valid,
    input  wire [7:0]  start_n_valid,
    input  wire [3:0]  start_k_valid,

    // streaming operand buffer, one word per cycle
    input wire         opb_wr_en,
    input wire         opb_wr_buf,
    input wire [7:0]   opb_wr_x,
    input wire [2:0]   opb_wr_kw,
    input wire [31:0]  opb_wr_data,

    // stationary operand registers, one word per cycle
    input wire         st_wr_en,
    input wire         st_wr_set,
    input wire [7:0]   st_wr_vec,
    input wire [2:0]   st_wr_kw,
    input wire [31:0]  st_wr_data,

    // accumulator, one element per cycle (read data one cycle later)
    input wire         acc_en,
    input wire         acc_wr,
    input wire         acc_half,
    input wire [6:0]   acc_m,
    input wire [7:0]   acc_n,
    input wire [31:0]  acc_wdata,
    output wire [31:0] acc_rdata,

    // status
    output wire        ktile_done,
    output wire        busy,
    output wire        fedp_fire,
    output wire [1:0]  acc_wr_pending,

    // reference FEDP
    input wire [4:0]                    ref_fmt_s,
    input wire [DTCU_FEDP_K-1:0][31:0]  ref_a,
    input wire [DTCU_FEDP_K-1:0][31:0]  ref_b,
    input wire [31:0]                   ref_c,
    output wire [31:0]                  ref_d
);
    localparam STATIONARY_A = (ENGINE == DTCU_ENGINE_CLUSTER) ? 1 : 0;
    localparam NUM_PE     = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_NUM_PE     : DTCU_SOCKET_NUM_PE;
    localparam ACC_BANKS  = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_ACC_BANKS  : DTCU_SOCKET_ACC_BANKS;
    localparam TILE_M     = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_TILE_M     : DTCU_SOCKET_TILE_M;
    localparam TILE_N_MAX = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_TILE_N_MAX : DTCU_SOCKET_TILE_N_MAX;

    // streaming operand: A (TILE_M rows) on the socket, B (TILE_N_MAX columns) on the cluster
    localparam STRM_WORDS = ((STATIONARY_A != 0) ? TILE_N_MAX : TILE_M) * DTCU_TILE_K_WORDS;
    localparam OPB_DEPTH  = STRM_WORDS / DTCU_SMEM_BANKS;
    localparam OPB_ADDRW  = `CLOG2(OPB_DEPTH);
    localparam ACC_DEPTH  = TILE_M * TILE_N_MAX / ACC_BANKS;
    localparam ACC_ADDRW  = `CLOG2(ACC_DEPTH);
    localparam N_MAX_LOG2 = `CLOG2(TILE_N_MAX);
    localparam BANK_BITS  = `CLOG2(ACC_BANKS);

    // operand buffer
    wire [1:0]                opb_rd_en;
    wire                      opb_rd_buf;
    wire [1:0][OPB_ADDRW-1:0] opb_rd_addr;
    wire [1:0][31:0]          opb_rd_data;

    wire tb_opb_bank = dtcu_strm_bank(STATIONARY_A, opb_wr_x, opb_wr_kw);
    wire [OPB_ADDRW-1:0] tb_opb_addr = OPB_ADDRW'(dtcu_strm_addr(STATIONARY_A, N_MAX_LOG2, opb_wr_x, opb_wr_kw));

    VX_dtcu_opbuf #(
        .DEPTH (OPB_DEPTH)
    ) opbuf (
        .clk     (clk),
        .reset   (reset),
        .wr_en   ({opb_wr_en && tb_opb_bank, opb_wr_en && ~tb_opb_bank}),
        .wr_buf  (opb_wr_buf),
        .wr_addr ({2{tb_opb_addr}}),
        .wr_data ({2{opb_wr_data}}),
        .rd_en   (opb_rd_en),
        .rd_buf  (opb_rd_buf),
        .rd_addr (opb_rd_addr),
        .rd_data (opb_rd_data)
    );

    // accumulator
    wire [ACC_BANKS-1:0]                acc_rd_en, acc_wr_en;
    wire                                acc_rd_half, acc_wr_half;
    wire [ACC_BANKS-1:0][ACC_ADDRW-1:0] acc_rd_addr, acc_wr_addr;
    wire [ACC_BANKS-1:0][31:0]          acc_rd_data, acc_wr_data;

    wire [BANK_BITS-1:0] tb_acc_bank = BANK_BITS'(dtcu_acc_bank(STATIONARY_A, acc_m, acc_n));
    wire [ACC_ADDRW-1:0] tb_acc_addr = ACC_ADDRW'(dtcu_acc_addr(STATIONARY_A, acc_m, acc_n));

    wire [ACC_BANKS-1:0]       line_en = ACC_BANKS'(acc_en) << tb_acc_bank;
    wire [ACC_BANKS-1:0][31:0] line_rdata;

    reg [BANK_BITS-1:0] tb_acc_bank_r;
    always @(posedge clk) begin
        tb_acc_bank_r <= tb_acc_bank;
    end
    assign acc_rdata = line_rdata[tb_acc_bank_r];

    VX_dtcu_acc #(
        .NUM_BANKS (ACC_BANKS),
        .DEPTH     (ACC_DEPTH)
    ) acc (
        .clk         (clk),
        .reset       (reset),
        .cmp_rd_en   (acc_rd_en),
        .cmp_rd_half (acc_rd_half),
        .cmp_rd_addr (acc_rd_addr),
        .cmp_rd_data (acc_rd_data),
        .cmp_wr_en   (acc_wr_en),
        .cmp_wr_half (acc_wr_half),
        .cmp_wr_addr (acc_wr_addr),
        .cmp_wr_data (acc_wr_data),
        .lrd_en      (line_en & {ACC_BANKS{~acc_wr}}),
        .lrd_half    (acc_half),
        .lrd_addr    ({ACC_BANKS{tb_acc_addr}}),
        .lrd_data    (line_rdata),
        .lwr_en      (line_en & {ACC_BANKS{acc_wr}}),
        .lwr_half    (acc_half),
        .lwr_addr    ({ACC_BANKS{tb_acc_addr}}),
        .lwr_data    ({ACC_BANKS{acc_wdata}}),
        .wr_pending  (acc_wr_pending)
    );

    VX_dtcu_array #(
        .INSTANCE_ID  ("dtcu_array"),
        .STATIONARY_A (STATIONARY_A),
        .NUM_PE       (NUM_PE),
        .TILE_M       (TILE_M),
        .TILE_N_MAX   (TILE_N_MAX),
        .ACC_BANKS    (ACC_BANKS),
        .OPB_ADDRW    (OPB_ADDRW),
        .ACC_ADDRW    (ACC_ADDRW)
    ) array (
        .clk            (clk),
        .reset          (reset),
        .start_valid    (start_valid),
        .start_ready    (start_ready),
        .start_buf      (start_buf),
        .start_half     (start_half),
        .start_first_k  (start_first_k),
        .start_zero_acc (start_zero_acc),
        .start_fmt_s    (start_fmt_s),
        .start_tile_n   (start_tile_n),
        .start_m_valid  (start_m_valid),
        .start_n_valid  (start_n_valid),
        .start_k_valid  (start_k_valid),
        .st_wr_en       ({1'b0, st_wr_en}),
        .st_wr_set      (st_wr_set),
        .st_wr_vec      ({8'd0, st_wr_vec}),
        .st_wr_kw       ({3'd0, st_wr_kw}),
        .st_wr_data     ({32'd0, st_wr_data}),
        .opb_rd_en      (opb_rd_en),
        .opb_rd_buf     (opb_rd_buf),
        .opb_rd_addr    (opb_rd_addr),
        .opb_rd_data    (opb_rd_data),
        .acc_rd_en      (acc_rd_en),
        .acc_rd_half    (acc_rd_half),
        .acc_rd_addr    (acc_rd_addr),
        .acc_rd_data    (acc_rd_data),
        .acc_wr_en      (acc_wr_en),
        .acc_wr_half    (acc_wr_half),
        .acc_wr_addr    (acc_wr_addr),
        .acc_wr_data    (acc_wr_data),
        .ktile_done     (ktile_done),
        .busy           (busy),
        .fedp_fire      (fedp_fire)
    );

    // reference FEDP: the same cell, driven directly by the testbench
`ifdef VX_CFG_TCU_TYPE_DPI
    VX_tcu_fedp_dpi #(
        .INSTANCE_ID ("ref_fedp"),
        .LATENCY (4),
        .N       (DTCU_FEDP_K)
    ) ref_fedp (
        .clk    (clk),
        .reset  (reset),
        .enable (1'b1),
        .fmt_s  (ref_fmt_s),
        .fmt_d  (5'(TCU_FP32_ID)),
        .a_row  (ref_a),
        .b_col  (ref_b),
        .c_val  (ref_c),
        .d_val  (ref_d)
    );
`else
    VX_tcu_fedp_tfr #(
        .INSTANCE_ID ("ref_fedp"),
        .LATENCY   (4),
        .N         (DTCU_FEDP_K),
        .LANE_MASK (0)
    ) ref_fedp (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .vld_mask ('1),
        .fmt_s    (ref_fmt_s),
        .fmt_d    (5'(TCU_FP32_ID)),
        .a_row    (ref_a),
        .b_col    (ref_b),
        .c_val    (ref_c),
        .d_val    (ref_d)
    );
`endif

endmodule
