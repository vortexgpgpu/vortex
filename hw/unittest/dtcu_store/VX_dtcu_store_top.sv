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

// Unit-test top for the DTCU output store: the store and the accumulator it
// reads. The testbench plays the control unit (kicks), the port arbiter and
// the memory (store channel), the C preload (line write port) and the array
// (queued writes and reads on the array port).

module VX_dtcu_store_top import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; #(
    parameter ENGINE = DTCU_ENGINE_SOCKET
) (
    input wire clk,
    input wire reset,

    // byte address width of the build
    output wire [7:0]  cfg_addr_w,

    // store kick
    input  wire                   st_valid,
    output wire                   st_ready,
    input  wire                   st_half,
    input  wire [DTCU_ADDR_W-1:0] st_ptrD,
    input  wire [31:0]            st_ldmD,
    input  wire [15:0]            st_m0,
    input  wire [15:0]            st_n0,
    input  wire [6:0]             st_m_valid,
    input  wire [7:0]             st_n_valid,
    output wire                   st_done,
    output wire [1:0]             st_rd_lock,

    // D line store channel
    output wire                       sr_valid,
    input  wire                       sr_ready,
    output wire [DTCU_LINE_AW-1:0]    sr_line,
    output wire [DTCU_LINE_DATAW-1:0] sr_data,
    output wire [DTCU_LINE_BYTES-1:0] sr_byteen,
    input  wire                       sr_ack,

    // accumulator reads of the store (bank b uses bit b and address b)
    output wire [15:0]       lrd_en,
    output wire              lrd_half,
    output wire [15:0][15:0] lrd_addr,
    output wire [1:0]        acc_wr_pending,

    // line write port, one element per cycle
    input wire         lw_en,
    input wire         lw_half,
    input wire [6:0]   lw_m,
    input wire [7:0]   lw_n,
    input wire [31:0]  lw_data,

    // array write port (queued), one element per cycle
    input wire         cw_en,
    input wire         cw_half,
    input wire [6:0]   cw_m,
    input wire [7:0]   cw_n,
    input wire [31:0]  cw_data,

    // array read port: any set of banks at one address. A bank the line write
    // port uses on the same half in the same cycle is left out.
    input wire [15:0]  cr_en,
    input wire         cr_half,
    input wire [15:0]  cr_addr
);
    localparam STATIONARY_A = (ENGINE == DTCU_ENGINE_CLUSTER) ? 1 : 0;
    localparam ACC_BANKS    = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_ACC_BANKS  : DTCU_SOCKET_ACC_BANKS;
    localparam TILE_M       = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_TILE_M     : DTCU_SOCKET_TILE_M;
    localparam TILE_N_MAX   = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_TILE_N_MAX : DTCU_SOCKET_TILE_N_MAX;
    localparam ACC_DEPTH    = TILE_M * TILE_N_MAX / ACC_BANKS;
    localparam ACC_ADDRW    = `CLOG2(ACC_DEPTH);
    localparam BANK_BITS    = `CLOG2(ACC_BANKS);

    assign cfg_addr_w = 8'(DTCU_ADDR_W);

    dtcu_st_kick_t st_kick;
    assign st_kick.half    = st_half;
    assign st_kick.ptrD    = st_ptrD;
    assign st_kick.ldmD    = st_ldmD;
    assign st_kick.m0      = st_m0;
    assign st_kick.n0      = st_n0;
    assign st_kick.m_valid = st_m_valid;
    assign st_kick.n_valid = st_n_valid;

    wire [ACC_BANKS-1:0]                s_lrd_en;
    wire [ACC_BANKS-1:0][ACC_ADDRW-1:0] s_lrd_addr;
    wire [ACC_BANKS-1:0][31:0]          s_lrd_data;

    VX_dtcu_store #(
        .ENGINE (ENGINE)
    ) store (
        .clk            (clk),
        .reset          (reset),
        .st_valid       (st_valid),
        .st_ready       (st_ready),
        .st_kick        (st_kick),
        .st_done        (st_done),
        .st_rd_lock     (st_rd_lock),
        .acc_wr_pending (acc_wr_pending),
        .lrd_en         (s_lrd_en),
        .lrd_half       (lrd_half),
        .lrd_addr       (s_lrd_addr),
        .lrd_data       (s_lrd_data),
        .sr_valid       (sr_valid),
        .sr_ready       (sr_ready),
        .sr_line        (sr_line),
        .sr_data        (sr_data),
        .sr_byteen      (sr_byteen),
        .sr_ack         (sr_ack)
    );

    assign lrd_en = 16'(s_lrd_en);
    for (genvar b = 0; b < 16; ++b) begin : g_lrd_addr
        if (b < ACC_BANKS) begin : g_bank
            assign lrd_addr[b] = 16'(s_lrd_addr[b]);
        end else begin : g_none
            assign lrd_addr[b] = '0;
        end
    end

    // test ports: element (m, n) to bank and address
    wire [BANK_BITS-1:0] lw_bank = BANK_BITS'(dtcu_acc_bank(STATIONARY_A, lw_m, lw_n));
    wire [ACC_ADDRW-1:0] lw_addr = ACC_ADDRW'(dtcu_acc_addr(STATIONARY_A, lw_m, lw_n));
    wire [BANK_BITS-1:0] cw_bank = BANK_BITS'(dtcu_acc_bank(STATIONARY_A, cw_m, cw_n));
    wire [ACC_ADDRW-1:0] cw_addr = ACC_ADDRW'(dtcu_acc_addr(STATIONARY_A, cw_m, cw_n));

    wire [ACC_BANKS-1:0] lwr_en    = ACC_BANKS'(lw_en) << lw_bank;
    wire [ACC_BANKS-1:0] cmp_wr_en = ACC_BANKS'(cw_en) << cw_bank;
    wire [ACC_BANKS-1:0] cmp_rd_en = cr_en[ACC_BANKS-1:0] & ~(lwr_en & {ACC_BANKS{lw_half == cr_half}});

    wire [ACC_BANKS-1:0][31:0] cmp_rd_data;
    `UNUSED_VAR (cmp_rd_data)
    `UNUSED_VAR (cr_en)
    `UNUSED_VAR (cr_addr)

    VX_dtcu_acc #(
        .NUM_BANKS (ACC_BANKS),
        .DEPTH     (ACC_DEPTH)
    ) acc (
        .clk         (clk),
        .reset       (reset),
        .cmp_rd_en   (cmp_rd_en),
        .cmp_rd_half (cr_half),
        .cmp_rd_addr ({ACC_BANKS{cr_addr[ACC_ADDRW-1:0]}}),
        .cmp_rd_data (cmp_rd_data),
        .cmp_wr_en   (cmp_wr_en),
        .cmp_wr_half (cw_half),
        .cmp_wr_addr ({ACC_BANKS{cw_addr}}),
        .cmp_wr_data ({ACC_BANKS{cw_data}}),
        .lrd_en      (s_lrd_en),
        .lrd_half    (lrd_half),
        .lrd_addr    (s_lrd_addr),
        .lrd_data    (s_lrd_data),
        .lwr_en      (lwr_en),
        .lwr_half    (lw_half),
        .lwr_addr    ({ACC_BANKS{lw_addr}}),
        .lwr_data    ({ACC_BANKS{lw_data}}),
        .wr_pending  (acc_wr_pending)
    );

endmodule
