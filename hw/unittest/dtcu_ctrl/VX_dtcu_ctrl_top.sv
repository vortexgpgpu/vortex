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

// Unit-test top for the DTCU control side: descriptor queue, descriptor decode
// and control unit, connected as in the engine. Every other port of the
// control unit is a port of this wrapper: the testbench plays the loader, the
// array, the store and the memory. Kicks are split into their fields, and the
// wires between the three modules are brought out for observation.

module VX_dtcu_ctrl_top import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; #(
    parameter ENGINE          = DTCU_ENGINE_SOCKET,
    parameter LOOKAHEAD       = 1,
    parameter DONE_LOAD_GATE  = 0,
    parameter START_TAG_WIDTH = 4
) (
    input wire clk,
    input wire reset,

    // build constant the testbench needs
    output wire [7:0]                   cfg_addr_width,

    // start request and ticket
    input  wire                         start_req_valid,
    output wire                         start_req_ready,
    input  wire [DTCU_ADDR_W-1:0]       start_req_addr,
    input  wire [START_TAG_WIDTH-1:0]   start_req_tag,
    output wire                         start_rsp_valid,
    input  wire                         start_rsp_ready,
    output wire [31:0]                  start_rsp_ticket,
    output wire [START_TAG_WIDTH-1:0]   start_rsp_tag,

    // queue to control unit (observation)
    output wire                         q_valid,
    output wire [DTCU_ADDR_W-1:0]       q_addr,
    output wire                         q_pop,

    // descriptor read
    output wire                         dr_valid,
    input  wire                         dr_ready,
    output wire [DTCU_LINE_AW-1:0]      dr_line,
    input  wire                         dr_rsp_valid,
    input  wire [DTCU_LINE_DATAW-1:0]   dr_rsp_data,

    // decode (observation)
    output wire [DTCU_ADDR_W-1:0]       dd_addr,
    output wire [DTCU_ERR_BITS-1:0]     dd_err,
    output wire [DTCU_ADDR_W-1:0]       dd_ptrA,
    output wire [DTCU_ADDR_W-1:0]       dd_ptrB,
    output wire [DTCU_ADDR_W-1:0]       dd_ptrC,
    output wire [DTCU_ADDR_W-1:0]       dd_ptrD,
    output wire [31:0]                  dd_ldmA,
    output wire [31:0]                  dd_ldmB,
    output wire [31:0]                  dd_ldmC,
    output wire [31:0]                  dd_ldmD,
    output wire [15:0]                  dd_M,
    output wire [15:0]                  dd_N,
    output wire [15:0]                  dd_K,
    output wire                         dd_zero_acc,
    output wire                         dd_no_tma,
    output wire [DTCU_N_BITS-1:0]       dd_tile_n,
    output wire [DTCU_KIDX_BITS-1:0]    dd_k_last,
    output wire [3:0]                   dd_kw_last,
    output wire                         dd_k_odd,

    // done flag
    output wire                         df_valid,
    input  wire                         df_ready,
    output wire [DTCU_ADDR_W-1:0]       df_addr,
    output wire [31:0]                  df_value,

    // load kick
    output wire                         ld_valid,
    input  wire                         ld_ready,
    output wire                         ld_kick_buf_sel,
    output wire                         ld_kick_half,
    output wire                         ld_kick_first_k,
    output wire                         ld_kick_zero_acc,
    output wire [DTCU_ADDR_W-1:0]       ld_kick_ptrA,
    output wire [DTCU_ADDR_W-1:0]       ld_kick_ptrB,
    output wire [DTCU_ADDR_W-1:0]       ld_kick_ptrC,
    output wire [31:0]                  ld_kick_ldmA,
    output wire [31:0]                  ld_kick_ldmB,
    output wire [31:0]                  ld_kick_ldmC,
    output wire [15:0]                  ld_kick_m0,
    output wire [15:0]                  ld_kick_n0,
    output wire [DTCU_KIDX_BITS-1:0]    ld_kick_k_idx,
    output wire [DTCU_M_BITS-1:0]       ld_kick_m_valid,
    output wire [DTCU_N_BITS-1:0]       ld_kick_n_valid,
    output wire [3:0]                   ld_kick_k_valid,
    output wire                         ld_kick_k_partial,
    input  wire                         ld_done,
    output wire                         ld_gate,
    output wire                         opw_block,
    output wire                         accw_block,

    // array kick
    output wire                         arr_start_valid,
    input  wire                         arr_start_ready,
    output wire                         arr_start_buf,
    output wire                         arr_start_half,
    output wire                         arr_start_first_k,
    output wire                         arr_start_zero_acc,
    output wire [TCU_FMT_WIDTH-1:0]     arr_start_fmt_s,
    output wire [DTCU_N_BITS-1:0]       arr_start_tile_n,
    output wire [DTCU_M_BITS-1:0]       arr_start_m_valid,
    output wire [DTCU_N_BITS-1:0]       arr_start_n_valid,
    output wire [3:0]                   arr_start_k_valid,
    input  wire                         arr_ktile_done,

    // store kick
    output wire                         st_valid,
    input  wire                         st_ready,
    output wire                         st_kick_half,
    output wire [DTCU_ADDR_W-1:0]       st_kick_ptrD,
    output wire [31:0]                  st_kick_ldmD,
    output wire [15:0]                  st_kick_m0,
    output wire [15:0]                  st_kick_n0,
    output wire [DTCU_M_BITS-1:0]       st_kick_m_valid,
    output wire [DTCU_N_BITS-1:0]       st_kick_n_valid,
    input  wire                         st_done,
    input  wire [1:0]                   st_rd_lock,

    // status
    output wire                         ctrl_busy,
    output wire                         ev_desc_wait,
    output wire                         ev_k0_lock_wait
);
    localparam QUEUE_DEPTH = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_QUEUE_DEPTH : DTCU_SOCKET_QUEUE_DEPTH;

    assign cfg_addr_width = 8'(DTCU_ADDR_W);

    dtcu_desc_t    dd_desc;
    dtcu_ld_kick_t ld_kick;
    dtcu_st_kick_t st_kick;

    VX_dtcu_req #(
        .QUEUE_DEPTH     (QUEUE_DEPTH),
        .START_TAG_WIDTH (START_TAG_WIDTH)
    ) req (
        .clk              (clk),
        .reset            (reset),
        .start_req_valid  (start_req_valid),
        .start_req_ready  (start_req_ready),
        .start_req_addr   (start_req_addr),
        .start_req_tag    (start_req_tag),
        .start_rsp_valid  (start_rsp_valid),
        .start_rsp_ready  (start_rsp_ready),
        .start_rsp_ticket (start_rsp_ticket),
        .start_rsp_tag    (start_rsp_tag),
        .q_valid          (q_valid),
        .q_addr           (q_addr),
        .q_pop            (q_pop)
    );

    VX_dtcu_desc #(
        .ENGINE (ENGINE)
    ) decode (
        .line (dr_rsp_data),
        .addr (dd_addr),
        .desc (dd_desc),
        .err  (dd_err)
    );

    VX_dtcu_ctrl #(
        .ENGINE         (ENGINE),
        .LOOKAHEAD      (LOOKAHEAD),
        .DONE_LOAD_GATE (DONE_LOAD_GATE)
    ) ctrl (
        .clk                (clk),
        .reset              (reset),
        .q_valid            (q_valid),
        .q_addr             (q_addr),
        .q_pop              (q_pop),
        .dr_valid           (dr_valid),
        .dr_ready           (dr_ready),
        .dr_line            (dr_line),
        .dr_rsp_valid       (dr_rsp_valid),
        .dd_addr            (dd_addr),
        .dd_desc            (dd_desc),
        .dd_err             (dd_err),
        .df_valid           (df_valid),
        .df_ready           (df_ready),
        .df_addr            (df_addr),
        .df_value           (df_value),
        .ld_valid           (ld_valid),
        .ld_ready           (ld_ready),
        .ld_kick            (ld_kick),
        .ld_done            (ld_done),
        .ld_gate            (ld_gate),
        .opw_block          (opw_block),
        .accw_block         (accw_block),
        .arr_start_valid    (arr_start_valid),
        .arr_start_ready    (arr_start_ready),
        .arr_start_buf      (arr_start_buf),
        .arr_start_half     (arr_start_half),
        .arr_start_first_k  (arr_start_first_k),
        .arr_start_zero_acc (arr_start_zero_acc),
        .arr_start_fmt_s    (arr_start_fmt_s),
        .arr_start_tile_n   (arr_start_tile_n),
        .arr_start_m_valid  (arr_start_m_valid),
        .arr_start_n_valid  (arr_start_n_valid),
        .arr_start_k_valid  (arr_start_k_valid),
        .arr_ktile_done     (arr_ktile_done),
        .st_valid           (st_valid),
        .st_ready           (st_ready),
        .st_kick            (st_kick),
        .st_done            (st_done),
        .st_rd_lock         (st_rd_lock),
        .ctrl_busy          (ctrl_busy),
        .ev_desc_wait       (ev_desc_wait),
        .ev_k0_lock_wait    (ev_k0_lock_wait)
    );

    assign dd_ptrA     = dd_desc.ptrA;
    assign dd_ptrB     = dd_desc.ptrB;
    assign dd_ptrC     = dd_desc.ptrC;
    assign dd_ptrD     = dd_desc.ptrD;
    assign dd_ldmA     = dd_desc.ldmA;
    assign dd_ldmB     = dd_desc.ldmB;
    assign dd_ldmC     = dd_desc.ldmC;
    assign dd_ldmD     = dd_desc.ldmD;
    assign dd_M        = dd_desc.M;
    assign dd_N        = dd_desc.N;
    assign dd_K        = dd_desc.K;
    assign dd_zero_acc = dd_desc.zero_acc;
    assign dd_no_tma   = dd_desc.no_tma;
    assign dd_tile_n   = dd_desc.tile_n;
    assign dd_k_last   = dd_desc.k_last;
    assign dd_kw_last  = dd_desc.kw_last;
    assign dd_k_odd    = dd_desc.k_odd;

    assign ld_kick_buf_sel   = ld_kick.buf_sel;
    assign ld_kick_half      = ld_kick.half;
    assign ld_kick_first_k   = ld_kick.first_k;
    assign ld_kick_zero_acc  = ld_kick.zero_acc;
    assign ld_kick_ptrA      = ld_kick.ptrA;
    assign ld_kick_ptrB      = ld_kick.ptrB;
    assign ld_kick_ptrC      = ld_kick.ptrC;
    assign ld_kick_ldmA      = ld_kick.ldmA;
    assign ld_kick_ldmB      = ld_kick.ldmB;
    assign ld_kick_ldmC      = ld_kick.ldmC;
    assign ld_kick_m0        = ld_kick.m0;
    assign ld_kick_n0        = ld_kick.n0;
    assign ld_kick_k_idx     = ld_kick.k_idx;
    assign ld_kick_m_valid   = ld_kick.m_valid;
    assign ld_kick_n_valid   = ld_kick.n_valid;
    assign ld_kick_k_valid   = ld_kick.k_valid;
    assign ld_kick_k_partial = ld_kick.k_partial;

    assign st_kick_half    = st_kick.half;
    assign st_kick_ptrD    = st_kick.ptrD;
    assign st_kick_ldmD    = st_kick.ldmD;
    assign st_kick_m0      = st_kick.m0;
    assign st_kick_n0      = st_kick.n0;
    assign st_kick_m_valid = st_kick.m_valid;
    assign st_kick_n_valid = st_kick.n_valid;

endmodule
