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

// Disaggregated tensor core (DTCU): one GEMM engine.
//
// A core submits the address of a GEMM descriptor and gets a ticket. The
// engine reads the descriptor from memory, fetches A, B and (unless the GEMM
// starts from zero) C line by line, computes D = C + A * B one output tile
// at a time, stores D with byte enables that keep every byte outside the
// matrix untouched, and finally writes the done flag into the descriptor:
// 1, or the error code of a descriptor it cannot run.
//
//   ENGINE = 0 (socket):  32 x 16 output tile, 4 PEs, A streams and B is
//     held next to the PEs. Two memory ports: the read port (descriptor, A,
//     B, done flag) and the D port (C, D).
//   ENGINE = 1 (cluster): 64 x (16..128) output tile, 16 PEs, B streams and
//     A is held next to the PEs. One memory port.
//
// Every request moves one 64-byte line. Responses carry the request's tag,
// may come in any order and are never back-pressured.
//
// Descriptors that wait in the queue together must be independent. While the
// last output tile of a descriptor is still being computed, the engine already
// reads the next queued descriptor and fetches its first operands and C lines,
// before the D lines of that tile are stored. A descriptor that reads the
// output of another one may therefore be submitted only after that one's done
// flag has been seen.
//
// This module only connects the blocks; besides them it holds the busy
// output, five counters and the checks on the contracts between the blocks.

module VX_dtcu_engine import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter ENGINE          = DTCU_ENGINE_SOCKET,
    parameter START_TAG_WIDTH = 1, // opaque tag returned with the ticket
    parameter LOOKAHEAD       = 1, // read the next queued descriptor during the last output tile
    parameter DONE_LOAD_GATE  = 0  // 1: no operand line is issued while a done flag is pending
) (
    input wire clk,
    input wire reset,

    // start request: descriptor address in, ticket out (0 = queue full)
    input  wire                         start_req_valid,
    output wire                         start_req_ready,
    input  wire [DTCU_ADDR_W-1:0]       start_req_addr,
    input  wire [START_TAG_WIDTH-1:0]   start_req_tag,
    output wire                         start_rsp_valid,
    input  wire                         start_rsp_ready,
    output wire [31:0]                  start_rsp_ticket,
    output wire [START_TAG_WIDTH-1:0]   start_rsp_tag,

    // read port
    output wire                         mem_req_valid,
    input  wire                         mem_req_ready,
    output wire                         mem_req_rw,
    output wire [DTCU_LINE_AW-1:0]      mem_req_addr,
    output wire [DTCU_LINE_DATAW-1:0]   mem_req_data,
    output wire [DTCU_LINE_BYTES-1:0]   mem_req_byteen,
    output wire [DTCU_TAG_W-1:0]        mem_req_tag,
    output wire                         mem_req_wack, // the engine waits for this write's response
    input  wire                         mem_rsp_valid,
    output wire                         mem_rsp_ready,
    input  wire [DTCU_LINE_DATAW-1:0]   mem_rsp_data,
    input  wire [DTCU_TAG_W-1:0]        mem_rsp_tag,

    // D port (socket engine only)
    output wire                         d_req_valid,
    input  wire                         d_req_ready,
    output wire                         d_req_rw,
    output wire [DTCU_LINE_AW-1:0]      d_req_addr,
    output wire [DTCU_LINE_DATAW-1:0]   d_req_data,
    output wire [DTCU_LINE_BYTES-1:0]   d_req_byteen,
    output wire [DTCU_TAG_W-1:0]        d_req_tag,
    output wire                         d_req_wack,
    input  wire                         d_rsp_valid,
    output wire                         d_rsp_ready,
    input  wire [DTCU_LINE_DATAW-1:0]   d_rsp_data,
    input  wire [DTCU_TAG_W-1:0]        d_rsp_tag,

    // a descriptor, a ticket or a memory request is still inside the engine
    output wire                         busy,

    output wire [PERF_CTR_BITS-1:0]     perf_op_reqs,          // operand lines requested (A, B, C)
    output wire [PERF_CTR_BITS-1:0]     perf_out_reqs,         // D lines stored
    output wire [PERF_CTR_BITS-1:0]     perf_instr_tcu,        // FEDP operations started
    output wire [PERF_CTR_BITS-1:0]     perf_busy_cycles,
    output wire [PERF_CTR_BITS-1:0]     perf_desc_wait_cycles  // cycles spent waiting for a descriptor read
);
    localparam STATIONARY_A = (ENGINE == DTCU_ENGINE_CLUSTER) ? 1 : 0;
    localparam HAS_D_PORT   = (ENGINE == DTCU_ENGINE_SOCKET) ? 1 : 0;
    localparam TILE_M       = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_TILE_M      : DTCU_SOCKET_TILE_M;
    localparam TILE_N_MAX   = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_TILE_N_MAX  : DTCU_SOCKET_TILE_N_MAX;
    localparam NUM_PE       = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_NUM_PE      : DTCU_SOCKET_NUM_PE;
    localparam ACC_BANKS    = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_ACC_BANKS   : DTCU_SOCKET_ACC_BANKS;
    localparam QUEUE_DEPTH  = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_QUEUE_DEPTH : DTCU_SOCKET_QUEUE_DEPTH;

    // the streaming operand is A (TILE_M rows) on the socket engine and B
    // (TILE_N_MAX columns) on the cluster engine
    localparam OPB_DEPTH    = ((STATIONARY_A != 0) ? TILE_N_MAX : TILE_M) * DTCU_TILE_K_WORDS / DTCU_SMEM_BANKS;
    localparam OPB_ADDRW    = `CLOG2(OPB_DEPTH);
    localparam ACC_DEPTH    = TILE_M * TILE_N_MAX / ACC_BANKS;
    localparam ACC_ADDRW    = `CLOG2(ACC_DEPTH);

    `STATIC_ASSERT (ENGINE == DTCU_ENGINE_SOCKET || ENGINE == DTCU_ENGINE_CLUSTER, ("invalid parameter: ENGINE"))
    `STATIC_ASSERT (`VX_CFG_MEM_BLOCK_SIZE == DTCU_LINE_BYTES, ("the engine moves 64-byte memory lines"))
    `STATIC_ASSERT (TCU_TC_K == 4, ("the engine is built for a 4-word FEDP"))
    `STATIC_ASSERT (DTCU_WINDOW == 16, ("the request tag holds a 4-bit window slot"))

    ///////////////////////////////////////////////////////////////////////////
    // Descriptor queue, decode and control

    wire                        q_valid, q_pop;
    wire [DTCU_ADDR_W-1:0]      q_addr;

    wire                        dr_valid, dr_ready, dr_rsp_valid;
    wire [DTCU_LINE_AW-1:0]     dr_line;
    wire [DTCU_LINE_DATAW-1:0]  dr_rsp_data;
    wire [DTCU_ADDR_W-1:0]      dd_addr;
    dtcu_desc_t                 dd_desc;
    wire [DTCU_ERR_BITS-1:0]    dd_err;

    wire                        df_valid, df_ready;
    wire [DTCU_ADDR_W-1:0]      df_addr;
    wire [31:0]                 df_value;

    wire                        ld_valid, ld_ready, ld_done, ld_gate;
    dtcu_ld_kick_t              ld_kick;
    wire                        opw_block, accw_block;

    wire                        arr_start_valid, arr_start_ready;
    wire                        arr_start_buf, arr_start_half, arr_start_first_k, arr_start_zero_acc;
    wire [TCU_FMT_WIDTH-1:0]    arr_start_fmt_s;
    wire [DTCU_N_BITS-1:0]      arr_start_tile_n;
    wire [DTCU_M_BITS-1:0]      arr_start_m_valid;
    wire [DTCU_N_BITS-1:0]      arr_start_n_valid;
    wire [3:0]                  arr_start_k_valid;
    wire                        arr_ktile_done;
    wire                        arr_fedp_fire;

    wire                        st_valid, st_ready, st_done;
    dtcu_st_kick_t              st_kick;
    wire [1:0]                  st_rd_lock;

    wire                        ctrl_busy, ev_desc_wait, ev_k0_lock_wait;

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

    // a first K tile held only by the store's lock on its accumulator half:
    // the control sequence keeps this from happening, so it is only observed
    `UNUSED_VAR (ev_k0_lock_wait)

    ///////////////////////////////////////////////////////////////////////////
    // Load path: address generation, request window, writers

    wire                        ag_valid, ag_ready;
    wire [DTCU_LINE_AW-1:0]     ag_line;
    dtcu_lmeta_t                ag_meta;
    wire                        win_empty, op_below_cap;
    dtcu_fill_ctx_t             fk;

    wire                        lr_valid, lr_ready;
    wire [DTCU_LINE_AW-1:0]     lr_line;
    wire [DTCU_TAG_W-1:0]       lr_tag;
    wire                        lrsp0_valid, lrsp1_valid;
    wire [DTCU_SLOT_BITS-1:0]   lrsp0_slot, lrsp1_slot;
    wire [DTCU_LINE_DATAW-1:0]  lrsp0_data, lrsp1_data;

    wire                        opl_valid, opl_done, acl_valid, acl_done;
    dtcu_lmeta_t                opl_meta, acl_meta;
    wire [DTCU_LINE_DATAW-1:0]  opl_data, acl_data;

    wire [1:0]                  opb_wr_en;
    wire                        opb_wr_buf;
    wire [1:0][OPB_ADDRW-1:0]   opb_wr_addr;
    wire [1:0][31:0]            opb_wr_data;

    wire [1:0]                   st_wr_en;
    wire                         st_wr_set;
    wire [1:0][DTCU_N_BITS-1:0]  st_wr_vec;
    wire [1:0][DTCU_KW_BITS-1:0] st_wr_kw;
    wire [1:0][31:0]             st_wr_data;

    wire [ACC_BANKS-1:0]                lwr_en;
    wire                                lwr_half;
    wire [ACC_BANKS-1:0][ACC_ADDRW-1:0] lwr_addr;
    wire [ACC_BANKS-1:0][31:0]          lwr_data;

    VX_dtcu_ld_agu ld_agu (
        .clk          (clk),
        .reset        (reset),
        .ld_valid     (ld_valid),
        .ld_ready     (ld_ready),
        .ld_kick      (ld_kick),
        .ld_done      (ld_done),
        .ag_valid     (ag_valid),
        .ag_ready     (ag_ready),
        .ag_line      (ag_line),
        .ag_meta      (ag_meta),
        .win_empty    (win_empty),
        .op_below_cap (op_below_cap),
        .fk           (fk)
    );

    VX_dtcu_window #(
        .HAS_D_PORT (HAS_D_PORT)
    ) window (
        .clk          (clk),
        .reset        (reset),
        .ag_valid     (ag_valid),
        .ag_ready     (ag_ready),
        .ag_line      (ag_line),
        .ag_meta      (ag_meta),
        .ld_gate      (ld_gate),
        .lr_valid     (lr_valid),
        .lr_ready     (lr_ready),
        .lr_line      (lr_line),
        .lr_tag       (lr_tag),
        .lrsp0_valid  (lrsp0_valid),
        .lrsp0_slot   (lrsp0_slot),
        .lrsp0_data   (lrsp0_data),
        .lrsp1_valid  (lrsp1_valid),
        .lrsp1_slot   (lrsp1_slot),
        .lrsp1_data   (lrsp1_data),
        .opl_valid    (opl_valid),
        .opl_meta     (opl_meta),
        .opl_data     (opl_data),
        .opl_done     (opl_done),
        .acl_valid    (acl_valid),
        .acl_meta     (acl_meta),
        .acl_data     (acl_data),
        .acl_done     (acl_done),
        .win_empty    (win_empty),
        .op_below_cap (op_below_cap)
    );

    VX_dtcu_fill #(
        .ENGINE (ENGINE)
    ) fill (
        .clk         (clk),
        .reset       (reset),
        .fk          (fk),
        .opl_valid   (opl_valid),
        .opl_meta    (opl_meta),
        .opl_data    (opl_data),
        .opl_done    (opl_done),
        .acl_valid   (acl_valid),
        .acl_meta    (acl_meta),
        .acl_data    (acl_data),
        .acl_done    (acl_done),
        .opw_block   (opw_block),
        .accw_block  (accw_block),
        .opb_wr_en   (opb_wr_en),
        .opb_wr_buf  (opb_wr_buf),
        .opb_wr_addr (opb_wr_addr),
        .opb_wr_data (opb_wr_data),
        .st_wr_en    (st_wr_en),
        .st_wr_set   (st_wr_set),
        .st_wr_vec   (st_wr_vec),
        .st_wr_kw    (st_wr_kw),
        .st_wr_data  (st_wr_data),
        .lwr_en      (lwr_en),
        .lwr_half    (lwr_half),
        .lwr_addr    (lwr_addr),
        .lwr_data    (lwr_data)
    );

    ///////////////////////////////////////////////////////////////////////////
    // Compute core: streaming-operand buffer, PE array, accumulator

    wire [1:0]                  opb_rd_en;
    wire                        opb_rd_buf;
    wire [1:0][OPB_ADDRW-1:0]   opb_rd_addr;
    wire [1:0][31:0]            opb_rd_data;

    wire [ACC_BANKS-1:0]                acc_rd_en, acc_wr_en;
    wire                                acc_rd_half, acc_wr_half;
    wire [ACC_BANKS-1:0][ACC_ADDRW-1:0] acc_rd_addr, acc_wr_addr;
    wire [ACC_BANKS-1:0][31:0]          acc_rd_data, acc_wr_data;
    wire [1:0]                          acc_wr_pending;

    wire [ACC_BANKS-1:0]                lrd_en;
    wire                                lrd_half;
    wire [ACC_BANKS-1:0][ACC_ADDRW-1:0] lrd_addr;
    wire [ACC_BANKS-1:0][31:0]          lrd_data;

    VX_dtcu_opbuf #(
        .DEPTH (OPB_DEPTH)
    ) opbuf (
        .clk     (clk),
        .reset   (reset),
        .wr_en   (opb_wr_en),
        .wr_buf  (opb_wr_buf),
        .wr_addr (opb_wr_addr),
        .wr_data (opb_wr_data),
        .rd_en   (opb_rd_en),
        .rd_buf  (opb_rd_buf),
        .rd_addr (opb_rd_addr),
        .rd_data (opb_rd_data)
    );

    VX_dtcu_array #(
        .INSTANCE_ID  (`SFORMATF(("%s-array", INSTANCE_ID))),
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
        .start_valid    (arr_start_valid),
        .start_ready    (arr_start_ready),
        .start_buf      (arr_start_buf),
        .start_half     (arr_start_half),
        .start_first_k  (arr_start_first_k),
        .start_zero_acc (arr_start_zero_acc),
        .start_fmt_s    (arr_start_fmt_s),
        .start_tile_n   (arr_start_tile_n),
        .start_m_valid  (arr_start_m_valid),
        .start_n_valid  (arr_start_n_valid),
        .start_k_valid  (arr_start_k_valid),
        .st_wr_en       (st_wr_en),
        .st_wr_set      (st_wr_set),
        .st_wr_vec      (st_wr_vec),
        .st_wr_kw       (st_wr_kw),
        .st_wr_data     (st_wr_data),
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
        .ktile_done     (arr_ktile_done),
        `UNUSED_PIN (busy),
        .fedp_fire      (arr_fedp_fire)
    );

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
        .lrd_en      (lrd_en),
        .lrd_half    (lrd_half),
        .lrd_addr    (lrd_addr),
        .lrd_data    (lrd_data),
        .lwr_en      (lwr_en),
        .lwr_half    (lwr_half),
        .lwr_addr    (lwr_addr),
        .lwr_data    (lwr_data),
        .wr_pending  (acc_wr_pending)
    );

    ///////////////////////////////////////////////////////////////////////////
    // Store path and memory ports

    wire                        sr_valid, sr_ready, sr_ack;
    wire [DTCU_LINE_AW-1:0]     sr_line;
    wire [DTCU_LINE_DATAW-1:0]  sr_data;
    wire [DTCU_LINE_BYTES-1:0]  sr_byteen;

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
        .lrd_en         (lrd_en),
        .lrd_half       (lrd_half),
        .lrd_addr       (lrd_addr),
        .lrd_data       (lrd_data),
        .sr_valid       (sr_valid),
        .sr_ready       (sr_ready),
        .sr_line        (sr_line),
        .sr_data        (sr_data),
        .sr_byteen      (sr_byteen),
        .sr_ack         (sr_ack)
    );

    VX_dtcu_mem_arb #(
        .HAS_D_PORT (HAS_D_PORT)
    ) mem_arb (
        .clk            (clk),
        .reset          (reset),
        .df_valid       (df_valid),
        .df_ready       (df_ready),
        .df_addr        (df_addr),
        .df_value       (df_value),
        .dr_valid       (dr_valid),
        .dr_ready       (dr_ready),
        .dr_line        (dr_line),
        .dr_rsp_valid   (dr_rsp_valid),
        .dr_rsp_data    (dr_rsp_data),
        .lr_valid       (lr_valid),
        .lr_ready       (lr_ready),
        .lr_line        (lr_line),
        .lr_tag         (lr_tag),
        .lrsp0_valid    (lrsp0_valid),
        .lrsp0_slot     (lrsp0_slot),
        .lrsp0_data     (lrsp0_data),
        .lrsp1_valid    (lrsp1_valid),
        .lrsp1_slot     (lrsp1_slot),
        .lrsp1_data     (lrsp1_data),
        .sr_valid       (sr_valid),
        .sr_ready       (sr_ready),
        .sr_line        (sr_line),
        .sr_data        (sr_data),
        .sr_byteen      (sr_byteen),
        .sr_ack         (sr_ack),
        .mem_req_valid  (mem_req_valid),
        .mem_req_ready  (mem_req_ready),
        .mem_req_rw     (mem_req_rw),
        .mem_req_addr   (mem_req_addr),
        .mem_req_data   (mem_req_data),
        .mem_req_byteen (mem_req_byteen),
        .mem_req_tag    (mem_req_tag),
        .mem_req_wack   (mem_req_wack),
        .mem_rsp_valid  (mem_rsp_valid),
        .mem_rsp_ready  (mem_rsp_ready),
        .mem_rsp_data   (mem_rsp_data),
        .mem_rsp_tag    (mem_rsp_tag),
        .d_req_valid    (d_req_valid),
        .d_req_ready    (d_req_ready),
        .d_req_rw       (d_req_rw),
        .d_req_addr     (d_req_addr),
        .d_req_data     (d_req_data),
        .d_req_byteen   (d_req_byteen),
        .d_req_tag      (d_req_tag),
        .d_req_wack     (d_req_wack),
        .d_rsp_valid    (d_rsp_valid),
        .d_rsp_ready    (d_rsp_ready),
        .d_rsp_data     (d_rsp_data),
        .d_rsp_tag      (d_rsp_tag)
    );

    ///////////////////////////////////////////////////////////////////////////
    // Busy and counters

    // The done flag leaves the control unit when it enters a port buffer; the
    // engine stays busy until the memory has taken it.
    assign busy = ctrl_busy || start_rsp_valid || mem_req_valid || d_req_valid;

    reg [PERF_CTR_BITS-1:0] perf_op_reqs_r;
    reg [PERF_CTR_BITS-1:0] perf_out_reqs_r;
    reg [PERF_CTR_BITS-1:0] perf_instr_tcu_r;
    reg [PERF_CTR_BITS-1:0] perf_busy_cycles_r;
    reg [PERF_CTR_BITS-1:0] perf_desc_wait_cycles_r;

    always @(posedge clk) begin
        if (reset) begin
            perf_op_reqs_r          <= '0;
            perf_out_reqs_r         <= '0;
            perf_instr_tcu_r        <= '0;
            perf_busy_cycles_r      <= '0;
            perf_desc_wait_cycles_r <= '0;
        end else begin
            perf_op_reqs_r          <= perf_op_reqs_r + PERF_CTR_BITS'(lr_valid && lr_ready);
            perf_out_reqs_r         <= perf_out_reqs_r + PERF_CTR_BITS'(sr_valid && sr_ready);
            perf_instr_tcu_r        <= perf_instr_tcu_r + (arr_fedp_fire ? PERF_CTR_BITS'(NUM_PE) : '0);
            perf_busy_cycles_r      <= perf_busy_cycles_r + PERF_CTR_BITS'(busy);
            perf_desc_wait_cycles_r <= perf_desc_wait_cycles_r + PERF_CTR_BITS'(ev_desc_wait);
        end
    end

    assign perf_op_reqs          = perf_op_reqs_r;
    assign perf_out_reqs         = perf_out_reqs_r;
    assign perf_instr_tcu        = perf_instr_tcu_r;
    assign perf_busy_cycles      = perf_busy_cycles_r;
    assign perf_desc_wait_cycles = perf_desc_wait_cycles_r;

    ///////////////////////////////////////////////////////////////////////////
    // Contracts between the blocks

    // The control unit kicks a worker only when its own busy bit for that
    // worker is clear, and the worker is idle whenever that bit is clear.
    `RUNTIME_ASSERT (~ld_valid || ld_ready, ("%t: %s: load kick offered to a busy address generator", $time, INSTANCE_ID))
    `RUNTIME_ASSERT (~st_valid || st_ready, ("%t: %s: store kick offered to a busy store", $time, INSTANCE_ID))

    // The first K tile of an output tile never starts on an accumulator half
    // the store still reads.
    `RUNTIME_ASSERT (~(arr_start_valid && arr_start_ready && arr_start_first_k && st_rd_lock[arr_start_half]),
        ("%t: %s: first K tile kicked on accumulator half %0d while the store reads it", $time, INSTANCE_ID, arr_start_half))

    // The writers hold still while their target is in use.
    `RUNTIME_ASSERT (~(opw_block && ((| opb_wr_en) || (| st_wr_en))),
        ("%t: %s: operand write into a buffer the array still uses", $time, INSTANCE_ID))
    `RUNTIME_ASSERT (~(accw_block && (| lwr_en)),
        ("%t: %s: C write into an accumulator half the store still reads", $time, INSTANCE_ID))

    // A C line is written into a half only after every result of the tile
    // that used it before has left the accumulator's write queue: a queued
    // result written later would overwrite the new C value.
    `RUNTIME_ASSERT (~((| lwr_en) && acc_wr_pending[lwr_half]),
        ("%t: %s: C write into accumulator half %0d with queued array results", $time, INSTANCE_ID, lwr_half))

`ifdef SIMULATION
    // A kicked worker is busy, and a kicked store holds its half, from the
    // very next cycle.
    reg ld_fire_r, st_fire_r, st_fire_half_r;

    always @(posedge clk) begin
        if (reset) begin
            ld_fire_r <= 0;
            st_fire_r <= 0;
        end else begin
            ld_fire_r <= ld_valid && ld_ready;
            st_fire_r <= st_valid && st_ready;
        end
        st_fire_half_r <= st_kick.half;
    end

    `RUNTIME_ASSERT (~(ld_fire_r && ld_ready), ("%t: %s: address generator still idle after a load kick", $time, INSTANCE_ID))
    `RUNTIME_ASSERT (~(st_fire_r && (st_ready || ~st_rd_lock[st_fire_half_r])),
        ("%t: %s: store idle or accumulator half %0d unlocked after a store kick", $time, INSTANCE_ID, st_fire_half_r))
`endif

endmodule
