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

// Unit-test top for one DTCU engine.
//
// Besides the engine it holds REF_LANES stand-alone FEDP cells, the same cell
// the engine's PE array is built from: the testbench drives them to compute
// the expected D with the same arithmetic. It also counts a few events on the
// engine's internal wires that cannot be seen at the ports, and brings out
// the kick and done pulses the testbench uses to time its stimulus and to
// measure the phases of an output tile.

module VX_dtcu_engine_top import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; #(
    parameter ENGINE          = DTCU_ENGINE_SOCKET,
    parameter LOOKAHEAD       = 1,
    parameter DONE_LOAD_GATE  = 0,
    parameter START_TAG_WIDTH = 4,
    parameter REF_LANES       = 8,
    parameter NCOV            = 105
) (
    input wire clk,
    input wire reset,

    // build constants the testbench checks itself against
    output wire [7:0]                   cfg_addr_width,
    output wire [7:0]                   cfg_queue_depth,
    output wire [7:0]                   cfg_ref_lanes,

    // start request and ticket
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
    output wire                         mem_req_wack,
    input  wire                         mem_rsp_valid,
    output wire                         mem_rsp_ready,
    input  wire [DTCU_LINE_DATAW-1:0]   mem_rsp_data,
    input  wire [DTCU_TAG_W-1:0]        mem_rsp_tag,

    // D port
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

    output wire                         busy,
    output wire [PERF_CTR_BITS-1:0]     perf_op_reqs,
    output wire [PERF_CTR_BITS-1:0]     perf_out_reqs,
    output wire [PERF_CTR_BITS-1:0]     perf_instr_tcu,
    output wire [PERF_CTR_BITS-1:0]     perf_busy_cycles,
    output wire [PERF_CTR_BITS-1:0]     perf_desc_wait_cycles,

    // event counts since reset
    output wire [31:0]                  n_accw_wait,    // a C line waited for the store to release its half
    output wire [31:0]                  n_opw_wait,     // an operand line waited for the array to release its buffer
    output wire [31:0]                  n_k0_lock_wait, // a loaded first K tile waited for the store
    output wire [31:0]                  n_gate_viol,    // an operand line was issued under the done-flag gate
    output wire [31:0]                  n_gate_hold,    // an operand line was held by the done-flag gate
    output wire [31:0]                  n_arb_viol,     // a memory request was granted against the port priority
    output wire [31:0]                  n_flag_desc,    // a descriptor read waited behind a done flag

    // reach counters
    output wire [NCOV-1:0][31:0]        cov,

    // kick and done pulses
    output wire                         pr_ld_fire,
    output wire                         pr_ld_first_k,
    output wire                         pr_ld_done,
    output wire                         pr_arr_fire,
    output wire                         pr_arr_first_k,
    output wire                         pr_ktile_done,
    output wire                         pr_st_fire,
    output wire                         pr_st_done,
    output wire                         pr_q_pop,
    output wire                         pr_df_fire,     // done flag handed to the port arbiter
    output wire                         pr_fetch_ahead, // first K tile of the next tile or descriptor kicked ahead
    output wire                         pr_opw_block,
    output wire [3:0]                   pr_ctrl_state,
    output wire [15:0]                  pr_ld_m0,
    output wire [15:0]                  pr_ld_n0,
    output wire [DTCU_KIDX_BITS-1:0]    pr_ld_k,
    output wire [15:0]                  pr_st_m0,
    output wire [15:0]                  pr_st_n0,
    output wire [DTCU_M_BITS-1:0]       pr_arr_m_valid,
    output wire [DTCU_N_BITS-1:0]       pr_arr_n_valid,
    output wire [3:0]                   pr_arr_k_valid,
    output wire                         pr_lr_fire,     // operand line handed to the port arbiter
    output wire [DTCU_KIND_BITS-1:0]    pr_lr_kind,
    output wire [DTCU_SLOT_BITS:0]      pr_op_cnt,      // window entries holding A or B lines
    output wire [1:0]                   pr_crs_left,    // load cursors with a line left: operand, C

    // reference FEDP cells
    input  wire [4:0]                                   ref_fmt_s,
    input  wire [REF_LANES-1:0][DTCU_FEDP_K-1:0][31:0]  ref_a,
    input  wire [REF_LANES-1:0][DTCU_FEDP_K-1:0][31:0]  ref_b,
    input  wire [REF_LANES-1:0][31:0]                   ref_c,
    output wire [REF_LANES-1:0][31:0]                   ref_d
);
    localparam QUEUE_DEPTH = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_QUEUE_DEPTH : DTCU_SOCKET_QUEUE_DEPTH;
    localparam HAS_D_PORT  = (ENGINE == DTCU_ENGINE_SOCKET) ? 1 : 0;

    assign cfg_addr_width  = 8'(DTCU_ADDR_W);
    assign cfg_queue_depth = 8'(QUEUE_DEPTH);
    assign cfg_ref_lanes   = 8'(REF_LANES);

    VX_dtcu_engine #(
        .INSTANCE_ID     ("dtcu"),
        .ENGINE          (ENGINE),
        .START_TAG_WIDTH (START_TAG_WIDTH),
        .LOOKAHEAD       (LOOKAHEAD),
        .DONE_LOAD_GATE  (DONE_LOAD_GATE)
    ) engine (
        .clk                   (clk),
        .reset                 (reset),
        .start_req_valid       (start_req_valid),
        .start_req_ready       (start_req_ready),
        .start_req_addr        (start_req_addr),
        .start_req_tag         (start_req_tag),
        .start_rsp_valid       (start_rsp_valid),
        .start_rsp_ready       (start_rsp_ready),
        .start_rsp_ticket      (start_rsp_ticket),
        .start_rsp_tag         (start_rsp_tag),
        .mem_req_valid         (mem_req_valid),
        .mem_req_ready         (mem_req_ready),
        .mem_req_rw            (mem_req_rw),
        .mem_req_addr          (mem_req_addr),
        .mem_req_data          (mem_req_data),
        .mem_req_byteen        (mem_req_byteen),
        .mem_req_tag           (mem_req_tag),
        .mem_req_wack          (mem_req_wack),
        .mem_rsp_valid         (mem_rsp_valid),
        .mem_rsp_ready         (mem_rsp_ready),
        .mem_rsp_data          (mem_rsp_data),
        .mem_rsp_tag           (mem_rsp_tag),
        .d_req_valid           (d_req_valid),
        .d_req_ready           (d_req_ready),
        .d_req_rw              (d_req_rw),
        .d_req_addr            (d_req_addr),
        .d_req_data            (d_req_data),
        .d_req_byteen          (d_req_byteen),
        .d_req_tag             (d_req_tag),
        .d_req_wack            (d_req_wack),
        .d_rsp_valid           (d_rsp_valid),
        .d_rsp_ready           (d_rsp_ready),
        .d_rsp_data            (d_rsp_data),
        .d_rsp_tag             (d_rsp_tag),
        .busy                  (busy),
        .perf_op_reqs          (perf_op_reqs),
        .perf_out_reqs         (perf_out_reqs),
        .perf_instr_tcu        (perf_instr_tcu),
        .perf_busy_cycles      (perf_busy_cycles),
        .perf_desc_wait_cycles (perf_desc_wait_cycles)
    );

    ///////////////////////////////////////////////////////////////////////////
    // Events on the engine's internal wires

    wire df_fire = engine.df_valid && engine.df_ready;
    wire dr_fire = engine.dr_valid && engine.dr_ready;
    wire lr_fire = engine.lr_valid && engine.lr_ready;
    wire sr_fire = engine.sr_valid && engine.sr_ready;

    // port of the operand line offered in this cycle: 1 = D port
    wire lr_on_d = (HAS_D_PORT != 0) && (engine.lr_tag[DTCU_TAG_W-1:DTCU_SLOT_BITS] == DTCU_KIND_BITS'(DTCU_KIND_C));

    // Port priority, checked on the transfers: a requester is served only if
    // no requester above it on the same port is waiting.
    //   read port: done flag, descriptor read, operand line (, D store)
    //   D port:    C line, D store
    wire arb_viol_m = (dr_fire && engine.df_valid)
                   || (lr_fire && ~lr_on_d && (engine.df_valid || engine.dr_valid))
                   || (sr_fire && (HAS_D_PORT == 0) && (engine.df_valid || engine.dr_valid || engine.lr_valid));
    wire arb_viol_d = sr_fire && (HAS_D_PORT != 0) && engine.lr_valid && lr_on_d;

    reg [31:0] n_accw_wait_r, n_opw_wait_r, n_k0_lock_wait_r;
    reg [31:0] n_gate_viol_r, n_gate_hold_r, n_arb_viol_r, n_flag_desc_r;

    always @(posedge clk) begin
        if (reset) begin
            n_accw_wait_r    <= '0;
            n_opw_wait_r     <= '0;
            n_k0_lock_wait_r <= '0;
            n_gate_viol_r    <= '0;
            n_gate_hold_r    <= '0;
            n_arb_viol_r     <= '0;
            n_flag_desc_r    <= '0;
        end else begin
            n_accw_wait_r    <= n_accw_wait_r    + 32'(engine.accw_block && engine.acl_valid);
            n_opw_wait_r     <= n_opw_wait_r     + 32'(engine.opw_block && engine.opl_valid);
            n_k0_lock_wait_r <= n_k0_lock_wait_r + 32'(engine.ev_k0_lock_wait);
            n_gate_viol_r    <= n_gate_viol_r    + 32'(engine.ld_gate && lr_fire);
            n_gate_hold_r    <= n_gate_hold_r    + 32'(engine.ld_gate && engine.ag_valid);
            n_arb_viol_r     <= n_arb_viol_r     + 32'(arb_viol_m || arb_viol_d);
            n_flag_desc_r    <= n_flag_desc_r    + 32'(engine.df_valid && engine.dr_valid);
        end
    end

    assign n_accw_wait    = n_accw_wait_r;
    assign n_opw_wait     = n_opw_wait_r;
    assign n_k0_lock_wait = n_k0_lock_wait_r;
    assign n_gate_viol    = n_gate_viol_r;
    assign n_gate_hold    = n_gate_hold_r;
    assign n_arb_viol     = n_arb_viol_r;
    assign n_flag_desc    = n_flag_desc_r;

    assign pr_ld_fire     = engine.ld_valid && engine.ld_ready;
    assign pr_ld_first_k  = engine.ld_kick.first_k;
    assign pr_ld_done     = engine.ld_done;
    assign pr_arr_fire    = engine.arr_start_valid && engine.arr_start_ready;
    assign pr_arr_first_k = engine.arr_start_first_k;
    assign pr_ktile_done  = engine.arr_ktile_done;
    assign pr_st_fire     = engine.st_valid && engine.st_ready;
    assign pr_st_done     = engine.st_done;
    assign pr_q_pop       = engine.q_pop;
    assign pr_df_fire     = df_fire;
    assign pr_fetch_ahead = engine.ctrl.fetch_ahead;
    assign pr_opw_block   = engine.opw_block;
    assign pr_ctrl_state  = engine.ctrl.state;
    assign pr_ld_m0       = engine.ld_kick.m0;
    assign pr_ld_n0       = engine.ld_kick.n0;
    assign pr_ld_k        = engine.ld_kick.k_idx;
    assign pr_st_m0       = engine.st_kick.m0;
    assign pr_st_n0       = engine.st_kick.n0;
    assign pr_arr_m_valid = engine.arr_start_m_valid;
    assign pr_arr_n_valid = engine.arr_start_n_valid;
    assign pr_arr_k_valid = engine.arr_start_k_valid;
    assign pr_lr_fire     = lr_fire;
    assign pr_lr_kind     = engine.lr_tag[DTCU_TAG_W-1:DTCU_SLOT_BITS];
    assign pr_op_cnt      = engine.window.op_cnt_r;
    assign pr_crs_left    = engine.ld_agu.crs_left;

    ///////////////////////////////////////////////////////////////////////////
    // Reach counters

    localparam TILE_M_W = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_TILE_M : DTCU_SOCKET_TILE_M;
    wire lr_on_store_port = (HAS_D_PORT != 0) ? lr_on_d : 1'b1;

`include "cov_gen.svh"

    ///////////////////////////////////////////////////////////////////////////
    // Reference FEDP cells, driven directly by the testbench

    for (genvar i = 0; i < REF_LANES; ++i) begin : g_ref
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
            .a_row  (ref_a[i]),
            .b_col  (ref_b[i]),
            .c_val  (ref_c[i]),
            .d_val  (ref_d[i])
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
            .a_row    (ref_a[i]),
            .b_col    (ref_b[i]),
            .c_val    (ref_c[i]),
            .d_val    (ref_d[i])
        );
    `endif
    end

endmodule
