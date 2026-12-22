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

// Unit-test top for the DTCU load path: address generator, request window and
// fill, writing into the streaming-operand buffer, the accumulator and a
// register array that stands in for the stationary registers of the array.
// The testbench plays the control unit (kick, blocks, gate) and the memory
// port arbiter with its memory (line requests and responses). It preloads and
// reads the storage through the test ports: whole SRAM addresses at a time,
// with the element-to-address maps exported so that it can address elements.

module VX_dtcu_load_top import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; #(
    parameter ENGINE     = DTCU_ENGINE_SOCKET,

    // derived from ENGINE
    parameter ACC_BANKS  = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_ACC_BANKS : DTCU_SOCKET_ACC_BANKS,
    parameter TILE_M     = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_TILE_M : DTCU_SOCKET_TILE_M,
    parameter TILE_N_MAX = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_TILE_N_MAX : DTCU_SOCKET_TILE_N_MAX,
    parameter OPB_DEPTH  = ((ENGINE == DTCU_ENGINE_CLUSTER) ? TILE_N_MAX : TILE_M) * DTCU_TILE_K_WORDS / DTCU_SMEM_BANKS,
    parameter OPB_ADDRW  = `CLOG2(OPB_DEPTH),
    parameter ACC_DEPTH  = TILE_M * TILE_N_MAX / ACC_BANKS,
    parameter ACC_ADDRW  = `CLOG2(ACC_DEPTH),
    parameter BANK_BITS  = `CLOG2(ACC_BANKS),
    parameter ST_VECS    = (ENGINE == DTCU_ENGINE_CLUSTER) ? TILE_M : TILE_N_MAX,
    parameter ST_VECW    = `CLOG2(ST_VECS)
) (
    input wire clk,
    input wire reset,

    // load kick
    input  wire                      ld_valid,
    output wire                      ld_ready,
    input  wire                      ld_buf_sel,
    input  wire                      ld_half,
    input  wire                      ld_first_k,
    input  wire                      ld_zero_acc,
    input  wire [DTCU_ADDR_W-1:0]    ld_ptrA,
    input  wire [DTCU_ADDR_W-1:0]    ld_ptrB,
    input  wire [DTCU_ADDR_W-1:0]    ld_ptrC,
    input  wire [31:0]               ld_ldmA,
    input  wire [31:0]               ld_ldmB,
    input  wire [31:0]               ld_ldmC,
    input  wire [15:0]               ld_m0,
    input  wire [15:0]               ld_n0,
    input  wire [DTCU_KIDX_BITS-1:0] ld_k_idx,
    input  wire [DTCU_M_BITS-1:0]    ld_m_valid,
    input  wire [DTCU_N_BITS-1:0]    ld_n_valid,
    input  wire [3:0]                ld_k_valid,
    input  wire                      ld_k_partial,
    output wire                      ld_done,

    // control unit side
    input wire ld_gate,
    input wire opw_block,
    input wire accw_block,

    // memory port arbiter side
    output wire                       lr_valid,
    input  wire                       lr_ready,
    output wire [DTCU_LINE_AW-1:0]    lr_line,
    output wire [DTCU_TAG_W-1:0]      lr_tag,
    input  wire                       lrsp0_valid,
    input  wire [DTCU_SLOT_BITS-1:0]  lrsp0_slot,
    input  wire [DTCU_LINE_DATAW-1:0] lrsp0_data,
    input  wire                       lrsp1_valid,
    input  wire [DTCU_SLOT_BITS-1:0]  lrsp1_slot,
    input  wire [DTCU_LINE_DATAW-1:0] lrsp1_data,

    // observation
    output wire                   fk_buf_sel,
    output wire                   fk_half,
    output wire [3:0]             fk_k_valid,
    output wire                   fk_k_partial,
    output wire [DTCU_N_BITS-1:0] fk_n_valid,
    output wire [3:0]             fk_gap_a,
    output wire [3:0]             fk_gap_b,
    output wire [3:0]             fk_gap_c,
    output wire                   win_empty,
    output wire                   op_below_cap,
    output wire                   opl_valid,
    output wire                   opl_done,
    output wire                   acl_valid,
    output wire                   acl_done,
    output wire [1:0]             opb_wr_en,
    output wire [1:0]             st_wr_en,
    output wire [ACC_BANKS-1:0]   lwr_en,

    // test access, streaming-operand SRAM: both banks of one address
    input  wire                 tb_opb_wr,
    input  wire                 tb_opb_rd,
    input  wire                 tb_opb_buf,
    input  wire [OPB_ADDRW-1:0] tb_opb_addr,
    input  wire [31:0]          tb_opb_wdata,
    output wire [1:0][31:0]     tb_opb_rdata, // one cycle after tb_opb_rd

    // test access, accumulator: all banks of one address
    input  wire                       tb_acc_wr,
    input  wire                       tb_acc_rd,
    input  wire                       tb_acc_half,
    input  wire [ACC_ADDRW-1:0]       tb_acc_addr,
    input  wire [31:0]                tb_acc_wdata,
    output wire [ACC_BANKS-1:0][31:0] tb_acc_rdata, // one cycle after tb_acc_rd

    // test access, recorded stationary words
    input  wire                    tb_st_clear,
    input  wire [31:0]             tb_st_wdata,
    input  wire                    tb_st_set,
    input  wire [ST_VECW-1:0]      tb_st_vec,
    input  wire [DTCU_KW_BITS-1:0] tb_st_kw,
    output wire [31:0]             tb_st_rdata,
    output wire                    tb_st_stray, // a write named a vector the array does not have

    // where an element lives: streaming word (x, kw), accumulator element (m, n)
    input  wire [DTCU_N_BITS-1:0]  tb_map_x,
    input  wire [DTCU_KW_BITS-1:0] tb_map_kw,
    output wire                    tb_map_opb_bank,
    output wire [OPB_ADDRW-1:0]    tb_map_opb_addr,
    input  wire [DTCU_M_BITS-1:0]  tb_map_m,
    input  wire [DTCU_N_BITS-1:0]  tb_map_n,
    output wire [BANK_BITS-1:0]    tb_map_acc_bank,
    output wire [ACC_ADDRW-1:0]    tb_map_acc_addr
);
    localparam STATIONARY_A = (ENGINE == DTCU_ENGINE_CLUSTER) ? 1 : 0;
    localparam HAS_D_PORT   = (ENGINE == DTCU_ENGINE_SOCKET) ? 1 : 0;
    localparam N_MAX_LOG2   = `CLOG2(TILE_N_MAX);

    ///////////////////////////////////////////////////////////////////////////
    // Load path

    dtcu_ld_kick_t ld_kick;
    always @(*) begin
        ld_kick.buf_sel   = ld_buf_sel;
        ld_kick.half      = ld_half;
        ld_kick.first_k   = ld_first_k;
        ld_kick.zero_acc  = ld_zero_acc;
        ld_kick.ptrA      = ld_ptrA;
        ld_kick.ptrB      = ld_ptrB;
        ld_kick.ptrC      = ld_ptrC;
        ld_kick.ldmA      = ld_ldmA;
        ld_kick.ldmB      = ld_ldmB;
        ld_kick.ldmC      = ld_ldmC;
        ld_kick.m0        = ld_m0;
        ld_kick.n0        = ld_n0;
        ld_kick.k_idx     = ld_k_idx;
        ld_kick.m_valid   = ld_m_valid;
        ld_kick.n_valid   = ld_n_valid;
        ld_kick.k_valid   = ld_k_valid;
        ld_kick.k_partial = ld_k_partial;
    end

    wire                       ag_valid, ag_ready;
    wire [DTCU_LINE_AW-1:0]    ag_line;
    dtcu_lmeta_t               ag_meta;
    dtcu_fill_ctx_t            fk;
    dtcu_lmeta_t               opl_meta, acl_meta;
    wire [DTCU_LINE_DATAW-1:0] opl_data, acl_data;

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

    wire                                opb_wr_buf;
    wire [1:0][OPB_ADDRW-1:0]           opb_wr_addr;
    wire [1:0][31:0]                    opb_wr_data;
    wire                                st_wr_set;
    wire [1:0][DTCU_N_BITS-1:0]         st_wr_vec;
    wire [1:0][DTCU_KW_BITS-1:0]        st_wr_kw;
    wire [1:0][31:0]                    st_wr_data;
    wire                                lwr_half;
    wire [ACC_BANKS-1:0][ACC_ADDRW-1:0] lwr_addr;
    wire [ACC_BANKS-1:0][31:0]          lwr_data;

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

    assign fk_buf_sel   = fk.buf_sel;
    assign fk_half      = fk.half;
    assign fk_k_valid   = fk.k_valid;
    assign fk_k_partial = fk.k_partial;
    assign fk_n_valid   = fk.n_valid;
    assign fk_gap_a     = fk.gap_a;
    assign fk_gap_b     = fk.gap_b;
    assign fk_gap_c     = fk.gap_c;

    ///////////////////////////////////////////////////////////////////////////
    // Streaming-operand buffer: written by the fill or by the test port

    VX_dtcu_opbuf #(
        .DEPTH (OPB_DEPTH)
    ) opbuf (
        .clk     (clk),
        .reset   (reset),
        .wr_en   (tb_opb_wr ? 2'b11 : opb_wr_en),
        .wr_buf  (tb_opb_wr ? tb_opb_buf : opb_wr_buf),
        .wr_addr (tb_opb_wr ? {2{tb_opb_addr}} : opb_wr_addr),
        .wr_data (tb_opb_wr ? {2{tb_opb_wdata}} : opb_wr_data),
        .rd_en   ({2{tb_opb_rd}}),
        .rd_buf  (tb_opb_buf),
        .rd_addr ({2{tb_opb_addr}}),
        .rd_data (tb_opb_rdata)
    );

    assign tb_map_opb_bank = dtcu_strm_bank(STATIONARY_A, tb_map_x, tb_map_kw);
    assign tb_map_opb_addr = OPB_ADDRW'(dtcu_strm_addr(STATIONARY_A, N_MAX_LOG2, tb_map_x, tb_map_kw));

    ///////////////////////////////////////////////////////////////////////////
    // Accumulator: written by the fill or by the test port, read by the test
    // port; the array ports are idle

    wire [ACC_BANKS-1:0][31:0] acc_cmp_rd_data;
    wire [1:0]                 acc_wr_pending;
    `UNUSED_VAR ({acc_cmp_rd_data, acc_wr_pending})

    VX_dtcu_acc #(
        .NUM_BANKS (ACC_BANKS),
        .DEPTH     (ACC_DEPTH)
    ) acc (
        .clk         (clk),
        .reset       (reset),
        .cmp_rd_en   ('0),
        .cmp_rd_half (1'b0),
        .cmp_rd_addr ('0),
        .cmp_rd_data (acc_cmp_rd_data),
        .cmp_wr_en   ('0),
        .cmp_wr_half (1'b0),
        .cmp_wr_addr ('0),
        .cmp_wr_data ('0),
        .lrd_en      ({ACC_BANKS{tb_acc_rd}}),
        .lrd_half    (tb_acc_half),
        .lrd_addr    ({ACC_BANKS{tb_acc_addr}}),
        .lrd_data    (tb_acc_rdata),
        .lwr_en      (tb_acc_wr ? {ACC_BANKS{1'b1}} : lwr_en),
        .lwr_half    (tb_acc_wr ? tb_acc_half : lwr_half),
        .lwr_addr    (tb_acc_wr ? {ACC_BANKS{tb_acc_addr}} : lwr_addr),
        .lwr_data    (tb_acc_wr ? {ACC_BANKS{tb_acc_wdata}} : lwr_data),
        .wr_pending  (acc_wr_pending)
    );

    assign tb_map_acc_bank = BANK_BITS'(dtcu_acc_bank(STATIONARY_A, tb_map_m, tb_map_n));
    assign tb_map_acc_addr = ACC_ADDRW'(dtcu_acc_addr(STATIONARY_A, tb_map_m, tb_map_n));

    ///////////////////////////////////////////////////////////////////////////
    // Stationary operand words as the fill writes them, kept by (set, vector,
    // K word); a write to a vector the array does not have sets a sticky flag

    localparam ST_IDXW = 1 + ST_VECW + DTCU_KW_BITS;

    reg [31:0] st_rec [0:(1 << ST_IDXW)-1];
    reg        st_stray_r;

    always @(posedge clk) begin
        if (tb_st_clear) begin
            for (integer i = 0; i < (1 << ST_IDXW); ++i) begin
                st_rec[i] <= tb_st_wdata;
            end
            st_stray_r <= 0;
        end else begin
            for (integer w = 0; w < 2; ++w) begin
                if (st_wr_en[w]) begin
                    st_rec[{st_wr_set, st_wr_vec[w][ST_VECW-1:0], st_wr_kw[w]}] <= st_wr_data[w];
                    if (st_wr_vec[w] >= DTCU_N_BITS'(ST_VECS)) begin
                        st_stray_r <= 1;
                    end
                end
            end
        end
    end

    assign tb_st_rdata = st_rec[{tb_st_set, tb_st_vec, tb_st_kw}];
    assign tb_st_stray = st_stray_r;

endmodule
