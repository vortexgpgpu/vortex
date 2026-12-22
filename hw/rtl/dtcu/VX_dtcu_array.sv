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

// DTCU compute array: NUM_PE FEDP cells running in lockstep.
//
// One operand (the "stationary" one) sits in registers next to each PE for a
// whole K tile: every PE holds DTCU_PE_VECS vectors of 8 words, in two sets so
// the next K tile can be loaded while the current one computes. The other
// operand (the "streaming" one) is read from the operand SRAM, two words per
// cycle, and broadcast to all PEs.
//   STATIONARY_A = 0 (socket):  PE p holds B columns 4p..4p+3, A rows stream.
//   STATIONARY_A = 1 (cluster): PE p holds A rows    4p..4p+3, B columns stream.
//
// Work is cut into 16-cycle groups of 8 output elements per PE (2 streaming
// vectors x 4 stationary vectors). An element needs two chained FEDPs (K words
// 0-3, then 4-7 with the first result as the addend). The first FEDP of all 8
// elements runs in cycles 0-7 and the second in cycles 8-15, so the chain never
// waits for the 5-cycle FEDP path. A K tile of G groups takes exactly 16*G
// cycles, and consecutive K tiles follow each other without a gap.
//
// Pipeline, relative to the control stage P:
//   P     operand SRAM read (cycles 0,1 of each 4-cycle chunk slot)
//   P+2   accumulator read (first FEDP of an element)
//   P+3   operand select: streaming chunk, stationary entry, addend
//   P+4   FEDP input
//   P+8   FEDP result: first result -> 3-stage delay, second -> accumulator

module VX_dtcu_array import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter STATIONARY_A = 0,
    parameter NUM_PE       = 4,
    parameter TILE_M       = 32,
    parameter TILE_N_MAX   = 16,
    parameter ACC_BANKS    = 4,
    parameter OPB_ADDRW    = 7,
    parameter ACC_ADDRW    = 7
) (
    input wire clk,
    input wire reset,

    // K-tile kick. Accepted when the array is idle or in the last control
    // cycle of the running K tile (then the next one follows seamlessly).
    input  wire                     start_valid,
    output wire                     start_ready,
    input  wire                     start_buf,      // operand buffer and stationary set
    input  wire                     start_half,     // accumulator half
    input  wire                     start_first_k,  // first K tile of the output tile
    input  wire                     start_zero_acc, // start from 0 instead of C
    input  wire [TCU_FMT_WIDTH-1:0] start_fmt_s,
    input  wire [DTCU_N_BITS-1:0]   start_tile_n,   // cluster tile width (16..TILE_N_MAX)
    input  wire [DTCU_M_BITS-1:0]   start_m_valid,  // rows inside the matrix
    input  wire [DTCU_N_BITS-1:0]   start_n_valid,  // columns inside the matrix
    input  wire [3:0]               start_k_valid,  // K words inside the matrix (1..8)

    // stationary operand write, two words per cycle
    input wire [1:0]                  st_wr_en,
    input wire                        st_wr_set,
    input wire [1:0][DTCU_N_BITS-1:0] st_wr_vec, // B column (socket) or A row (cluster)
    input wire [1:0][DTCU_KW_BITS-1:0] st_wr_kw,
    input wire [1:0][31:0]            st_wr_data,

    // streaming operand read
    output wire [1:0]                 opb_rd_en,
    output wire                       opb_rd_buf,
    output wire [1:0][OPB_ADDRW-1:0]  opb_rd_addr,
    input  wire [1:0][31:0]           opb_rd_data,

    // accumulator
    output wire [ACC_BANKS-1:0]                acc_rd_en,
    output wire                                acc_rd_half,
    output wire [ACC_BANKS-1:0][ACC_ADDRW-1:0] acc_rd_addr,
    input  wire [ACC_BANKS-1:0][31:0]          acc_rd_data,
    output wire [ACC_BANKS-1:0]                acc_wr_en,
    output wire                                acc_wr_half,
    output wire [ACC_BANKS-1:0][ACC_ADDRW-1:0] acc_wr_addr,
    output wire [ACC_BANKS-1:0][31:0]          acc_wr_data,

    // status
    output wire ktile_done, // last result of a K tile handed to the accumulator
    output wire busy,       // a K tile is in the control stage or in the pipeline
    output wire fedp_fire   // NUM_PE FEDP operations start this cycle
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam FEDP_N       = DTCU_FEDP_K;
    localparam FEDP_LATENCY = 4;
    localparam N_MAX_LOG2   = `CLOG2(TILE_N_MAX);
    localparam PE_BITS      = `CLOG2(NUM_PE);
    localparam BANK_BITS    = `CLOG2(ACC_BANKS);
    localparam GROUPS_MAX   = (STATIONARY_A != 0) ? (TILE_N_MAX / DTCU_GROUP_STRM)
                                                  : (TILE_M / DTCU_GROUP_STRM);
    localparam GRP_BITS     = `CLOG2(GROUPS_MAX);

    // pipeline stage numbers relative to P
    localparam ST_CAP  = 1; // operand SRAM data
    localparam ST_ACC  = 2; // accumulator read
    localparam ST_SEL  = 3; // operand select
    localparam ST_FIN  = 4; // FEDP input
    localparam ST_OUT  = ST_FIN + FEDP_LATENCY;
    localparam MID_DLY = 8 - (ST_OUT - ST_SEL); // first result waits for its second FEDP

    `STATIC_ASSERT (DTCU_FEDP_CHAIN == 2, ("the array schedule assumes two FEDPs per element (TCU_TC_K = 4)"))
    `STATIC_ASSERT (ACC_BANKS == NUM_PE, ("one accumulator bank per PE"))
    `STATIC_ASSERT (MID_DLY >= 2, ("FEDP path too long for a group of 8 elements"))
    `STATIC_ASSERT (((STATIONARY_A != 0) ? TILE_M : TILE_N_MAX) == NUM_PE * DTCU_PE_VECS, ("stationary operand does not fit the PE registers"))

    ///////////////////////////////////////////////////////////////////////////
    // Stage P: control

    typedef struct packed {
        logic                     valid;
        logic [DTCU_N_BITS-1:0]   x;        // streaming vector: A row (socket) or B column (cluster)
        logic [1:0]               v;        // stationary vector inside the PE
        logic                     h;        // 0: K words 0-3, 1: K words 4-7
        logic                     opb_rd;   // operand SRAM read issued in P
        logic                     opb_pair; // 0: words 0,1 of the chunk, 1: words 2,3
        logic                     opb_sel;  // bank swap of the swizzle
        logic                     buf_sel;
        logic                     half;
        logic                     first_k;
        logic                     zero_acc;
        logic [TCU_FMT_WIDTH-1:0] fmt_s;
        logic                     x_oor;    // streaming vector outside the matrix
        logic [DTCU_N_BITS-1:0]   s_valid;  // stationary vectors inside the matrix
        logic [3:0]               k_valid;
        logic                     last;     // last element of the K tile
    } meta_t;

    reg                     p_valid;
    reg [GRP_BITS-1:0]      p_grp;
    reg [3:0]               p_cyc;
    reg [GRP_BITS-1:0]      p_last_grp;
    reg                     p_buf, p_half, p_first_k, p_zero_acc;
    reg [TCU_FMT_WIDTH-1:0] p_fmt_s;
    reg [DTCU_N_BITS-1:0]   p_x_valid, p_s_valid;
    reg [3:0]               p_k_valid;

    wire p_last_cycle = p_valid && (p_grp == p_last_grp) && (p_cyc == 4'd15);

    assign start_ready = ~p_valid || p_last_cycle;
    wire start_fire = start_valid && start_ready;

    // groups in this K tile: the streaming dimension, two vectors per group
    wire [DTCU_N_BITS-1:0] start_strm_len = (STATIONARY_A != 0) ? start_tile_n : DTCU_N_BITS'(TILE_M);
    wire [GRP_BITS-1:0]    start_last_grp = GRP_BITS'(start_strm_len >> 1) - GRP_BITS'(1);

    always @(posedge clk) begin
        if (reset) begin
            p_valid <= 0;
        end else begin
            if (start_fire) begin
                p_valid <= 1;
            end else if (p_last_cycle) begin
                p_valid <= 0;
            end
        end
        if (start_fire) begin
            p_grp      <= '0;
            p_cyc      <= '0;
            p_last_grp <= start_last_grp;
            p_buf      <= start_buf;
            p_half     <= start_half;
            p_first_k  <= start_first_k;
            p_zero_acc <= start_zero_acc;
            p_fmt_s    <= start_fmt_s;
            p_x_valid  <= (STATIONARY_A != 0) ? start_n_valid : DTCU_N_BITS'(start_m_valid);
            p_s_valid  <= (STATIONARY_A != 0) ? DTCU_N_BITS'(start_m_valid) : start_n_valid;
            p_k_valid  <= start_k_valid;
        end else if (p_valid) begin
            p_cyc <= p_cyc + 4'd1;
            if (p_cyc == 4'd15) begin
                p_grp <= p_grp + GRP_BITS'(1);
            end
        end
    end

    // element in the control stage: x = 2*group + cyc[2], v = cyc[1:0], h = cyc[3]
    wire [DTCU_N_BITS-1:0] p_x = (DTCU_N_BITS'(p_grp) << 1) | DTCU_N_BITS'(p_cyc[2]);
    wire p_x_oor = (p_x >= p_x_valid);

    meta_t meta_p;
    always @(*) begin
        meta_p.valid    = p_valid;
        meta_p.x        = p_x;
        meta_p.v        = p_cyc[1:0];
        meta_p.h        = p_cyc[3];
        meta_p.opb_rd   = p_valid && ~p_cyc[1] && ~p_x_oor;
        meta_p.opb_pair = p_cyc[0];
        meta_p.opb_sel  = (STATIONARY_A != 0) ? p_x[0] : p_x[1];
        meta_p.buf_sel  = p_buf;
        meta_p.half     = p_half;
        meta_p.first_k  = p_first_k;
        meta_p.zero_acc = p_zero_acc;
        meta_p.fmt_s    = p_fmt_s;
        meta_p.x_oor    = p_x_oor;
        meta_p.s_valid  = p_s_valid;
        meta_p.k_valid  = p_k_valid;
        meta_p.last     = p_last_cycle;
    end

    // metadata travels with the element: meta[i] is stage P+i
    meta_t meta [1:ST_OUT];
    always @(posedge clk) begin
        meta[1] <= meta_p;
        for (integer i = 2; i <= ST_OUT; ++i) begin
            meta[i] <= meta[i-1];
        end
        // only the valid bits need a reset
        if (reset) begin
            for (integer i = 1; i <= ST_OUT; ++i) begin
                meta[i].valid <= 0;
            end
        end
    end

    wire [ST_OUT:1] meta_valids;
    for (genvar i = 1; i <= ST_OUT; ++i) begin : g_meta_valids
        assign meta_valids[i] = meta[i].valid;
    end

    assign busy      = p_valid || (| meta_valids);
    assign fedp_fire = meta[ST_FIN].valid;

    ///////////////////////////////////////////////////////////////////////////
    // Stage P: streaming operand read. A 4-word chunk (one FEDP input) is read
    // as two pairs in cycles 0 and 1 of its 4-cycle slot; each pair takes one
    // word from each bank. Bank b returns chunk word 2*pair + (b ^ sel).

    for (genvar b = 0; b < 2; ++b) begin : g_opb_rd
        wire [DTCU_KW_BITS-1:0] kw = {meta_p.h, meta_p.opb_pair, 1'(b) ^ meta_p.opb_sel};
        assign opb_rd_en[b]   = meta_p.opb_rd;
        assign opb_rd_addr[b] = OPB_ADDRW'(dtcu_strm_addr(STATIONARY_A, N_MAX_LOG2, meta_p.x, kw));
    end
    assign opb_rd_buf = meta_p.buf_sel;

    // capture (stage P+1): pair 0 into a holding register, pair 1 completes the chunk
    reg [1:0][31:0]        strm_pair0;
    reg [FEDP_N-1:0][31:0] strm_chunk; // valid in stage P+3 of its 4-cycle slot

    always @(posedge clk) begin
        if (meta[ST_CAP].opb_rd) begin
            if (~meta[ST_CAP].opb_pair) begin
                strm_pair0[1'b0 ^ meta[ST_CAP].opb_sel] <= opb_rd_data[0];
                strm_pair0[1'b1 ^ meta[ST_CAP].opb_sel] <= opb_rd_data[1];
            end else begin
                strm_chunk[1:0] <= strm_pair0;
                strm_chunk[{1'b1, 1'b0 ^ meta[ST_CAP].opb_sel}] <= opb_rd_data[0];
                strm_chunk[{1'b1, 1'b1 ^ meta[ST_CAP].opb_sel}] <= opb_rd_data[1];
            end
        end
    end

    ///////////////////////////////////////////////////////////////////////////
    // Stationary operand registers: [set][PE][entry = {vector, half}][word]

    reg [FEDP_N-1:0][31:0] st_regs [0:1][0:NUM_PE-1][0:7];

    always @(posedge clk) begin
        for (integer w = 0; w < 2; ++w) begin
            if (st_wr_en[w]) begin
                st_regs[st_wr_set][st_wr_vec[w][2 +: PE_BITS]][{st_wr_vec[w][1:0], st_wr_kw[w][2]}][st_wr_kw[w][1:0]] <= st_wr_data[w];
            end
        end
    end

    for (genvar w = 0; w < 2; ++w) begin : g_st_wr_unused
        `UNUSED_VAR (st_wr_vec[w][DTCU_N_BITS-1 : 2 + PE_BITS])
    end

    ///////////////////////////////////////////////////////////////////////////
    // Element coordinates per PE and the accumulator bank map.
    //   socket:  m = x,        n = 4p + v
    //   cluster: m = 4p + v,   n = x

    /* verilator lint_off UNUSED */
    function automatic logic [DTCU_M_BITS-1:0] elem_m (input integer p, input meta_t t);
        return (STATIONARY_A != 0) ? DTCU_M_BITS'(p * DTCU_PE_VECS + 32'(t.v)) : DTCU_M_BITS'(t.x);
    endfunction

    function automatic logic [DTCU_N_BITS-1:0] elem_n (input integer p, input meta_t t);
        return (STATIONARY_A != 0) ? t.x : DTCU_N_BITS'(p * DTCU_PE_VECS + 32'(t.v));
    endfunction

    function automatic logic [BANK_BITS-1:0] elem_bank (input integer p, input meta_t t);
        return BANK_BITS'(dtcu_acc_bank(STATIONARY_A, elem_m(p, t), elem_n(p, t)));
    endfunction

    function automatic logic [ACC_ADDRW-1:0] elem_addr (input integer p, input meta_t t);
        return ACC_ADDRW'(dtcu_acc_addr(STATIONARY_A, elem_m(p, t), elem_n(p, t)));
    endfunction
    /* verilator lint_on UNUSED */

    ///////////////////////////////////////////////////////////////////////////
    // Stage P+2: accumulator read for the first FEDP of an element

    wire acc_rd_fire = meta[ST_ACC].valid && ~meta[ST_ACC].h;

    reg [ACC_BANKS-1:0]                acc_rd_en_w;
    reg [ACC_BANKS-1:0][ACC_ADDRW-1:0] acc_rd_addr_w;
    always @(*) begin
        acc_rd_en_w   = '0;
        acc_rd_addr_w = 'x;
        for (integer p = 0; p < NUM_PE; ++p) begin
            acc_rd_en_w[elem_bank(p, meta[ST_ACC])]   = acc_rd_fire;
            acc_rd_addr_w[elem_bank(p, meta[ST_ACC])] = elem_addr(p, meta[ST_ACC]);
        end
    end
    assign acc_rd_en   = acc_rd_en_w;
    assign acc_rd_addr = acc_rd_addr_w;
    assign acc_rd_half = meta[ST_ACC].half;

    ///////////////////////////////////////////////////////////////////////////
    // Stages P+3 .. P+8 per PE

    wire [NUM_PE-1:0][31:0] pe_d_val;

    // K words beyond the matrix are zero in both operands (SimX zero-fills A and
    // B; masking one side only would let a stale Inf produce 0 * Inf = NaN)
    wire [FEDP_N-1:0] sel_kmask;
    for (genvar z = 0; z < FEDP_N; ++z) begin : g_kmask
        wire [3:0] kw = {1'b0, meta[ST_SEL].h, 2'(z)};
        assign sel_kmask[z] = (kw < meta[ST_SEL].k_valid);
    end

    for (genvar p = 0; p < NUM_PE; ++p) begin : g_pe

        wire [DTCU_N_BITS-1:0] st_index = DTCU_N_BITS'(p * DTCU_PE_VECS) + DTCU_N_BITS'(meta[ST_SEL].v);
        wire st_oor = (st_index >= meta[ST_SEL].s_valid);

        wire [FEDP_N-1:0][31:0] st_entry = st_regs[meta[ST_SEL].buf_sel][p][{meta[ST_SEL].v, meta[ST_SEL].h}];

        wire [FEDP_N-1:0][31:0] strm_m, stat_m;
        for (genvar z = 0; z < FEDP_N; ++z) begin : g_mask
            assign strm_m[z] = (sel_kmask[z] && ~meta[ST_SEL].x_oor) ? strm_chunk[z] : 32'd0;
            assign stat_m[z] = (sel_kmask[z] && ~st_oor)             ? st_entry[z]   : 32'd0;
        end

        // first result of each element waits MID_DLY cycles for its second FEDP
        reg [MID_DLY-1:0][31:0] mid_r;
        always @(posedge clk) begin
            mid_r <= {mid_r[MID_DLY-2:0], pe_d_val[p]};
        end

        // addend: the accumulator (or 0 on the first K tile of a ZERO_ACC tile
        // and for elements outside the matrix), then the first FEDP's result
        wire c_zero = meta[ST_SEL].first_k && (meta[ST_SEL].zero_acc || meta[ST_SEL].x_oor || st_oor);
        wire [31:0] c_acc = acc_rd_data[elem_bank(p, meta[ST_SEL])];
        wire [31:0] c_sel = meta[ST_SEL].h ? mid_r[MID_DLY-1] : (c_zero ? 32'd0 : c_acc);

        wire [FEDP_N-1:0][31:0] a_sel = (STATIONARY_A != 0) ? stat_m : strm_m;
        wire [FEDP_N-1:0][31:0] b_sel = (STATIONARY_A != 0) ? strm_m : stat_m;

        reg [FEDP_N-1:0][31:0] a_r, b_r;
        reg [31:0]             c_r;
        always @(posedge clk) begin
            if (meta[ST_SEL].valid) begin
                a_r <= a_sel;
                b_r <= b_sel;
                c_r <= c_sel;
            end
        end

    `ifdef VX_CFG_TCU_TYPE_DPI
        VX_tcu_fedp_dpi #(
            .INSTANCE_ID (INSTANCE_ID),
            .LATENCY (FEDP_LATENCY),
            .N       (FEDP_N)
        ) fedp (
            .clk    (clk),
            .reset  (reset),
            .enable (1'b1),
            .fmt_s  (meta[ST_FIN].fmt_s),
            .fmt_d  (TCU_FMT_WIDTH'(TCU_FP32_ID)),
            .a_row  (a_r),
            .b_col  (b_r),
            .c_val  (c_r),
            .d_val  (pe_d_val[p])
        );
    `else
        VX_tcu_fedp_tfr #(
            .INSTANCE_ID (INSTANCE_ID),
            .LATENCY   (FEDP_LATENCY),
            .N         (FEDP_N),
            .LANE_MASK (0)
        ) fedp (
            .clk      (clk),
            .reset    (reset),
            .enable   (1'b1),
            .vld_mask ('1),
            .fmt_s    (meta[ST_FIN].fmt_s),
            .fmt_d    (TCU_FMT_WIDTH'(TCU_FP32_ID)),
            .a_row    (a_r),
            .b_col    (b_r),
            .c_val    (c_r),
            .d_val    (pe_d_val[p])
        );
    `endif
    end

    ///////////////////////////////////////////////////////////////////////////
    // Stage P+8: second result goes to the accumulator write queue

    wire acc_wr_fire = meta[ST_OUT].valid && meta[ST_OUT].h;

    reg [ACC_BANKS-1:0]                acc_wr_en_w;
    reg [ACC_BANKS-1:0][ACC_ADDRW-1:0] acc_wr_addr_w;
    reg [ACC_BANKS-1:0][31:0]          acc_wr_data_w;
    always @(*) begin
        acc_wr_en_w   = '0;
        acc_wr_addr_w = 'x;
        acc_wr_data_w = 'x;
        for (integer p = 0; p < NUM_PE; ++p) begin
            acc_wr_en_w[elem_bank(p, meta[ST_OUT])]   = acc_wr_fire;
            acc_wr_addr_w[elem_bank(p, meta[ST_OUT])] = elem_addr(p, meta[ST_OUT]);
            acc_wr_data_w[elem_bank(p, meta[ST_OUT])] = pe_d_val[p];
        end
    end
    assign acc_wr_en   = acc_wr_en_w;
    assign acc_wr_addr = acc_wr_addr_w;
    assign acc_wr_data = acc_wr_data_w;
    assign acc_wr_half = meta[ST_OUT].half;

    assign ktile_done = meta[ST_OUT].valid && meta[ST_OUT].last;

endmodule
