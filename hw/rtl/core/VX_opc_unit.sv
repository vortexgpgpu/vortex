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

module VX_opc_unit import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_BANKS = 4,
    parameter OUT_BUF   = 3
) (
    input wire              clk,
    input wire              reset,
    input gpr_layout_t     gpr_layout,

`ifdef PERF_ENABLE
    output wire [PERF_CTR_BITS-1:0] perf_stalls,
`endif

    VX_writeback_if.slave   writeback_if,
    VX_scoreboard_if.slave  scoreboard_if,
    VX_operands_if.master   operands_if
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam REQ_SEL_WIDTH    = SRC_OPD_WIDTH;
    localparam BANK_SEL_BITS    = `CLOG2(NUM_BANKS);
    localparam BANK_SEL_WIDTH   = `UP(BANK_SEL_BITS);
    localparam BANK_DATA_WIDTH  = `VX_CFG_XLEN * `VX_CFG_SIMD_WIDTH;
    localparam BANK_DATA_SIZE   = BANK_DATA_WIDTH / 8;

    // A warp slot's register set starts at slot * R rows (gpr_layout). R is a
    // multiple of 4, so a register's bank is still its number's low bits.
    localparam GPR_W            = `CLOG2(`VX_CFG_GPR_ROWS);
    localparam BANK_ROWS        = `VX_CFG_GPR_ROWS / NUM_BANKS;
    localparam ROW_W            = `CLOG2(BANK_ROWS);
    localparam BANK_SIZE        = (SIMD_COUNT == 1) ? BANK_ROWS : (SIMD_COUNT << ROW_W);
    `STATIC_ASSERT (NUM_BANKS <= 4, ("register sets are 4-register aligned"))
    localparam BANK_ADDR_WIDTH  = `CLOG2(BANK_SIZE);

    // read ports: the GPR banks, then the uniform file's banks
    localparam NUM_UBANKS       = `VX_CFG_EXT_U_ENABLED ? `VX_CFG_NUM_UREG_BANKS : 0;
    localparam UBANK_SEL_BITS   = `CLOG2(`VX_CFG_NUM_UREG_BANKS);
    localparam UBANK_SEL_WIDTH  = `UP(UBANK_SEL_BITS);
    `STATIC_ASSERT (`VX_CFG_NUM_UREG_BANKS <= 4, ("uniform register sets are 4-register aligned"))
    localparam NUM_RBANKS       = NUM_BANKS + NUM_UBANKS;
    localparam RBANK_SEL_WIDTH  = `UP(`CLOG2(NUM_RBANKS));

    localparam REG_REM_BITS     = NUM_REGS_BITS - BANK_SEL_BITS;

    localparam META_DATAW       = UUID_WIDTH + ISSUE_WIS_W + NCTA_WIDTH + SIMD_IDX_W + `VX_CFG_SIMD_WIDTH + PC_BITS + EX_BITS + INST_OP_BITS + INST_ARGS_BITS + 1 + NUM_XREGS + NUM_REGS_BITS + BYTESEL_BITS + 1 + 1;
    localparam OUT_DATAW        = $bits(operands_t);

    `UNUSED_VAR (writeback_if.data.sop)

    wire [NUM_SRC_OPDS-1:0] src_valid;
    wire [NUM_SRC_OPDS-1:0] req_valid_in, req_ready_in;
    wire [NUM_SRC_OPDS-1:0][REG_REM_BITS-1:0] req_addr_in;
    wire [NUM_SRC_OPDS-1:0][RBANK_SEL_WIDTH-1:0] req_bank_idx;

    wire [NUM_RBANKS-1:0] gpr_rd_valid, gpr_rd_ready;
    wire [NUM_RBANKS-1:0] gpr_rd_valid_st1, gpr_rd_valid_st2;
    wire [NUM_RBANKS-1:0][REG_REM_BITS-1:0] gpr_rd_reg, gpr_rd_reg_st1;
    wire [NUM_BANKS-1:0][`VX_CFG_SIMD_WIDTH-1:0][`VX_CFG_XLEN-1:0] gpr_rd_data_st2;
    wire [`UP(NUM_UBANKS)-1:0][`VX_CFG_XLEN-1:0] ureg_rd_data_st2;
    wire [NUM_RBANKS-1:0][REQ_SEL_WIDTH-1:0] gpr_rd_opd, gpr_rd_opd_st1, gpr_rd_opd_st2;

    wire [`VX_CFG_SIMD_WIDTH-1:0] simd_out;
    wire [SIMD_IDX_W-1:0] simd_pid;
    wire simd_sop, simd_eop;

    wire pipe_ready_in;
    wire pipe_valid_st1, pipe_ready_st1;
    wire pipe_valid_st2, pipe_ready_st2;
    wire [META_DATAW-1:0] pipe_mdata, pipe_mdata_st1, pipe_mdata_st2;

    reg [NUM_SRC_OPDS-1:0][(`VX_CFG_SIMD_WIDTH * `VX_CFG_XLEN)-1:0] opd_buffer_st2, opd_buffer_n_st2;

    reg [NUM_SRC_OPDS-1:0] opd_fetched_st1;

    reg has_collision;
    wire has_collision_st1;

    wire [NUM_SRC_OPDS-1:0][NUM_REGS_BITS-1:0] src_regs;
    assign src_regs = {scoreboard_if.data.rs3, scoreboard_if.data.rs2, scoreboard_if.data.rs1};

    // u0 reads zero and takes no row, so u(n) sits at row n-1 of its warp's
    // uniform set, whose base is 4-aligned: its uniform bank is (n-1)'s low bits.
    for (genvar i = 0; i < NUM_SRC_OPDS; ++i) begin : g_req
        wire                    is_u = `VX_CFG_EXT_U_ENABLED && (get_reg_type(src_regs[i]) == REG_TYPE_U);
        wire [RV_REGS_BITS-1:0] uoff = get_reg_idx(src_regs[i]) - RV_REGS_BITS'(1);
        wire [BANK_SEL_WIDTH-1:0] gbank;
        wire [UBANK_SEL_WIDTH-1:0] ubank;
        if (NUM_BANKS != 1) begin : g_bn
            assign gbank = src_regs[i][BANK_SEL_BITS-1:0];
        end else begin : g_b1
            assign gbank = '0;
        end
        if (UBANK_SEL_BITS != 0) begin : g_ubn
            assign ubank = uoff[UBANK_SEL_WIDTH-1:0];
        end else begin : g_ub1
            assign ubank = '0;
        end
        assign req_bank_idx[i] = is_u ? RBANK_SEL_WIDTH'(NUM_BANKS + ubank) : RBANK_SEL_WIDTH'(gbank);
        assign req_addr_in[i]  = is_u ? REG_REM_BITS'(uoff >> UBANK_SEL_BITS)
                                      : src_regs[i][NUM_REGS_BITS-1 -: REG_REM_BITS];
        assign src_valid[i] = scoreboard_if.data.used_rs[i] && ~opd_fetched_st1[i]
                           && (is_u ? (get_reg_idx(src_regs[i]) != 0) : (src_regs[i] != 0));
    end

    assign req_valid_in = {NUM_SRC_OPDS{scoreboard_if.valid}} & src_valid;

    VX_stream_xbar #(
        .NUM_INPUTS  (NUM_SRC_OPDS),
        .NUM_OUTPUTS (NUM_RBANKS),
        .DATAW       (REG_REM_BITS),
        .ARBITER     ("P"), // use priority arbiter
        .OUT_BUF     (0)    // no output buffering
    ) req_xbar (
        .clk       (clk),
        .reset     (reset),
        `UNUSED_PIN(collisions),
        .valid_in  (req_valid_in),
        .data_in   (req_addr_in),
        .sel_in    (req_bank_idx),
        .ready_in  (req_ready_in),
        .valid_out (gpr_rd_valid),
        .data_out  (gpr_rd_reg),
        .sel_out   (gpr_rd_opd),
        .ready_out (gpr_rd_ready)
    );

    assign gpr_rd_ready = {NUM_RBANKS{pipe_ready_in}};

    always @(*) begin
        has_collision = 0;
        for (integer i = 0; i < NUM_SRC_OPDS; ++i) begin
            for (integer j = 1; j < (NUM_SRC_OPDS-i); ++j) begin
                has_collision |= src_valid[i]
                              && src_valid[j+i]
                              && (req_bank_idx[i] == req_bank_idx[j+i]);
            end
        end
    end

    wire opd_last_fetch = pipe_ready_in && ~has_collision;

    // simd iterator (skip requests with inactive threads)
    VX_nz_iterator #(
        .DATAW (`VX_CFG_SIMD_WIDTH),
        .N     (SIMD_COUNT)
    ) simd_iter (
        .clk     (clk),
        .reset   (reset),
        .valid_in(scoreboard_if.valid),
        .data_in (scoreboard_if.data.tmask),
        .next    (opd_last_fetch),
        `UNUSED_PIN (valid_out),
        .data_out(simd_out),
        .pid     (simd_pid),
        .sop     (simd_sop),
        .eop     (simd_eop)
    );

    assign pipe_mdata = {
        scoreboard_if.data.uuid,
        scoreboard_if.data.wis,
        scoreboard_if.data.cta_id,
        simd_pid,
        simd_out,
        scoreboard_if.data.PC,
        scoreboard_if.data.wb,
        scoreboard_if.data.wr_xregs,
        scoreboard_if.data.ex_type,
        scoreboard_if.data.op_type,
        scoreboard_if.data.op_args,
        scoreboard_if.data.rd,
        scoreboard_if.data.bytesel,
        simd_sop,
        simd_eop
    };

    assign scoreboard_if.ready = opd_last_fetch && simd_eop;

    wire pipe_fire_st1 = pipe_valid_st1 && pipe_ready_st1;
    wire pipe_fire_st2 = pipe_valid_st2 && pipe_ready_st2;

    // An invalid slot must carry this cycle's gpr_rd_valid (all clear), not a
    // held one: pipe_reg2 loads every pass and stage 2 merges what it carries.
    VX_pipe_buffer #(
        .DATAW     (NUM_RBANKS + META_DATAW + 1 + NUM_RBANKS * (REG_REM_BITS + REQ_SEL_WIDTH)),
        .RESETW    (1),
        .DATA_GATE (0)
    ) pipe_reg1 (
        .clk      (clk),
        .reset    (reset),
        .valid_in (scoreboard_if.valid),
        .ready_in (pipe_ready_in),
        .data_in  ({gpr_rd_valid,     pipe_mdata,     has_collision,     gpr_rd_reg,     gpr_rd_opd}),
        .data_out ({gpr_rd_valid_st1, pipe_mdata_st1, has_collision_st1, gpr_rd_reg_st1, gpr_rd_opd_st1}),
        .valid_out(pipe_valid_st1),
        .ready_out(pipe_ready_st1)
    );

    wire [NUM_SRC_OPDS-1:0] req_fire_in = req_valid_in & req_ready_in;

    always @(posedge clk) begin
        if (reset || opd_last_fetch) begin
            opd_fetched_st1 <= '0;
        end else begin
            opd_fetched_st1 <= opd_fetched_st1 | req_fire_in;
        end
    end

    wire pipe_valid2_st1 = pipe_valid_st1 && ~has_collision_st1;

    // Collision passes enter with valid_in low and still deliver their bank
    // reads to opd_buffer_n_st2, so the data must load on every pass.
    VX_pipe_buffer #(
        .DATAW     (NUM_RBANKS * (1 + REQ_SEL_WIDTH) + META_DATAW),
        .RESETW    (1),
        .DATA_GATE (0)
    ) pipe_reg2 (
        .clk      (clk),
        .reset    (reset),
        .valid_in (pipe_valid2_st1),
        .ready_in (pipe_ready_st1),
        .data_in  ({gpr_rd_valid_st1, gpr_rd_opd_st1, pipe_mdata_st1}),
        .data_out ({gpr_rd_valid_st2, gpr_rd_opd_st2, pipe_mdata_st2}),
        .valid_out(pipe_valid_st2),
        .ready_out(pipe_ready_st2)
    );

    always @(*) begin
        opd_buffer_n_st2 = opd_buffer_st2;
        for (integer b = 0; b < NUM_BANKS; ++b) begin
            if (gpr_rd_valid_st2[b]) begin
                opd_buffer_n_st2[gpr_rd_opd_st2[b]] = gpr_rd_data_st2[b];
            end
        end
        // a uniform source, broadcast to every lane
        for (integer b = 0; b < NUM_UBANKS; ++b) begin
            if (gpr_rd_valid_st2[NUM_BANKS + b]) begin
                opd_buffer_n_st2[gpr_rd_opd_st2[NUM_BANKS + b]] = {`VX_CFG_SIMD_WIDTH{ureg_rd_data_st2[b]}};
            end
        end
    end

    // The operand buffer changes only when a bank read arrives or stage 2 fires.
    wire opd_buffer_upd = reset || pipe_fire_st2 || (| gpr_rd_valid_st2);
    `RUNTIME_ASSERT (opd_buffer_upd || (opd_buffer_n_st2 == opd_buffer_st2),
        ("%t: operand buffer changed without a bank read", $time))
`ifdef ASIC
    wire opd_buffer_clk;
    VX_clockgate opd_buffer_cg (.clk_in (clk), .en (opd_buffer_upd), .clk_out (opd_buffer_clk));
`endif

    always @(posedge `GATED_CLK(clk, opd_buffer_clk)) begin
        if (reset || pipe_fire_st2) begin
            opd_buffer_st2 <= '0;
        end else begin
            opd_buffer_st2 <= opd_buffer_n_st2;
        end
    end

    // warps are dealt round-robin across the collectors: slot = wis / NUM_OPCS
    wire [PER_OPC_NW_W-1:0] wr_slot = PER_OPC_NW_W'(writeback_if.data.wis / `VX_CFG_NUM_OPCS);
    wire [PER_OPC_NW_W-1:0] rd_slot = PER_OPC_NW_W'(pipe_mdata_st1[META_DATAW-UUID_WIDTH-1 -: ISSUE_WIS_W] / `VX_CFG_NUM_OPCS);
    if (PER_OPC_NW_BITS == 0) begin : g_slot_unused
        `UNUSED_VAR ({wr_slot, rd_slot})
    end

    wire wb_is_ureg = (get_reg_type(writeback_if.data.rd) == REG_TYPE_U);

    // The slot bases follow gpr_layout, which changes only when a kernel launches:
    // on ASIC they take a clock edge only when it differs from last cycle's.
`ifdef ASIC
    gpr_layout_t gpr_layout_q;
    always @(posedge clk) begin
        gpr_layout_q <= reset ? '0 : gpr_layout;
    end
    wire slot_base_clk;
    VX_clockgate slot_base_cg (.clk_in (clk), .en (reset || (gpr_layout != gpr_layout_q)), .clk_out (slot_base_clk));
`endif

`ifdef VX_CFG_EXT_U_ENABLE
    // Uniform registers: a warp slot's u1..u(Ru) are the Ru rows from its base
    // (u0 reads zero and takes no row), dealt across the banks like the GPRs.
    localparam UREG_ROWS  = `VX_CFG_UREG_ROWS;
    localparam UREG_W     = `CLOG2(UREG_ROWS);
    localparam UBANK_ROWS = UREG_ROWS / NUM_UBANKS;
    localparam UROW_W     = `UP(`CLOG2(UBANK_ROWS));
    `STATIC_ASSERT ((UREG_ROWS % NUM_UBANKS) == 0, ("uniform rows must fill the banks"))

    reg [PER_OPC_WARPS-1:0][UREG_W-1:0] slot_ubase_r;
    always_ff @(posedge `GATED_CLK(clk, slot_base_clk)) begin
        for (integer i = 0; i < PER_OPC_WARPS; ++i) begin
            slot_ubase_r[i] <= UREG_W'(i * gpr_layout.usize4 * 4);
        end
    end

    // A uniform destination takes the first active lane of the instruction:
    // the lowest lane of the first writeback beat with one.
    reg [`VX_CFG_XLEN-1:0] wb_first_data;
    reg wb_any;
    always @(*) begin
        wb_first_data = '0;
        wb_any = 1'b0;
        for (integer t = `VX_CFG_SIMD_WIDTH-1; t >= 0; --t) begin
            if (writeback_if.data.tmask[t]) begin
                wb_first_data = writeback_if.data.data[t];
                wb_any = 1'b1;
            end
        end
    end
    reg  ureg_seek_r;
    wire ureg_seek = writeback_if.data.sop || ureg_seek_r;
    wire [RV_REGS_BITS-1:0] wb_uidx = get_reg_idx(writeback_if.data.rd);
    always @(posedge clk) begin
        if (reset) begin
            ureg_seek_r <= 1'b1;
        end else if (writeback_if.valid) begin
            ureg_seek_r <= writeback_if.data.eop || (ureg_seek && ~wb_any);
        end
    end

    wire ureg_wr_en = writeback_if.valid && wb_is_ureg && ureg_seek && wb_any && (wb_uidx != '0);
    wire [UREG_W-1:0] ureg_wr_flat = slot_ubase_r[wr_slot] + UREG_W'(wb_uidx) - UREG_W'(1);
    wire [UROW_W-1:0] ureg_wr_row  = UROW_W'(ureg_wr_flat >> UBANK_SEL_BITS);
    wire [UBANK_SEL_WIDTH-1:0] ureg_wr_bank;
    if (UBANK_SEL_BITS != 0) begin : g_ureg_wr_bank_bn
        assign ureg_wr_bank = ureg_wr_flat[UBANK_SEL_WIDTH-1:0];
    end else begin : g_ureg_wr_bank_b1
        assign ureg_wr_bank = '0;
    end
    wire [UROW_W-1:0] ureg_rd_base = UROW_W'(slot_ubase_r[rd_slot] >> UBANK_SEL_BITS);

    for (genvar b = 0; b < NUM_UBANKS; ++b) begin : g_ureg_rams
        VX_dp_ram #(
            .DATAW (`VX_CFG_XLEN),
            .SIZE  (UBANK_ROWS),
         `ifdef GPR_RESET
            .RESET_RAM (1),
         `endif
            .OUT_REG (1),
            .RDW_MODE ("R")
        ) ureg_ram (
            .clk   (clk),
            .reset (reset),
            .read  (pipe_fire_st1 && gpr_rd_valid_st1[NUM_BANKS + b]),
            .wren  (1'b1),
            .write (ureg_wr_en && (ureg_wr_bank == UBANK_SEL_WIDTH'(b))),
            .waddr (ureg_wr_row),
            .wdata (wb_first_data),
            .raddr (ureg_rd_base + UROW_W'(gpr_rd_reg_st1[NUM_BANKS + b])),
            .rdata (ureg_rd_data_st2[b])
        );
    end
`else
    assign ureg_rd_data_st2 = '0;
    `UNUSED_VAR (ureg_rd_data_st2)
`endif

    // register-set base per warp slot, in registers
    reg [PER_OPC_WARPS-1:0][GPR_W-1:0] slot_base_r;
    always_ff @(posedge `GATED_CLK(clk, slot_base_clk)) begin
        for (integer i = 0; i < PER_OPC_WARPS; ++i) begin
            slot_base_r[i] <= GPR_W'(i * gpr_layout.size4 * 4);
        end
    end

    // bank row of x register num in a slot: the bank holds every NUM_BANKS-th
    // register, so the row is the set base over NUM_BANKS plus the number's
    // upper bits. The type bit above them (U) is not part of the row.
    `IGNORE_UNUSED_BEGIN
    function automatic logic [ROW_W-1:0] gpr_row(input logic [PER_OPC_NW_W-1:0] slot,
                                                 input logic [REG_REM_BITS-1:0] reg_rem);
        return ROW_W'(slot_base_r[slot] >> BANK_SEL_BITS) + ROW_W'(reg_rem[RV_REGS_BITS-BANK_SEL_BITS-1:0]);
    endfunction
    `IGNORE_UNUSED_END

    wire [ROW_W-1:0] gpr_wr_row = gpr_row(wr_slot, writeback_if.data.rd[NUM_REGS_BITS-1 -: REG_REM_BITS]);
    wire [BANK_ADDR_WIDTH-1:0] gpr_wr_addr;
    if (SIMD_COUNT != 1) begin : g_gpr_wr_addr_sid
        assign gpr_wr_addr = {writeback_if.data.sid, gpr_wr_row};
    end else begin : g_gpr_wr_addr
        assign gpr_wr_addr = gpr_wr_row;
    end

    wire [BANK_SEL_WIDTH-1:0] gpr_wr_bank_idx;
    if (NUM_BANKS != 1) begin : g_gpr_wr_bank_idx_bn
        assign gpr_wr_bank_idx = writeback_if.data.rd[BANK_SEL_BITS-1:0];
    end else begin : g_gpr_wr_bank_idx_b1
        assign gpr_wr_bank_idx = '0;
    end

    wire [BANK_DATA_SIZE-1:0] gpr_wr_byteen;
    for (genvar i = 0; i < `VX_CFG_SIMD_WIDTH; ++i) begin : g_gpr_wr_byteen
        assign gpr_wr_byteen[i*XLENB+:XLENB] = writeback_if.data.byteen[i];
    end


`ifdef WB_GROUP_ENABLE
    // A register group's result comes in phases. Its words are numbered thread-major
    // across the SIMD slice, word k of thread u being word u * N + k
    // (N = 2^count registers), and a phase brings SIMD_WIDTH slots of XLEN bits:
    // the slot of word F sits on lane (F / RPS) % SIMD_WIDTH of phase
    // F / (RPS * SIMD_WIDTH), RPS words to a slot. Register rd + k of the
    // group, rd aligned to N, is in bank (rd + k) % NUM_BANKS, so each bank
    // writes its thread's word from a fixed lane of the phase that holds it,
    // sign-extended at XLEN 64 (Zfinx), and the other banks keep their rows.
    localparam RPS = XLENB / 4;
    `STATIC_ASSERT (NUM_BANKS >= 4, ("a register group's 4 registers need 4 GPR banks"))
    wire [WB_CNT_BITS-1:0]   wb_cnt   = writeback_if.data.grp[WB_CNT_BITS-1:0];
    wire [WB_PHASE_BITS-1:0] wb_phase = writeback_if.data.grp[WB_CNT_BITS +: WB_PHASE_BITS];
    wire [1:0] wb_grp_mask = (wb_cnt == 2) ? 2'b11 : ((wb_cnt == 1) ? 2'b01 : 2'b00);
    wire [NUM_BANKS-1:0] gpr_wr_valid;
    wire [NUM_BANKS-1:0][BANK_DATA_SIZE-1:0] gpr_wr_byteen_b;
    wire [NUM_BANKS-1:0][`VX_CFG_SIMD_WIDTH-1:0][`VX_CFG_XLEN-1:0] gpr_wr_data_b;
    for (genvar b = 0; b < NUM_BANKS; ++b) begin : g_gpr_wr
        wire [BANK_SEL_BITS-1:0] bank_off = BANK_SEL_BITS'(b) ^ writeback_if.data.rd[BANK_SEL_BITS-1:0];
        assign gpr_wr_valid[b] = writeback_if.valid
                              && ((bank_off & ~BANK_SEL_BITS'(wb_grp_mask)) == '0);
        for (genvar u = 0; u < `VX_CFG_SIMD_WIDTH; ++u) begin : g_lanes
            // the word, its lane and its phase, for 2 and 4 registers
            localparam F2 = u * 2 + (b % 2);
            localparam F4 = u * 4 + (b % 4);
            localparam L2 = (F2 / RPS) % `VX_CFG_SIMD_WIDTH;
            localparam L4 = (F4 / RPS) % `VX_CFG_SIMD_WIDTH;
            localparam P2 = F2 / (RPS * `VX_CFG_SIMD_WIDTH);
            localparam P4 = F4 / (RPS * `VX_CFG_SIMD_WIDTH);
            wire [31:0] word2 = writeback_if.data.data[L2][32 * (F2 % RPS) +: 32];
            wire [31:0] word4 = writeback_if.data.data[L4][32 * (F4 % RPS) +: 32];
            wire in_phase2 = (wb_phase == WB_PHASE_BITS'(P2));
            wire in_phase4 = (wb_phase == WB_PHASE_BITS'(P4));
            wire [`VX_CFG_XLEN-1:0] box2, box4;
            // Zfinx: a word lands in its x register sign-extended
            assign box2 = `VX_CFG_XLEN'(signed'(word2));
            assign box4 = `VX_CFG_XLEN'(signed'(word4));
            reg [`VX_CFG_XLEN-1:0] wdata;
            reg [XLENB-1:0]        wbyteen;
            always @(*) begin
                case (wb_cnt)
                2: begin
                    wdata   = box4;
                    wbyteen = in_phase4 ? writeback_if.data.byteen[L4] : '0;
                end
                1: begin
                    wdata   = box2;
                    wbyteen = in_phase2 ? writeback_if.data.byteen[L2] : '0;
                end
                default: begin
                    wdata   = writeback_if.data.data[u];
                    wbyteen = writeback_if.data.byteen[u];
                end
                endcase
            end
            assign gpr_wr_data_b[b][u] = wdata;
            assign gpr_wr_byteen_b[b][u*XLENB +: XLENB] = wbyteen;
        end
    end
    `RUNTIME_ASSERT(~writeback_if.valid || ((writeback_if.data.rd[1:0] & wb_grp_mask) == '0),
        ("%t: *** %s misaligned register group: rd=%0d, count=%0d", $time, INSTANCE_ID,
            writeback_if.data.rd, wb_cnt))
    `UNUSED_VAR ({gpr_wr_bank_idx, gpr_wr_byteen})
`endif

    // GPR banks
    for (genvar b = 0; b < NUM_BANKS; ++b) begin : g_gpr_rams
        wire gpr_wr_enabled;
        wire [BANK_DATA_SIZE-1:0] gpr_wr_byteen_bank;
        wire [`VX_CFG_SIMD_WIDTH-1:0][`VX_CFG_XLEN-1:0] gpr_wr_data_bank;
    `ifdef WB_GROUP_ENABLE
        // a register group writes every bank
        assign gpr_wr_enabled     = gpr_wr_valid[b] && ~wb_is_ureg;
        assign gpr_wr_byteen_bank = gpr_wr_byteen_b[b];
        assign gpr_wr_data_bank   = gpr_wr_data_b[b];
    `else
        if (BANK_SEL_BITS != 0) begin : g_gpr_wr_enabled_bn
            assign gpr_wr_enabled = writeback_if.valid && ~wb_is_ureg && (gpr_wr_bank_idx == BANK_SEL_BITS'(b));
        end else begin : g_gpr_wr_enabled_b1
            assign gpr_wr_enabled = writeback_if.valid && ~wb_is_ureg;
        end
        assign gpr_wr_byteen_bank = gpr_wr_byteen;
        assign gpr_wr_data_bank   = writeback_if.data.data;
    `endif

        wire [ROW_W-1:0] gpr_rd_row = gpr_row(rd_slot, gpr_rd_reg_st1[b]);
        wire [BANK_ADDR_WIDTH-1:0] gpr_rd_addr;
        if (SIMD_COUNT != 1) begin : g_gpr_rd_addr_sid
            // pipe_mdata packs {uuid, wis, cta_id, simd_pid, ...}; skip uuid+wis+cta_id
            // to extract simd_pid, which must match writeback_if.data.sid on the write path.
            assign gpr_rd_addr = {pipe_mdata_st1[META_DATAW-UUID_WIDTH-ISSUE_WIS_W-NCTA_WIDTH-1 -: SIMD_IDX_W], gpr_rd_row};
        end else begin : g_gpr_rd_addr
            assign gpr_rd_addr = gpr_rd_row;
        end

        VX_dp_ram #(
            .DATAW (BANK_DATA_WIDTH),
            .SIZE  (BANK_SIZE),
            .WRENW (BANK_DATA_SIZE),
         `ifdef GPR_RESET
            .RESET_RAM (1),
         `endif
            .OUT_REG (1),
            .RDW_MODE ("R")
        ) gpr_ram (
            .clk   (clk),
            .reset (reset),
            .read  (pipe_fire_st1 && gpr_rd_valid_st1[b]),
            .wren  (gpr_wr_byteen_bank),
            .write (gpr_wr_enabled),
            .waddr (gpr_wr_addr),
            .wdata (gpr_wr_data_bank),
            .raddr (gpr_rd_addr),
            .rdata (gpr_rd_data_st2[b])
        );
    end

    // output buffer
    VX_elastic_buffer #(
        .DATAW   (OUT_DATAW),
        .SIZE    (`TO_OUT_BUF_SIZE(OUT_BUF)),
        .OUT_REG (`TO_OUT_BUF_REG(OUT_BUF))
    ) out_buf (
        .clk      (clk),
        .reset    (reset),
        .valid_in (pipe_valid_st2),
        .ready_in (pipe_ready_st2),
        .data_in  ({pipe_mdata_st2[META_DATAW-1:2], // remove sop/eop
                    opd_buffer_n_st2, // operand data
                    pipe_mdata_st2[1:0]}), // sop/eop
        .data_out ({
            operands_if.data.uuid,
            operands_if.data.wis,
            operands_if.data.cta_id,
            operands_if.data.sid,
            operands_if.data.tmask,
            operands_if.data.PC,
            operands_if.data.wb,
            operands_if.data.wr_xregs,
            operands_if.data.ex_type,
            operands_if.data.op_type,
            operands_if.data.op_args,
            operands_if.data.rd,
            operands_if.data.bytesel,
            operands_if.data.rs3_data,
            operands_if.data.rs2_data,
            operands_if.data.rs1_data,
            operands_if.data.sop,
            operands_if.data.eop
        }),
        .valid_out(operands_if.valid),
        .ready_out(operands_if.ready)
    );

`ifdef PERF_ENABLE
    reg [PERF_CTR_BITS-1:0] collisions_r;
    always @(posedge clk) begin
        if (reset) begin
            collisions_r <= '0;
        end else begin
            collisions_r <= collisions_r + PERF_CTR_BITS'(scoreboard_if.valid && pipe_ready_in && has_collision);
        end
    end
    assign perf_stalls = collisions_r;
`endif

endmodule
