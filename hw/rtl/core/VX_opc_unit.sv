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

    // A warp slot's register set starts at a base row. With a full set for
    // every warp of the collector (the default VX_CFG_GPR_ROWS) the bases are
    // static, slot * NUM_RV_REGS, and a bank row is {slot, register}. A smaller
    // file packs the sets at slot * R (gpr_layout, R from VX_DCR_KMU_NUM_REGS).
    // R is a multiple of GPR_ALIGN registers (a whole row of every bank), so a
    // register's bank is still its number's low bits.
    localparam GPR_FULL         = (`VX_CFG_GPR_ROWS >= RV_REGS * PER_OPC_WARPS);
    localparam BANK_ROWS        = `VX_CFG_GPR_ROWS / NUM_BANKS;
    localparam ROW_W            = `CLOG2(BANK_ROWS);
    localparam BANK_SIZE        = (SIMD_COUNT == 1) ? BANK_ROWS : (SIMD_COUNT << ROW_W);
    `STATIC_ASSERT (GPR_FULL || ((GPR_ALIGN % NUM_BANKS) == 0), ("register sets must span whole bank rows"))
    localparam BANK_ADDR_WIDTH  = `CLOG2(BANK_SIZE);

    localparam REG_REM_BITS     = NUM_REGS_BITS - BANK_SEL_BITS;
    // a read request's register field from the crossbar on: the bank row with
    // static bases, the register's upper bits with packed ones
    localparam RD_REG_W         = GPR_FULL ? ROW_W : REG_REM_BITS;

    localparam META_DATAW       = UUID_WIDTH + ISSUE_WIS_W + NCTA_WIDTH + SIMD_IDX_W + `VX_CFG_SIMD_WIDTH + PC_BITS + EX_BITS + INST_OP_BITS + INST_ARGS_BITS + 1 + NUM_XREGS + NUM_REGS_BITS + BYTESEL_BITS + 1 + 1;
    localparam OUT_DATAW        = $bits(operands_t);

    `UNUSED_VAR (writeback_if.data.sop)

    wire [NUM_SRC_OPDS-1:0] src_valid;
    wire [NUM_SRC_OPDS-1:0] req_valid_in, req_ready_in;
    wire [NUM_SRC_OPDS-1:0][REG_REM_BITS-1:0] req_addr_in;
    wire [NUM_SRC_OPDS-1:0][BANK_SEL_WIDTH-1:0] req_bank_idx;

    wire [NUM_BANKS-1:0] gpr_rd_valid, gpr_rd_ready;
    wire [NUM_BANKS-1:0] gpr_rd_valid_st1, gpr_rd_valid_st2;
    wire [NUM_BANKS-1:0][RD_REG_W-1:0] gpr_rd_reg, gpr_rd_reg_st1;
    wire [NUM_BANKS-1:0][ROW_W-1:0] gpr_rd_row_st1;
    wire [NUM_BANKS-1:0][`VX_CFG_SIMD_WIDTH-1:0][`VX_CFG_XLEN-1:0] gpr_rd_data_st2;
    wire [NUM_BANKS-1:0][REQ_SEL_WIDTH-1:0] gpr_rd_opd, gpr_rd_opd_st1, gpr_rd_opd_st2;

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

    // Reset does not clear a RAM: after it, a sweep zeroes one row of every bank
    // per cycle, and the collector takes no instruction until the sweep ends.
    reg                       gpr_clear_r;
    reg [BANK_ADDR_WIDTH-1:0] gpr_clear_addr_r;
    always @(posedge clk) begin
        if (reset) begin
            gpr_clear_r      <= 1'b1;
            gpr_clear_addr_r <= '0;
        end else if (gpr_clear_r) begin
            gpr_clear_r      <= (gpr_clear_addr_r != BANK_ADDR_WIDTH'(BANK_SIZE-1));
            gpr_clear_addr_r <= gpr_clear_addr_r + BANK_ADDR_WIDTH'(1);
        end
    end
    `RUNTIME_ASSERT(reset || ~(gpr_clear_r && writeback_if.valid),
        ("%t: *** %s writeback during the register-file clear: rd=%0d", $time, INSTANCE_ID, writeback_if.data.rd))

    wire valid_in = scoreboard_if.valid && ~gpr_clear_r;

    wire [NUM_SRC_OPDS-1:0][NUM_REGS_BITS-1:0] src_regs;
    assign src_regs = {scoreboard_if.data.rs3, scoreboard_if.data.rs2, scoreboard_if.data.rs1};

    for (genvar i = 0; i < NUM_SRC_OPDS; ++i) begin : g_gpr_rd_reg
        assign req_addr_in[i] = src_regs[i][NUM_REGS_BITS-1 -: REG_REM_BITS];
    end

    // warps are dealt round-robin across the collectors: slot = wis / NUM_OPCS
    wire [PER_OPC_NW_W-1:0] req_slot = PER_OPC_NW_W'(scoreboard_if.data.wis / `VX_CFG_NUM_OPCS);
    wire [PER_OPC_NW_W-1:0] wr_slot  = PER_OPC_NW_W'(writeback_if.data.wis / `VX_CFG_NUM_OPCS);
    wire [REG_REM_BITS-1:0] wr_rem   = writeback_if.data.rd[NUM_REGS_BITS-1 -: REG_REM_BITS];

    // Bank row of a register: its set base over NUM_BANKS plus its number's
    // upper bits.
    wire [NUM_SRC_OPDS-1:0][RD_REG_W-1:0] req_reg_in;
    wire [ROW_W-1:0] gpr_wr_row;
    if (GPR_FULL) begin : g_static_base
        // base = slot * NUM_RV_REGS: the row is {slot, upper bits}, formed
        // before the crossbar, so the read address is the stage register's
        localparam FULL_ROW_W = PER_OPC_NW_BITS + REG_REM_BITS;
        for (genvar i = 0; i < NUM_SRC_OPDS; ++i) begin : g_req_row
            wire [FULL_ROW_W-1:0] row;
            `CONCAT(row, req_slot, req_addr_in[i], PER_OPC_NW_BITS, REG_REM_BITS)
            assign req_reg_in[i] = RD_REG_W'(row);
        end
        assign gpr_rd_row_st1 = gpr_rd_reg_st1;
        wire [FULL_ROW_W-1:0] wr_row;
        `CONCAT(wr_row, wr_slot, wr_rem, PER_OPC_NW_BITS, REG_REM_BITS)
        assign gpr_wr_row = ROW_W'(wr_row);
        if (PER_OPC_NW_BITS == 0) begin : g_slot_unused
            `UNUSED_VAR ({req_slot, wr_slot})
        end
        `UNUSED_VAR (gpr_layout)
    end else begin : g_packed_base
        // base = slot * R, in bank rows (R / NUM_BANKS each, whole rows as R
        // is a multiple of GPR_ALIGN)
        wire [ROW_W-1:0] set_rows = ROW_W'((32'(gpr_layout.size4) * 4) / NUM_BANKS);
        reg [PER_OPC_WARPS-1:0][ROW_W-1:0] slot_base_r;
        always_ff @(posedge clk) begin
            for (integer i = 0; i < PER_OPC_WARPS; ++i) begin
                slot_base_r[i] <= ROW_W'(i * set_rows);
            end
        end
        assign req_reg_in = req_addr_in;
        // the read's base is selected with the request and loads with the
        // stage register (pipe_reg1), so only the add is left before the RAM
        reg [ROW_W-1:0] rd_base_st1;
        always_ff @(posedge clk) begin
            if (pipe_ready_in) begin
                rd_base_st1 <= slot_base_r[req_slot];
            end
        end
        for (genvar b = 0; b < NUM_BANKS; ++b) begin : g_rd_row
            assign gpr_rd_row_st1[b] = rd_base_st1 + ROW_W'(gpr_rd_reg_st1[b]);
        end
        assign gpr_wr_row = slot_base_r[wr_slot] + ROW_W'(wr_rem);
        // A register past the running kernel's set is in the next warp's
        // rows: the kernel names more registers than its image declares.
        // (A register group starts aligned inside the set, which is whole
        // groups, so its first register bounds it.) SimX stops the same way.
        wire [31:0] set_regs = 32'(gpr_layout.size4) * 4;
        for (genvar i = 0; i < NUM_SRC_OPDS; ++i) begin : g_set_bound
            `RUNTIME_ASSERT(~req_valid_in[i] || (32'(src_regs[i]) < set_regs),
                ("%t: *** %s x%0d read past the warp's %0d-register set, wis=%0d", $time, INSTANCE_ID,
                    src_regs[i], set_regs, scoreboard_if.data.wis))
        end
        `RUNTIME_ASSERT(~writeback_if.valid || (32'(writeback_if.data.rd) < set_regs),
            ("%t: *** %s x%0d written past the warp's %0d-register set, wis=%0d", $time, INSTANCE_ID,
                writeback_if.data.rd, set_regs, writeback_if.data.wis))
    end

    for (genvar i = 0; i < NUM_SRC_OPDS; ++i) begin : g_req_bank_idx
        if (NUM_BANKS != 1) begin : g_bn
            assign req_bank_idx[i] = src_regs[i][BANK_SEL_BITS-1:0];
        end else begin : g_b1
            assign req_bank_idx[i] = '0;
        end
    end

    for (genvar i = 0; i < NUM_SRC_OPDS; ++i) begin : g_src_valid
        assign src_valid[i] = scoreboard_if.data.used_rs[i] && (src_regs[i] != 0) && ~opd_fetched_st1[i];
    end

    assign req_valid_in = {NUM_SRC_OPDS{valid_in}} & src_valid;

    VX_stream_xbar #(
        .NUM_INPUTS  (NUM_SRC_OPDS),
        .NUM_OUTPUTS (NUM_BANKS),
        .DATAW       (RD_REG_W),
        .ARBITER     ("P"), // use priority arbiter
        .OUT_BUF     (0)    // no output buffering
    ) req_xbar (
        .clk       (clk),
        .reset     (reset),
        `UNUSED_PIN(collisions),
        .valid_in  (req_valid_in),
        .data_in   (req_reg_in),
        .sel_in    (req_bank_idx),
        .ready_in  (req_ready_in),
        .valid_out (gpr_rd_valid),
        .data_out  (gpr_rd_reg),
        .sel_out   (gpr_rd_opd),
        .ready_out (gpr_rd_ready)
    );

    assign gpr_rd_ready = {NUM_BANKS{pipe_ready_in}};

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
        .valid_in(valid_in),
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

    assign scoreboard_if.ready = opd_last_fetch && simd_eop && ~gpr_clear_r;

    wire pipe_fire_st1 = pipe_valid_st1 && pipe_ready_st1;
    wire pipe_fire_st2 = pipe_valid_st2 && pipe_ready_st2;

    VX_pipe_buffer #(
        .DATAW  (NUM_BANKS + META_DATAW + 1 + NUM_BANKS * (RD_REG_W + REQ_SEL_WIDTH)),
        .RESETW (1)
    ) pipe_reg1 (
        .clk      (clk),
        .reset    (reset),
        .valid_in (valid_in),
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

    VX_pipe_buffer #(
        .DATAW  (NUM_BANKS * (1 + REQ_SEL_WIDTH) + META_DATAW),
        .RESETW (1)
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
    end

    always @(posedge clk) begin
        if (reset || pipe_fire_st2) begin
            opd_buffer_st2 <= '0;
        end else begin
            opd_buffer_st2 <= opd_buffer_n_st2;
        end
    end

    wire [BANK_ADDR_WIDTH-1:0] wb_addr;
    if (SIMD_COUNT != 1) begin : g_gpr_wr_addr_sid
        assign wb_addr = {writeback_if.data.sid, gpr_wr_row};
    end else begin : g_gpr_wr_addr
        assign wb_addr = gpr_wr_row;
    end

    wire [BANK_SEL_WIDTH-1:0] gpr_wr_bank_idx;
    if (NUM_BANKS != 1) begin : g_gpr_wr_bank_idx_bn
        assign gpr_wr_bank_idx = writeback_if.data.rd[BANK_SEL_BITS-1:0];
    end else begin : g_gpr_wr_bank_idx_b1
        assign gpr_wr_bank_idx = '0;
    end

    // The clear shares the write port: a write of zero to its row in every bank.
    wire [BANK_ADDR_WIDTH-1:0] gpr_wr_addr = gpr_clear_r ? gpr_clear_addr_r : wb_addr;
    wire [`VX_CFG_SIMD_WIDTH-1:0][`VX_CFG_XLEN-1:0] gpr_wr_data;
    wire [`VX_CFG_SIMD_WIDTH-1:0][XLENB-1:0] gpr_wr_byteen;
    for (genvar i = 0; i < `VX_CFG_SIMD_WIDTH; ++i) begin : g_gpr_wr_data
        assign gpr_wr_data[i]   = gpr_clear_r ? '0 : writeback_if.data.data[i];
        assign gpr_wr_byteen[i] = writeback_if.data.byteen[i] | {XLENB{gpr_clear_r}};
    end

    // pipe_mdata packs {uuid, wis, cta_id, simd_pid, ...}; skip uuid+wis+cta_id
    // to extract simd_pid, which must match writeback_if.data.sid on the write path.
    wire [SIMD_IDX_W-1:0] rd_sid = pipe_mdata_st1[META_DATAW-UUID_WIDTH-ISSUE_WIS_W-NCTA_WIDTH-1 -: SIMD_IDX_W];


`ifdef WB_GROUP_ENABLE
    // A register group's result comes in phases, as the LSU's wide-load passes
    // lay it out (VX_lsu_block): word k of thread u (N = 2^count registers,
    // RPS words to an XLEN-bit slot) is word k % RPS of the thread's slot
    // w = k / RPS, S = N / RPS slots to a thread. The thread is lane v of its
    // LSU packet p, in D-cache channel c = v / LPC; the channel's slots are
    // thread-major, the thread's slot being q = (v % LPC) * S + w of them, and
    // pass j takes the channel's LPC slots (j + rot) % S. Slot q is thus on
    // lane c * LPC + q % LPC of pass j of packet p, which is part p * S + j of
    // the slice, NP parts to a phase. Register rd + k of the group, rd aligned
    // to N, is in bank (rd + k) % NUM_BANKS, so each bank writes its thread's
    // word from a fixed lane of the phase that holds it, sign-extended at
    // XLEN 64 (Zfinx), and the other banks keep their rows.
    localparam RPS = XLENB / 4;
    localparam WB_L   = `VX_CFG_NUM_LSU_LANES;
    localparam WB_NP  = (WB_L < `VX_CFG_SIMD_WIDTH) ? (`VX_CFG_SIMD_WIDTH / WB_L) : 1;
    localparam WB_LPC = WB_L / DCACHE_CHANNELS;
    `STATIC_ASSERT (NUM_BANKS >= 4, ("a register group's 4 registers need 4 GPR banks"))
    wire [WB_CNT_BITS-1:0]   wb_cnt   = gpr_clear_r ? '0 : writeback_if.data.grp[WB_CNT_BITS-1:0];
    wire [WB_PHASE_BITS-1:0] wb_phase = writeback_if.data.grp[WB_CNT_BITS +: WB_PHASE_BITS];
    wire [1:0] wb_grp_mask = (wb_cnt == 2) ? 2'b11 : ((wb_cnt == 1) ? 2'b01 : 2'b00);
    wire [NUM_BANKS-1:0] gpr_wr_valid;
    wire [NUM_BANKS-1:0][`VX_CFG_SIMD_WIDTH-1:0][XLENB-1:0] gpr_wr_byteen_b;
    wire [NUM_BANKS-1:0][`VX_CFG_SIMD_WIDTH-1:0][`VX_CFG_XLEN-1:0] gpr_wr_data_b;
    for (genvar b = 0; b < NUM_BANKS; ++b) begin : g_gpr_wr
        wire [BANK_SEL_BITS-1:0] bank_off = BANK_SEL_BITS'(b) ^ writeback_if.data.rd[BANK_SEL_BITS-1:0];
        assign gpr_wr_valid[b] = writeback_if.valid
                              && ((bank_off & ~BANK_SEL_BITS'(wb_grp_mask)) == '0);
        for (genvar u = 0; u < `VX_CFG_SIMD_WIDTH; ++u) begin : g_lanes
            // the word, its lane and its phase, for 2 and 4 registers
            localparam WB_P  = u / WB_L;
            localparam WB_C  = (u % WB_L) / WB_LPC;
            localparam S2    = `MAX(2 / RPS, 1);
            localparam S4    = 4 / RPS;
            localparam ROT2  = (DCACHE_CHANNELS >= S2) ? (WB_C / (DCACHE_CHANNELS / S2)) : WB_C;
            localparam ROT4  = (DCACHE_CHANNELS >= S4) ? (WB_C / (DCACHE_CHANNELS / S4)) : WB_C;
            localparam Q2    = ((u % WB_L) % WB_LPC) * S2 + ((b % 2) / RPS);
            localparam Q4    = ((u % WB_L) % WB_LPC) * S4 + ((b % 4) / RPS);
            localparam PART2 = WB_P * S2 + ((Q2 / WB_LPC) + S2 - (ROT2 % S2)) % S2;
            localparam PART4 = WB_P * S4 + ((Q4 / WB_LPC) + S4 - (ROT4 % S4)) % S4;
            localparam L2 = (PART2 % WB_NP) * WB_L + WB_C * WB_LPC + (Q2 % WB_LPC);
            localparam L4 = (PART4 % WB_NP) * WB_L + WB_C * WB_LPC + (Q4 % WB_LPC);
            localparam P2 = PART2 / WB_NP;
            localparam P4 = PART4 / WB_NP;
            wire [31:0] word2 = gpr_wr_data[L2][32 * ((b % 2) % RPS) +: 32];
            wire [31:0] word4 = gpr_wr_data[L4][32 * ((b % 4) % RPS) +: 32];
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
                    wbyteen = in_phase4 ? gpr_wr_byteen[L4] : '0;
                end
                1: begin
                    wdata   = box2;
                    wbyteen = in_phase2 ? gpr_wr_byteen[L2] : '0;
                end
                default: begin
                    wdata   = gpr_wr_data[u];
                    wbyteen = gpr_wr_byteen[u];
                end
                endcase
            end
            assign gpr_wr_data_b[b][u] = wdata;
            assign gpr_wr_byteen_b[b][u] = wbyteen;
        end
    end
    `RUNTIME_ASSERT(~writeback_if.valid || ((writeback_if.data.rd[1:0] & wb_grp_mask) == '0),
        ("%t: *** %s misaligned register group: rd=%0d, count=%0d", $time, INSTANCE_ID,
            writeback_if.data.rd, wb_cnt))
    `UNUSED_VAR (gpr_wr_bank_idx)
`endif

    // GPR banks
    for (genvar b = 0; b < NUM_BANKS; ++b) begin : g_gpr_rams
        VX_opc_gpr_bank #(
            .NUM_BANKS (NUM_BANKS),
            .BANK_SIZE (BANK_SIZE),
            .ROW_W     (ROW_W)
        ) gpr_bank (
            .clk         (clk),
            .reset       (reset),
            .bank_id     (BANK_SEL_WIDTH'(b)),
            .wr_all      (gpr_clear_r),
        `ifdef WB_GROUP_ENABLE
            // a register group writes every bank
            .wr_valid    (gpr_wr_valid[b]),
            .wr_bank_idx (BANK_SEL_WIDTH'(b)),
            .wr_addr     (gpr_wr_addr),
            .wr_byteen   (gpr_wr_byteen_b[b]),
            .wr_data     (gpr_wr_data_b[b]),
        `else
            .wr_valid    (writeback_if.valid),
            .wr_bank_idx (gpr_wr_bank_idx),
            .wr_addr     (gpr_wr_addr),
            .wr_byteen   (gpr_wr_byteen),
            .wr_data     (gpr_wr_data),
        `endif
            .rd_fire     (pipe_fire_st1),
            .rd_valid    (gpr_rd_valid_st1[b]),
            .rd_sid      (rd_sid),
            .rd_row      (gpr_rd_row_st1[b]),
            .rd_data     (gpr_rd_data_st2[b])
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
            collisions_r <= collisions_r + PERF_CTR_BITS'(valid_in && pipe_ready_in && has_collision);
        end
    end
    assign perf_stalls = collisions_r;
`endif

endmodule
