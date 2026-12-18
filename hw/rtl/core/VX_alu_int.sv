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

module VX_alu_int import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_LANES = 1
) (
    input wire              clk,
    input wire              reset,

    input wire [`LOG2UP(`VX_CFG_NUM_ALU_BLOCKS)-1:0] block_idx,

    // Inputs
    VX_execute_if.slave     execute_if,

    // Outputs
    VX_result_if.master     result_if,
    VX_branch_ctl_if.master branch_ctl_if
);

    typedef result_if.header_t header_t;

    `UNUSED_SPARAM (INSTANCE_ID)

    localparam LANE_BITS      = `CLOG2(NUM_LANES);
    localparam LANE_WIDTH     = `UP(LANE_BITS);

    wire [NUM_LANES-1:0][`VX_CFG_XLEN:0]   ln_sum;     // +1 bit for the compare
    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] shr_zic_result;
    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] msc_result;

    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] shr_result_w;
    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] msc_result_w;
    reg  [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] vote_result;
    wire  [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] shfl_result;

    logic [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] alu_result;
    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] alu_result_r;

`ifdef VX_CFG_XLEN_64
    // is_w shares its bit with br_args.is_rvc in the packed op_args encoding, so
    // it is only a valid W-op flag for ALU (non-branch) ops. Masking with the
    // branch-op check keeps a compressed branch (is_rvc=1) from being executed
    // as a 32-bit W operation, which would truncate its comparison/target.
    wire is_alu_w = execute_if.data.op_args.alu.is_w
                  & (execute_if.data.op_args.alu.xtype != ALU_TYPE_BRANCH);
`else
    wire is_alu_w = 0;
`endif

    wire [INST_ALU_BITS-1:0] alu_op = INST_ALU_BITS'(execute_if.data.op_type);
    wire [INST_BR_BITS-1:0]   br_op = INST_BR_BITS'(execute_if.data.op_type);
    wire                   is_br_op = (execute_if.data.op_args.alu.xtype == ALU_TYPE_BRANCH);
    wire                  is_alu_op = (execute_if.data.op_args.alu.xtype == ALU_TYPE_ARITH);
    wire                  is_sub_op = inst_alu_is_sub(alu_op);
    wire                  is_signed = inst_alu_signed(alu_op);
    wire [1:0]             op_class = is_br_op ? inst_br_class(alu_op) : inst_alu_class(alu_op);

    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] alu_in1 = execute_if.data.rs1_data;
    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] alu_in2 = execute_if.data.rs2_data;

    wire [19:0] imm20 = execute_if.data.op_args.alu.imm20;
    wire [1:0] wg_src_offset = imm20[1:0]; // group-relative source index

    wire is_lui_op = is_alu_op && (alu_op == INST_ALU_LUI || alu_op == INST_ALU_AUIPC);

    wire [31:0] lui_imm32 = {imm20, 12'd0};
    wire [20:0] br_imm21 = {imm20, 1'b0};

    wire [`VX_CFG_XLEN-1:0] alu_imm = `SEXT(`VX_CFG_XLEN, imm20);
    wire [`VX_CFG_XLEN-1:0] lui_imm = `SEXT(`VX_CFG_XLEN, lui_imm32);
    wire [`VX_CFG_XLEN-1:0] br_imm  = `SEXT(`VX_CFG_XLEN, br_imm21);

    // The PC-relative adds (AUIPC, JAL and the conditional branch target)
    // are the same for every lane: one adder of their own, straight off the
    // PC, beside the lanes' rs1 + rs2/imm (ADD*, ADDI*, JALR). LUI is its
    // immediate.
    wire use_pc_add = execute_if.data.op_args.alu.use_PC;
    wire is_lui_imm = is_lui_op && ~use_pc_add;
    wire [`VX_CFG_XLEN-1:0] pc_base = to_fullPC(execute_if.data.header.PC);
    wire [`VX_CFG_XLEN-1:0] pc_imm  = is_br_op ? br_imm : lui_imm;  // JAL, B*: offset; AUIPC: upper
    wire [`VX_CFG_XLEN-1:0] pc_add;
    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] alu_in2_imm = execute_if.data.op_args.alu.use_imm ? {NUM_LANES{alu_imm}} : alu_in2;

    // At XLEN 64 the adds are carry-select at bit 32: the upper half both
    // ways beside the lower half's carry, which selects (a + b + 1 as one
    // adder, its carry-in in a forced low bit).
    if (`VX_CFG_XLEN > 32) begin : g_pc_csel
        wire [32:0] lo = {1'b0, pc_base[31:0]} + {1'b0, pc_imm[31:0]};
        wire [`VX_CFG_XLEN-33:0] hi0 = pc_base[`VX_CFG_XLEN-1:32] + pc_imm[`VX_CFG_XLEN-1:32];
        wire [`VX_CFG_XLEN-32:0] hi1 = {pc_base[`VX_CFG_XLEN-1:32], 1'b1} + {pc_imm[`VX_CFG_XLEN-1:32], 1'b1};
        assign pc_add = {(lo[32] ? hi1[`VX_CFG_XLEN-32:1] : hi0), lo[31:0]};
        `UNUSED_VAR (hi1[0])
    end else begin : g_pc_plain
        assign pc_add = pc_base + pc_imm;
    end

    // One adder per lane: rs1 + rs2/imm (ADD*, ADDI*, JALR) or rs1 - rs2/imm
    // (SUB*, SLT*, and the conditional branches' compare, against rs2),
    // one bit wider for the compare's sign.
    wire ln_sub = execute_if.data.op_args.alu.is_sub;   // op_class == 2'b01, from the decoder
    wire ln_imm = execute_if.data.op_args.alu.use_imm && ~(is_br_op && ln_sub);
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_ln_add
        wire [`VX_CFG_XLEN-1:0] b = ln_imm ? alu_imm : alu_in2[i];
        wire [`VX_CFG_XLEN:0] in1 = {is_signed & alu_in1[i][`VX_CFG_XLEN-1], alu_in1[i]};
        wire [`VX_CFG_XLEN:0] in2 = {is_signed & b[`VX_CFG_XLEN-1], b} ^ {(`VX_CFG_XLEN+1){ln_sub}};
        if (`VX_CFG_XLEN > 32) begin : g_csel
            wire [33:0] lo_c = {1'b0, in1[31:0], 1'b1} + {1'b0, in2[31:0], ln_sub};
            wire [32:0] lo = lo_c[33:1];
            `UNUSED_VAR (lo_c[0])
            wire [`VX_CFG_XLEN-32:0] hi0 = in1[`VX_CFG_XLEN:32] + in2[`VX_CFG_XLEN:32];
            wire [`VX_CFG_XLEN-31:0] hi1_c = {in1[`VX_CFG_XLEN:32], 1'b1} + {in2[`VX_CFG_XLEN:32], 1'b1};
            wire [`VX_CFG_XLEN-32:0] hi1 = hi1_c[`VX_CFG_XLEN-31:1];
            `UNUSED_VAR (hi1_c[0])
            assign ln_sum[i] = {(lo[32] ? hi1 : hi0), lo[31:0]};
        end else begin : g_plain
            assign ln_sum[i] = in1 + in2 + (`VX_CFG_XLEN+1)'(ln_sub);
        end
    end

    // VOTE: a reduction over the warp's active lanes. With fewer lanes than
    // threads the warp reaches this block as packets (sop..eop, back to back),
    // so the reduction also takes the earlier packets' accumulated votes (see
    // the collector below), and a lane's ballot bit is its thread index.
    localparam WARP_PACKETS = `VX_CFG_NUM_THREADS / NUM_LANES;
    localparam WARP_PID_W   = `LOG2UP(WARP_PACKETS);
    wire is_vote = (execute_if.data.op_args.alu.xtype == ALU_TYPE_OTHER) && (alu_op[3:2] == 2'b00);
    wire [NUM_LANES-1:0] vote_true, vote_false;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_vote_calc
        wire pred = alu_in1[i][0];
        assign vote_true[i]  = execute_if.data.header.tmask[i] && pred;
        assign vote_false[i] = execute_if.data.header.tmask[i] && ~pred;
    end
    wire vote_acc_true, vote_acc_false;
    wire [`VX_CFG_NUM_THREADS-1:0] vote_acc_ballot;
    wire [`VX_CFG_NUM_THREADS-1:0] vote_ballot;
    if (WARP_PACKETS > 1) begin : g_vote_ballot
        for (genvar p = 0; p < WARP_PACKETS; ++p) begin : g_p
            assign vote_ballot[p * NUM_LANES +: NUM_LANES] = (execute_if.data.header.pid == WARP_PID_W'(p)) ? vote_true : '0;
        end
    end else begin : g_vote_ballot_1
        assign vote_ballot = vote_true;
    end
    wire has_vote_true  = vote_acc_true  || (| vote_true);
    wire has_vote_false = vote_acc_false || (| vote_false);
    wire [`VX_CFG_NUM_THREADS-1:0] vote_ballot_all = vote_acc_ballot | vote_ballot;
    wire vote_all  = ~has_vote_false;
    wire vote_any  = has_vote_true;
    wire vote_none = ~has_vote_true;
    wire vote_uni  = vote_all || vote_none;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_vote_result
        always @(*) begin
            case (alu_op[1:0])
                INST_VOTE_ALL: vote_result[i] = `VX_CFG_XLEN'(vote_all);
                INST_VOTE_ANY: vote_result[i] = `VX_CFG_XLEN'(vote_any);
                INST_VOTE_UNI: vote_result[i] = `VX_CFG_XLEN'(vote_uni);
                INST_VOTE_BAL: vote_result[i] = `VX_CFG_XLEN'(vote_ballot_all);
            endcase
        end
    end

    wire [LANE_WIDTH-1:0] last_tid, last_tid_r;

    // WGATHER — each group of 4 lanes operates independently. Source lane =
    // nominal (group_base | wg_src_offset), falling back to the last active lane
    // (branch's last_tid) when the nominal lane is masked — partial-warp safe.
    // The fallback lane is shared by all lanes, so its operands are read once.
    localparam WG_SIZE = (NUM_LANES < 4) ? NUM_LANES : 4;
    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] alu_in3 = execute_if.data.rs3_data;
    wire [`VX_CFG_XLEN-1:0] last_in1 = alu_in1[last_tid];
    wire [`VX_CFG_XLEN-1:0] last_in2 = alu_in2[last_tid];
    wire [`VX_CFG_XLEN-1:0] last_in3 = alu_in3[last_tid];
    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] wgather_result;

    // shifts, logic ops and WGATHER
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lane_ops
        localparam WG_BASE = i - (i % WG_SIZE);

        VX_alu_int_lane #(
            .NUM_LANES (NUM_LANES)
        ) lane_ops (
            .wg_pos         (2'(i)),
            .op             (alu_op[1:0]),
            .is_signed      (is_signed),
            .wg_src_offset  (wg_src_offset),
            .in1            (alu_in1[i]),
            .in2            (alu_in2[i]),
            .in2_imm        (alu_in2_imm[i]),
            .wg_in1         (alu_in1[WG_BASE +: WG_SIZE]),
            .wg_in2         (alu_in2[WG_BASE +: WG_SIZE]),
            .wg_in3         (alu_in3[WG_BASE +: WG_SIZE]),
            .wg_tmask       (execute_if.data.header.tmask[WG_BASE +: WG_SIZE]),
            .last_in1       (last_in1),
            .last_in2       (last_in2),
            .last_in3       (last_in3),
            .shr_zic_result (shr_zic_result[i]),
            .shr_result_w   (shr_result_w[i]),
            .msc_result     (msc_result[i]),
            .msc_result_w   (msc_result_w[i]),
            .wgather_result (wgather_result[i])
        );
    end

    // SHFL reads any lane of the warp.
    if (SHFL_AT_DISPATCH) begin : g_shfl_at_dispatch
        // the lane dispatch read rs1 from the source lane
        assign shfl_result = alu_in1;
    end else if (SHFL_COLLECT) begin : g_shfl_collected
        // the collector below replays the result
        assign shfl_result = '0;
    end else if (NUM_LANES > 1) begin : g_shfl
        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_i
            VX_alu_shfl_lane #(
                .NUM_LANES (NUM_LANES)
            ) shfl_lane (
                .lane_id   (LANE_BITS'(i)),
                .op        (alu_op[1:0]),
                .sel       (alu_in2[i]),
                .tmask     (execute_if.data.header.tmask),
                .data      (alu_in1),
                .self_data (alu_in1[i]),
                .result    (shfl_result[i])
            );
        end
    end else begin : g_shfl_0
        assign shfl_result[0] = alu_in1[0];
    end

    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_alu_result
        // the difference is zero exactly when the operands are equal, which
        // a compare decides alongside the subtractor rather than after it
        wire is_equal_i = (alu_in1[i] == g_ln_add[i].b);
        wire [`VX_CFG_XLEN-1:0] slt_br_result = `VX_CFG_XLEN'({is_br_op && is_equal_i, ln_sum[i][`VX_CFG_XLEN]});
        wire is_arith  = (execute_if.data.op_args.alu.xtype != ALU_TYPE_OTHER);
        wire take_add  = is_arith && (op_class == 2'b00);                                   // ADD*, LUI, AUIPC, JAL*
        wire take_sub  = is_arith && (op_class == 2'b01) && (is_alu_w || (is_sub_op && ~is_br_op)); // SUB, SUBW
        wire take_slt  = is_arith && ({is_alu_w, op_class} == 3'b001) && ~(is_sub_op && ~is_br_op);
        reg [`VX_CFG_XLEN-1:0] rest_result;
        always @(*) begin
            if (~is_arith) begin
                case (alu_op[3:2])
                    2'b00: rest_result = vote_result[i];
                    2'b01: rest_result = shfl_result[i];
                    2'b10: rest_result = wgather_result[i];
                    default: rest_result = vote_result[i];
                endcase
            end else begin
                case ({is_alu_w, op_class})
                    3'b010: rest_result = shr_zic_result[i];  // SRL, SRA, SRLI, SRAI, CZERO*
                    3'b011: rest_result = msc_result[i];      // AND, OR, XOR, SLL, SLLI
                    3'b110: rest_result = shr_result_w[i];    // SRLW, SRAW, SRLIW, SRAIW
                    3'b111: rest_result = msc_result_w[i];    // SLLW
                    default: rest_result = '0;                // ADD*, SUB*, SLT*, BR* below
                endcase
            end
        end
        // rest_result is zero for SLT*/BR*, whose result is bits [1:0] only
        wire [`VX_CFG_XLEN-1:0] rest_slt_result = rest_result | (take_slt ? slt_br_result : '0)
                                                | (is_lui_imm ? lui_imm : '0);
        wire take_pc_add = take_add && use_pc_add;                                 // AUIPC, JAL
        wire take_arith  = (take_add && ~use_pc_add && ~is_lui_imm) || take_sub;    // the lane adder's sum
        wire [`VX_CFG_XLEN-1:0] early_result = take_pc_add ? pc_add : rest_slt_result;
    `ifdef VX_CFG_XLEN_64
        // The lane adder settles last, so it selects last: its carry picks the
        // upper half, and a word form (ADDW, ADDIW, SUBW) picks all ones or
        // all zeros by its sign bit instead.
        wire c_sel = is_alu_w ? g_ln_add[i].g_csel.lo[31] : g_ln_add[i].g_csel.lo[32];
        for (genvar k = 0; k < `VX_CFG_XLEN; ++k) begin : g_bit
            if (k < 32) begin : g_lo
                assign alu_result[i][k] = take_arith ? g_ln_add[i].g_csel.lo[k] : early_result[k];
            end else begin : g_hi
                wire x0_k = ~is_alu_w & g_ln_add[i].g_csel.hi0[k-32];
                wire x1_k =  is_alu_w | g_ln_add[i].g_csel.hi1[k-32];
                assign alu_result[i][k] = take_arith ? (c_sel ? x1_k : x0_k) : early_result[k];
            end
        end
    `else
        assign alu_result[i] = take_arith ? ln_sum[i][`VX_CFG_XLEN-1:0] : early_result;
    `endif
    end

    // branch

    wire [INST_BR_BITS-1:0] br_op_r;
    wire [PC_BITS-1:0] cbr_dest, cbr_dest_r;
    wire is_br_op_r;

    assign cbr_dest = from_fullPC(pc_add); // conditional branches: PC + offset

    if (LANE_BITS != 0) begin : g_last_tid
        VX_priority_encoder #(
            .N (NUM_LANES),
            .REVERSE (1)
        ) last_tid_sel (
            .data_in (execute_if.data.header.tmask),
            .index_out (last_tid),
            `UNUSED_PIN (onehot_out),
            `UNUSED_PIN (valid_out)
        );
    end else begin : g_tid_0
        assign last_tid = 0;
    end

    // Without C, a jump or branch target with bit 1 set is misaligned (JALR
    // clears bit 0 first); the warp follows its last active lane's target. A
    // jump to it traps without writing any lane.
`ifdef VX_CFG_EXT_C_ENABLE
    wire br_misaligned = 1'b0;
`else
    wire is_jmp_cbr_op = ~br_op[3] || (br_op[2:1] == 2'b00);
    // the target: PC + offset (JAL, B*) or the lane's rs1 + offset (JALR)
    wire br_tgt_bit1 = use_pc_add ? pc_add[1] : ln_sum[last_tid][1];
    wire br_misaligned = is_br_op && is_jmp_cbr_op && br_tgt_bit1;
`endif

    // For WGATHER, suppress write-back for every source lane (one per group of 4).
    // Lane k is a source if its lower 2 bits equal wg_src_offset.
    wire [NUM_LANES-1:0] wg_src_mask;
    for (genvar k = 0; k < NUM_LANES; ++k) begin : g_wg_src_mask
        assign wg_src_mask[k] = (2'(k) == wg_src_offset);
    end

    // WGATHER writes the FULL nibble (every non-source lane), regardless of the
    // active mask, so the gathered value is materialised even in masked lanes:
    // the consumer can then read any nibble lane under a partial warp. Source
    // lanes stay suppressed (keep their self value). Full warps are unchanged
    // (header.tmask is all-ones there).
    // The written lanes are selected whole and the header takes them in one
    // assignment: with two conditional writes of header.tmask in one block,
    // the 5.050 simulator build set the header bits above tmask (cta_id, wid,
    // uuid).
    wire is_wgather = (execute_if.data.op_args.alu.xtype == ALU_TYPE_OTHER) && alu_op[3];
    wire is_jmp_misaligned = br_misaligned && inst_br_is_static(br_op);

`ifdef VX_CFG_EXT_A_ENABLE
    // An atomic's alignment check traps when an active lane's address is not
    // aligned to the access size. Its SIMD slices and packets reach the block
    // back to back, so a misaligned lane of an earlier one is held until the
    // last, which resolves the check.
    wire is_chk = is_br_op && (br_op[3:2] == 2'b00) && br_op[0];
    wire chk_is_d = execute_if.data.op_args.br.is_rvc;
    wire [NUM_LANES-1:0] chk_lane_mis;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_chk_lane_mis
        assign chk_lane_mis[i] = execute_if.data.header.tmask[i]
                              && ((alu_in1[i][1:0] != 2'b00) || (chk_is_d && alu_in1[i][2]));
    end
    // A register-pair atomic (no LR: LR.D is illegal on a 32-bit hart) with
    // an active lane in the stack window faults (access fault) unless one is
    // misaligned: the window interleaves the threads' stacks word by word, so
    // the pair's two words are a row of NUM_THREADS words apart and no one
    // access holds both.
    wire [NUM_LANES-1:0] chk_lane_acc;
`ifdef LSU_PAIR_STACK_FAULT
    if (`VX_CFG_NUM_THREADS > 1) begin : g_chk_lane_acc
        localparam WIN_BITS = `VX_CFG_XLEN - `VX_MEM_STACK_LOG2_SIZE;
        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lanes
            wire [WIN_BITS-1:0] win = alu_in1[i][`VX_CFG_XLEN-1:`VX_MEM_STACK_LOG2_SIZE];
            assign chk_lane_acc[i] = execute_if.data.header.tmask[i] && chk_is_d
                                  && (win >= WIN_BITS'(STACK_WINDOW_BOTTOM >> `VX_MEM_STACK_LOG2_SIZE))
                                  && (win <  WIN_BITS'(STACK_WINDOW_TOP >> `VX_MEM_STACK_LOG2_SIZE));
        end
    end else begin : g_no_chk_lane_acc
        assign chk_lane_acc = '0;
    end
`else
    assign chk_lane_acc = '0;
`endif
    reg chk_mis_r, chk_acc_r;
    wire chk_mis = chk_mis_r || (| chk_lane_mis);
    wire chk_acc = chk_acc_r || (| chk_lane_acc);
    always @(posedge clk) begin
        if (reset) begin
            chk_mis_r <= 1'b0;
            chk_acc_r <= 1'b0;
        end else if (execute_if.valid && execute_if.ready && is_chk) begin
            chk_mis_r <= chk_mis && ~execute_if.data.header.eop;
            chk_acc_r <= chk_acc && ~execute_if.data.header.eop;
        end
    end
    wire chk_trap  = is_chk && (chk_mis || chk_acc);
    wire chk_fault = is_chk && chk_acc && ~chk_mis;
`endif
    wire [NUM_LANES-1:0] alu_tmask = is_jmp_misaligned ? NUM_LANES'(0)
                                   : is_wgather ? ~wg_src_mask
                                   : execute_if.data.header.tmask;

    header_t alu_hdr_in;
    always @(*) begin
        alu_hdr_in = execute_if.data.header;
        alu_hdr_in.tmask = alu_tmask;
    end

`ifdef VX_CFG_EXT_C_ENABLE
    // Capture is_rvc from br_args (which aliases alu_args bit positions).
    wire is_rvc_in = execute_if.data.op_args.br.is_rvc;
    wire is_rvc_r;
`endif
    wire br_misaligned_r;
    wire chk_trap_r, chk_fault_r;

    localparam RSP_DATAW = $bits(header_t) + (NUM_LANES * `VX_CFG_XLEN) + PC_BITS + 1 + INST_BR_BITS + LANE_WIDTH + 1 + `VX_CFG_EXT_C_ENABLED + 2 * `VX_CFG_EXT_A_ENABLED;

    wire                 rsp_valid_in;
    wire [RSP_DATAW-1:0] rsp_data_in;
    wire                 rsp_ready_in;

    wire [RSP_DATAW-1:0] alu_rsp_data = {alu_hdr_in, alu_result, cbr_dest, is_br_op, br_op, last_tid, br_misaligned
            `ifdef VX_CFG_EXT_C_ENABLE , is_rvc_in `endif
            `ifdef VX_CFG_EXT_A_ENABLE , chk_trap, chk_fault `endif };

    if (WARP_PACKETS > 1) begin : g_collector
        // A vote spanning several packets: each packet is accepted and held
        // (its header queued) while the votes accumulate; the last packet
        // (eop) completes the warp's result, and the held packets then leave
        // in order with it, the input stalled meanwhile. A SHFL on a warp of
        // several SIMD slices is held the same way while its packets' values
        // collect, and reads them as it leaves.
        // Hold releaser: the held instruction's eop packet, which dispatch
        // sends right behind the held ones, independent of this unit's output.
        // The queue holds at most one instruction's packets.
        wire is_shfl = SHFL_COLLECT && inst_is_shfl(alu_op, execute_if.data.op_args.alu.xtype);
        wire hold_op = is_shfl || (is_vote && ~(execute_if.data.header.sop && execute_if.data.header.eop));
        wire hold_fire = execute_if.valid && execute_if.ready && hold_op;

        reg                            acc_true_r, acc_false_r;
        reg [`VX_CFG_NUM_THREADS-1:0]  acc_ballot_r;
        reg                            replay_r;
        reg [`VX_CFG_XLEN-1:0]         vote_final_r;

        wire [$bits(header_t)-1:0] q_hdr;
        wire [`CLOG2(WARP_PACKETS+1)-1:0] q_size;
        wire q_pop = replay_r && rsp_ready_in;

        VX_fifo_queue #(
            .DATAW  ($bits(header_t)),
            .DEPTH  (WARP_PACKETS),
            .LUTRAM (1)
        ) hdr_queue (
            .clk      (clk),
            .reset    (reset),
            .push     (hold_fire),
            .pop      (q_pop),
            .data_in  (alu_hdr_in),
            .data_out (q_hdr),
            `UNUSED_PIN (empty),
            `UNUSED_PIN (alm_empty),
            `UNUSED_PIN (full),
            `UNUSED_PIN (alm_full),
            .size     (q_size)
        );

        always @(posedge clk) begin
            if (reset) begin
                acc_true_r   <= 1'b0;
                acc_false_r  <= 1'b0;
                acc_ballot_r <= '0;
                replay_r     <= 1'b0;
            end else begin
                if (hold_fire) begin
                    if (execute_if.data.header.eop) begin
                        acc_true_r   <= 1'b0;
                        acc_false_r  <= 1'b0;
                        acc_ballot_r <= '0;
                        replay_r     <= 1'b1;
                    end else begin
                        acc_true_r   <= has_vote_true;
                        acc_false_r  <= has_vote_false;
                        acc_ballot_r <= vote_ballot_all;
                    end
                end
                if (q_pop && (q_size == 1)) begin
                    replay_r <= 1'b0;
                end
            end
            if (hold_fire && execute_if.data.header.eop) begin
                vote_final_r <= vote_result[0];
            end
        end

        assign vote_acc_true   = acc_true_r;
        assign vote_acc_false  = acc_false_r;
        assign vote_acc_ballot = acc_ballot_r;

        header_t replay_hdr;
        assign replay_hdr = q_hdr;
        wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] replay_result;

        if (SHFL_COLLECT) begin : g_shfl_collector
            // The warp's values and active lanes, and per held packet each
            // lane's source lane (its own when that one is out of bounds).
            reg [WARP_PACKETS-1:0][NUM_LANES-1:0][`VX_CFG_XLEN-1:0] value_r;
            reg [WARP_PACKETS-1:0][NUM_LANES-1:0] active_r;
            reg shfl_r;
            wire [NUM_LANES-1:0][NT_BITS-1:0] src_lane, q_src_lane;
            wire [`VX_CFG_NUM_THREADS-1:0][`VX_CFG_XLEN-1:0] values = value_r;
            wire [`VX_CFG_NUM_THREADS-1:0] actives = active_r;

            always @(posedge clk) begin
                if (hold_fire) begin
                    shfl_r <= is_shfl;
                    for (integer p = 0; p < WARP_PACKETS; ++p) begin
                        if (execute_if.data.header.pid == WARP_PID_W'(p)) begin
                            value_r[p]  <= alu_in1;
                            active_r[p] <= execute_if.data.header.tmask;
                        end else if (execute_if.data.header.sop) begin
                            active_r[p] <= '0;
                        end
                    end
                end
            end

            VX_fifo_queue #(
                .DATAW  (NUM_LANES * NT_BITS),
                .DEPTH  (WARP_PACKETS),
                .LUTRAM (1)
            ) src_queue (
                .clk      (clk),
                .reset    (reset),
                .push     (hold_fire),
                .pop      (q_pop),
                .data_in  (src_lane),
                .data_out (q_src_lane),
                `UNUSED_PIN (empty),
                `UNUSED_PIN (alm_empty),
                `UNUSED_PIN (full),
                `UNUSED_PIN (alm_full),
                `UNUSED_PIN (size)
            );

            for (genvar i = 0; i < NUM_LANES; ++i) begin : g_i
                wire [NT_BITS-1:0] lane_id = NT_BITS'(execute_if.data.header.pid * NUM_LANES + i);
                shfl_src_t src;
                assign src = shfl_src(lane_id, alu_op[1:0], alu_in2[i]);
                assign src_lane[i] = src.in_bounds ? src.lane : lane_id;
                wire [NT_BITS-1:0] own_lane = NT_BITS'(replay_hdr.pid * NUM_LANES + i);
                wire [NT_BITS-1:0] read_lane = actives[q_src_lane[i]] ? q_src_lane[i] : own_lane;
                assign replay_result[i] = shfl_r ? values[read_lane] : vote_final_r;
            end
        end else begin : g_no_shfl_collector
            assign replay_result = {NUM_LANES{vote_final_r}};
        end

        wire [RSP_DATAW-1:0] replay_data = {replay_hdr, replay_result, PC_BITS'(0), 1'b0, INST_BR_BITS'(0), LANE_WIDTH'(0), 1'b0
            `ifdef VX_CFG_EXT_C_ENABLE , 1'b0 `endif
            `ifdef VX_CFG_EXT_A_ENABLE , 2'b00 `endif };

        assign rsp_valid_in     = replay_r || (execute_if.valid && ~hold_op);
        assign rsp_data_in      = replay_r ? replay_data : alu_rsp_data;
        assign execute_if.ready = ~replay_r && (hold_op || rsp_ready_in);
    end else begin : g_no_collector
        assign vote_acc_true    = 1'b0;
        assign vote_acc_false   = 1'b0;
        assign vote_acc_ballot  = '0;
        assign rsp_valid_in     = execute_if.valid;
        assign rsp_data_in      = alu_rsp_data;
        assign execute_if.ready = rsp_ready_in;
        `UNUSED_VAR (is_vote)
    end

    VX_elastic_buffer #(
        .DATAW (RSP_DATAW)
    ) rsp_buf (
        .clk      (clk),
        .reset    (reset),
        .valid_in (rsp_valid_in),
        .ready_in (rsp_ready_in),
        .data_in  (rsp_data_in),
        .data_out ({result_if.data.header, alu_result_r, cbr_dest_r, is_br_op_r, br_op_r, last_tid_r, br_misaligned_r
            `ifdef VX_CFG_EXT_C_ENABLE , is_rvc_r `endif
            `ifdef VX_CFG_EXT_A_ENABLE , chk_trap_r, chk_fault_r `endif }),
        .valid_out (result_if.valid),
        .ready_out (result_if.ready)
    );
`ifndef VX_CFG_EXT_A_ENABLE
    assign chk_trap_r  = 1'b0;
    assign chk_fault_r = 1'b0;
    `UNUSED_VAR (chk_fault_r)
`endif

    `UNUSED_VAR (br_op_r)
    wire is_br_neg  = inst_br_is_neg(br_op_r);
    wire is_br_less = inst_br_is_less(br_op_r);
    wire is_br_static = inst_br_is_static(br_op_r);

    wire [`VX_CFG_XLEN-1:0] br_result = alu_result_r[last_tid_r];
    wire is_less  = br_result[0];
    wire is_equal = br_result[1];

    wire result_fire = result_if.valid && result_if.ready;
    wire br_enable = result_fire && is_br_op_r && result_if.data.header.eop;
    wire br_taken = ((is_br_less ? is_less : is_equal) ^ is_br_neg) | is_br_static;

    // Synchronous traps: ECALL/EBREAK, an illegal instruction, a taken
    // transfer to a misaligned target and an atomic's failed check enter a
    // trap (redirect to mtvec);
    // MRET/SRET/URET return (restore PC from mepc). The scheduler acts on
    // these via branch_ctl_if.{is_trap,is_mret,trap_cause}.
    wire is_trap_op    = is_br_op_r && (br_op_r == INST_BR_ECALL || br_op_r == INST_BR_EBREAK || br_op_r == INST_BR_ILLEGAL);
    wire is_misaligned = br_misaligned_r && br_taken;
    wire is_trap_entry = is_trap_op || is_misaligned || chk_trap_r;
    // A trap's `dest` is its own PC (saved into mepc). The select does not wait
    // for the compare: a not-taken branch with a misaligned target ignores dest.
    wire [PC_BITS-1:0] br_dest = (is_trap_op || br_misaligned_r || chk_trap_r) ? result_if.data.header.PC
                               : is_br_static ? from_fullPC({br_result[`VX_CFG_XLEN-1:1], 1'b0})
                               : cbr_dest_r;
    wire is_mret_op    = is_br_op_r && (br_op_r == INST_BR_MRET || br_op_r == INST_BR_SRET || br_op_r == INST_BR_URET);
    reg [TRAP_CAUSE_BITS-1:0] br_trap_cause;
    always @(*) begin
        if (is_misaligned) begin
            br_trap_cause = TRAP_CAUSE_BITS'(0);  // instruction address misaligned
        end else begin
            case (br_op_r)
                INST_BR_EBREAK:  br_trap_cause = TRAP_CAUSE_BITS'(3);  // breakpoint
                INST_BR_ILLEGAL: br_trap_cause = TRAP_CAUSE_BITS'(2);  // illegal instruction
            `ifdef VX_CFG_EXT_A_ENABLE
                INST_BR_LRCHK:   br_trap_cause = TRAP_CAUSE_BITS'(4);  // load address misaligned
                // store/AMO address misaligned, or store/AMO access fault
                INST_BR_AMOCHK:  br_trap_cause = TRAP_CAUSE_BITS'(chk_fault_r ? 7 : 6);
            `endif
                default:         br_trap_cause = TRAP_CAUSE_BITS'(11); // ECALL from M-mode
            endcase
        end
    end
    wire [NW_WIDTH-1:0] br_wid;
    assign br_wid = blocked_wid(result_if.data.header.wid, NW_WIDTH'(block_idx), `VX_CFG_NUM_ALU_BLOCKS);
    if (`VX_CFG_NUM_ALU_BLOCKS == 1) begin : g_block_idx_unused
        `UNUSED_VAR (block_idx)
    end

    if (`VX_CFG_BRANCH_REG != 0) begin : g_branch_reg
        VX_pipe_register #(
            .DATAW  (1 + NW_WIDTH + 1 + PC_BITS + 1 + 1 + TRAP_CAUSE_BITS),
            .RESETW (1)
        ) branch_reg (
            .clk      (clk),
            .reset    (reset),
            .enable   (1'b1),
            .data_in  ({br_enable,           br_wid,            br_taken,            br_dest,            is_trap_entry,         is_mret_op,            br_trap_cause}),
            .data_out ({branch_ctl_if.valid, branch_ctl_if.wid, branch_ctl_if.taken, branch_ctl_if.dest, branch_ctl_if.is_trap, branch_ctl_if.is_mret, branch_ctl_if.trap_cause})
        );
    end else begin : g_branch_direct
        assign branch_ctl_if.valid      = br_enable;
        assign branch_ctl_if.wid        = br_wid;
        assign branch_ctl_if.taken      = br_taken;
        assign branch_ctl_if.dest       = br_dest;
        assign branch_ctl_if.is_trap    = is_trap_entry;
        assign branch_ctl_if.is_mret    = is_mret_op;
        assign branch_ctl_if.trap_cause = br_trap_cause;
    end

    `IGNORE_UNOPTFLAT_BEGIN
    wire [PC_BITS-1:0] current_pc = result_if.data.header.PC;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_result
    `ifdef VX_CFG_EXT_C_ENABLE
        // c.jal/c.jalr return to PC+2 (instruction is 2 bytes).
        wire [`VX_CFG_XLEN-1:0] PC_next = to_fullPC(current_pc) + (is_rvc_r ? `VX_CFG_XLEN'(2) : `VX_CFG_XLEN'(4));
    `else
        wire [`VX_CFG_XLEN-1:0] PC_next = to_fullPC(current_pc) + `VX_CFG_XLEN'(4);
    `endif
        assign result_if.data.data[i] = (is_br_op_r && is_br_static) ? PC_next : alu_result_r[i];
    end
    `IGNORE_UNOPTFLAT_END

`ifdef DBG_TRACE_PIPELINE
    always @(posedge clk) begin
        if (br_enable) begin
            `TRACE(2, ("%t: %s branch: wid=%0d, cta_id=%0d, PC=0x%0h, taken=%b, dest=0x%0h, trap=%b, cause=%0d (#%0d)\n",
                $time, INSTANCE_ID, br_wid, result_if.data.header.cta_id, to_fullPC(result_if.data.header.PC), br_taken, to_fullPC(br_dest), is_trap_entry, br_trap_cause, result_if.data.header.uuid))
        end
    end
`endif

endmodule
