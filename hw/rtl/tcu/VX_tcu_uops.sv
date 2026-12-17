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

//
// TCU uop expander.
//
module VX_tcu_uops import VX_tcu_pkg::*, VX_gpu_pkg::*; (
    input clk,
    input reset,

    input  ibuffer_t ibuf_in,
    output ibuffer_t ibuf_out,

    input wire start,
    input wire advance,
    input wire [UOP_CTR_W-1:0] uop_idx,
    output wire [UOP_CTR_W-1:0] uop_count
);
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    // Counter sized strictly for the MMA expansion (TCU_LD handles metadata preload).
    localparam MAX_UOPS = SYM_SPARSE ? TCU_UOPS : (TCU_UOPS / 2);
`else
    localparam MAX_UOPS = TCU_UOPS;
`endif

    localparam LG_N = $clog2(TCU_N_STEPS);
    localparam LG_M = $clog2(TCU_M_STEPS);
    localparam LG_K = $clog2(TCU_K_STEPS);

    // Index extractions below assume eff_ctr is at least
    // LG_N + LG_M + LG_K bits wide (k_index slice covers the top end).
    // For configs where the sparse-only MAX_UOPS encodes fewer bits than
    // the index range (NT=8 non-sym sparse: MAX_UOPS=16 → 4 bits, but
    // LG_N+LG_M+LG_K=5), pad CTR_W up so the part-selects stay in-range.
    // The extra bit reads as zero (the counter never reaches it under the
    // sparse uop count).
    localparam IDX_BITS = LG_N + LG_M + LG_K;
`ifdef VX_CFG_TCU_WGMMA_ENABLE
  `ifdef VX_CFG_TCU_SPARSE_ENABLE
    localparam TCU_WG_K_STEPS_SP = (TCU_WG_K_STEPS > 1) ? (TCU_WG_K_STEPS / 2) : 1;
    localparam MAX_WG_UOPS_SP = TCU_WG_M_STEPS * TCU_WG_N_STEPS * TCU_WG_K_STEPS_SP;
  `ifdef VX_CFG_TCU_FEDP2K
    localparam MAX_WG_UOPS_DENSE = TCU_WG_UOPS + 1;
  `else
    localparam MAX_WG_UOPS_DENSE = TCU_WG_UOPS;
  `endif
    localparam CTR_W_MAX_WMMA = MAX_UOPS > MAX_WG_UOPS_DENSE ? MAX_UOPS : MAX_WG_UOPS_DENSE;
    localparam CTR_W_BASE = $clog2(CTR_W_MAX_WMMA > MAX_WG_UOPS_SP ? CTR_W_MAX_WMMA : MAX_WG_UOPS_SP);
  `else
  `ifdef VX_CFG_TCU_FEDP2K
    localparam MAX_WG_UOPS_DENSE = TCU_WG_UOPS + 1;
  `else
    localparam MAX_WG_UOPS_DENSE = TCU_WG_UOPS;
  `endif
    localparam CTR_W_BASE = $clog2(MAX_UOPS > MAX_WG_UOPS_DENSE ? MAX_UOPS : MAX_WG_UOPS_DENSE);
  `endif
`else
    localparam CTR_W_BASE = $clog2(MAX_UOPS);
`endif
    localparam CTR_W = (CTR_W_BASE > IDX_BITS) ? CTR_W_BASE : IDX_BITS;
    `STATIC_ASSERT (CTR_W <= UOP_CTR_W, ("invalid parameter"))

`ifdef VX_CFG_TCU_SPARSE_ENABLE
    localparam LG_A_SB = $clog2(TCU_A_SUB_BLOCKS);
`endif

    `UNUSED_VAR ({clk, reset, start, advance, uop_idx})

    // Truncate the wide uop_idx to the bits this expander actually uses.
    wire [`UP(CTR_W)-1:0] ctr = `UP(CTR_W)'(uop_idx);

`ifdef VX_CFG_TCU_WGMMA_ENABLE
    // is_sparse is derived from op_type (INST_TCU_*_SP variants).
    wire is_wgmma = (ibuf_in.op_type == INST_TCU_WGMMA)
              `ifdef VX_CFG_TCU_SPARSE_ENABLE
                 || (ibuf_in.op_type == INST_TCU_WGMMA_SP)
              `endif
              `ifdef VX_CFG_TCU_ASYNC_ENABLE
                 || tcu_op_is_async(ibuf_in.op_type)
              `endif
                 ;
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    wire wg_is_sparse = (ibuf_in.op_type == INST_TCU_WGMMA_SP)
                    `ifdef TCU_SP_STREAM_ENABLE
                     || (tcu_op_is_async(ibuf_in.op_type) && ibuf_in.op_args.tcu.fmt_d[INST_TCU_ASYNC_SP_FMT_BIT])
                    `endif
                     ;
`endif
`ifdef VX_CFG_TCU_ASYNC_ENABLE
    // Async WGMMA (SS, dense): each k-step's NRC fragments run as G groups
    // (tcu_async_groups): group 0 is fragment 0, carrying the descriptors on
    // k-step 0, and group g > 0 runs fragments 3g-2 up to 3g (at most NRC-1).
    // A group uop reads C of its first two fragments on rs1 and rs2 and of
    // its last on rs3, and writes the last (rd); VX_tcu_ctl splits it. ZC: the
    // k0 uops read no C. The commit WGMMA's uops are locked in their slot
    // (10 ... 01), so the turn's uops all reach every block before the next
    // turn's; the others are unlocked (00) and interleave with other warps'
    // instructions. A sparse one has a single k-step.
    wire is_async     = tcu_op_is_async(ibuf_in.op_type);
`ifdef TCU_SP_STREAM_ENABLE
    wire [1:0] async_ks = wg_is_sparse ? 2'd1 : 2'(TCU_WG_K_STEPS);
`else
    wire [1:0] async_ks = 2'(TCU_WG_K_STEPS);
`endif
    wire async_commit = ibuf_in.op_type[INST_TCU_ASYNC_COMMIT_BIT];
    wire async_zc     = tcu_op_async_zc(ibuf_in.op_type);
    wire async_step   = tcu_op_is_step(ibuf_in.op_type);
    wire [5:0] async_nrc = tcu_async_nrc(ibuf_in.op_args.tcu.cd_nregs);
    wire [3:0] async_ng  = tcu_async_groups(ibuf_in.op_args.tcu.cd_nregs);
    `STATIC_ASSERT (TCU_WG_K_STEPS <= 2, ("an async uop's k-step is ctr >= G"))
    `STATIC_ASSERT (TCU_WG_M_STEPS == 2, ("a fragment index is n * 2 + m"))
    wire       async_k1    = (async_ks == 2'd2) && (`UP(CTR_W)'(ctr) >= `UP(CTR_W)'(async_ng));
    wire [3:0] async_g     = 4'(ctr) - (async_k1 ? async_ng : 4'd0);
    wire [5:0] async_first = (async_g == 4'd0) ? 6'd0 : (6'(async_g) * 6'd3 - 6'd2);
    wire [1:0] async_size  = tcu_async_group_size(async_first, async_nrc);
    wire [`UP(CTR_W)-1:0] wg_ctr = is_async
        ? (`UP(CTR_W)'(async_first) + (async_k1 ? `UP(CTR_W)'(async_nrc) : '0))
        : ctr;
`else
    wire [`UP(CTR_W)-1:0] wg_ctr = ctr;
`endif
    wire wg_a_from_smem = ibuf_in.op_args.tcu.a_from_smem;
    wire wg_needs_setup =
        `ifdef VX_CFG_TCU_FEDP2K
            !wg_a_from_smem
        `ifdef VX_CFG_TCU_SPARSE_ENABLE
            && !wg_is_sparse
        `endif
        `else
            1'b0
        `endif
            ;

    // Variable NRC based on cd_nregs: 0→8, 1→16, 2→32
    // Loop order: m (inner) → n → k (outer)  [K-outer]
    // m_steps=2; k_steps is 2 normally and 1 with FEDP2K.
    // K-outer lets independent (m,n) tiles overlap FEDP latency.
    localparam LG_M_WG = $clog2(TCU_WG_M_STEPS);  // 1
    localparam LG_K_WG = $clog2(TCU_WG_K_STEPS);   // 1
    localparam LG_N_WG_MAX = $clog2(TCU_WG_N_STEPS); // 4 (for NRC=32)

    // Pre-computed (m×n) uop counts per k-step for each cd_nregs value
    localparam WG_MN_NR8  =  8;   // nrc=8:  n_steps=4,  mn=8
    localparam WG_MN_NR16 = 16;   // nrc=16: n_steps=8,  mn=16
    localparam WG_MN_NR32 = 32;   // nrc=32: n_steps=16, mn=32

    // Pre-computed compute uop counts for each cd_nregs value (dense)
    localparam WG_UOPS_NR8  =  WG_MN_NR8  * TCU_WG_K_STEPS;
    localparam WG_UOPS_NR16 = WG_MN_NR16 * TCU_WG_K_STEPS;
    localparam WG_UOPS_NR32 = WG_MN_NR32 * TCU_WG_K_STEPS;
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    localparam WG_UOPS_SP_NR8  =  WG_MN_NR8  * TCU_WG_K_STEPS_SP;
    localparam WG_UOPS_SP_NR16 = WG_MN_NR16 * TCU_WG_K_STEPS_SP;
    localparam WG_UOPS_SP_NR32 = WG_MN_NR32 * TCU_WG_K_STEPS_SP;
`endif

    // VX_tcu_bbuf sets its first-uop refetch flag on a first compute uop and
    // clears it on a last one, so a WGMMA is never a single compute uop.
    `STATIC_ASSERT (WG_UOPS_NR8 > 1, ("a dense WGMMA must have more than one compute uop"))
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    `STATIC_ASSERT (WG_UOPS_SP_NR8 > 1, ("a sparse WGMMA must have more than one compute uop"))
`endif

    // Mux uop count based on cd_nregs: 0→8, 1→16, 2→32
    reg [UOP_CTR_W-1:0] wg_uop_cnt;
    reg [UOP_CTR_W-1:0] wg_compute_uop_cnt;
    always_comb begin
        case (ibuf_in.op_args.tcu.cd_nregs)
            2'd0: wg_compute_uop_cnt = UOP_CTR_W'(WG_UOPS_NR8);
            2'd1: wg_compute_uop_cnt = UOP_CTR_W'(WG_UOPS_NR16);
            default: wg_compute_uop_cnt = UOP_CTR_W'(WG_UOPS_NR32);
        endcase
    `ifdef VX_CFG_TCU_SPARSE_ENABLE
        if (wg_is_sparse) begin
            case (ibuf_in.op_args.tcu.cd_nregs)
                2'd0: wg_compute_uop_cnt = UOP_CTR_W'(WG_UOPS_SP_NR8);
                2'd1: wg_compute_uop_cnt = UOP_CTR_W'(WG_UOPS_SP_NR16);
                default: wg_compute_uop_cnt = UOP_CTR_W'(WG_UOPS_SP_NR32);
            endcase
            wg_uop_cnt = wg_compute_uop_cnt;
        end else
    `endif
            wg_uop_cnt = wg_compute_uop_cnt + UOP_CTR_W'(wg_needs_setup);
    `ifdef VX_CFG_TCU_ASYNC_ENABLE
        if (is_async) begin
            wg_uop_cnt = UOP_CTR_W'(async_ng) * UOP_CTR_W'(async_ks);
        end
    `endif
    end

    // K-outer index extraction:
    //   Dense:  ctr = k * (n_steps * m_steps) + n * m_steps + m
    //   Sparse: ctr = n * m_steps + m  (k always 0)
    // Since n_steps varies by cd_nregs, k-index bit position shifts.
    // m is always bit 0 (m_steps=2). n and k extracted via mux.
    wire is_wg_setup_uop = wg_needs_setup && (ctr == '0);
    wire [`UP(CTR_W)-1:0] wg_idx_ctr = wg_needs_setup
        ? (is_wg_setup_uop ? '0 : (ctr - `UP(CTR_W)'(1)))
        : wg_ctr;
    wire is_wg_first_compute_uop = !is_wg_setup_uop && (wg_idx_ctr == '0);
    wire [`UP(LG_M_WG)-1:0] wg_m_index = wg_idx_ctr[0 +: `UP(LG_M_WG)];
    reg [`UP(LG_K_WG)-1:0] wg_k_index;
    reg [`UP(LG_N_WG_MAX)-1:0] wg_n_index;
    always_comb begin
    `ifdef VX_CFG_TCU_SPARSE_ENABLE
        if (wg_is_sparse) begin
            // Sparse: k always 0, n right after m
            wg_k_index = '0;
            wg_n_index = `UP(LG_N_WG_MAX)'(wg_idx_ctr[LG_M_WG +: `UP(LG_N_WG_MAX)]);
        end else
    `endif
        begin
            // Dense K-outer: m (inner) → n (middle) → k (outer)
            // n width varies by cd_nregs; k bit shifts accordingly.
            case (ibuf_in.op_args.tcu.cd_nregs)
                2'd0: begin // nrc=8, n_steps=4, LG_N=2
                    wg_n_index = `UP(LG_N_WG_MAX)'(wg_idx_ctr[LG_M_WG +: 2]);
                    wg_k_index = `UP(LG_K_WG)'(wg_idx_ctr[LG_M_WG + 2 +: `UP(LG_K_WG)]);
                end
                2'd1: begin // nrc=16, n_steps=8, LG_N=3
                    wg_n_index = `UP(LG_N_WG_MAX)'(wg_idx_ctr[LG_M_WG +: 3]);
                    wg_k_index = `UP(LG_K_WG)'(wg_idx_ctr[LG_M_WG + 3 +: `UP(LG_K_WG)]);
                end
                default: begin // nrc=32, n_steps=16, LG_N=4
                    wg_n_index = `UP(LG_N_WG_MAX)'(wg_idx_ctr[LG_M_WG +: LG_N_WG_MAX]);
                    wg_k_index = `UP(LG_K_WG)'(wg_idx_ctr[LG_M_WG + LG_N_WG_MAX +: `UP(LG_K_WG)]);
                end
            endcase
        end
    end

    // Accumulator register index: n * m_steps + m  (n-major layout)
    wire [4:0] wg_rs3_off = (5'(wg_n_index) << LG_M_WG) | 5'(wg_m_index);
    // Fixed A register base for RS mode: f24..f27
    localparam [4:0] wg_ra_base = TCU_WG_RA;

    // Register offsets for from-reg mode
    // Dense A: rs1_off = m * 2 + k  (NRA=4 regs at ra_base: f24..f27)
    // Sparse A: rs1_off = m  (NRA compressed to 2 regs f24,f25; f26,f27 hold metadata)
    wire [`UP(CTR_W)-1:0] wg_rs1_reg_off_dense = (`UP(CTR_W)'(wg_m_index) << 1) | `UP(CTR_W)'(wg_k_index);
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    wire [`UP(CTR_W)-1:0] wg_rs1_reg_off = (wg_is_sparse && !wg_a_from_smem)
        ? `UP(CTR_W)'(wg_m_index)
        : wg_rs1_reg_off_dense;
`else
    wire [`UP(CTR_W)-1:0] wg_rs1_reg_off = wg_rs1_reg_off_dense;
`endif
    if (`UP(CTR_W) > 5) begin : g_unused_wg_rs1_off
        `UNUSED_VAR (wg_rs1_reg_off[`UP(CTR_W)-1 : 5])
    end
`endif

`ifdef VX_CFG_TCU_SPARSE_ENABLE
    // is_sparse covers WMMA_SP (and WGMMA_SP, since the WGMMA path branches earlier).
    wire is_sparse = (ibuf_in.op_type == INST_TCU_WMMA_SP)
              `ifdef VX_CFG_TCU_WGMMA_ENABLE
                  || (ibuf_in.op_type == INST_TCU_WGMMA_SP)
              `endif
                  ;
`endif

    // Dense FEDP2K RS adds one descriptor setup uop. Other WGMMA modes fuse
    // descriptor transport into their first compute uop.
    assign uop_count =
`ifdef VX_CFG_TCU_WGMMA_ENABLE
        is_wgmma ? wg_uop_cnt :
`endif
`ifdef VX_CFG_TCU_SPARSE_ENABLE
        is_sparse ? (SYM_SPARSE ? UOP_CTR_W'(TCU_UOPS) : UOP_CTR_W'(TCU_UOPS / 2)) :
`endif
        UOP_CTR_W'(TCU_UOPS);

    wire [`UP(CTR_W)-1:0] eff_ctr = ctr;
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    // Parametric symmetric tmask for sparse mode
    // sym_mask_lo[t] = 1 for threads where (t % tcN) < (tcN/2)
    logic [`VX_CFG_NUM_THREADS-1:0] sym_mask_lo;
    if (SYM_SPARSE) begin : g_sym_mask
        for (genvar t = 0; t < `VX_CFG_NUM_THREADS; ++t) begin : g_bit
            assign sym_mask_lo[t] = ((t % TCU_TC_N) < (TCU_TC_N / 2)) ? 1'b1 : 1'b0;
        end
    end else begin : g_sym_mask
        assign sym_mask_lo = '0;
    end

    // Symmetric sparse issue order: every low-half uop before any high-half
    // uop, i.e. the uop counter rotated left by one bit. Uops 2r and 2r+1 of
    // sym_ctr write the two lane halves of the same accumulator register; the
    // scoreboard tracks whole registers, so issued back to back the high half
    // would wait for the low half's writeback. Rotated, the two halves are
    // half a macro apart, as the accumulator reuse of the dense k-outer order.
    // Mirrors: TcuUopGen::get (sim/simx/tcu/tcu_unit.cpp).
    wire [`UP(CTR_W)-1:0] sym_ctr;
    if (SYM_SPARSE && IDX_BITS > 1) begin : g_sym_ctr
        assign sym_ctr = `UP(CTR_W)'({eff_ctr[IDX_BITS-2:0], eff_ctr[IDX_BITS-1]});
        if (`UP(CTR_W) > IDX_BITS) begin : g_unused_upper_sym_ctr
            `UNUSED_VAR (sym_ctr[`UP(CTR_W)-1 : IDX_BITS])
        end
    end else begin : g_sym_ctr0
        assign sym_ctr = eff_ctr;
        `UNUSED_VAR (sym_ctr)
    end
`endif

    // -----------------------------------------------------------------------
    // Index extraction from uop_idx
    // -----------------------------------------------------------------------
    logic [`UP(LG_N)-1:0] n_index;
    logic [`UP(LG_M)-1:0] m_index;
    logic [`UP(LG_K)-1:0] k_index;

    if (LG_N != 0) begin : g_n_idx
        assign n_index = eff_ctr[0 +: LG_N];
    end else begin : g_n_idx0
        assign n_index = 0;
    end

    if (LG_M != 0) begin : g_m_idx
        assign m_index = eff_ctr[LG_N +: LG_M];
    end else begin : g_m_idx0
        assign m_index = 0;
    end

    if (LG_K != 0) begin : g_k_idx
        assign k_index = eff_ctr[LG_N + LG_M +: LG_K];
    end else begin : g_k_idx0
        assign k_index = 0;
    end

    // -----------------------------------------------------------------------
    // Register-offset arithmetic.
    // -----------------------------------------------------------------------
    logic [`UP(CTR_W)-1:0] rs1_offset;
    logic [`UP(CTR_W)-1:0] rs2_offset;
    logic [`UP(CTR_W)-1:0] rs3_offset;

    // Bank-conflict-free register offsets: all three operands of a step land
    // in different GPR banks, so the RF read ports never stall.
    wire [`UP(CTR_W)-1:0] ra_off = `UP(CTR_W)'(mtx_ra_off(m_index, k_index));
    wire [`UP(CTR_W)-1:0] rb_off = `UP(CTR_W)'(mtx_rb_off(n_index, k_index));
    wire [`UP(CTR_W)-1:0] rc_off = `UP(CTR_W)'(mtx_rc_off(m_index, n_index));

`ifdef VX_CFG_TCU_SPARSE_ENABLE
    if (SYM_SPARSE) begin : g_sym_off
        wire [`UP(CTR_W)-1:0] n_sp = `UP(CTR_W)'(sym_ctr[0 +: (LG_N + LG_K)]);
        wire [`UP(CTR_W)-1:0] m_sp = `UP(CTR_W)'(sym_ctr[(LG_N + LG_K) +: LG_M]);
        assign rs1_offset = is_sparse ? `UP(CTR_W)'(m_sp) : ra_off;
        assign rs2_offset = is_sparse ? `UP(CTR_W)'(n_sp) : rb_off;
        // C is permuted so that no operand of a uop shares a bank with C.
        // Mirrors: frag::rc_off_sym (sim/simx/fragment_layout.h).
        `STATIC_ASSERT (TCU_M_STEPS == 4 && TCU_N_STEPS == 2 && TCU_K_STEPS == 2,
            ("symmetric sparse C offsets assume 4 M steps, 2 N steps, 2 K steps"))
        wire [`UP(CTR_W)-1:0] rc_off_sym = `UP(CTR_W)'(mtx_rc_off_sym(`UP(MTX_LG_M)'(m_sp), `UP(MTX_LG_N)'(n_sp >> LG_K)));
        assign rs3_offset = is_sparse ? rc_off_sym : rc_off;
    end else begin : g_def_off
        // Non-symmetric sparse: A stays identity; B and C are permuted.
        wire [`UP(CTR_W)-1:0] rb_off_sp = `UP(CTR_W)'(mtx_rb_off_sp(n_index, k_index));
        wire [`UP(CTR_W)-1:0] rc_off_sp = `UP(CTR_W)'(mtx_rc_off_sp(m_index, n_index));
        assign rs1_offset = is_sparse
            ? ((`UP(CTR_W)'(m_index) >> LG_A_SB) << (LG_K / 2)) | `UP(CTR_W)'(k_index)
            : ra_off;
        assign rs2_offset = is_sparse ? rb_off_sp : rb_off;
        assign rs3_offset = is_sparse ? rc_off_sp : rc_off;
    end
`else
    assign rs1_offset = ra_off;
    assign rs2_offset = rb_off;
    assign rs3_offset = rc_off;
`endif
    // Suppress Verilator warnings for upper bits widened by WGMMA/SPARSE.
    if (`UP(CTR_W) > LG_N+LG_M+LG_K) begin : g_unused_upper_eff_ctr
        `UNUSED_VAR (eff_ctr[`UP(CTR_W)-1 : LG_N+LG_M+LG_K])
    end
    if (`UP(CTR_W) > 5) begin : g_unused_upper_offsets
        `UNUSED_VAR (rs1_offset[`UP(CTR_W)-1 : 5])
        `UNUSED_VAR (rs2_offset[`UP(CTR_W)-1 : 5])
        `UNUSED_VAR (rs3_offset[`UP(CTR_W)-1 : 5])
    end

    wire [4:0] rs1 = TCU_RA + 5'(rs1_offset);
    wire [4:0] rs2 = TCU_RB + 5'(rs2_offset);
    wire [4:0] rs3 = TCU_RC + 5'(rs3_offset);

    // -----------------------------------------------------------------------
    // Output uop assembly.
    // -----------------------------------------------------------------------
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    logic [3:0] n_sp_s;
    logic [3:0] m_sp_s;
`endif

    ibuffer_t ibuf_r;
    always_comb begin
        ibuf_r = ibuf_in;
    `ifdef VX_CFG_TCU_SPARSE_ENABLE
        n_sp_s = '0;
        m_sp_s = '0;
    `endif
    `ifdef VX_CFG_TCU_WGMMA_ENABLE
        if (is_wgmma) begin
            ibuf_r.op_args.tcu.step_m = is_wg_setup_uop ? 4'd0 : 4'(wg_m_index);
            ibuf_r.op_args.tcu.step_n = is_wg_setup_uop ? 4'd0 : 4'(wg_n_index);
            ibuf_r.op_args.tcu.step_k = is_wg_setup_uop ? 4'd0 : 4'(wg_k_index);
            ibuf_r.wb  = !is_wg_setup_uop;
            ibuf_r.rd  = make_reg_num(REG_TYPE_F, TCU_WG_RC + wg_rs3_off);
            ibuf_r.rs3 = make_reg_num(REG_TYPE_F, TCU_WG_RC + wg_rs3_off);
            ibuf_r.used_rs[2] = !is_wg_setup_uop;
            if (is_wg_setup_uop) begin
                ibuf_r.used_rs[0] = 1'b0;
            end else if (is_wg_first_compute_uop && wg_a_from_smem) begin
                ibuf_r.rs1 = make_reg_num(REG_TYPE_I, 5'd10);
                ibuf_r.used_rs[0] = 1'b1;
            end else if (wg_a_from_smem) begin
                ibuf_r.rs1 = make_reg_num(REG_TYPE_I, 5'd10);
                ibuf_r.used_rs[0] = 1'b0;
            end else begin
                ibuf_r.rs1 = make_reg_num(REG_TYPE_F, wg_ra_base + 5'(wg_rs1_reg_off));
                ibuf_r.used_rs[0] = 1'b1;
            end
            // Dense FEDP2K RS reserves rs2 for upper A and transports the B
            // descriptor in its setup uop. Other modes read x11 on first compute.
            ibuf_r.rs2 = make_reg_num(REG_TYPE_I, 5'd11);
            if (is_wg_setup_uop || (!wg_needs_setup && is_wg_first_compute_uop)) begin
                ibuf_r.used_rs[1] = 1'b1;
            end else if (wg_needs_setup) begin
                ibuf_r.rs2 = make_reg_num(REG_TYPE_F, wg_ra_base + 5'(wg_rs1_reg_off) + 5'd1);
                ibuf_r.used_rs[1] = 1'b1;
            end else begin
                ibuf_r.used_rs[1] = 1'b0;
            end
        `ifdef VX_CFG_TCU_ASYNC_ENABLE
            if (is_async) begin
                ibuf_r.rd  = make_reg_num(REG_TYPE_F, TCU_WG_RC + wg_rs3_off + 5'(async_size) - 5'd1);
                ibuf_r.rs3 = ibuf_r.rd;
                if (async_size >= 2'd2) begin
                    ibuf_r.rs1 = make_reg_num(REG_TYPE_F, TCU_WG_RC + wg_rs3_off);
                    ibuf_r.used_rs[0] = 1'b1;
                end
                if (async_size == 2'd3) begin
                    ibuf_r.rs2 = make_reg_num(REG_TYPE_F, TCU_WG_RC + wg_rs3_off + 5'd1);
                    ibuf_r.used_rs[1] = 1'b1;
                end
                if (async_zc && (wg_k_index == '0)) begin
                    ibuf_r.used_rs[2] = 1'b0;
                    if (async_size >= 2'd2) begin
                        ibuf_r.used_rs[0] = 1'b0;
                        ibuf_r.used_rs[1] = 1'b0;
                    end
                end
                // the step form's descriptors come from the TCU: its first
                // uop reads neither a0 nor a1
                if (async_step && is_wg_first_compute_uop) begin
                    ibuf_r.used_rs[0] = 1'b0;
                    ibuf_r.used_rs[1] = 1'b0;
                end
            end
        `endif
        end else
    `endif
        begin
    `ifdef VX_CFG_TCU_SPARSE_ENABLE
        if (SYM_SPARSE) begin
            ibuf_r.tmask = is_sparse
                ? (sym_ctr[0] ? ibuf_in.tmask & ~sym_mask_lo : ibuf_in.tmask &  sym_mask_lo)
                : ibuf_in.tmask;
            n_sp_s = 4'(sym_ctr[0 +: (LG_N + LG_K)]);
            m_sp_s = 4'(sym_ctr[(LG_N + LG_K) +: LG_M]);
        end

        ibuf_r.op_args.tcu.step_m = SYM_SPARSE && is_sparse ? 4'(m_sp_s) : 4'(m_index);
        ibuf_r.op_args.tcu.step_n = SYM_SPARSE && is_sparse ? 4'(n_sp_s >> LG_K) : 4'(n_index);
        ibuf_r.op_args.tcu.step_k = SYM_SPARSE && is_sparse ? 4'(0)      : 4'(k_index);
        ibuf_r.wb = 1'b1;
        ibuf_r.rd = make_reg_num(REG_TYPE_F, rs3);
        ibuf_r.rs1 = make_reg_num(REG_TYPE_F, rs1);
        ibuf_r.rs2 = make_reg_num(REG_TYPE_F, rs2);
        ibuf_r.rs3 = make_reg_num(REG_TYPE_F, rs3);
        ibuf_r.used_rs[0] = 1'b1;
        ibuf_r.used_rs[1] = 1'b1;
        ibuf_r.used_rs[2] = 1'b1;
    `else
        ibuf_r.op_args.tcu.step_m = 4'(m_index);
        ibuf_r.op_args.tcu.step_n = 4'(n_index);
        ibuf_r.op_args.tcu.step_k = 4'(k_index);
        ibuf_r.wb  = 1'b1;
        ibuf_r.rd  = make_reg_num(REG_TYPE_F, rs3);
        ibuf_r.rs1 = make_reg_num(REG_TYPE_F, rs1);
        ibuf_r.rs2 = make_reg_num(REG_TYPE_F, rs2);
        ibuf_r.rs3 = make_reg_num(REG_TYPE_F, rs3);
        ibuf_r.used_rs[0] = 1'b1;
        ibuf_r.used_rs[1] = 1'b1;
        ibuf_r.used_rs[2] = 1'b1;
    `endif
        end
    `ifdef VX_CFG_TCU_WGMMA_ENABLE
        if (is_wgmma) begin
            ibuf_r.fu_lock   = (uop_idx == '0);
            ibuf_r.fu_unlock = (uop_idx == (uop_count - UOP_CTR_W'(1)));
        `ifdef VX_CFG_TCU_ASYNC_ENABLE
            if (is_async && !async_commit) begin
                ibuf_r.fu_lock   = 1'b0;
                ibuf_r.fu_unlock = 1'b0;
            end
        `endif
            // Expose first/last-uop predicates via op_args.tcu so downstream
            // consumers (bbuf, lockstep) read a single source of truth.
            ibuf_r.op_args.tcu.is_first_uop = is_wg_first_compute_uop;
            ibuf_r.op_args.tcu.is_last_uop  = !is_wg_setup_uop && (uop_idx == (uop_count - UOP_CTR_W'(1)));
        end
    `endif
        // Other TCU uops retain 11 so they cannot enter a locked WGMMA sequence.
    end

    assign ibuf_out = ibuf_r;

endmodule
