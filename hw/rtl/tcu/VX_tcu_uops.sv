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
    localparam FEDP2K = TCU_FEDP2K_EN;

    // Index extractions below assume eff_ctr is at least
    // LG_N + LG_M + LG_K bits wide (k_index slice covers the top end).
    // For configs where the sparse-only MAX_UOPS encodes fewer bits than
    // the index range (NT=8 non-sym sparse: MAX_UOPS=16 → 4 bits, but
    // LG_N+LG_M+LG_K=5), pad CTR_W up so the part-selects stay in-range.
    // The extra bit reads as zero (the counter never reaches it under the
    // sparse uop count).
    localparam IDX_BITS = LG_N + LG_M + LG_K;
`ifdef TCU_WARP_WGMMA_ENABLE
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
    `STATIC_ASSERT (RV_REGS_BITS >= 6, ("the WGMMA register A fragment sits at x56: the tensor unit needs register windows with at least 64 registers"))

`ifdef VX_CFG_TCU_SPARSE_ENABLE
    localparam LG_A_SB = $clog2(TCU_A_SUB_BLOCKS);
`endif

    `UNUSED_VAR ({clk, reset, start, advance, uop_idx})

    // The MMAs name their register groups: decode puts each group's first
    // register, widened by its window, in the macro-op's rd (C/D), rs1 (A) and
    // rs2 (B), and checks that every group stays inside its window. A uop's
    // register is its group's window and the field plus the uop's offset.
    wire [RV_REGS_BITS-1:0] rc_base = ibuf_in.rd[RV_REGS_BITS-1:0];
    wire [RV_REGS_BITS-1:0] ra_base = ibuf_in.rs1[RV_REGS_BITS-1:0];
    wire [RV_REGS_BITS-1:0] rb_base = ibuf_in.rs2[RV_REGS_BITS-1:0];
    function automatic logic [RV_REGS_BITS-1:0] group_reg(input logic [RV_REGS_BITS-1:0] base, input logic [4:0] off);
        return {base[RV_REGS_BITS-1:5], base[4:0] + off};
    endfunction

    // Truncate the wide uop_idx to the bits this expander actually uses.
    wire [`UP(CTR_W)-1:0] ctr = `UP(CTR_W)'(uop_idx);

`ifdef TCU_WARP_WGMMA_ENABLE
    // is_sparse is derived from op_type (INST_TCU_*_SP variants).
    wire is_wgmma = (ibuf_in.op_type == INST_TCU_WGMMA)
              `ifdef VX_CFG_TCU_SPARSE_ENABLE
                 || (ibuf_in.op_type == INST_TCU_WGMMA_SP)
              `endif
                 ;
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    wire wg_is_sparse = (ibuf_in.op_type == INST_TCU_WGMMA_SP);
`endif
    wire wg_a_from_smem = ibuf_in.op_args.tcu.a_from_smem;
    // A dense WGMMA at XLEN 64 packs its two m-steps in each register: one
    // uop covers both, in two FEDP passes (#1098).
    // A dense uop with A in registers reads A from both rs1 and rs2 with
    // FEDP2K (the two K halves), and packed A is one register per K half
    // read as two words: either way the B descriptor takes a setup uop.
    wire wg_needs_setup = (1'(FEDP2K) || 1'(MTX_PACKED)) && !wg_a_from_smem
        `ifdef VX_CFG_TCU_SPARSE_ENABLE
            && !wg_is_sparse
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

    // Mux uop count based on cd_nregs: 0→8, 1→16, 2→32. A dense WGMMA at
    // XLEN 64 packs its two m-steps in one uop (#1098). The counts with and
    // without the setup uop are constants: the setup flag selects one, with no
    // add after it.
    localparam WG_PK_SH = MTX_PACKED ? LG_M_WG : 0;
    localparam WG_DN_NR8  = WG_UOPS_NR8  >> WG_PK_SH;
    localparam WG_DN_NR16 = WG_UOPS_NR16 >> WG_PK_SH;
    localparam WG_DN_NR32 = WG_UOPS_NR32 >> WG_PK_SH;
    reg [UOP_CTR_W-1:0] wg_uop_cnt;
    always_comb begin
        case (ibuf_in.op_args.tcu.cd_nregs)
            2'd0: wg_uop_cnt = wg_needs_setup ? UOP_CTR_W'(WG_DN_NR8 + 1)  : UOP_CTR_W'(WG_DN_NR8);
            2'd1: wg_uop_cnt = wg_needs_setup ? UOP_CTR_W'(WG_DN_NR16 + 1) : UOP_CTR_W'(WG_DN_NR16);
            default: wg_uop_cnt = wg_needs_setup ? UOP_CTR_W'(WG_DN_NR32 + 1) : UOP_CTR_W'(WG_DN_NR32);
        endcase
    `ifdef VX_CFG_TCU_SPARSE_ENABLE
        if (wg_is_sparse) begin
            case (ibuf_in.op_args.tcu.cd_nregs)
                2'd0: wg_uop_cnt = UOP_CTR_W'(WG_UOPS_SP_NR8);
                2'd1: wg_uop_cnt = UOP_CTR_W'(WG_UOPS_SP_NR16);
                default: wg_uop_cnt = UOP_CTR_W'(WG_UOPS_SP_NR32);
            endcase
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
        : ctr;
    wire is_wg_first_compute_uop = !is_wg_setup_uop && (wg_idx_ctr == '0);
    logic [`UP(LG_M_WG)-1:0] wg_m_index;
    logic [`UP(LG_K_WG)-1:0] wg_k_index;
    logic [`UP(LG_N_WG_MAX)-1:0] wg_n_index;
    wire [4:0] wg_rs3_off;
    wire [`UP(CTR_W)-1:0] wg_rs1_reg_off_dense;
    if (MTX_PACKED) begin : g_wg_pk
        // A packed dense uop (#1098) has no m field: its index is {k, n}, a
        // fixed split of the counter, so no select precedes the register
        // offsets. A sparse uop stays unpacked, {n, m}.
        always_comb begin
            wg_m_index = '0;
        `ifdef VX_CFG_TCU_SPARSE_ENABLE
            if (wg_is_sparse) begin
                wg_m_index = wg_idx_ctr[0 +: `UP(LG_M_WG)];
                wg_k_index = '0;
                wg_n_index = `UP(LG_N_WG_MAX)'(wg_idx_ctr[LG_M_WG +: `UP(LG_N_WG_MAX)]);
            end else
        `endif
            begin
                case (ibuf_in.op_args.tcu.cd_nregs)
                    2'd0: begin // 4 packed C registers, LG_N=2
                        wg_n_index = `UP(LG_N_WG_MAX)'(wg_idx_ctr[0 +: 2]);
                        wg_k_index = `UP(LG_K_WG)'(wg_idx_ctr[2 +: `UP(LG_K_WG)]);
                    end
                    2'd1: begin // 8, LG_N=3
                        wg_n_index = `UP(LG_N_WG_MAX)'(wg_idx_ctr[0 +: 3]);
                        wg_k_index = `UP(LG_K_WG)'(wg_idx_ctr[3 +: `UP(LG_K_WG)]);
                    end
                    default: begin // 16, LG_N=4
                        wg_n_index = `UP(LG_N_WG_MAX)'(wg_idx_ctr[0 +: LG_N_WG_MAX]);
                        wg_k_index = `UP(LG_K_WG)'(wg_idx_ctr[LG_N_WG_MAX +: `UP(LG_K_WG)]);
                    end
                endcase
            end
        end
        // The accumulator is the pair's register n (decode aligns the group
        // to its packed size); packed A register k holds both m-steps of K
        // half k (with FEDP2K a uop reads both halves, x56 and x57; k is 0).
    `ifdef VX_CFG_TCU_SPARSE_ENABLE
        assign wg_rs3_off = wg_is_sparse ? ((5'(wg_n_index) << LG_M_WG) | 5'(wg_m_index)) : 5'(wg_n_index);
    `else
        assign wg_rs3_off = 5'(wg_n_index);
    `endif
        assign wg_rs1_reg_off_dense = `UP(CTR_W)'(wg_k_index);
    end else begin : g_wg_unpk
        assign wg_m_index = wg_idx_ctr[0 +: `UP(LG_M_WG)];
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
        // Accumulator register index: n * m_steps + m  (n-major layout), in the
        // C/D group, which decode aligns to its size
        assign wg_rs3_off = (5'(wg_n_index) << LG_M_WG) | 5'(wg_m_index);
        // Dense A: rs1_off = m * 2 + k  (NRA=4 regs at ra_base: x56..x59)
        assign wg_rs1_reg_off_dense = (`UP(CTR_W)'(wg_m_index) << 1) | `UP(CTR_W)'(wg_k_index);
    end
    wire [RV_REGS_BITS-1:0] wg_rc = {rc_base[RV_REGS_BITS-1:5], rc_base[4:0] | wg_rs3_off};
    // Fixed A register base for RS mode: x56..x59
    localparam [RV_REGS_BITS-1:0] wg_ra_base = RV_REGS_BITS'(TCU_WG_RA);

    // Register offsets for from-reg mode
    // Sparse A: rs1_off = m  (NRA compressed to 2 regs x56,x57; x58,x59 hold metadata)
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
    // A's registers from the offset: rs1 (and with FEDP2K rs2, the next one)
    wire [RV_REGS_BITS-1:0] wg_ra_rs1, wg_ra_rs2;
    if (MTX_PACKED) begin : g_wg_ra_pk
        // Packed A is x56 + k, or x56 and x57 with FEDP2K (sparse: x56 + m):
        // the offset, at most 1, and the next register stay in the aligned
        // group, so they are ORed in with no carry.
        // (the offset is a one-bit k or m index)
        `STATIC_ASSERT ((TCU_WG_RA % 4) == 0 && LG_K_WG <= 1 && LG_M_WG <= 1,
            ("packed WGMMA A registers: a 4-aligned base and a one-bit offset"))
        if (`UP(CTR_W) > 1) begin : g_unused_wg_ra_off
            `UNUSED_VAR (wg_rs1_reg_off[`UP(CTR_W)-1 : 1])
        end
        assign wg_ra_rs1 = wg_ra_base | RV_REGS_BITS'(wg_rs1_reg_off[0]);
        assign wg_ra_rs2 = wg_ra_base | RV_REGS_BITS'(2'(wg_rs1_reg_off[0]) + 2'd1);
    end else begin : g_wg_ra
        assign wg_ra_rs1 = wg_ra_base + RV_REGS_BITS'(5'(wg_rs1_reg_off));
        assign wg_ra_rs2 = wg_ra_base + RV_REGS_BITS'(5'(wg_rs1_reg_off)) + RV_REGS_BITS'(1);
    end
`endif

`ifdef VX_CFG_TCU_SPARSE_ENABLE
    // is_sparse covers WMMA_SP (and WGMMA_SP, since the WGMMA path branches earlier).
    wire is_sparse = (ibuf_in.op_type == INST_TCU_WMMA_SP)
              `ifdef TCU_WARP_WGMMA_ENABLE
                  || (ibuf_in.op_type == INST_TCU_WGMMA_SP)
              `endif
                  ;
`endif

`ifdef VX_CFG_TCU_UMMA_ENABLE
    wire is_tmem = (ibuf_in.op_type == INST_TCU_TMEM_LD)
                || (ibuf_in.op_type == INST_TCU_TMEM_ST);
    wire [4:0] tmem_idx = 5'(uop_idx);
    // a transfer's registers stay within the operand's 32-register window:
    // decode traps one that would leave it
    wire [4:0] tmem_reg0 = (ibuf_in.op_type == INST_TCU_TMEM_LD) ? ibuf_in.rd[4:0] : ibuf_in.rs2[4:0];
    `RUNTIME_ASSERT (~(start && is_tmem) || (6'(tmem_reg0) + 6'(ibuf_in.op_args.tcu.fmt_s) + 6'd1 <= 6'd32),
        ("%t: TMEM transfer of %0d registers from window register %0d", $time, 32'(ibuf_in.op_args.tcu.fmt_s) + 1, tmem_reg0))
`endif

    // Dense RS with FEDP2K or packed registers adds one descriptor setup uop.
    // Other WGMMA modes fuse descriptor transport into their first compute uop.
    assign uop_count =
`ifdef VX_CFG_TCU_UMMA_ENABLE
        is_tmem ? (UOP_CTR_W'(ibuf_in.op_args.tcu.fmt_s) + UOP_CTR_W'(1)) :
`endif
`ifdef TCU_WARP_WGMMA_ENABLE
        is_wgmma ? wg_uop_cnt :
`endif
`ifdef VX_CFG_TCU_SPARSE_ENABLE
        is_sparse ? (SYM_SPARSE ? UOP_CTR_W'(TCU_UOPS) : UOP_CTR_W'(TCU_UOPS / 2)) :
`endif
        pk_wmma ? pk_uop_cnt :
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

    // Packed WMMA (XLEN 64, #1098), below.
    wire pk_wmma;
    wire [UOP_CTR_W-1:0] pk_uop_cnt;
    wire [2:0] pk_ra_off, pk_rb_off, pk_rc_off;
    wire [3:0] pk_step_m, pk_step_n, pk_step_k;

    // Bank-conflict-free register offsets: all three operands of a step land
    // in different GPR banks, so the RF read ports never stall. At XLEN 64
    // every dense WMMA is packed: its offsets take the dense ones' place.
    wire [`UP(CTR_W)-1:0] ra_off, rb_off, rc_off;
    if (MTX_PACKED) begin : g_off_pk
        assign ra_off = `UP(CTR_W)'(pk_ra_off);
        assign rb_off = `UP(CTR_W)'(pk_rb_off);
        assign rc_off = `UP(CTR_W)'(pk_rc_off);
    end else begin : g_off
        assign ra_off = `UP(CTR_W)'(mtx_ra_off(m_index, k_index));
        assign rb_off = `UP(CTR_W)'(mtx_rb_off(n_index, k_index));
        assign rc_off = `UP(CTR_W)'(mtx_rc_off(m_index, n_index));
    end

`ifdef VX_CFG_TCU_SPARSE_ENABLE
    if (SYM_SPARSE) begin : g_sym_off
        wire [`UP(CTR_W)-1:0] n_sp = `UP(CTR_W)'(eff_ctr[0 +: (LG_N + LG_K)]);
        wire [`UP(CTR_W)-1:0] m_sp = `UP(CTR_W)'(eff_ctr[(LG_N + LG_K) +: LG_M]);
        assign rs1_offset = is_sparse ? `UP(CTR_W)'(m_sp) : ra_off;
        assign rs2_offset = is_sparse ? `UP(CTR_W)'(n_sp) : rb_off;
        assign rs3_offset = is_sparse ? (`UP(CTR_W)'(eff_ctr) >> 1) : rc_off;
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

    // -----------------------------------------------------------------------
    // Packed WMMA (XLEN 64, #1098): a register holds two 32-bit words, and a
    // uop runs one FEDP pass per word of its result.
    //   M pairing, index {k, n, m'}: pass p is m-step 2m'+p; step_m = 2m'.
    //   K pairing, index {k, n', m}, or {k', n', m} with FEDP2K, whose passes
    //   each take both k-steps: pass s is n-step 2n'+s; step_n = 2n'.
    // The tensor core adds the pass to the step it pairs.
    // -----------------------------------------------------------------------
    if (MTX_PACKED) begin : g_pk
        localparam LG_MP = LG_M - 1;
        localparam LG_NP = LG_N - 1;
        `STATIC_ASSERT (MTX_KPAIR_OK ? (LG_M == 1 && LG_N == 2 && LG_K == 2)
                                     : (LG_M == 2 && LG_N == 1 && LG_K == 1),
            ("packed fragments cover the 8-register tile shapes"))
        wire kpair = tcu_wmma_kpair(ibuf_in.op_args.tcu.fmt_s);
        wire [31:0] c = 32'(ctr);
        // M pairing: {k, n, m'}
        wire [1:0] m_mp = 2'(c & ((1 << LG_MP) - 1));
        wire [1:0] m_n  = 2'((c >> LG_MP) & ((1 << LG_N) - 1));
        wire [1:0] m_k  = 2'((c >> (LG_MP + LG_N)) & ((1 << LG_K) - 1));
        // K pairing: {k, n', m}; with FEDP2K the uop count halves, so the k
        // field is k' (its top bit reads zero)
        wire [1:0] k_m  = 2'(c & ((1 << LG_M) - 1));
        wire [1:0] k_np = 2'((c >> LG_M) & ((1 << LG_NP) - 1));
        wire [1:0] k_k  = 2'((c >> (LG_M + LG_NP)) & ((1 << LG_K) - 1));
        wire [1:0] k_kp = FEDP2K ? k_k : (k_k >> 1);
        `UNUSED_VAR (c)
        assign pk_wmma    = (ibuf_in.op_type == INST_TCU_WMMA);
        assign pk_uop_cnt = (kpair && (FEDP2K != 0)) ? UOP_CTR_W'(TCU_UOPS / 4) : UOP_CTR_W'(TCU_UOPS / 2);
        assign pk_step_m  = kpair ? 4'(k_m) : 4'({m_mp, 1'b0});
        assign pk_step_n  = kpair ? 4'({k_np, 1'b0}) : 4'(m_n);
        assign pk_step_k  = kpair ? 4'(k_k) : 4'(m_k);
        assign pk_ra_off  = kpair ? mtx_pa_off_k(k_m, k_kp) : mtx_pa_off_m(m_mp, m_k);
        assign pk_rb_off  = kpair ? mtx_pb_off_k(k_np, k_kp) : mtx_pb_off_m(2'(m_n >> TCU_LG_B_SB), 2'(m_k >> 1));
        assign pk_rc_off  = kpair ? mtx_pc_off_k(k_m, k_np) : mtx_pc_off_m(m_mp, m_n);
    end else begin : g_no_pk
        assign pk_wmma    = 1'b0;
        assign pk_uop_cnt = '0;
        assign pk_step_m  = '0;
        assign pk_step_n  = '0;
        assign pk_step_k  = '0;
        assign pk_ra_off  = '0;
        assign pk_rb_off  = '0;
        assign pk_rc_off  = '0;
        `UNUSED_VAR ({pk_uop_cnt, pk_step_m, pk_step_n, pk_step_k, pk_ra_off, pk_rb_off, pk_rc_off})
    end

    wire [RV_REGS_BITS-1:0] rs1 = group_reg(ra_base, 5'(rs1_offset));
    wire [RV_REGS_BITS-1:0] rs2 = group_reg(rb_base, 5'(rs2_offset));
    wire [RV_REGS_BITS-1:0] rs3 = group_reg(rc_base, 5'(rs3_offset));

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
    `ifdef VX_CFG_TCU_UMMA_ENABLE
        if (is_tmem) begin
            // Uop i moves register (base + i); fmt_d carries i to the TMEM port.
            ibuf_r.op_args.tcu.fmt_d = tmem_idx;
            if (ibuf_in.op_type == INST_TCU_TMEM_LD) begin
                ibuf_r.rd = ibuf_in.rd + NUM_REGS_BITS'(tmem_idx);
            end else begin
                ibuf_r.rs2 = ibuf_in.rs2 + NUM_REGS_BITS'(tmem_idx);
            end
        end else
    `endif
    `ifdef TCU_WARP_WGMMA_ENABLE
        if (is_wgmma) begin
            ibuf_r.op_args.tcu.step_m = is_wg_setup_uop ? 4'd0 : 4'(wg_m_index);
            ibuf_r.op_args.tcu.step_n = is_wg_setup_uop ? 4'd0 : 4'(wg_n_index);
            ibuf_r.op_args.tcu.step_k = is_wg_setup_uop ? 4'd0 : 4'(wg_k_index);
            ibuf_r.wb  = !is_wg_setup_uop;
            ibuf_r.rd  = make_reg_num(REG_TYPE_I, wg_rc);
            ibuf_r.rs3 = make_reg_num(REG_TYPE_I, wg_rc);
            ibuf_r.used_rs[2] = !is_wg_setup_uop;
            if (is_wg_setup_uop) begin
                ibuf_r.used_rs[0] = 1'b0;
            end else if (is_wg_first_compute_uop && wg_a_from_smem) begin
                ibuf_r.rs1 = make_reg_num(REG_TYPE_I, RV_REGS_BITS'(10));
                ibuf_r.used_rs[0] = 1'b1;
            end else if (wg_a_from_smem) begin
                ibuf_r.rs1 = make_reg_num(REG_TYPE_I, RV_REGS_BITS'(10));
                ibuf_r.used_rs[0] = 1'b0;
            end else begin
                ibuf_r.rs1 = make_reg_num(REG_TYPE_I, wg_ra_rs1);
                ibuf_r.used_rs[0] = 1'b1;
            end
            // Dense FEDP2K RS reserves rs2 for upper A and transports the B
            // descriptor in its setup uop, as does packed RS, whose A takes
            // rs2 with FEDP2K only. Other modes read x11 on first compute.
            ibuf_r.rs2 = make_reg_num(REG_TYPE_I, RV_REGS_BITS'(11));
            if (is_wg_setup_uop || (!wg_needs_setup && is_wg_first_compute_uop)) begin
                ibuf_r.used_rs[1] = 1'b1;
            end else if (wg_needs_setup && 1'(FEDP2K)) begin
                ibuf_r.rs2 = make_reg_num(REG_TYPE_I, wg_ra_rs2);
                ibuf_r.used_rs[1] = 1'b1;
            end else begin
                ibuf_r.used_rs[1] = 1'b0;
            end
        end else
    `endif
        begin
    `ifdef VX_CFG_TCU_SPARSE_ENABLE
        if (SYM_SPARSE) begin
            ibuf_r.tmask = is_sparse
                ? (eff_ctr[0] ? ibuf_in.tmask & ~sym_mask_lo : ibuf_in.tmask &  sym_mask_lo)
                : ibuf_in.tmask;
            n_sp_s = 4'(eff_ctr[0 +: (LG_N + LG_K)]);
            m_sp_s = 4'(eff_ctr[(LG_N + LG_K) +: LG_M]);
        end

        ibuf_r.op_args.tcu.step_m = SYM_SPARSE && is_sparse ? 4'(m_sp_s) : (pk_wmma ? pk_step_m : 4'(m_index));
        ibuf_r.op_args.tcu.step_n = SYM_SPARSE && is_sparse ? 4'(n_sp_s >> LG_K) : (pk_wmma ? pk_step_n : 4'(n_index));
        ibuf_r.op_args.tcu.step_k = SYM_SPARSE && is_sparse ? 4'(0)      : (pk_wmma ? pk_step_k : 4'(k_index));
        ibuf_r.wb = 1'b1;
        ibuf_r.rd = make_reg_num(REG_TYPE_I, rs3);
        ibuf_r.rs1 = make_reg_num(REG_TYPE_I, rs1);
        ibuf_r.rs2 = make_reg_num(REG_TYPE_I, rs2);
        ibuf_r.rs3 = make_reg_num(REG_TYPE_I, rs3);
        ibuf_r.used_rs[0] = 1'b1;
        ibuf_r.used_rs[1] = 1'b1;
        ibuf_r.used_rs[2] = 1'b1;
    `else
        ibuf_r.op_args.tcu.step_m = pk_wmma ? pk_step_m : 4'(m_index);
        ibuf_r.op_args.tcu.step_n = pk_wmma ? pk_step_n : 4'(n_index);
        ibuf_r.op_args.tcu.step_k = pk_wmma ? pk_step_k : 4'(k_index);
        ibuf_r.wb  = 1'b1;
        ibuf_r.rd  = make_reg_num(REG_TYPE_I, rs3);
        ibuf_r.rs1 = make_reg_num(REG_TYPE_I, rs1);
        ibuf_r.rs2 = make_reg_num(REG_TYPE_I, rs2);
        ibuf_r.rs3 = make_reg_num(REG_TYPE_I, rs3);
        ibuf_r.used_rs[0] = 1'b1;
        ibuf_r.used_rs[1] = 1'b1;
        ibuf_r.used_rs[2] = 1'b1;
    `endif
        end
    `ifdef TCU_WARP_WGMMA_ENABLE
        if (is_wgmma) begin
            // A WGMMA issues asynchronously: its uops take no FU lock, so the
            // slice's other warps issue between them; VX_scoreboard keeps the
            // TCU itself with the warp until the last one.
            ibuf_r.fu_lock   = 1'b0;
            ibuf_r.fu_unlock = (uop_idx == (uop_count - UOP_CTR_W'(1)));
            // Expose first/last-uop predicates via op_args.tcu so downstream
            // consumers (bbuf, CTA lock) read a single source of truth.
            ibuf_r.op_args.tcu.is_first_uop = is_wg_first_compute_uop;
            ibuf_r.op_args.tcu.is_last_uop  = !is_wg_setup_uop && (uop_idx == (uop_count - UOP_CTR_W'(1)));
        end
    `endif
        // Other TCU uops retain 11: each issues alone and holds no lock.
    end

    assign ibuf_out = ibuf_r;

endmodule
