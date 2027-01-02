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

`ifndef VX_TCU_PKG_VH
`define VX_TCU_PKG_VH

`include "VX_define.vh"

`IGNORE_UNUSED_BEGIN

package VX_tcu_pkg;

`ifdef SIMULATION
`ifdef SV_DPI
    `include "dpi_trace.vh"
`endif
`endif

    import VX_gpu_pkg::*;

    // WARNING: Changing this list requires updating format utility functions below
    // Supported floating-point types (prefer setting bfloat versions to odd)
    localparam TCU_FP32_ID  = 0;
    localparam TCU_TF32_ID  = 1;
    localparam TCU_FP16_ID  = 2;
    localparam TCU_BF16_ID  = 3;
    localparam TCU_FP8_ID   = 4;
    localparam TCU_BF8_ID   = 5;
    // MX formats have 2nd-MSB set
    localparam TCU_MXFP8_ID = 8;
    localparam TCU_MXBF8_ID = 9;
    localparam TCU_MXFP4_ID = 10;
    localparam TCU_NVFP4_ID = 11;
    localparam TCU_LNSF4_ID = 12;
    // Supported integer-point types (prefer setting unsigned versions to even)
    localparam TCU_I32_ID   = 16;
    localparam TCU_I8_ID    = 17;
    localparam TCU_U8_ID    = 18;
    localparam TCU_I4_ID    = 19;
    localparam TCU_U4_ID    = 20;
    localparam TCU_FMT_WIDTH= 5;

    // Set configuration parameters
    localparam TCU_NT = MTX_NT;

    localparam TCU_WG_NRA = 4;  // A registers per warp (fixed)
    localparam TCU_WG_NR = 32;  // max NRC (C/D registers, variable via cd_nregs)

    // Tile and block dimensions: the warp's matrix fragment geometry
    localparam TCU_TILE_M = MTX_TILE_M;
    localparam TCU_TILE_N = MTX_TILE_N;
    localparam TCU_TILE_K = MTX_TILE_K;

    localparam TCU_BLOCK_CAP = MTX_BLOCK_CAP;
    localparam TCU_TC_M = MTX_TC_M;
    localparam TCU_TC_N = MTX_TC_N;
    localparam TCU_TC_K = MTX_TC_K;

    // The FEDP array's rows (VX_tcu_core): a PE computes VX_CFG_TCU_PE_RATIO
    // outputs in turn, column slices first.
    localparam TCU_PE_M = TCU_TC_M / (`VX_CFG_TCU_PE_RATIO / `MIN(`VX_CFG_TCU_PE_RATIO, TCU_TC_N));
    // A micro-op's control as the array's operand selects decode it: its
    // op_type above its op_args, and at XLEN 64 its packed word selects
    // (tcu_pe_sel) below them.
    localparam TCU_PE_SEL_W  = MTX_PACKED ? 5 : 0;
    localparam TCU_PE_CTRL_W = INST_OP_BITS + INST_ARGS_BITS + TCU_PE_SEL_W;

    // Step counts
    localparam TCU_M_STEPS = MTX_M_STEPS;
    localparam TCU_N_STEPS = MTX_N_STEPS;
    localparam TCU_K_STEPS = MTX_K_STEPS;

    // A micro-tiling
    localparam TCU_A_BLOCK_SIZE = TCU_TC_M * TCU_TC_K;
    localparam TCU_A_SUB_BLOCKS = TCU_BLOCK_CAP / TCU_A_BLOCK_SIZE;

    // B micro-tiling (dense)
    localparam TCU_B_BLOCK_SIZE = TCU_TC_K * TCU_TC_N;
    localparam TCU_B_SUB_BLOCKS = MTX_B_SUB_BLOCKS;

    // WGMMA per-warp tile dimensions (NRA=4 fixed, NRC=NR variable).
    // Derived from block geometry: xtileM = 2*tcM, xtileK = 2*tcK.
    // Dense FEDP width doubles under VX_CFG_TCU_FEDP2K
    localparam TCU_WG_TILE_M = 2 * TCU_TC_M;
    localparam TCU_WG_TILE_K = 2 * TCU_TC_K;
`ifdef VX_CFG_TCU_FEDP2K
    localparam TCU_WG_FEDP_K = 2 * TCU_TC_K;
    localparam TCU_FEDP2K_EN = 1;
`else
    localparam TCU_WG_FEDP_K = TCU_TC_K;
    localparam TCU_FEDP2K_EN = 0;
`endif
    localparam TCU_WG_TILE_N = (TCU_WG_NR * TCU_NT) / TCU_WG_TILE_M;

    // WG step counts: block geometry (TC_M/TC_N/TC_K) unchanged, tile is larger
    localparam TCU_WG_M_STEPS = TCU_WG_TILE_M / TCU_TC_M;
    localparam TCU_WG_N_STEPS = TCU_WG_TILE_N / TCU_TC_N;
    localparam TCU_WG_K_STEPS = TCU_WG_TILE_K / TCU_WG_FEDP_K;

    localparam TCU_WG_UOPS = TCU_WG_M_STEPS * TCU_WG_N_STEPS * TCU_WG_K_STEPS;

    // WG A/B micro-tiling (block geometry is shared with non-WG)
    localparam TCU_WG_A_BLOCK_SIZE = TCU_TC_M * TCU_TC_K;
    localparam TCU_WG_A_DATA_SIZE  = TCU_TC_M * TCU_WG_FEDP_K;
    localparam TCU_WG_A_SUB_BLOCKS = TCU_BLOCK_CAP / TCU_WG_A_BLOCK_SIZE;

    localparam TCU_WG_B_BLOCK_SIZE = TCU_WG_FEDP_K * TCU_TC_N;
    localparam TCU_WG_B_SUB_BLOCKS = TCU_BLOCK_CAP / TCU_WG_B_BLOCK_SIZE;

    // WGMMA shared-memory descriptor: the slab's local-memory byte offset,
    // and above it the row stride in 32-bit words. The offset's bit 0, which a
    // word-aligned slab leaves zero, marks a swizzled operand.
    localparam TCU_SMEM_DESC_OFF_BITS = 18;
    localparam TCU_SMEM_DESC_SWZ_BIT  = 0;

    // Symmetric sparse flag (NT=4, NT=16: block_em == block_en). It selects the
    // WMMA_SP layout only: WGMMA_SP always reads the full interleaved layout.
    localparam SYM_SPARSE = MTX_SYM_SPARSE;

    // B micro-tiling (sparse 2:4)
    // NT=8/32: standard interleaved layout (tcK × tcN × 2 = NT lanes per block)
    // NT=16 (SYM_SPARSE): WMMA_SP uses column-pair layout (2 cols × tcK × 2 = NT lanes);
    //   WGMMA_SP needs the full tcK × tcN × 2 candidate lanes (may exceed TCU_BLOCK_CAP).
    localparam TCU_B_BLOCK_SIZE_SP    = SYM_SPARSE ? TCU_BLOCK_CAP : (TCU_TC_K * TCU_TC_N) * 2;
    localparam TCU_B_SUB_BLOCKS_SP    = TCU_BLOCK_CAP / TCU_B_BLOCK_SIZE_SP;
    // WGMMA_SP always needs the full candidate lane set, regardless of SYM_SPARSE.
    localparam TCU_WG_B_BLOCK_SIZE_SP = TCU_TC_K * TCU_TC_N * 2;
    // A tensor op's sparse step (UMMA builds, FEDP2K) fills the doubled-K FEDP
    // with compressed A, as Blackwell's sparse tcgen05.mma: it needs two half-K
    // metadata banks per m-step.
`ifdef TCU_SP_FULLK
    localparam TCU_WG_SP_FULLK   = (TCU_K_STEPS / 2 >= 2) ? 1 : 0;
`else
    localparam TCU_WG_SP_FULLK   = 0;
`endif
    localparam TCU_WG_SP_K_WORDS = (TCU_WG_SP_FULLK != 0) ? TCU_WG_FEDP_K : TCU_TC_K;
    localparam TCU_WG_B_KMAJ_SIZE_SP = TCU_WG_SP_K_WORDS * TCU_TC_N * 2;
    localparam TCU_WG_RS2_WIDTH_DENSE =
        (TCU_WG_B_BLOCK_SIZE > TCU_BLOCK_CAP) ? TCU_WG_B_BLOCK_SIZE : TCU_BLOCK_CAP;
    localparam TCU_WG_RS2_WIDTH_SP =
        (TCU_WG_B_KMAJ_SIZE_SP > TCU_WG_B_BLOCK_SIZE_SP) ? TCU_WG_B_KMAJ_SIZE_SP : TCU_WG_B_BLOCK_SIZE_SP;
    localparam TCU_WG_RS2_WIDTH = `VX_CFG_TCU_SPARSE_ENABLED
        ? ((TCU_WG_RS2_WIDTH_SP > TCU_WG_RS2_WIDTH_DENSE) ? TCU_WG_RS2_WIDTH_SP : TCU_WG_RS2_WIDTH_DENSE)
        : TCU_WG_RS2_WIDTH_DENSE;

    localparam TCU_MIN_FMT_WIDTH = 4; //int4
    localparam TCU_MAX_ELT_RATIO = 32 / TCU_MIN_FMT_WIDTH;

    // Max metadata widths (sized for widest type: 4-bit elements, I_RATIO=8)
    localparam TCU_MAX_META_ROW_WIDTH   = TCU_TC_K * 2 * TCU_MAX_ELT_RATIO;
    localparam TCU_MAX_META_BLOCK_WIDTH = TCU_NT   * 2 * TCU_MAX_ELT_RATIO;

    // Meta-store micro-op expansion parameters (WMMA)
    localparam TCU_META_PER_WARP_DEPTH = TCU_M_STEPS * (TCU_K_STEPS / 2);
    localparam TCU_META_COLS_PER_LOAD  = (TCU_BLOCK_CAP >= TCU_META_PER_WARP_DEPTH)
        ? (TCU_BLOCK_CAP / TCU_META_PER_WARP_DEPTH) : 1;

    // Partial-bank write parameters (NT < PER_WARP_DEPTH)
    localparam TCU_BANKS_PER_STORE = (TCU_NT < TCU_META_PER_WARP_DEPTH)
        ? TCU_NT : TCU_META_PER_WARP_DEPTH;
    localparam TCU_STORES_PER_COL = (TCU_META_PER_WARP_DEPTH + TCU_NT - 1) / TCU_NT;

`ifdef VX_CFG_TCU_WGMMA_ENABLE
    // Meta-store micro-op expansion parameters (WGMMA RS sparse)
    localparam TCU_WG_META_PER_WARP_DEPTH = TCU_WG_M_STEPS * (TCU_WG_K_STEPS / 2);
    localparam TCU_WG_META_COLS_PER_LOAD  = (TCU_BLOCK_CAP >= TCU_WG_META_PER_WARP_DEPTH)
        ? (TCU_BLOCK_CAP / TCU_WG_META_PER_WARP_DEPTH) : 1;
    localparam TCU_WG_STORES_PER_COL = (TCU_WG_META_PER_WARP_DEPTH + TCU_NT - 1) / TCU_NT;
`endif

    // Register counts
    localparam TCU_NRA = (TCU_TILE_M * TCU_TILE_K) / TCU_NT;
    localparam TCU_NRB = MTX_NRB;
    localparam TCU_NRC = (TCU_TILE_M * TCU_TILE_N) / TCU_NT;

    // The MMAs name their C/D, A and B register groups (decode checks them);
    // the one fragment still at a fixed register is a WGMMA's A in registers,
    // x56..x59.
    localparam TCU_WG_RA = 56;

    localparam TCU_UOPS = TCU_M_STEPS * TCU_N_STEPS * TCU_K_STEPS;

    localparam TCU_LG_M    = MTX_LG_M;
    localparam TCU_LG_N    = MTX_LG_N;
    localparam TCU_LG_K    = MTX_LG_K;
    localparam TCU_LG_B_SB = MTX_LG_B_SB;

    // K steps one instruction walks: a tensor op is a single step.
    localparam TCU_SWZ_K_STEPS = `VX_CFG_TCU_UMMA_ENABLED ? 1 : TCU_WG_K_STEPS;

    // A swizzled operand: the row stride is a power-of-two number of K-slices
    // up to a bank-row, and the first row starts a group of TCU_SWZ_COLS rows
    // early enough that the K steps' slices of each row stay below the stride
    // (any bank-row starts one when the stride is a bank-row).
    function automatic logic tcu_swizzle_legal(input logic [31:0] desc);
        automatic int unsigned base   = 32'(desc[TCU_SMEM_DESC_OFF_BITS-1:0]) >> 2;
        automatic int unsigned stride = 32'(desc[31:TCU_SMEM_DESC_OFF_BITS]);
        return (stride != 0) && ((stride & (stride - 1)) == 0)
            && (stride >= TCU_WG_FEDP_K) && (stride <= TCU_SWZ_COLS * TCU_WG_FEDP_K)
            && (base % TCU_WG_FEDP_K == 0)
            && ((stride == TCU_SWZ_COLS * TCU_WG_FEDP_K)
             || (base % (TCU_SWZ_COLS * stride) + TCU_SWZ_K_STEPS * TCU_WG_FEDP_K <= stride));
    endfunction

    function automatic int unsigned mx_fedp_sf_count(
        input int unsigned data_bits,
        input int unsigned block_elems
    );
        automatic int unsigned sparse_ratio = `VX_CFG_TCU_SPARSE_ENABLED ? 2 : 1;
        automatic int unsigned fedp_elems = TCU_WG_FEDP_K * (32 / data_bits) * sparse_ratio;
        return (fedp_elems + block_elems - 1) / block_elems;
    endfunction

    // Per-format scale-factor counts, folded into TCU_MX_MAX_SF below.
    //
    // These are localparams rather than the one zero-argument helper function
    // they replace, because sv2v miscompiles a ZERO-ARGUMENT function while
    // folding an argument-taking one correctly: mx_fedp_sf_count() above
    // disappears from the generated Verilog entirely, but a `mx_max_fedp_sf()`
    // came out as a hierarchically-qualified call carrying a spurious argument,
    //   ...tcu_core.VX_tcu_pkg_mx_max_fedp_sf(0)
    // which Yosys rejects with "syntax error, unexpected '('". It only surfaced
    // once the module sat inside generate scopes, so the standalone `tcu` DUT
    // synthesized while `tensor` -- the same RTL nested under
    // g_cores[].tcu_unit.g_blocks[].tcu_core -- failed asic_gate before Yosys
    // read a line. Expressing the value as constants avoids that folding path.
    //
    // A disabled format contributes 1, matching the old max_sf = 1 seed, so the
    // computed value is unchanged for every configuration.
`ifdef VX_CFG_TCU_FP8_ENABLE
    localparam TCU_MX_SF_FP8 = mx_fedp_sf_count(8, 32);
`else
    localparam TCU_MX_SF_FP8 = 1;
`endif
`ifdef VX_CFG_TCU_MXFP4_ENABLE
    localparam TCU_MX_SF_MXFP4 = mx_fedp_sf_count(4, 32);
`else
    localparam TCU_MX_SF_MXFP4 = 1;
`endif
`ifdef VX_CFG_TCU_NVFP4_ENABLE
    localparam TCU_MX_SF_NVFP4 = mx_fedp_sf_count(4, 16);
`else
    localparam TCU_MX_SF_NVFP4 = 1;
`endif
`ifdef VX_CFG_TCU_LNSF4_ENABLE
    localparam TCU_MX_SF_LNSF4 = mx_fedp_sf_count(4, 16);
`else
    localparam TCU_MX_SF_LNSF4 = 1;
`endif

    localparam TCU_MX_MAX_SF = `MAX(`MAX(TCU_MX_SF_FP8, TCU_MX_SF_MXFP4),
                                    `MAX(TCU_MX_SF_NVFP4, TCU_MX_SF_LNSF4));

    // MX block scales span 2^-254 .. 2^256 on top of the elements' own range.
    `ifdef VX_CFG_TCU_TF32_ENABLE
        localparam TCU_EXP_BITS = 10;
    `elsif VX_CFG_TCU_FP16_ENABLE
        localparam TCU_EXP_BITS = 10;
    `elsif VX_CFG_TCU_MX_ENABLE
        localparam TCU_EXP_BITS = 10;
    `else
        localparam TCU_EXP_BITS = 9;
    `endif

    typedef struct packed {
        logic is_zero;
        logic is_sub;
        logic is_inf;
        logic is_nan;
    } fedp_class_t;

    typedef struct packed {
        logic is_inf;
        logic is_nan;
        logic sign;
    } fedp_excep_t;

    function automatic int exp_bits(input int fmt);
        case (fmt)
            TCU_FP32_ID: return 8;
            TCU_FP16_ID: return 5;
            TCU_BF16_ID: return 8;
            TCU_FP8_ID:  return 4;
            TCU_BF8_ID:  return 5;
            TCU_TF32_ID: return 8;
            default:     return 0;
        endcase
    endfunction

    function automatic int sig_bits(input int fmt);
        case (fmt)
            TCU_FP32_ID: return 23;
            TCU_FP16_ID: return 10;
            TCU_BF16_ID: return 7;
            TCU_FP8_ID:  return 3;
            TCU_BF8_ID:  return 2;
            TCU_TF32_ID: return 10;
            default:     return 0;
        endcase
    endfunction

    function automatic int sign_pos(input int fmt);
        case (fmt)
            TCU_FP32_ID: return 31;
            TCU_FP16_ID: return 15;
            TCU_BF16_ID: return 15;
            TCU_FP8_ID:  return 7;
            TCU_BF8_ID:  return 7;
            TCU_TF32_ID: return 18;
            default:     return 0;
        endcase
    endfunction

    function automatic int unsigned tcu_fmt_width(input logic [TCU_FMT_WIDTH-1:0] fmt);
        case (fmt)
            TCU_FP16_ID, TCU_BF16_ID:
                return 16;
            TCU_MXFP4_ID, TCU_NVFP4_ID, TCU_I4_ID, TCU_U4_ID:
                return 4;
        `ifdef VX_CFG_TCU_LNSF4_ENABLE
            TCU_LNSF4_ID:
                return 4;
        `endif
            TCU_FP8_ID,
            TCU_BF8_ID,
            TCU_I8_ID,
            TCU_U8_ID,
            TCU_MXFP8_ID,
            TCU_MXBF8_ID:
                return 8;
            TCU_FP32_ID,
            TCU_I32_ID,
            TCU_TF32_ID:
                return 32;
            default:
                return 0;
        endcase
    endfunction

    // A format code some format has (the list above); an MMA naming another
    // code is illegal. The output format follows the input format: int32 for
    // the integer formats, fp32 for the others.
    function automatic logic tcu_fmt_defined(input logic [TCU_FMT_WIDTH-1:0] fmt);
        case (fmt)
            TCU_FP32_ID, TCU_TF32_ID, TCU_FP16_ID, TCU_BF16_ID, TCU_FP8_ID, TCU_BF8_ID,
            TCU_MXFP8_ID, TCU_MXBF8_ID, TCU_MXFP4_ID, TCU_NVFP4_ID, TCU_LNSF4_ID,
            TCU_I32_ID, TCU_I8_ID, TCU_U8_ID, TCU_I4_ID, TCU_U4_ID:
                return 1'b1;
            default:
                return 1'b0;
        endcase
    endfunction

    function automatic logic [TCU_FMT_WIDTH-1:0] tcu_fmt_output(input logic [TCU_FMT_WIDTH-1:0] fmt);
        return tcu_fmt_is_int(fmt) ? TCU_FMT_WIDTH'(TCU_I32_ID) : TCU_FMT_WIDTH'(TCU_FP32_ID);
    endfunction

    function automatic logic tcu_fmt_is_int(input logic [TCU_FMT_WIDTH-1:0] fmt);
        return fmt[TCU_FMT_WIDTH-1];
    endfunction

    function automatic logic tcu_fmt_is_signed_int(input logic [TCU_FMT_WIDTH-2:0] int_fmt);
        return int_fmt[0];
    endfunction

    function automatic logic tcu_fmt_is_bfloat(input logic [TCU_FMT_WIDTH-2:0] float_fmt);
        return float_fmt[0];
    endfunction

    function automatic logic tcu_fmt_is_mx(input logic [TCU_FMT_WIDTH-1:0] fmt);
        case (fmt)
            TCU_MXFP8_ID, TCU_MXBF8_ID, TCU_MXFP4_ID, TCU_NVFP4_ID:
                return 1'b1;
        `ifdef VX_CFG_TCU_LNSF4_ENABLE
            TCU_LNSF4_ID:
                return 1'b1;
        `endif
            default:
                return 1'b0;
        endcase
    endfunction

    // A packed WMMA's pairing (XLEN 64): its two passes pair along K
    // where a B register holds two B sub-blocks, along M elsewhere and for
    // the block-scaled formats, whose scales follow the k-step. The pairing
    // is the fragments' register layout, so every block-scaled format pairs
    // along M whether or not this build computes it.
    function automatic logic tcu_wmma_kpair(input logic [TCU_FMT_WIDTH-1:0] fmt);
        return 1'(MTX_PACKED && MTX_KPAIR_OK)
            && !((fmt >= TCU_FMT_WIDTH'(TCU_MXFP8_ID)) && (fmt <= TCU_FMT_WIDTH'(TCU_LNSF4_ID)));
    endfunction

    // A micro-op's packed selects, decoded ahead of the dispatch
    // buffer's per-row control copies, so the array reads them from
    // registers: {takes a result slot, takes one and runs two passes, along
    // K, A's word when along K, B's word}. A WMMA along K reads A and B word
    // k[0] (both words at once with FEDP2K); along M, B reads word k[0] and A
    // the pass's word. A result slot is a compute micro-op's or a WG_COMMIT's.
    function automatic logic [4:0] tcu_pe_sel(input logic [INST_OP_BITS-1:0] op_type,
                                              input logic [TCU_FMT_WIDTH-1:0] fmt_s,
                                              input logic [3:0] step_k,
                                              input logic wb);
        logic wm_pk = 1'(MTX_PACKED) && (op_type == INST_TCU_WMMA);
        logic kpair = wm_pk && tcu_wmma_kpair(fmt_s);
        logic fedp2k = (TCU_FEDP2K_EN != 0);
    `ifdef TCU_WARP_WGMMA_ENABLE
        logic two_pass = wm_pk || (1'(MTX_PACKED) && (op_type == INST_TCU_WGMMA));
        logic slot = wb || (op_type == INST_TCU_WG_COMMIT);
    `else
        logic two_pass = wm_pk;
        logic slot = wb;
    `endif
        return {slot, slot && two_pass, kpair, kpair && step_k[0] && !fedp2k, wm_pk && !(kpair && fedp2k) && step_k[0]};
    endfunction

    // A micro-op's per-row control copy (VX_tcu_dispatch_buf).
    function automatic logic [TCU_PE_CTRL_W-1:0] tcu_row_ctrl(input logic [INST_OP_BITS-1:0] op_type,
                                                              input op_args_t op_args,
                                                              input logic wb);
        if (MTX_PACKED) begin
            return TCU_PE_CTRL_W'({op_type, op_args, tcu_pe_sel(op_type, op_args.tcu.fmt_s, op_args.tcu.step_k, wb)});
        end else begin
            return TCU_PE_CTRL_W'({op_type, op_args});
        end
    endfunction

    function automatic int unsigned mx_scale_block_size(input logic [TCU_FMT_WIDTH-1:0] fmt);
        case (fmt)
            TCU_MXFP8_ID, TCU_MXBF8_ID, TCU_MXFP4_ID: return 32;
            TCU_NVFP4_ID:                                          return 16;
        `ifdef VX_CFG_TCU_LNSF4_ENABLE
            TCU_LNSF4_ID:                                          return 16;
        `endif
            default:                                               return 1;
        endcase
    endfunction

    // Block sizes are powers of two, so scale-block indexing is a shift, not a divider.
    function automatic logic [2:0] mx_scale_block_log2(input logic [TCU_FMT_WIDTH-1:0] fmt);
        case (fmt)
            TCU_MXFP8_ID, TCU_MXBF8_ID, TCU_MXFP4_ID: return 3'd5;
            TCU_NVFP4_ID:                             return 3'd4;
        `ifdef VX_CFG_TCU_LNSF4_ENABLE
            TCU_LNSF4_ID:                             return 3'd4;
        `endif
            default:                                  return 3'd0;
        endcase
    endfunction

    function automatic int unsigned mx_scale_blocks_k_words(
        input logic [TCU_FMT_WIDTH-1:0] fmt,
        input int unsigned tile_k_words
    );
        automatic int unsigned data_bits = tcu_fmt_width(fmt);
        automatic int unsigned block_elems = mx_scale_block_size(fmt);
        automatic int unsigned tile_elems = (data_bits != 0) ? tile_k_words * (32 / data_bits) : 0;
        return (tile_elems + block_elems - 1) / block_elems;
    endfunction

    // log2 of mx_scale_blocks_k_words: elements per word, block sizes and a
    // power-of-two tile K make the block count a power of two (or 0 for a
    // format without elements), so it scales an index by a shift.
    function automatic int unsigned mx_scale_blocks_k_lg2(
        input logic [TCU_FMT_WIDTH-1:0] fmt,
        input int unsigned tile_k_words
    );
        automatic int unsigned blocks = mx_scale_blocks_k_words(fmt, tile_k_words);
        automatic int unsigned lg2 = 0;
        for (int unsigned i = 1; i < 32; ++i) begin
            if (blocks == (1 << i)) begin
                lg2 = i;
            end
        end
        return lg2;
    endfunction

    function automatic int unsigned mx_scale_blocks_k(input logic [TCU_FMT_WIDTH-1:0] fmt);
        return mx_scale_blocks_k_words(fmt, TCU_TILE_K);
    endfunction

    function automatic logic [4:0] meta_num_cols(input logic [TCU_FMT_WIDTH-1:0] fmt);
        automatic int hw = tcu_fmt_width(fmt) / 2;
        return 5'((TCU_BLOCK_CAP + hw - 1) / hw);
    endfunction

    // Words-per-bank stride in the host's packed metadata layout:
    //   ceil((tcM * tcK * 2 * elt_ratio) / 32)
    function automatic int unsigned tcu_meta_stride_words(input logic [TCU_FMT_WIDTH-1:0] fmt);
        automatic int unsigned fb   = tcu_fmt_width(fmt);
        automatic int unsigned elr  = (fb != 0) ? (32 / fb) : 1; // input ratio
        automatic int unsigned rowb = TCU_TC_K * 2 * elr;
        return (TCU_TC_M * rowb + 31) / 32;
    endfunction

    // Tracing info
`ifdef SIMULATION
    task trace_fmt(input int level, input [TCU_FMT_WIDTH-1:0] fmt);
        case (fmt)
            TCU_FP32_ID:  `TRACE(level, ("fp32"))
            TCU_FP16_ID:  `TRACE(level, ("fp16"))
            TCU_BF16_ID:  `TRACE(level, ("bf16"))
            TCU_FP8_ID:   `TRACE(level, ("fp8"))
            TCU_BF8_ID:   `TRACE(level, ("bf8"))
            TCU_TF32_ID:  `TRACE(level, ("tf32"))
            TCU_MXFP8_ID: `TRACE(level, ("mxfp8"))
            TCU_MXBF8_ID: `TRACE(level, ("mxbf8"))
            TCU_MXFP4_ID: `TRACE(level, ("mxfp4"))
            TCU_NVFP4_ID: `TRACE(level, ("nvfp4"))
            TCU_LNSF4_ID: `TRACE(level, ("lnsf4"))
            TCU_I32_ID:   `TRACE(level, ("i32"))
            TCU_I8_ID:    `TRACE(level, ("i8"))
            TCU_U8_ID:    `TRACE(level, ("u8"))
            TCU_I4_ID:    `TRACE(level, ("i4"))
            TCU_U4_ID:    `TRACE(level, ("u4"))
            default:      `TRACE(level, ("?"))
        endcase
    endtask

    task trace_ex_op(input int level,
                     input [INST_OP_BITS-1:0] op_type,
                     input op_args_t op_args
    );
        case (INST_TCU_BITS'(op_type))
            INST_TCU_WMMA: begin
                `TRACE(level, ("WMMA."));
                trace_fmt(level, op_args.tcu.fmt_s);
                `TRACE(level, ("."));
                trace_fmt(level, op_args.tcu.fmt_d);
                `TRACE(level, (".%0d.%0d.%0d", op_args.tcu.step_m, op_args.tcu.step_n, op_args.tcu.step_k));
            end
        `ifdef VX_CFG_TCU_WGMMA_ENABLE
            INST_TCU_WGMMA: begin
                `TRACE(level, ("WGMMA."));
                trace_fmt(level, op_args.tcu.fmt_s);
                `TRACE(level, ("."));
                trace_fmt(level, op_args.tcu.fmt_d);
                `TRACE(level, (".%0d.%sS.%0d.%0d",
                    (op_args.tcu.cd_nregs == 2'd0) ? 8 : (op_args.tcu.cd_nregs == 2'd1) ? 16 : 32,
                    op_args.tcu.a_from_smem ? "S" : "R",
                    op_args.tcu.step_m, op_args.tcu.step_n));
            end
        `endif
        `ifdef TCU_META_ENABLE
            INST_TCU_LD: begin
                `TRACE(level, ("TCU_LD.%s.slot=%0d.",
                    op_args.tcu.fmt_d[4] ? "MX" : "SP", op_args.tcu.fmt_d[3:0]));
                trace_fmt(level, op_args.tcu.fmt_s);
            end
        `endif
        `ifdef VX_CFG_TCU_WGMMA_ENABLE
            INST_TCU_WG_COMMIT: `TRACE(level, ("WG_COMMIT"))
        `endif
        `ifdef VX_CFG_TCU_UMMA_ENABLE
            INST_TCU_TMEM_LD: begin `TRACE(level, ("TMEM_LD%s.%0d", op_args.tcu.a_from_smem ? ".R" : "", op_args.tcu.fmt_d)); end
            INST_TCU_TMEM_ST: begin `TRACE(level, ("TMEM_ST%s.%0d", op_args.tcu.a_from_smem ? ".R" : "", op_args.tcu.fmt_d)); end
            INST_TCU_TC_CP:   begin `TRACE(level, ("TC_CP")); end
            INST_TCU_TMEM_ALLOC:   begin `TRACE(level, ("TMEM_ALLOC")); end
            INST_TCU_TMEM_DEALLOC: begin `TRACE(level, ("TMEM_DEALLOC")); end
            INST_TCU_TC_MMA:       begin `TRACE(level, ("TC_MMA.%0d", op_args.tcu.fmt_d)); end
            INST_TCU_TC_COMMIT:    begin `TRACE(level, ("TC_COMMIT")); end
        `endif
        `ifdef VX_CFG_TCU_SPARSE_ENABLE
            INST_TCU_WMMA_SP: begin
                `TRACE(level, ("WMMA.SP."));
                trace_fmt(level, op_args.tcu.fmt_s);
                `TRACE(level, ("."));
                trace_fmt(level, op_args.tcu.fmt_d);
                `TRACE(level, (".%0d.%0d.%0d", op_args.tcu.step_m, op_args.tcu.step_n, op_args.tcu.step_k));
            end
          `ifdef VX_CFG_TCU_WGMMA_ENABLE
            INST_TCU_WGMMA_SP: begin
                `TRACE(level, ("WGMMA.SP."));
                trace_fmt(level, op_args.tcu.fmt_s);
                `TRACE(level, ("."));
                trace_fmt(level, op_args.tcu.fmt_d);
                `TRACE(level, (".%0d.%sS.%0d.%0d",
                    (op_args.tcu.cd_nregs == 2'd0) ? 8 : (op_args.tcu.cd_nregs == 2'd1) ? 16 : 32,
                    op_args.tcu.a_from_smem ? "S" : "R",
                    op_args.tcu.step_m, op_args.tcu.step_n));
            end
          `endif
        `endif
            default: `TRACE(level, ("?"))
        endcase
    endtask
`endif

    // A TCU block's execute payload, as VX_execute_if #(.NUM_LANES(NUM_TCU_LANES))
    // carries it, for the UMMA engine's job ports.
    typedef struct packed {
        logic [UUID_WIDTH-1:0]           uuid;
        logic [NW_WIDTH-1:0]             wid;
        logic [NCTA_WIDTH-1:0]           cta_id;
        logic [`VX_CFG_NUM_TCU_LANES-1:0] tmask;
        logic [`LOG2UP(`VX_CFG_NUM_THREADS / `VX_CFG_NUM_TCU_LANES)-1:0] pid;
        logic                            sop;
        logic                            eop;
        logic [PC_BITS-1:0]              PC;
        logic                            wb;
        logic [NUM_XREGS-1:0]            wr_xregs;
        logic [NUM_REGS_BITS-1:0]        rd;
        logic [BYTESEL_BITS-1:0]         bytesel;
    } tcu_header_t;

    typedef struct packed {
        tcu_header_t                     header;
        logic [INST_OP_BITS-1:0]         op_type;
        op_args_t                        op_args;
        logic [`VX_CFG_NUM_TCU_LANES-1:0][`VX_CFG_XLEN-1:0] rs1_data;
        logic [`VX_CFG_NUM_TCU_LANES-1:0][`VX_CFG_XLEN-1:0] rs2_data;
        logic [`VX_CFG_NUM_TCU_LANES-1:0][`VX_CFG_XLEN-1:0] rs3_data;
    } tcu_execute_t;

    typedef struct packed {
        tcu_header_t                     header;
        logic [`VX_CFG_NUM_TCU_LANES-1:0][`VX_CFG_XLEN-1:0] data;
    } tcu_result_t;

    // N step width of a tile-buffer request: a tensor op walks up to 128
    // fragments; a WGMMA at most 16 N steps.
    localparam TCU_TBUF_N_W = `VX_CFG_TCU_UMMA_ENABLED ? 8 : 4;

    // The MMA micro-ops a tcu_core admits in flight: its FEDP latency plus the
    // issue stage, rounded up to a power of two.
    localparam TCU_CORE_ADMIT_DEPTH = 1 << $clog2(`VX_CFG_TCU_LATENCY + 1);

    // TFR cuts outside the base allocation: a register after the multiply
    // stage's format join, from 9 cycles (from 7 when VX_config.toml derives
    // VX_CFG_TCU_TFR_JOIN_FIRST for a multiply-limited format mix), and a
    // fan-out copy of the PE operands in each PE, from 10. The PE copy counts
    // in VX_CFG_TCU_LATENCY, so the PE and the FEDP split it between them.
    localparam TCU_TFR_JOIN_REG  = (`VX_CFG_TCU_LATENCY >= ((`VX_CFG_TCU_TFR_JOIN_FIRST != 0) ? 7 : 9)) ? 1 : 0;
    localparam TCU_TFR_PE_FANOUT = (`VX_CFG_TCU_LATENCY >= 10) ? 1 : 0;

    localparam TCU_UMMA_B_AHEAD = `VX_CFG_TCU_UMMA_ENABLED ? `VX_CFG_TCU_UMMA_B_AHEAD : 0;
    localparam TCU_TBUF_PF_W = (TCU_UMMA_B_AHEAD == 0) ? 1 : $clog2(TCU_UMMA_B_AHEAD + 1);

    // tcu_tbuf_req_t — per-block uop request packed for VX_tcu_tbuf.
    // `valid` is pre-gated to WGMMA and masked by `cta_conflict`.
    typedef struct packed {
        logic                       valid;
        logic [UUID_WIDTH-1:0]      uuid;   // originating WGMMA instruction uuid
        logic [NCTA_WIDTH-1:0]      cta_id;
        logic [3:0]                 step_m;
        logic [TCU_TBUF_N_W-1:0]    step_n;
        logic [3:0]                 step_k;
        logic [1:0]                 cd_nregs;
`ifdef VX_CFG_TCU_UMMA_ENABLE
        logic [NW_WIDTH-1:0]        wid;
        logic [`VX_CFG_XLEN-1:0]    desc_a;
        logic                       a_is_smem;
`endif
        logic [`VX_CFG_XLEN-1:0]    desc_b;
        // Precomputed per-uop expansion phase; avoids re-deriving from
        // step_m/step_n/step_k at every consumer.
        logic                       is_first_uop;
        logic                       is_last_uop;
        logic [TCU_TBUF_PF_W-1:0]   pf_n;
        logic                       setup_fire;
`ifdef VX_CFG_TCU_WGMMA_ENABLE
        logic                       pass_fire; // fires the last uop of its (step_k, step_n) B block
`endif
`ifdef VX_CFG_TCU_SPARSE_ENABLE
        logic                       is_sparse;
`endif
    } tcu_tbuf_req_t;

endpackage

`IGNORE_UNUSED_END

`endif // VX_TCU_PKG_VH
