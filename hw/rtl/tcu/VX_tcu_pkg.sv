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
`else
    localparam TCU_WG_FEDP_K = TCU_TC_K;
`endif
    localparam TCU_WG_TILE_N = (TCU_WG_NR * TCU_NT) / TCU_WG_TILE_M;

    // WG step counts: block geometry (TC_M/TC_N/TC_K) unchanged, tile is larger
    localparam TCU_WG_M_STEPS = TCU_WG_TILE_M / TCU_TC_M;
    localparam TCU_WG_N_STEPS = TCU_WG_TILE_N / TCU_TC_N;
    localparam TCU_WG_K_STEPS = TCU_WG_TILE_K / TCU_WG_FEDP_K;

    localparam TCU_WG_UOPS = TCU_WG_M_STEPS * TCU_WG_N_STEPS * TCU_WG_K_STEPS;

    // WG A/B micro-tiling (block geometry is shared with non-WG)
    localparam TCU_MIN_FMT_WIDTH = 4; //int4
    localparam TCU_MAX_ELT_RATIO = 32 / TCU_MIN_FMT_WIDTH;

    // Max metadata widths (sized for widest type: 4-bit elements, I_RATIO=8)
    localparam TCU_MAX_META_ROW_WIDTH   = TCU_TC_K * 2 * TCU_MAX_ELT_RATIO;
    localparam TCU_MAX_META_BLOCK_WIDTH = TCU_NT   * 2 * TCU_MAX_ELT_RATIO;

    localparam TCU_WG_A_BLOCK_SIZE = TCU_TC_M * TCU_TC_K;
    localparam TCU_WG_A_TILE_WORDS = TCU_TC_M * TCU_WG_FEDP_K;
`ifdef TCU_SP_STREAM_ENABLE
    // A streamed A tile of an async sparse WGMMA carries the uop's metadata
    // bank above it, a word per metadata column (VX_tcu_meta's block).
    localparam TCU_WG_A_META_WORDS = TCU_MAX_META_BLOCK_WIDTH / 32;
`else
    localparam TCU_WG_A_META_WORDS = 0;
`endif
    localparam TCU_WG_A_DATA_SIZE  = TCU_WG_A_TILE_WORDS + TCU_WG_A_META_WORDS;
    localparam TCU_WG_A_SUB_BLOCKS = TCU_BLOCK_CAP / TCU_WG_A_BLOCK_SIZE;

    localparam TCU_WG_B_BLOCK_SIZE = TCU_WG_FEDP_K * TCU_TC_N;
    localparam TCU_WG_B_SUB_BLOCKS = TCU_BLOCK_CAP / TCU_WG_B_BLOCK_SIZE;

    // WGMMA shared-memory descriptor: the slab's local-memory byte offset,
    // and above it the row stride in 32-bit words.
    localparam TCU_SMEM_DESC_OFF_BITS = 18;
    // With the shared-memory swizzle, [31:30] carry its mode and the stride
    // shrinks to 12 bits (rows up to 16 KB apart).
`ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    localparam TCU_SMEM_DESC_LDM_BITS = 12;
`else
    localparam TCU_SMEM_DESC_LDM_BITS = 32 - TCU_SMEM_DESC_OFF_BITS;
`endif
    localparam TCU_SMEM_DESC_SWZ_LSB  = TCU_SMEM_DESC_OFF_BITS + TCU_SMEM_DESC_LDM_BITS;
    localparam TCU_SMEM_SWZ_128B      = 2'd3;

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
    localparam TCU_WG_RS2_WIDTH_DENSE =
        (TCU_WG_B_BLOCK_SIZE > TCU_BLOCK_CAP) ? TCU_WG_B_BLOCK_SIZE : TCU_BLOCK_CAP;
    localparam TCU_WG_RS2_WIDTH = `VX_CFG_TCU_SPARSE_ENABLED
        ? ((TCU_WG_B_BLOCK_SIZE_SP > TCU_WG_RS2_WIDTH_DENSE) ? TCU_WG_B_BLOCK_SIZE_SP : TCU_WG_RS2_WIDTH_DENSE)
        : TCU_WG_RS2_WIDTH_DENSE;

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

    // Register base addresses
    localparam TCU_RC    = 0;
    localparam TCU_WG_RC = TCU_RC;  // WGMMA C accumulator starts at same base
    localparam TCU_WG_RA = 24;     // WGMMA A register base (fixed f24..f27)
    localparam TCU_RA = 10;
    localparam TCU_RB = (TCU_NRB == 4) ? 28 : 24;

    localparam TCU_UOPS = TCU_M_STEPS * TCU_N_STEPS * TCU_K_STEPS;

    localparam TCU_LG_M    = MTX_LG_M;
    localparam TCU_LG_N    = MTX_LG_N;
    localparam TCU_LG_K    = MTX_LG_K;
    localparam TCU_LG_B_SB = MTX_LG_B_SB;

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

`ifdef VX_CFG_TCU_ASYNC_ENABLE
    // Async WGMMA micro-op groups (VX_tcu_uops, VX_tcu_ctl). A k-step's NRC
    // fragments run as fragment 0 alone (it carries the descriptors), then
    // groups of up to three consecutive fragments.
    function automatic logic [5:0] tcu_async_nrc(input logic [1:0] cd_nregs);
        return (cd_nregs == 2'd0) ? 6'd8 : (cd_nregs == 2'd1) ? 6'd16 : 6'd32;
    endfunction

    // groups per k-step: 1 + ceil((NRC - 1) / 3)
    function automatic logic [3:0] tcu_async_groups(input logic [1:0] cd_nregs);
        return (cd_nregs == 2'd0) ? 4'd4 : (cd_nregs == 2'd1) ? 4'd6 : 4'd12;
    endfunction

    // fragments in the group that starts at fragment first
    function automatic logic [1:0] tcu_async_group_size(input logic [5:0] first, input logic [5:0] nrc);
        return (first == 6'd0) ? 2'd1 : ((nrc - first) >= 6'd3) ? 2'd3 : 2'(nrc - first);
    endfunction
`endif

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
        `ifdef VX_CFG_TCU_ASYNC_ENABLE
            INST_TCU_WG_COMMIT: `TRACE(level, ("WG_COMMIT"))
            INST_TCU_WG_WAIT:   `TRACE(level, ("WG_WAIT.%0d", op_args.tcu.fmt_d))
            INST_TCU_WG_ARRIVE: `TRACE(level, ("WG_ARRIVE"))
            INST_TCU_WGMMA_ASYNC,
            INST_TCU_WGMMA_ASYNC | 4'(1 << INST_TCU_ASYNC_COMMIT_BIT),
            INST_TCU_WGMMA_ASYNC | 4'(1 << INST_TCU_ASYNC_ZC_BIT),
            INST_TCU_WGMMA_ASYNC | 4'(1 << INST_TCU_ASYNC_COMMIT_BIT) | 4'(1 << INST_TCU_ASYNC_ZC_BIT),
            INST_TCU_WGMMA_STEP,
            INST_TCU_WGMMA_STEP | 4'(1 << INST_TCU_ASYNC_COMMIT_BIT): begin
            `ifdef TCU_SP_STREAM_ENABLE
                `TRACE(level, ("WGMMA%s.ASYNC%s%s%s.", op_args.tcu.fmt_d[INST_TCU_ASYNC_SP_FMT_BIT] ? ".SP" : "",
                    op_type[INST_TCU_ASYNC_COMMIT_BIT] ? ".COMMIT" : "",
                    tcu_op_async_zc(op_type) ? ".ZC" : "", tcu_op_is_step(op_type) ? ".STEP" : ""));
                trace_fmt(level, op_args.tcu.fmt_s);
                `TRACE(level, ("."));
                trace_fmt(level, op_args.tcu.fmt_d & ~5'(1 << INST_TCU_ASYNC_SP_FMT_BIT));
            `else
                `TRACE(level, ("WGMMA.ASYNC%s%s%s.", op_type[INST_TCU_ASYNC_COMMIT_BIT] ? ".COMMIT" : "",
                    tcu_op_async_zc(op_type) ? ".ZC" : "", tcu_op_is_step(op_type) ? ".STEP" : ""));
                trace_fmt(level, op_args.tcu.fmt_s);
                `TRACE(level, ("."));
                trace_fmt(level, op_args.tcu.fmt_d);
            `endif
                `TRACE(level, (".%0d.SS.%0d.%0d",
                    (op_args.tcu.cd_nregs == 2'd0) ? 8 : (op_args.tcu.cd_nregs == 2'd1) ? 16 : 32,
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

    // tcu_tbuf_req_t — per-block uop request packed for VX_tcu_tbuf.
    // `valid` is pre-gated to WGMMA and masked by `cta_conflict`.
    typedef struct packed {
        logic                       valid;
        logic [UUID_WIDTH-1:0]      uuid;   // originating WGMMA instruction uuid
        logic [NW_WIDTH-1:0]        wid;
        logic [NCTA_WIDTH-1:0]      cta_id;
        logic [3:0]                 step_m;
        logic [3:0]                 step_n;
        logic [3:0]                 step_k;
        logic [1:0]                 cd_nregs;
        logic [`VX_CFG_XLEN-1:0]    desc_a;
        logic [`VX_CFG_XLEN-1:0]    desc_b;
        logic                       a_is_smem;
        // Precomputed per-uop expansion phase; avoids re-deriving from
        // step_m/step_n/step_k at every consumer.
        logic                       is_first_uop;
        logic                       is_last_uop;
        logic                       setup_fire;
`ifdef VX_CFG_TCU_SPARSE_ENABLE
        logic                       is_sparse;
`endif
`ifdef VX_CFG_TCU_STREAM_ENABLE
        logic                       is_async;   // an async WGMMA uop
        logic                       commit;     // of a WGMMA that closes its group
        logic                       sa_ok;      // tcu_stream_ok(desc_a), formed before its select
        logic                       sb_ok;      // tcu_stream_ok(desc_b), likewise
`endif
`ifdef TCU_SP_STREAM_ENABLE
        logic [TCU_SMEM_DESC_OFF_BITS-1:0] meta;  // an async sparse WGMMA's metadata offset
        logic [3:0]                 meta_rw;    // its metadata words per step_m
`endif
    } tcu_tbuf_req_t;

`ifdef VX_CFG_TCU_ASYNC_ENABLE
    // Async WGMMA warpgroups: warp w is in warpgroup wid_to_wis(w) and is
    // served by TCU block wid_to_isw(w), so a block holds one warp of each
    // warpgroup.
    localparam TCU_ASYNC_WGS     = PER_ISSUE_WARPS;
    // Committed groups a warp may have in flight at a block. WG_WAIT N waits
    // as WG_WAIT min(N, TCU_ASYNC_GROUPS - 1), and a group closing beyond
    // them waits at the block input for the oldest group's results.
    localparam TCU_ASYNC_GROUPS  = 4;

`ifdef VX_CFG_TCU_STREAM_ENABLE
    // Streaming tile buffers: a slot is keyed by the turn epoch it was
    // fetched in. A block's epoch counts the batch closes it has accepted, and
    // the turn gate's grants; live slots are at most one epoch apart.
    localparam TCU_STREAM_TE_W = 4;
    // Slots: A k-stripes per block, and units of a bank row of K-major B rows in the
    // shared B ring (more B slots measured no faster, X-EV-8).
    localparam TCU_STREAM_ASLOTS = 2;
    localparam TCU_STREAM_BSLOTS = 2;

    // An operand the streaming tile buffers serve: a slab in the 128-byte
    // swizzle with a 128-byte (32-word) row stride.
    function automatic logic tcu_stream_ok(input logic [31:0] desc);
        return (desc[TCU_SMEM_DESC_SWZ_LSB +: 2] == TCU_SMEM_SWZ_128B)
            && (desc[TCU_SMEM_DESC_OFF_BITS +: TCU_SMEM_DESC_LDM_BITS] == TCU_SMEM_DESC_LDM_BITS'(32));
    endfunction

`ifdef TCU_SP_STREAM_ENABLE
    // A sparse B slab: a row holds the sparse block's two K slices per
    // 256 bytes (a 64-word stride).
    function automatic logic tcu_stream_ok_sp_b(input logic [31:0] desc);
        return (desc[TCU_SMEM_DESC_SWZ_LSB +: 2] == TCU_SMEM_SWZ_128B)
            && (desc[TCU_SMEM_DESC_OFF_BITS +: TCU_SMEM_DESC_LDM_BITS] == TCU_SMEM_DESC_LDM_BITS'(64));
    endfunction

    // TCU_LD's slot selector that sets the warp's async sparse metadata
    // pointer (sw/common/tensor_cfg.h, tcu_ld_sp_meta_ptr).
    localparam TCU_LD_SP_META_PTR = 8;

    // An async sparse WGMMA's metadata words in shared memory: for each
    // step_m, the words of its metadata bank (sw/common/tensor_cfg.h,
    // wgmma_sp_meta_row_words).
    function automatic logic [3:0] tcu_sp_meta_row_words(input logic [TCU_FMT_WIDTH-1:0] fmt);
        int unsigned w;
        w = tcu_fmt_width(fmt);
        if (w == 0) begin
            w = 32;
        end
        return 4'((TCU_TC_M * TCU_TC_K * 2 * (32 / w) + 31) / 32);
    endfunction
`endif
`endif

    // From the warpgroup turn gate (VX_tcu_turn) to every block, registered.
    typedef struct packed {
        logic                              grant;    // warpgroup grant_wg takes the turn
        logic [ISSUE_WIS_W-1:0]            grant_wg;
        logic [TCU_ASYNC_WGS-1:0]          rd_done;  // the warpgroup's oldest unread group is read at every block
    } tcu_turn_t;

`ifdef VX_CFG_TCU_STREAM_ENABLE
    // A block's streaming tile-buffer prefetch for the warp of the turn's
    // warpgroup, from its WG_ARRIVE descriptors.
    typedef struct packed {
        logic                       valid;
        logic [31:0]                desc_a;
        logic [31:0]                desc_b;
        logic [TCU_STREAM_TE_W-1:0] te;     // the turn's epoch: grants so far
    `ifdef TCU_SP_STREAM_ENABLE
        logic [TCU_SMEM_DESC_OFF_BITS-1:0] meta; // the warp's metadata pointer at its WG_ARRIVE
    `endif
    } tcu_prefetch_t;
`endif
`endif

`ifdef VX_CFG_TCU_WGMMA_ENABLE
    // What the core-wide TCU state (VX_tcu_shared) returns to one block.
    typedef struct packed {
    `ifdef VX_CFG_TCU_ASYNC_ENABLE
        tcu_turn_t  turn;
    `endif
        logic       tbuf_ready;
    } tcu_shared_rsp_t;
`endif

endpackage

`IGNORE_UNUSED_END

`endif // VX_TCU_PKG_VH
