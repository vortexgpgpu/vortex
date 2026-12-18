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

#pragma once

#include <vx_tensor_common.h>

namespace vortex {
namespace tensor {

template <uint32_t NT,             // number of threads per warp
          typename It,             // input type (A,B)
          typename Ot,             // output type (C,D)
          bool is_sparse = false,  // sparse mode flag
          uint32_t NR_ = 8,        // registers per C/D fragment
          uint32_t DK_ = 0,        // K dimension of the tile
          bool ldst_matrix = false // move fragments with vx_ldm/vx_stm where they have a shape
          >
struct wmma_context {
private:
  using cfg = wmma_config_t<NT, fp32, fp32, NR_, DK_>;

  using vreg_t = float;

  template <frag_use_t U, typename T, uint32_t N>
  struct fragment_t {
    using Type = T;
    static constexpr frag_use_t Use = U;
    static constexpr uint32_t NR = N;
    std::array<vreg_t, N> data;
  };

public:
  static_assert(tcu_output_valid(It::id, Ot::id),
                "TCU output type must be fp32 (int32 for integer inputs)");

  using input_t = typename It::dtype;
  using output_t = typename Ot::dtype;

  using input_acessor_t = detail::data_accessor_t<It, vreg_t>;
  using output_acessor_t = detail::data_accessor_t<Ot, vreg_t>;

  static constexpr uint32_t input_is_subbyte = (It::bits < 8);
  static constexpr bool input_is_mx = mx_scale_format(It::id);

  static constexpr uint32_t i_ratio = sizeof(vreg_t) / sizeof(input_t);
  static constexpr uint32_t tileM = cfg::tileM;
  static constexpr uint32_t tileN = cfg::tileN;
  static constexpr uint32_t tileK = cfg::tileK * i_ratio;

  // Sparse metadata constants (using actual It, not cfg's fp32 default)
  static constexpr uint32_t sp_rtl_i_ratio = 32 / It::bits;
  static constexpr uint32_t sp_meta_cols = (NT * 2 * sp_rtl_i_ratio + 31) / 32;
  static constexpr uint32_t sp_per_warp_depth = cfg::m_steps * (cfg::k_steps / 2);
  static constexpr uint32_t sp_cols_per_load = (NT >= sp_per_warp_depth) ? (NT / sp_per_warp_depth) : 1;
  static constexpr uint32_t sp_num_meta_loads = (sp_per_warp_depth * sp_meta_cols + NT - 1) / NT;
  static constexpr uint32_t meta_stride = sp_num_meta_loads * NT;
  static constexpr uint32_t sparse_k_steps = cfg::k_steps / 2;
  static constexpr uint32_t sparse_regs = cfg::m_steps * sparse_k_steps;
  static constexpr uint32_t a_k_stride_sp = tileK / 2;

  // WGMMA_SP smem metadata layout constants (smem stored immediately after compressed A)
  // meta_row_w: bits per tcM row = tcK * 2 * (32/It::bits)
  // wg_meta_stride_bytes: bytes per (step_m, step_k) bank = ceil(tcM * meta_row_w / 32) * 4
  static constexpr uint32_t wg_meta_banks = cfg::m_steps * (cfg::k_steps / 2);
  static constexpr uint32_t wg_meta_row_bits = cfg::tcK * 2 * sp_rtl_i_ratio;
  static constexpr uint32_t wg_meta_stride_words = (cfg::tcM * wg_meta_row_bits + 31) / 32;
  static constexpr uint32_t wg_meta_stride_bytes = wg_meta_stride_words * 4;
  static constexpr uint32_t wg_meta_total_bytes = wg_meta_banks * wg_meta_stride_bytes;

  using fragment_a = fragment_t<frag_use_t::matrix_a, input_t, cfg::NRA>;
  using fragment_b = fragment_t<frag_use_t::matrix_b, input_t, cfg::NRB>;
  using fragment_acc = fragment_t<frag_use_t::accumulator, output_t, cfg::NRC>;

  // Emits one TCU_LD per metadata-load batch; for sp_num_meta_loads == 2,
  // emits two TCU_LDs into separate slots to match the sparse-meta-phase counter.
  template <typename Frag>
  static __attribute__((always_inline)) void load_sp_metadata(Frag &frag, const void *meta_sp_ptr) {
    static_assert(is_sparse, "load_sp_metadata requires sparse configuration");
    static_assert(Frag::Use == frag_use_t::matrix_a, "sparse metadata load is only valid for matrix_a fragment");
    (void)frag;
    uintptr_t addr = reinterpret_cast<uintptr_t>(meta_sp_ptr);
    __asm__ volatile(".insn r %[insn], 2, 2, x0, %[base], x%[fmt]"
                     :
                     : [insn] "i"(RISCV_CUSTOM0),
                       [base] "r"(addr),
                       [fmt] "i"(It::id)
                     : "memory");
    if constexpr (sp_num_meta_loads == 2) {
      uintptr_t addr2 = addr + (NT * sizeof(float));
      __asm__ volatile(".insn r %[insn], 2, 2, x1, %[base], x%[fmt]"
                       :
                       : [insn] "i"(RISCV_CUSTOM0),
                         [base] "r"(addr2),
                         [fmt] "i"(It::id)
                       : "memory");
    }
  }

  // Load one warp-wide packed MX scale array into the independent A or B
  // metadata SRAM. rd[4] selects the MX namespace; rd[0] selects the axis.
  template <typename Frag>
  static __attribute__((always_inline)) void load_mx_metadata(Frag &frag, const void *meta_mx_ptr) {
    static_assert(input_is_mx, "load_mx_metadata requires an MX input format");
    static_assert(Frag::Use == frag_use_t::matrix_a || Frag::Use == frag_use_t::matrix_b,
                  "MX metadata load is only valid for matrix_a or matrix_b fragments");
    (void)frag;
    uintptr_t addr = reinterpret_cast<uintptr_t>(meta_mx_ptr);
    if constexpr (Frag::Use == frag_use_t::matrix_a) {
      __asm__ volatile(".insn r %[insn], 2, 2, x16, %[base], x%[fmt]"
                       :
                       : [insn] "i"(RISCV_CUSTOM0), [base] "r"(addr), [fmt] "i"(It::id)
                       : "memory");
    } else {
      __asm__ volatile(".insn r %[insn], 2, 2, x17, %[base], x%[fmt]"
                       :
                       : [insn] "i"(RISCV_CUSTOM0), [base] "r"(addr), [fmt] "i"(It::id)
                       : "memory");
    }
  }

  template <typename Frag, typename T>
  static __attribute__((always_inline)) void fill_fragment(Frag &dst, T value) {
    vreg_t fill_data;
    if constexpr (Frag::Use == frag_use_t::accumulator) {
      fill_data = output_acessor_t::bit_fill(value);
    } else {
      fill_data = input_acessor_t::bit_fill(value);
    }
    detail::unroll_for<Frag::NR>([&](auto r) {
      vreg_t tmp;
      __asm__ volatile("fmv.s %0, %1" : "=f"(tmp) : "f"(fill_data));
      dst.data[r] = tmp;
    });
  }

  // Element offset of the calling lane's first fragment element in a tile with
  // leading dimension ldm. A K loop computes it once and passes it to
  // load_matrix_sync: an asm with side effects ahead of the load (a barrier, a
  // metadata load) keeps the compiler from hoisting the lane id read.
  template <typename Frag, mem_layout layout = row_major>
  static __attribute__((always_inline)) size_t lane_offset(size_t ldm) {
    uint32_t row, col;
    lane_coords<Frag, layout>(row, col);
    return row * ldm + col;
  }

  template <mem_layout src_layout = row_major, typename Frag>
  static __attribute__((always_inline)) void load_matrix_sync(Frag &dst, const void *src, size_t ldm) {
    uint32_t row, col;
    lane_coords<Frag, src_layout>(row, col);
    if constexpr (ldst_matrix && ldm_shape<Frag, src_layout>() != detail::LDM_NONE) {
      ldm_load<src_layout, 0>(dst, src, row * ldm + col, ldm);
    } else {
      load_fragment<src_layout>(dst, reinterpret_cast<const frag_elem_t<Frag> *>(src) + row * ldm + col, ldm);
    }
  }

  // k_off: a constant element offset from src, e.g. the next K tile of an
  // unrolled loop, which a vx_ldm takes in its immediate.
  template <mem_layout src_layout = row_major, int32_t k_off = 0, typename Frag>
  static __attribute__((always_inline)) void load_matrix_sync(Frag &dst, const void *src, size_t ldm, size_t lane_off) {
    if constexpr (ldst_matrix && ldm_shape<Frag, src_layout>() != detail::LDM_NONE) {
      ldm_load<src_layout, k_off>(dst, src, lane_off, ldm);
    } else {
      load_fragment<src_layout>(dst, reinterpret_cast<const frag_elem_t<Frag> *>(src) + lane_off + k_off, ldm);
    }
  }

private:
  template <typename Frag>
  using frag_elem_t = std::conditional_t<Frag::Use == frag_use_t::accumulator, output_t, input_t>;

  // Row and column of the calling lane's first fragment element in its tile
  template <typename Frag, mem_layout layout>
  static __attribute__((always_inline)) void lane_coords(uint32_t &row, uint32_t &col) {
    uint32_t lane = vx_thread_id();
    if constexpr (Frag::Use == frag_use_t::matrix_a) {
      uint32_t block_idx = (cfg::a_block_size == NT) ? 0 : (lane / cfg::a_block_size);
      uint32_t lane_in_blk = (cfg::a_block_size == NT) ? lane : (lane % cfg::a_block_size);
      row = (lane_in_blk / cfg::tcK) + (block_idx * cfg::tcM);
      col = (lane_in_blk % cfg::tcK) * i_ratio;
    } else if constexpr (Frag::Use == frag_use_t::matrix_b) {
      // Sparse B uses 2x tcK per block
      constexpr uint32_t b_tcK = is_sparse ? (cfg::tcK * 2) : cfg::tcK;
      constexpr uint32_t b_block_size = is_sparse ? cfg::b_block_size_sp : cfg::b_block_size;
      uint32_t block_idx = (b_block_size == NT) ? 0 : (lane / b_block_size);
      uint32_t lane_in_blk = (b_block_size == NT) ? lane : (lane % b_block_size);
      row = (lane_in_blk % b_tcK) * i_ratio;
      col = (lane_in_blk / b_tcK) + (block_idx * cfg::tcN);
    } else {
      row = lane / cfg::tcN;
      col = lane % cfg::tcN;
    }
    if constexpr (layout == col_major) {
      std::swap(row, col);
    }
  }

  // The TCU reads its operands in a bank-conflict-free register order, so a
  // fragment must sit in registers in that order. These map a register offset
  // back to the logical fragment index it holds.
  static constexpr uint32_t b_sub_eff = is_sparse ? cfg::b_sub_blocks_sp : cfg::b_sub_blocks;
  static constexpr bool bcfree_sp = is_sparse && !cfg::sym_sparse; // sparse non-sym
  static constexpr bool bcfree_a = !is_sparse && (b_sub_eff == 1); // dense pattern A
  static constexpr bool bcfree_b = !is_sparse && (b_sub_eff > 1);  // dense pattern B

  // A inverse: physical offset → logical fragment index
  static constexpr uint32_t ra_idx(uint32_t off) {
    if constexpr (bcfree_sp) {
      // Sparse non-sym: A is identity (off = m*k_count+k)
      return off;
    } else if constexpr (bcfree_a) {
      // Dense Pattern A (b_sub==1): forward A={m[0],~m[hi],k}
      uint32_t m = ((1 - ((off >> 1) & 1)) << 1) | (off >> 2);
      uint32_t k = off & 1;
      return m * cfg::k_steps + k;
    } else if constexpr (bcfree_b) {
      // Dense Pattern B (b_sub==2): forward A={k[0],~m,m^k[hi]}
      uint32_t m = 1 - ((off >> 1) & 1);
      uint32_t k_hi = m ^ (off & 1);
      uint32_t k_lo = off >> 2;
      return m * cfg::k_steps + (k_hi << 1 | k_lo);
    } else {
      return off;
    }
  }

  // B inverse: physical offset → logical fragment index
  static constexpr uint32_t rb_idx(uint32_t off) {
    if constexpr (bcfree_sp) {
      // Sparse non-sym: forward B={n[hi], ~(n[0]^k), ~k}
      // Inverse: k = 1-off[0], n[0] = (1-off[1])^k, n[hi] = off[2]
      uint32_t k = 1 - (off & 1);
      uint32_t n_lo = (1 - ((off >> 1) & 1)) ^ k;
      uint32_t n_hi = off >> 2;
      return k * cfg::n_steps + (n_hi << 1 | n_lo);
    } else if constexpr (bcfree_b) {
      // Dense Pattern B (b_sub==2): forward B={k[0],k[hi]^np,~np}
      uint32_t n_pair = 1 - (off & 1);
      uint32_t k_hi = ((off >> 1) & 1) ^ n_pair;
      uint32_t k_lo = off >> 2;
      return (k_hi << 1 | k_lo) * cfg::b_sub_blocks + n_pair;
    } else if constexpr (bcfree_a) {
      // Dense Pattern A (b_sub==1): forward B={n^k,~k}
      uint32_t k = 1 - (off & 1);
      uint32_t n = ((off >> 1) & 1) ^ k;
      return k * cfg::n_steps + n;
    } else {
      return off;
    }
  }

  // C inverse: physical offset → logical fragment index
  static constexpr uint32_t rc_idx(uint32_t off) {
    if constexpr (bcfree_sp) {
      // Sparse non-sym: forward C={n[hi], m, ~(m^n[0])}
      // Inverse: m = off[1], n[0] = (1-off[0])^m, n[hi] = off[2]
      uint32_t m = (off >> 1) & 1;
      uint32_t n_lo = (1 - (off & 1)) ^ m;
      uint32_t n_hi = off >> 2;
      return m * cfg::n_steps + (n_hi << 1 | n_lo);
    } else if constexpr (bcfree_a) {
      // Dense Pattern A (b_sub==1): forward C={m[0],~m[hi],XNOR(m[hi],n)}
      uint32_t m_hi = 1 - ((off >> 1) & 1);
      uint32_t m = (m_hi << 1) | (off >> 2);
      uint32_t n = 1 - (m_hi ^ (off & 1));
      return m * cfg::n_steps + n;
    } else if constexpr (bcfree_b) {
      // Dense Pattern B (b_sub==2): forward C={n[0],~m,n[hi]}
      uint32_t m = 1 - ((off >> 1) & 1);
      uint32_t n = ((off & 1) << 1) | (off >> 2);
      return m * cfg::n_steps + n;
    } else {
      return off;
    }
  }

  // vx_ldm/vx_stm geometry of a fragment: NR registers from FD in J row groups
  // row_step * ldm elements apart, span bytes of columns per row group, and Q
  // the registers of a J=4 group.
  template <typename Frag>
  struct ldm_geom {
    static constexpr bool is_a = (Frag::Use == frag_use_t::matrix_a);
    static constexpr bool is_b = (Frag::Use == frag_use_t::matrix_b);
    static constexpr uint32_t NR = (is_a && is_sparse) ? sparse_regs : Frag::NR;
    static constexpr uint32_t J = is_a   ? cfg::m_steps
                                  : is_b ? (is_sparse ? Frag::NR : cfg::b_sub_steps)
                                         : cfg::m_steps;
    static constexpr uint32_t row_step = is_a   ? (cfg::a_sub_blocks * cfg::tcM)
                                         : is_b ? (is_sparse ? (cfg::tcN / 2) : (cfg::b_sub_blocks * cfg::tcN))
                                                : cfg::tcM;
    static constexpr uint32_t col_bytes = (is_b && is_sparse) ? 4
                                          : (is_a || is_b)    ? (cfg::tcK * 4)
                                                              : (cfg::tcN * 4);
    static constexpr uint32_t span = (NR / J) * col_bytes;
    static constexpr uint32_t FD = is_a ? 10 : is_b ? ((Frag::NR == 8) ? 24 : 28)
                                                    : 0;
    static constexpr uint32_t Q = is_b ? 12 : 28;
  };

  // The fragment's vx_ldm/vx_stm shape in a memory layout; LDM_NONE when a
  // fragment register is not one word of the tile, the order is not covered,
  // the context is not the 8-register C/D tile the shapes are defined on, or
  // the macro-op does not pay: a sparse MX K tile is bound by its three
  // serialized metadata loads, which the fragment macro-ops cannot shorten and
  // their base-group setup delays; an asymmetric sparse B, one burst of eight
  // uops, stalls the MMA on its operands longer than the scalar loads do (it
  // has no shape).
  template <typename Frag, mem_layout layout>
  static constexpr int32_t ldm_shape() {
    if constexpr (NR_ != 8 || DK_ != 0 || (is_sparse && input_is_mx)) {
      return detail::LDM_NONE;
    } else if constexpr (Frag::Use == frag_use_t::matrix_a) {
      return (layout == row_major) ? (is_sparse ? detail::LDM_A_SP : detail::LDM_A) : detail::LDM_NONE;
    } else if constexpr (Frag::Use == frag_use_t::matrix_b) {
      if constexpr (is_sparse && !cfg::sym_sparse) {
        return detail::LDM_NONE;
      }
      return (layout == col_major) ? (is_sparse ? detail::LDM_B_SP : detail::LDM_B) : detail::LDM_NONE;
    } else {
      return (layout == row_major && !is_sparse) ? detail::LDM_C : detail::LDM_NONE;
    }
  }

  template <typename Frag>
  static constexpr uint32_t ldm_idx(uint32_t off) {
    if constexpr (Frag::Use == frag_use_t::matrix_a) {
      return ra_idx(off);
    } else if constexpr (Frag::Use == frag_use_t::matrix_b) {
      return rb_idx(off);
    } else {
      return rc_idx(off);
    }
  }

  // Lane addresses of the fragment's row groups; off_bytes is added unless it
  // folds into the instruction's immediate. Each is the lane's tile address
  // plus a loop-invariant row offset.
  template <typename Frag, int32_t off_bytes>
  static __attribute__((always_inline)) void ldm_group(uintptr_t (&g)[ldm_geom<Frag>::J],
                                                       const void *src, size_t lane_off, size_t ldm) {
    using geom = ldm_geom<Frag>;
    constexpr bool fold = detail::ldm_folds<off_bytes, geom::span>;
    size_t lane_bytes = lane_off * sizeof(frag_elem_t<Frag>) + (fold ? 0 : off_bytes);
    size_t row_bytes = geom::row_step * ldm * sizeof(frag_elem_t<Frag>);
    uintptr_t base = reinterpret_cast<uintptr_t>(src) + lane_bytes;
    // A dense A pair is cheaper hoisted; every other group is not: the sparse
    // metadata and MX scale loads, and a second shared-memory stage, leave too
    // few registers to keep each row group's address live across the K loop.
    // So the K loop keeps one base live and derives the other row groups with
    // adds the compiler cannot turn into induction variables. The base itself
    // goes into the group uncopied, and unrolled K tiles, which differ only in
    // the immediate, share the adds.
    if constexpr (geom::J == 4 || (geom::J > 1 && (!geom::is_a || is_sparse || input_is_mx))) {
      g[0] = base;
      __asm__("add %0, %1, %2" : "=r"(g[1]) : "r"(g[0]), "r"(row_bytes));
      if constexpr (geom::J == 4) {
        __asm__("add %0, %1, %2" : "=r"(g[2]) : "r"(g[1]), "r"(row_bytes));
        __asm__("add %0, %1, %2" : "=r"(g[3]) : "r"(g[2]), "r"(row_bytes));
      }
    } else {
      detail::unroll_for<geom::J>([&](auto j) {
        g[j] = base + j * row_bytes;
      });
    }
  }

  template <typename Frag, int32_t off_bytes, int32_t shape>
  static constexpr int32_t ldm_imm() {
    return (detail::ldm_folds<off_bytes, ldm_geom<Frag>::span> ? off_bytes : 0) | shape;
  }

  template <mem_layout src_layout, int32_t k_off, typename Frag>
  static __attribute__((always_inline)) void ldm_load(Frag &dst, const void *src, size_t lane_off, size_t ldm) {
    using geom = ldm_geom<Frag>;
    constexpr int32_t off_bytes = k_off * int32_t(sizeof(frag_elem_t<Frag>));
    uintptr_t g[geom::J];
    ldm_group<Frag, off_bytes>(g, src, lane_off, ldm);
    float v[geom::NR];
    detail::ldst_matrix_ops<ldst_matrix>::template ldm<geom::FD, geom::NR, geom::J, geom::Q,
                                                       ldm_imm<Frag, off_bytes, ldm_shape<Frag, src_layout>()>()>(v, g);
    detail::unroll_for<geom::NR>([&](auto r) {
      dst.data[ldm_idx<Frag>(r)] = v[r];
    });
  }

  // base already points at the calling lane's first element
  template <mem_layout src_layout, typename Frag>
  static __attribute__((always_inline)) void load_fragment(Frag &dst, const frag_elem_t<Frag> *base, size_t ldm) {
    if constexpr (Frag::Use == frag_use_t::matrix_a) {
      // Load row-major matrix A
      uint32_t m_stride = cfg::a_sub_blocks * cfg::tcM;
      uint32_t k_stride = cfg::tcK * i_ratio;
      if constexpr (is_sparse) {
        // Sparse A load: only load half the K-steps (compressed A)
        constexpr uint32_t sparse_k_steps = cfg::k_steps / 2;
        constexpr uint32_t sparse_regs = cfg::m_steps * sparse_k_steps;
        detail::unroll_for<sparse_regs>([&](auto r) {
          uint32_t block_m = r / sparse_k_steps;
          uint32_t block_k = r % sparse_k_steps;
          uint32_t elem_row = block_m * m_stride;
          uint32_t elem_col = block_k * k_stride;
          if constexpr (src_layout == col_major) {
            static_assert(input_is_subbyte == false, "col_major layout is not supported for sub-byte matrix_a");
            std::swap(elem_row, elem_col);
            auto ptr = base + elem_row * ldm + elem_col;
            if constexpr (sizeof(vreg_t) == sizeof(input_t) && !input_is_subbyte) {
              dst.data[r] = *reinterpret_cast<const vreg_t *>(ptr);
            } else {
              dst.data[r] = input_acessor_t::pack_row(ptr, ldm);
            }
          } else {
            // row_major layout
            auto ptr = base + elem_row * ldm + elem_col;
            assert(reinterpret_cast<uintptr_t>(ptr) % alignof(vreg_t) == 0 && "pointer must be aligned to 4 bytes");
            dst.data[r] = *reinterpret_cast<const vreg_t *>(ptr);
          }
        });
      } else {
        // Dense A load: load all K-steps
        detail::unroll_for<Frag::NR>([&](auto r) {
          uint32_t block_m = r / cfg::k_steps;
          uint32_t block_k = r % cfg::k_steps;
          uint32_t elem_row = block_m * m_stride;
          uint32_t elem_col = block_k * k_stride;
          if constexpr (src_layout == col_major) {
            static_assert(input_is_subbyte == false, "col_major layout is not supported for sub-byte matrix_a");
            std::swap(elem_row, elem_col);
            auto ptr = base + elem_row * ldm + elem_col;
            if constexpr (sizeof(vreg_t) == sizeof(input_t) && !input_is_subbyte) {
              dst.data[r] = *reinterpret_cast<const vreg_t *>(ptr);
            } else {
              dst.data[r] = input_acessor_t::pack_row(ptr, ldm);
            }
          } else {
            // raw_major layout
            auto ptr = base + elem_row * ldm + elem_col;
            assert(reinterpret_cast<uintptr_t>(ptr) % alignof(vreg_t) == 0 && "pointer must be aligned to 4 bytes");
            dst.data[r] = *reinterpret_cast<const vreg_t *>(ptr);
          }
        });
      }

    } else if constexpr (Frag::Use == frag_use_t::matrix_b) {
      if constexpr (is_sparse) {
        // Sparse B load: uses 2x tcK for B block
        constexpr uint32_t b_tcK = cfg::tcK * 2;
        // NT=16 sparse: each register = 2 columns × full K (n_stride=2, no K iteration)
        // NT=8/32 sparse: standard interleaved layout
        uint32_t n_stride = cfg::sym_sparse ? (cfg::tcN / 2) : (cfg::b_sub_blocks_sp * cfg::tcN);
        uint32_t k_stride = b_tcK * i_ratio;

        if constexpr (src_layout == row_major) {
          static_assert(input_is_subbyte == false, "row_major layout is not supported for sub-byte matrix_b");
          // Pre-compute k-group base pointers (elem_row * ldm varies by k-group)
          constexpr uint32_t num_k_groups = cfg::sym_sparse ? 1 : (Frag::NR / cfg::b_sub_steps_sp);
          const input_t *k_bases[num_k_groups];
          k_bases[0] = base;
          if constexpr (num_k_groups >= 2) {
            asm volatile("" : "+r"(k_bases[0])); // prevent reverse strength reduction
            size_t k_ldm_step = k_stride * ldm;
            detail::unroll_for<num_k_groups - 1>([&](auto i) {
              k_bases[i + 1] = k_bases[i] + k_ldm_step;
            });
          }
          detail::unroll_for<Frag::NR>([&](auto r) {
            uint32_t block_k, block_n;
            if constexpr (cfg::sym_sparse) {
              block_k = 0;
              block_n = r;
            } else {
              block_k = r / cfg::b_sub_steps_sp;
              block_n = r % cfg::b_sub_steps_sp;
            }
            uint32_t elem_col = block_n * n_stride;
            auto ptr = k_bases[block_k] + elem_col;
            if constexpr (sizeof(vreg_t) == sizeof(input_t) && !input_is_subbyte) {
              dst.data[r] = *reinterpret_cast<const vreg_t *>(ptr);
            } else {
              dst.data[r] = input_acessor_t::pack_row(ptr, ldm);
            }
          });
        } else {
          // col_major: after swap, elem_row = block_n * n_stride, elem_col = block_k * k_stride
          // NT=16 sparse: each register = separate column group, so num_n_groups = NRB
          constexpr uint32_t num_n_groups = cfg::sym_sparse ? Frag::NR : cfg::b_sub_steps_sp;
          const input_t *n_bases[num_n_groups];
          n_bases[0] = base;
          if constexpr (num_n_groups >= 2) {
            asm volatile("" : "+r"(n_bases[0])); // prevent reverse strength reduction
            size_t n_ldm_step = n_stride * ldm;
            detail::unroll_for<num_n_groups - 1>([&](auto i) {
              n_bases[i + 1] = n_bases[i] + n_ldm_step;
            });
          }
          detail::unroll_for<Frag::NR>([&](auto r) {
            uint32_t block_k, block_n;
            if constexpr (cfg::sym_sparse) {
              block_k = 0;
              block_n = r;
            } else {
              block_k = r / cfg::b_sub_steps_sp;
              block_n = r % cfg::b_sub_steps_sp;
            }
            uint32_t elem_col = block_k * k_stride;
            auto ptr = n_bases[block_n] + elem_col;
            assert(reinterpret_cast<uintptr_t>(ptr) % alignof(vreg_t) == 0 && "pointer must be aligned to 4 bytes");
            dst.data[r] = *reinterpret_cast<const vreg_t *>(ptr);
          });
        }
      } else {
        // Dense B load
        uint32_t n_stride = cfg::b_sub_blocks * cfg::tcN;
        uint32_t k_stride = cfg::tcK * i_ratio;
        detail::unroll_for<Frag::NR>([&](auto r) {
          uint32_t block_k = r / cfg::b_sub_steps;
          uint32_t block_n = r % cfg::b_sub_steps;
          uint32_t elem_row = block_k * k_stride;
          uint32_t elem_col = block_n * n_stride;
          if constexpr (src_layout == row_major) {
            static_assert(input_is_subbyte == false, "row_major layout is not supported for sub-byte matrix_b");
            auto ptr = base + elem_row * ldm + elem_col;
            if constexpr (sizeof(vreg_t) == sizeof(input_t) && !input_is_subbyte) {
              dst.data[r] = *reinterpret_cast<const vreg_t *>(ptr);
            } else {
              dst.data[r] = input_acessor_t::pack_row(ptr, ldm);
            }
          } else {
            // col_major layout
            std::swap(elem_row, elem_col);
            auto ptr = base + elem_row * ldm + elem_col;
            assert(reinterpret_cast<uintptr_t>(ptr) % alignof(vreg_t) == 0 && "pointer must be aligned to 4 bytes");
            dst.data[r] = *reinterpret_cast<const vreg_t *>(ptr);
          }
        });
      }

    } else {
      // Load accumulator matrix C
      uint32_t m_stride = cfg::tcM;
      uint32_t n_stride = cfg::tcN;
      detail::unroll_for<Frag::NR>([&](auto r) {
        uint32_t block_m = r / cfg::n_steps;
        uint32_t block_n = r % cfg::n_steps;
        uint32_t elem_row = block_m * m_stride;
        uint32_t elem_col = block_n * n_stride;
        if constexpr (src_layout == col_major) {
          std::swap(elem_row, elem_col);
        }
        auto ptr = base + elem_row * ldm + elem_col;
        if constexpr (sizeof(vreg_t) == sizeof(output_t)) {
          dst.data[r] = *reinterpret_cast<const vreg_t *>(ptr);
        } else {
          vreg_t tmp(0);
          *reinterpret_cast<output_t *>(&tmp) = *ptr;
          dst.data[r] = tmp;
        }
      });
    }
  }

public:
  template <mem_layout dst_layout = row_major, typename Frag>
  static __attribute__((always_inline)) void store_matrix_sync(void *dst, const Frag &src, size_t ldm) {
    static_assert(Frag::Use == frag_use_t::accumulator, "only accumulator fragment can be stored");
    uint32_t block_row, block_col;
    lane_coords<Frag, dst_layout>(block_row, block_col);
    uint32_t m_stride = cfg::tcM;
    uint32_t n_stride = cfg::tcN;
    auto base = reinterpret_cast<output_t *>(dst) + block_row * ldm + block_col;
    if constexpr (ldst_matrix && ldm_shape<Frag, dst_layout>() != detail::LDM_NONE) {
      using geom = ldm_geom<Frag>;
      uintptr_t g[geom::J];
      ldm_group<Frag, 0>(g, dst, block_row * ldm + block_col, ldm);
      float v[8];
      detail::unroll_for<8>([&](auto r) {
        v[r] = src.data[rc_idx(r)];
      });
      detail::ldst_matrix_ops<ldst_matrix>::template stm<geom::FD, 8, geom::J, geom::Q, detail::LDM_C>(v, g);
      return;
    }
    detail::unroll_for<Frag::NR>([&](auto r) {
      uint32_t block_m = r / cfg::n_steps;
      uint32_t block_n = r % cfg::n_steps;
      uint32_t elem_row = block_m * m_stride;
      uint32_t elem_col = block_n * n_stride;
      if constexpr (dst_layout == col_major) {
        std::swap(elem_row, elem_col);
      }
      auto ptr = base + elem_row * ldm + elem_col;
      if constexpr (sizeof(vreg_t) == sizeof(output_t)) {
        *reinterpret_cast<vreg_t *>(ptr) = src.data[r];
      } else {
        vreg_t tmp(src.data[r]);
        *ptr = *reinterpret_cast<const output_t *>(&tmp);
      }
    });
  }

  template <typename FragD, typename FragA, typename FragB, typename FragC>
  static __attribute__((always_inline)) void mma_sync(FragD &frag_d, const FragA &frag_a, const FragB &frag_b, const FragC &frag_c) {
    constexpr int flags = is_sparse ? 1 : 0;
    static_assert(FragA::Use == frag_use_t::matrix_a, "A must be matrix_a");
    static_assert(FragB::Use == frag_use_t::matrix_b, "B must be matrix_b");
    static_assert(FragC::Use == frag_use_t::accumulator, "C must be accumulator");
    static_assert(FragD::Use == frag_use_t::accumulator, "D must be accumulator");

    // frag_c initialized into accumulator registers (f0-f7)
    register float fd0 __asm__("f0") = frag_c.data[rc_idx(0)];
    register float fd1 __asm__("f1") = frag_c.data[rc_idx(1)];
    register float fd2 __asm__("f2") = frag_c.data[rc_idx(2)];
    register float fd3 __asm__("f3") = frag_c.data[rc_idx(3)];
    register float fd4 __asm__("f4") = frag_c.data[rc_idx(4)];
    register float fd5 __asm__("f5") = frag_c.data[rc_idx(5)];
    register float fd6 __asm__("f6") = frag_c.data[rc_idx(6)];
    register float fd7 __asm__("f7") = frag_c.data[rc_idx(7)];

    // frag_a: caller-saved registers (f10-f17)
    register float fa0 __asm__("f10") = frag_a.data[ra_idx(0)];
    register float fa1 __asm__("f11") = frag_a.data[ra_idx(1)];
    register float fa2 __asm__("f12") = frag_a.data[ra_idx(2)];
    register float fa3 __asm__("f13") = frag_a.data[ra_idx(3)];
    register float fa4 __asm__("f14") = frag_a.data[ra_idx(4)];
    register float fa5 __asm__("f15") = frag_a.data[ra_idx(5)];
    register float fa6 __asm__("f16") = frag_a.data[ra_idx(6)];
    register float fa7 __asm__("f17") = frag_a.data[ra_idx(7)];

    if constexpr (FragB::NR == 8) {

      // frag_b: caller-saved registers (f24-f31)
      register float fb0 __asm__("f24") = frag_b.data[rb_idx(0)];
      register float fb1 __asm__("f25") = frag_b.data[rb_idx(1)];
      register float fb2 __asm__("f26") = frag_b.data[rb_idx(2)];
      register float fb3 __asm__("f27") = frag_b.data[rb_idx(3)];
      register float fb4 __asm__("f28") = frag_b.data[rb_idx(4)];
      register float fb5 __asm__("f29") = frag_b.data[rb_idx(5)];
      register float fb6 __asm__("f30") = frag_b.data[rb_idx(6)];
      register float fb7 __asm__("f31") = frag_b.data[rb_idx(7)];

      __asm__ volatile(".insn r %[insn], 0, 2, x%[fmd], x%[fms], x%[flags]"
                       : "+f"(fd0), "+f"(fd1), "+f"(fd2), "+f"(fd3), "+f"(fd4), "+f"(fd5), "+f"(fd6), "+f"(fd7)
                       : [insn] "i"(RISCV_CUSTOM0), [fmd] "i"(Ot::id), [fms] "i"(It::id), [flags] "i"(flags),
                         "f"(fa0), "f"(fa1), "f"(fa2), "f"(fa3), "f"(fa4), "f"(fa5), "f"(fa6), "f"(fa7),
                         "f"(fb0), "f"(fb1), "f"(fb2), "f"(fb3), "f"(fb4), "f"(fb5), "f"(fb6), "f"(fb7));
    } else {
      static_assert(FragB::NR == 4, "Unsupported number of registers for FragB");

      // frag_b: caller-saved registers (f28-f31)
      register float fb0 __asm__("f28") = frag_b.data[rb_idx(0)];
      register float fb1 __asm__("f29") = frag_b.data[rb_idx(1)];
      register float fb2 __asm__("f30") = frag_b.data[rb_idx(2)];
      register float fb3 __asm__("f31") = frag_b.data[rb_idx(3)];

      __asm__ volatile(".insn r %[insn], 0, 2, x%[fmd], x%[fms], x%[flags]"
                       : "+f"(fd0), "+f"(fd1), "+f"(fd2), "+f"(fd3), "+f"(fd4), "+f"(fd5), "+f"(fd6), "+f"(fd7)
                       : [insn] "i"(RISCV_CUSTOM0), [fmd] "i"(Ot::id), [fms] "i"(It::id), [flags] "i"(flags),
                         "f"(fa0), "f"(fa1), "f"(fa2), "f"(fa3), "f"(fa4), "f"(fa5), "f"(fa6), "f"(fa7),
                         "f"(fb0), "f"(fb1), "f"(fb2), "f"(fb3));
    }

    // Write results to frag_d (inverse-permute back to logical order)
    frag_d.data[rc_idx(0)] = fd0;
    frag_d.data[rc_idx(1)] = fd1;
    frag_d.data[rc_idx(2)] = fd2;
    frag_d.data[rc_idx(3)] = fd3;
    frag_d.data[rc_idx(4)] = fd4;
    frag_d.data[rc_idx(5)] = fd5;
    frag_d.data[rc_idx(6)] = fd6;
    frag_d.data[rc_idx(7)] = fd7;
  }
};

} // namespace tensor
} // namespace vortex
