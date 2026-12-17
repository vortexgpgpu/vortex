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

#include <tensor_cfg.h>
#include <utility>
#include <vx_intrinsics.h>

namespace vortex {
namespace tensor {

enum mem_layout {
  row_major,
  col_major
};

// Shared-memory matrix descriptor (layout in smem_desc_pack).
struct smem_matrix_desc {
  uint32_t value;
};

// Build a smem descriptor from a pointer and a row stride in bytes, a multiple of 4.
// The TCU fetches only aligned operands (smem_desc_check), checked by wgmma_sync:
//   row-major (leading_bytes != 0): ptr and leading_bytes are multiples of the
//     operand's K-slice, fedpK words (sparse: tcK words for A, 2*tcK for B).
//     A multiple of one tile row (tileK elements, tileK/2 for sparse A) holds
//     in every configuration, so stepping a descriptor along K by tileK does.
//   block-major (leading_bytes == 0): ptr starts an LMEM bank row,
//     NUM_THREADS * XLEN/8 bytes.
// `swizzle` (VX_CFG_TCU_SWIZZLE_ENABLE): the smem_swizzle_mode the slab was
// written with, e.g. by DXA (dxa::set_layout). Only smem_swizzle_128B is
// implemented, on a row-major operand. The swizzle is a function of the LMEM
// address, so a descriptor may point inside a slab (a K step), as on Hopper.
static inline __attribute__((always_inline)) smem_matrix_desc vx_make_smem_desc(const void *ptr, uint32_t leading_bytes,
                                                                                uint32_t swizzle = smem_swizzle_none) {
  assert((leading_bytes % 4) == 0 && "smem descriptor stride must be a multiple of 4 bytes");
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
  assert((leading_bytes >> smem_desc_stride_lg) < (1u << smem_desc_stride_bits) && "smem descriptor stride too large for the swizzle field");
  assert((swizzle == smem_swizzle_none || (swizzle == smem_swizzle_128B && leading_bytes != 0)) && "only the 128-byte swizzle of a row-major operand is implemented");
#else
  assert(swizzle == smem_swizzle_none && "a swizzled descriptor needs VX_CFG_TCU_SWIZZLE_ENABLE");
#endif
  size_t lmem_base = csr_read_nv(VX_CSR_LOCAL_MEM_BASE);
  uint32_t offset = static_cast<uint32_t>(static_cast<size_t>(reinterpret_cast<uintptr_t>(ptr)) - lmem_base);
  return {smem_desc_pack(offset, leading_bytes, swizzle)};
}

namespace detail {

  enum class frag_use_t { matrix_a, matrix_b, accumulator };

  template <typename F, std::size_t... Is>
  __attribute__((always_inline))
  constexpr void unroll_for_impl(std::index_sequence<Is...>, F&& f) {
    (f(std::integral_constant<std::size_t, Is>{}), ...);
  }

  template <std::size_t N, typename F>
  __attribute__((always_inline))
  constexpr void unroll_for(F&& f) {
    unroll_for_impl(std::make_index_sequence<N>{}, std::forward<F>(f));
  }

  template <typename T>
  struct raw_unsigned {
    using type = std::conditional_t<(sizeof(T) == 1), uint8_t,
      std::conditional_t<(sizeof(T) == 2), uint16_t,
        std::conditional_t<(sizeof(T) == 4), uint32_t,
          uint64_t>>>;
  };
  template <typename T>
  using raw_unsigned_t = typename raw_unsigned<T>::type;

  template <typename T, typename D>
  struct data_accessor_t {
    using Type = typename T::dtype;

    static __attribute__((always_inline)) D bit_fill(Type src) {
      static_assert(sizeof(D) % sizeof(Type) == 0, "D must be a multiple of Type in size");
      if constexpr (std::is_same_v<Type, D>) {
        return src; // passthrough
      } else {
        constexpr uint32_t count = sizeof(D) / sizeof(Type);
        constexpr uint32_t bits = 8 * sizeof(Type);
        using US = raw_unsigned_t<Type>;
        using UD = raw_unsigned_t<D>;
        auto src_u = *reinterpret_cast<const US*>(&src); // unsigned cast
        auto src_d = static_cast<UD>(src_u); // zero-extend
        UD result_u(0);
        detail::unroll_for<count>([&](auto i) {
          result_u |= (src_d << (i * bits));
        });
        return *reinterpret_cast<const D*>(&result_u);
      }
    }

    static __attribute__((always_inline)) D pack_row(const Type *base, size_t ldm) {
      static_assert(sizeof(D) % sizeof(Type) == 0, "D must be a multiple of Type in size");
      if constexpr (sizeof(Type) == 1 && sizeof(D) == 4) {
        // 4 × 1-byte strided loads → single pack-load byte instruction
        return vx_packlb_f(base, ldm);
      } else if constexpr (sizeof(Type) == 2 && sizeof(D) == 4) {
        // 2 × 2-byte strided loads → single pack-load halfword instruction
        return vx_packlh_f(base, ldm * 2u);
      } else {
        constexpr uint32_t count = sizeof(D) / sizeof(Type);
        constexpr uint32_t bits = 8 * sizeof(Type);
        using US = raw_unsigned_t<Type>;
        using UD = raw_unsigned_t<D>;
        UD result_u(0);
        detail::unroll_for<count>([&](auto i) {
          auto src_u = *reinterpret_cast<const US*>(base); // unsigned cast
          auto src_d = static_cast<UD>(src_u); // zero-extend
          result_u |= (src_d << (i * bits));
          base += ldm; // next row
        });
        return *reinterpret_cast<const D*>(&result_u);
      }
    }
  };

  template <typename D>
  struct data_accessor_t<int4, D> {

    static __attribute__((always_inline)) D bit_fill(uint8_t src) {
      constexpr uint32_t count = sizeof(D);
      assert((src & 0xf0) == 0 && "src must be a 4-bit value");
      using UD = raw_unsigned_t<D>;
      uint8_t src_u8 = (src << 4) | src; // pack 2 nibbles
      auto src_d = static_cast<UD>(src_u8); // zero-extend
      UD result_u(0);
      detail::unroll_for<count>([&](auto i) {
        result_u |= (src_d << (i * 8));
      });
      return *reinterpret_cast<const D*>(&result_u);
    }
  };

  template <typename D>
  struct data_accessor_t<uint4, D> {

    static __attribute__((always_inline)) D bit_fill(uint8_t src) {
      constexpr uint32_t count = sizeof(D);
      assert((src & 0xf0) == 0 && "src must be a 4-bit value");
      using UD = raw_unsigned_t<D>;
      uint8_t src_u8 = (src << 4) | src; // pack 2 nibbles
      auto src_d = static_cast<UD>(src_u8); // zero-extend
      UD result_u(0);
      detail::unroll_for<count>([&](auto i) {
        result_u |= (src_d << (i * 8));
      });
      return *reinterpret_cast<const D*>(&result_u);
    }
  };

  // vx_ldm/vx_stm fragment shapes; LDM_NONE marks a fragment without one
  enum ldm_shape_t : int32_t {
    LDM_NONE = -1,
    LDM_A    = VX_LDM_A,
    LDM_A_SP = VX_LDM_A_SP,
    LDM_B    = VX_LDM_B,
    LDM_B_SP = VX_LDM_B_SP,
    LDM_C    = VX_LDM_C,
    LDM_WG_C = VX_LDM_WG_C
  };

  // vx_ldm/vx_stm, reached through a context's ldst_matrix flag: a context
  // without it compiles for a device without the matrix loads and stores.
  template <bool enable>
  struct ldst_matrix_ops {
    static_assert(!enable, "ldst_matrix needs VX_CFG_EXT_LDST_MATRIX_ENABLE");
  };

#ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
  template <>
  struct ldst_matrix_ops<true> {
    template <uint32_t FD, uint32_t NR, uint32_t J, uint32_t Q, int32_t IMM>
    static __attribute__((always_inline)) void ldm(float (&v)[NR], const uintptr_t (&g)[J]) {
      vx_ldm<FD, NR, J, Q, IMM>(v, g);
    }

    template <uint32_t FD, uint32_t NR, uint32_t J, uint32_t Q, int32_t IMM>
    static __attribute__((always_inline)) void stm(const float (&v)[NR], const uintptr_t (&g)[J]) {
      vx_stm<FD, NR, J, Q, IMM>(v, g);
    }
  };
#endif

  // The immediate of a fragment access at byte offset off from the group: off
  // folds in when it is a multiple of 8 and of the column span (the OR with
  // the uops' column offsets is then an add).
  template <int32_t off, uint32_t span>
  inline constexpr bool ldm_folds = (off % 8 == 0) && (off % int32_t(span) == 0)
                                 && (off >= -2048) && (off <= 2040);
}

// The ldst_matrix flag of a context for this device: fragments move with
// vx_ldm/vx_stm where the device has them.
#ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
constexpr bool ldst_matrix_enabled = true;
#else
constexpr bool ldst_matrix_enabled = false;
#endif

// Hoist detail::frag_use_t into the enclosing tensor namespace
using detail::frag_use_t;
// Compile-time loop, e.g. over the K tiles of an unrolled K loop
using detail::unroll_for;

template <uint32_t NT,              // number of threads per warp
          typename It,              // input type (A,B)
          typename Ot,              // output type (C,D)
          bool is_sparse = false,   // sparse mode flag
          uint32_t NR_ = 8,         // registers per C/D fragment
          uint32_t DK_ = 0,         // K dimension of the tile
          bool ldst_matrix = false  // move fragments with vx_ldm/vx_stm where they have a shape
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

  using input_t  = typename It::dtype;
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
  static constexpr uint32_t wg_meta_banks        = cfg::m_steps * (cfg::k_steps / 2);
  static constexpr uint32_t wg_meta_row_bits      = cfg::tcK * 2 * sp_rtl_i_ratio;
  static constexpr uint32_t wg_meta_stride_words  = (cfg::tcM * wg_meta_row_bits + 31) / 32;
  static constexpr uint32_t wg_meta_stride_bytes  = wg_meta_stride_words * 4;
  static constexpr uint32_t wg_meta_total_bytes   = wg_meta_banks * wg_meta_stride_bytes;

  using fragment_a   = fragment_t<frag_use_t::matrix_a, input_t, cfg::NRA>;
  using fragment_b   = fragment_t<frag_use_t::matrix_b, input_t, cfg::NRB>;
  using fragment_acc = fragment_t<frag_use_t::accumulator, output_t, cfg::NRC>;

  // Emits one TCU_LD per metadata-load batch; for sp_num_meta_loads == 2,
  // emits two TCU_LDs into separate slots to match the sparse-meta-phase counter.
  template <typename Frag>
  static __attribute__((always_inline)) void load_sp_metadata(Frag& frag, const void* meta_sp_ptr) {
    static_assert(is_sparse, "load_sp_metadata requires sparse configuration");
    static_assert(Frag::Use == frag_use_t::matrix_a, "sparse metadata load is only valid for matrix_a fragment");
    (void)frag;
    uintptr_t addr = reinterpret_cast<uintptr_t>(meta_sp_ptr);
    __asm__ volatile (".insn r %[insn], 2, 2, x0, %[base], x%[fmt]"
      :
      : [insn]"i"(RISCV_CUSTOM0),
        [base]"r"(addr),
        [fmt]"i"(It::id)
      : "memory"
    );
    if constexpr (sp_num_meta_loads == 2) {
      uintptr_t addr2 = addr + (NT * sizeof(float));
      __asm__ volatile (".insn r %[insn], 2, 2, x1, %[base], x%[fmt]"
        :
        : [insn]"i"(RISCV_CUSTOM0),
          [base]"r"(addr2),
          [fmt]"i"(It::id)
        : "memory"
      );
    }
  }

  // Load one warp-wide packed MX scale array into the independent A or B
  // metadata SRAM. rd[4] selects the MX namespace; rd[0] selects the axis.
  template <typename Frag>
  static __attribute__((always_inline)) void load_mx_metadata(Frag& frag, const void* meta_mx_ptr) {
    static_assert(input_is_mx, "load_mx_metadata requires an MX input format");
    static_assert(Frag::Use == frag_use_t::matrix_a || Frag::Use == frag_use_t::matrix_b,
                  "MX metadata load is only valid for matrix_a or matrix_b fragments");
    (void)frag;
    uintptr_t addr = reinterpret_cast<uintptr_t>(meta_mx_ptr);
    if constexpr (Frag::Use == frag_use_t::matrix_a) {
      __asm__ volatile (".insn r %[insn], 2, 2, x16, %[base], x%[fmt]"
        :
        : [insn]"i"(RISCV_CUSTOM0), [base]"r"(addr), [fmt]"i"(It::id)
        : "memory"
      );
    } else {
      __asm__ volatile (".insn r %[insn], 2, 2, x17, %[base], x%[fmt]"
        :
        : [insn]"i"(RISCV_CUSTOM0), [base]"r"(addr), [fmt]"i"(It::id)
        : "memory"
      );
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
      __asm__ volatile("fmv.s %0, %1" : "=f"(tmp): "f"(fill_data));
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
      load_fragment<src_layout>(dst, reinterpret_cast<const frag_elem_t<Frag>*>(src) + row * ldm + col, ldm);
    }
  }

  // k_off: a constant element offset from src, e.g. the next K tile of an
  // unrolled loop, which a vx_ldm takes in its immediate.
  template <mem_layout src_layout = row_major, int32_t k_off = 0, typename Frag>
  static __attribute__((always_inline)) void load_matrix_sync(Frag &dst, const void *src, size_t ldm, size_t lane_off) {
    if constexpr (ldst_matrix && ldm_shape<Frag, src_layout>() != detail::LDM_NONE) {
      ldm_load<src_layout, k_off>(dst, src, lane_off, ldm);
    } else {
      load_fragment<src_layout>(dst, reinterpret_cast<const frag_elem_t<Frag>*>(src) + lane_off + k_off, ldm);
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
  static constexpr bool bcfree_sp = is_sparse && !cfg::sym_sparse;      // sparse non-sym
  static constexpr bool bcfree_a  = !is_sparse && (b_sub_eff == 1);     // dense pattern A
  static constexpr bool bcfree_b  = !is_sparse && (b_sub_eff > 1);      // dense pattern B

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
    if constexpr (is_sparse && cfg::sym_sparse) {
      // Symmetric sparse: forward C={m[hi], ~n, m[0]^m[hi]^~n}
      // Inverse: m[hi] = off[2], n = 1-off[1], m[0] = off[0]^off[1]^m[hi]
      uint32_t m_hi = off >> 2;
      uint32_t n = 1 - ((off >> 1) & 1);
      uint32_t m_lo = (off & 1) ^ ((off >> 1) & 1) ^ m_hi;
      return ((m_hi << 1) | m_lo) * cfg::n_steps + n;
    } else if constexpr (bcfree_sp) {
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
    static constexpr uint32_t J = is_a ? cfg::m_steps
                                : is_b ? (is_sparse ? Frag::NR : cfg::b_sub_steps)
                                : cfg::m_steps;
    static constexpr uint32_t row_step = is_a ? (cfg::a_sub_blocks * cfg::tcM)
                                       : is_b ? (is_sparse ? (cfg::tcN / 2) : (cfg::b_sub_blocks * cfg::tcN))
                                       : cfg::tcM;
    static constexpr uint32_t col_bytes = (is_b && is_sparse) ? 4
                                        : (is_a || is_b) ? (cfg::tcK * 4) : (cfg::tcN * 4);
    static constexpr uint32_t span = (NR / J) * col_bytes;
    static constexpr uint32_t FD = is_a ? 10 : is_b ? ((Frag::NR == 8) ? 24 : 28) : 0;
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
      uint32_t m_stride  = cfg::a_sub_blocks * cfg::tcM;
      uint32_t k_stride  = cfg::tcK * i_ratio;
      if constexpr (is_sparse) {
        // Sparse A load: only load half the K-steps (compressed A)
        constexpr uint32_t sparse_k_steps = cfg::k_steps / 2;
        constexpr uint32_t sparse_regs = cfg::m_steps * sparse_k_steps;
        detail::unroll_for<sparse_regs>([&](auto r) {
          uint32_t block_m  = r / sparse_k_steps;
          uint32_t block_k  = r % sparse_k_steps;
          uint32_t elem_row = block_m * m_stride;
          uint32_t elem_col = block_k * k_stride;
          if constexpr (src_layout == col_major) {
            static_assert(input_is_subbyte == false, "col_major layout is not supported for sub-byte matrix_a");
            std::swap(elem_row, elem_col);
            auto ptr = base + elem_row * ldm + elem_col;
            if constexpr (sizeof(vreg_t) == sizeof(input_t) && !input_is_subbyte) {
              dst.data[r] = *reinterpret_cast<const vreg_t*>(ptr);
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
          uint32_t block_m  = r / cfg::k_steps;
          uint32_t block_k  = r % cfg::k_steps;
          uint32_t elem_row = block_m * m_stride;
          uint32_t elem_col = block_k * k_stride;
          if constexpr (src_layout == col_major) {
            static_assert(input_is_subbyte == false, "col_major layout is not supported for sub-byte matrix_a");
            std::swap(elem_row, elem_col);
            auto ptr = base + elem_row * ldm + elem_col;
            if constexpr (sizeof(vreg_t) == sizeof(input_t) && !input_is_subbyte) {
              dst.data[r] = *reinterpret_cast<const vreg_t*>(ptr);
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
        uint32_t n_stride  = cfg::sym_sparse ? (cfg::tcN / 2) : (cfg::b_sub_blocks_sp * cfg::tcN);
        uint32_t k_stride  = b_tcK * i_ratio;

        if constexpr (src_layout == row_major) {
          static_assert(input_is_subbyte == false, "row_major layout is not supported for sub-byte matrix_b");
          // Pre-compute k-group base pointers (elem_row * ldm varies by k-group)
          constexpr uint32_t num_k_groups = cfg::sym_sparse ? 1 : (Frag::NR / cfg::b_sub_steps_sp);
          const input_t* k_bases[num_k_groups];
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
            if constexpr (cfg::sym_sparse) { block_k = 0; block_n = r; }
            else { block_k = r / cfg::b_sub_steps_sp; block_n = r % cfg::b_sub_steps_sp; }
            uint32_t elem_col = block_n * n_stride;
            auto ptr = k_bases[block_k] + elem_col;
            if constexpr (sizeof(vreg_t) == sizeof(input_t) && !input_is_subbyte) {
              dst.data[r] = *reinterpret_cast<const vreg_t*>(ptr);
            } else {
              dst.data[r] = input_acessor_t::pack_row(ptr, ldm);
            }
          });
        } else {
          // col_major: after swap, elem_row = block_n * n_stride, elem_col = block_k * k_stride
          // NT=16 sparse: each register = separate column group, so num_n_groups = NRB
          constexpr uint32_t num_n_groups = cfg::sym_sparse ? Frag::NR : cfg::b_sub_steps_sp;
          const input_t* n_bases[num_n_groups];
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
            if constexpr (cfg::sym_sparse) { block_k = 0; block_n = r; }
            else { block_k = r / cfg::b_sub_steps_sp; block_n = r % cfg::b_sub_steps_sp; }
            uint32_t elem_col = block_k * k_stride;
            auto ptr = n_bases[block_n] + elem_col;
            assert(reinterpret_cast<uintptr_t>(ptr) % alignof(vreg_t) == 0 && "pointer must be aligned to 4 bytes");
            dst.data[r] = *reinterpret_cast<const vreg_t *>(ptr);
          });
        }
      } else {
        // Dense B load
        uint32_t n_stride  = cfg::b_sub_blocks * cfg::tcN;
        uint32_t k_stride  = cfg::tcK * i_ratio;
        detail::unroll_for<Frag::NR>([&](auto r) {
          uint32_t block_k = r / cfg::b_sub_steps;
          uint32_t block_n = r % cfg::b_sub_steps;
          uint32_t elem_row = block_k * k_stride;
          uint32_t elem_col = block_n * n_stride;
          if constexpr (src_layout == row_major) {
            static_assert(input_is_subbyte == false, "row_major layout is not supported for sub-byte matrix_b");
            auto ptr = base + elem_row * ldm + elem_col;
            if constexpr (sizeof(vreg_t) == sizeof(input_t) && !input_is_subbyte) {
              dst.data[r] = *reinterpret_cast<const vreg_t*>(ptr);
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
        uint32_t block_m  = r / cfg::n_steps;
        uint32_t block_n  = r % cfg::n_steps;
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
          *reinterpret_cast<output_t*>(&tmp) = *ptr;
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
    uint32_t m_stride  = cfg::tcM;
    uint32_t n_stride  = cfg::tcN;
    auto base = reinterpret_cast<output_t*>(dst) + block_row * ldm + block_col;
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
      uint32_t block_m  = r / cfg::n_steps;
      uint32_t block_n  = r % cfg::n_steps;
      uint32_t elem_row = block_m * m_stride;
      uint32_t elem_col = block_n * n_stride;
      if constexpr (dst_layout == col_major) {
        std::swap(elem_row, elem_col);
      }
      auto ptr = base + elem_row * ldm + elem_col;
      if constexpr (sizeof(vreg_t) == sizeof(output_t)) {
        *reinterpret_cast<vreg_t*>(ptr) = src.data[r];
      } else {
        vreg_t tmp(src.data[r]);
        *ptr = *reinterpret_cast<const output_t*>(&tmp);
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
      register float fb0 __asm__("f24")  = frag_b.data[rb_idx(0)];
      register float fb1 __asm__("f25")  = frag_b.data[rb_idx(1)];
      register float fb2 __asm__("f26")  = frag_b.data[rb_idx(2)];
      register float fb3 __asm__("f27")  = frag_b.data[rb_idx(3)];
      register float fb4 __asm__("f28")  = frag_b.data[rb_idx(4)];
      register float fb5 __asm__("f29")  = frag_b.data[rb_idx(5)];
      register float fb6 __asm__("f30")  = frag_b.data[rb_idx(6)];
      register float fb7 __asm__("f31")  = frag_b.data[rb_idx(7)];

      __asm__ volatile (".insn r %[insn], 0, 2, x%[fmd], x%[fms], x%[flags]"
        : "+f"(fd0), "+f"(fd1), "+f"(fd2), "+f"(fd3), "+f"(fd4), "+f"(fd5), "+f"(fd6), "+f"(fd7)
        : [insn]"i"(RISCV_CUSTOM0), [fmd]"i"(Ot::id), [fms]"i"(It::id), [flags]"i"(flags),
          "f"(fa0), "f"(fa1), "f"(fa2), "f"(fa3), "f"(fa4), "f"(fa5), "f"(fa6), "f"(fa7),
          "f"(fb0), "f"(fb1), "f"(fb2), "f"(fb3), "f"(fb4), "f"(fb5), "f"(fb6), "f"(fb7)
      );
    } else {
      static_assert(FragB::NR == 4, "Unsupported number of registers for FragB");

      // frag_b: caller-saved registers (f28-f31)
      register float fb0 __asm__("f28") = frag_b.data[rb_idx(0)];
      register float fb1 __asm__("f29") = frag_b.data[rb_idx(1)];
      register float fb2 __asm__("f30") = frag_b.data[rb_idx(2)];
      register float fb3 __asm__("f31") = frag_b.data[rb_idx(3)];

      __asm__ volatile (".insn r %[insn], 0, 2, x%[fmd], x%[fms], x%[flags]"
        : "+f"(fd0), "+f"(fd1), "+f"(fd2), "+f"(fd3), "+f"(fd4), "+f"(fd5), "+f"(fd6), "+f"(fd7)
        : [insn]"i"(RISCV_CUSTOM0), [fmd]"i"(Ot::id), [fms]"i"(It::id), [flags]"i"(flags),
          "f"(fa0), "f"(fa1), "f"(fa2), "f"(fa3), "f"(fa4), "f"(fa5), "f"(fa6), "f"(fa7),
          "f"(fb0), "f"(fb1), "f"(fb2), "f"(fb3)
      );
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

// =============================================================================
// WGMMA context — Warp-Group MMA with per-warp tiles larger than WMMA.
//
// Composes two wmma_context instantiations:
//   ctx_c: NR=NRC (accumulator/C/D config)
//   ctx_a: NR=NRA=4 (A register load config for RS mode)
//
// Provides: geometry constants, fragment types, fill, load, store, wgmma_sync.
// =============================================================================

template <uint32_t NT,
          typename It,
          typename Ot,
          bool is_sparse = false,
          uint32_t NRC_ = 8,
          bool ldst_matrix = false> // store the accumulator with vx_stm
struct wgmma_context {
  static_assert(tcu_output_valid(It::id, Ot::id),
                "TCU output type must be fp32 (int32 for integer inputs)");

private:
  static constexpr uint32_t NRA = 4;

  using ctx_c = wmma_context<NT, It, Ot, is_sparse, NRC_, 0, ldst_matrix>;
  using ctx_a = wmma_context<NT, It, Ot, is_sparse, NRA, 0, ldst_matrix>;

  // Direct geometry from NT (no wmma_config_t dependency)
  static constexpr uint32_t clog2(uint32_t x) {
    return (x < 2) ? 0 : (1 + clog2(x / 2));
  }
  static constexpr uint32_t XB = 4;
  static constexpr uint32_t lg_NT = clog2(NT);

  using vreg_t = float;

  // Type trait for smem descriptors
  template <typename T> struct is_smem_desc : std::false_type {};
  template <> struct is_smem_desc<smem_matrix_desc> : std::true_type {};

  // WGMMA flags encoding (rs2 field):
  //   bit 0     : is_sparse
  //   bits [2:1]: cd_nregs — 0=8, 1=16, 2=32
  //   bit 3     : a_from_smem
  //   bit 4     : async (VX_CFG_TCU_ASYNC_ENABLE); bit 0 is then the group
  //               commit bit and bit 3 is reserved: A and B are in smem
  static constexpr int cd_nregs_code = (NRC_ == 8) ? 0 : (NRC_ == 16) ? 1 : 2;

  template <bool a_is_smem>
  static constexpr int wgmma_flags() {
    return (is_sparse ? 1 : 0)
         | (cd_nregs_code << 1)
         | ((a_is_smem ? 1 : 0) << 3);
  }

  // The TCU requires one LMEM bank per thread.
  static constexpr uint32_t smem_bank_row_bytes = NT * (__riscv_xlen / 8);

  static bool smem_desc_valid(smem_matrix_desc desc, bool is_b) {
    uint32_t slice_words = wgmma_slice_words(is_b, is_sparse, tcK, fedpK);
    return smem_desc_check(desc.value, slice_words, smem_bank_row_bytes) == smem_desc_fault::none;
  }

public:
  // Types
  using input_t  = typename ctx_c::input_t;
  using output_t = typename ctx_c::output_t;

  // Fragments
  using fragment_acc = typename ctx_c::fragment_acc;
  using fragment_a   = typename ctx_a::fragment_a;
  using fragment_b   = typename ctx_c::fragment_b;

  static constexpr bool input_is_mx = mx_scale_format(It::id);

  // Block (micro-tile) geometry — derived from NT alone
  static constexpr uint32_t i_ratio = XB / sizeof(typename It::dtype);
  static constexpr uint32_t tcM = 1u << ((lg_NT + 1) / 2);
  static constexpr uint32_t tcN = 1u << (lg_NT / 2);
  static constexpr uint32_t tcK = tcN;

  // Per-warp tile geometry. WGMMA-2K keeps the logical tile K fixed and
  // consumes both K halves inside one widened FEDP uop.
  static constexpr uint32_t fedpK =
#ifdef VX_CFG_TCU_FEDP2K
      2 * tcK;
#else
      tcK;
#endif
  static constexpr uint32_t m_steps = 2;
  static constexpr uint32_t k_steps = (2 * tcK) / fedpK;
  static constexpr uint32_t a_reg_k_steps = 2;
  static constexpr uint32_t xtileM  = m_steps * tcM;
  static constexpr uint32_t xtileN  = (NRC_ * NT) / xtileM;
  static constexpr uint32_t tileK   = k_steps * fedpK * i_ratio;
  static constexpr uint32_t n_steps = xtileN / tcN;

  // Block-major SMEM constants.
  // BLOCK = micro-tile (tcM × tcK or tcK × tcN), measured in input_t element units.
  static constexpr uint32_t a_blk_elems  = tcM * fedpK * i_ratio; // elements per A block
  static constexpr uint32_t a_warp_elems = xtileM * tileK;      // elements per warp's A slice
  static constexpr uint32_t b_blk_k      = fedpK * i_ratio;     // K elements per B block
  static constexpr uint32_t b_blk_elems  = b_blk_k * tcN;       // elements per B block

  // Cooperative-load index into A_smem for an (r, c) target in the
  // row-major-equivalent A view (r ∈ [0, cta_M), c ∈ [0, tileK)).
  // Block layout: k outermost, m next, then within-block (i × K-elem).
  static __attribute__((always_inline)) uint32_t a_blockmajor_idx(uint32_t r, uint32_t c) {
    uint32_t warp_idx  = r / xtileM;
    uint32_t r_in_warp = r % xtileM;
    uint32_t m_blk     = r_in_warp / tcM;
    uint32_t i_in      = r_in_warp % tcM;
    uint32_t k_blk     = c / (fedpK * i_ratio);
    uint32_t k_in      = c % (fedpK * i_ratio);
    return warp_idx * a_warp_elems
         + (k_blk * m_steps + m_blk) * a_blk_elems
         + i_in * (fedpK * i_ratio) + k_in;
  }

  // Cooperative-load index into B_smem for an (r, c) target in the
  // row-major-equivalent B view (r ∈ [0, tileK_elem), c ∈ [0, xtileN)).
  // Within-block layout: N outer, K inner — each 32-bit word packs i_ratio
  // K-elements at one (j, k_word) cell, matching tcu_core's b_off + j*TC_K + k.
  static __attribute__((always_inline)) uint32_t b_blockmajor_idx(uint32_t r, uint32_t c) {
    uint32_t k_blk = r / b_blk_k;
    uint32_t r_in  = r % b_blk_k;
    uint32_t n_blk = c / tcN;
    uint32_t n_in  = c % tcN;
    return (k_blk * n_steps + n_blk) * b_blk_elems
         + n_in * b_blk_k + r_in;
  }

  // Flat sparse-B SMEM layout: per (k_blk, n_blk) block, words are stored
  // block-contiguous in K-word-major / N-inner order [kw_in*tcN + n_in].
  // This is producible by BOTH the sw cooperative load AND a stock DXA
  // RowMajor per-block tile (dim0=N inner, dim1=K-word outer) — no DXA engine
  // change. The RTL bbuf fetches it verbatim and applies a FIXED read-side
  // permutation (constant wiring) to deliver the FEDP candidate-pair order
  // rs2[k_idx*tcN*2 + j*2 + cand], dropping the data-dependent write crossbar.
  // r = K element [0, tileK), c = N [0, xtileN). A sparse block spans tcK*2
  // candidate words along K.
  static __attribute__((always_inline)) uint32_t b_sp_flat_idx(uint32_t r, uint32_t c) {
    // The DXA Flat producer conveys only tcN (via set_tile_geometry) and
    // derives the K-word block span as tcN*2; that matches this formula only
    // when tcK == tcN. Guard so a future tcK!=tcN config fails loudly here
    // instead of silently emitting a mismatched DXA layout.
    static_assert(tcK == tcN, "DXA Flat producer assumes tcK == tcN");
    constexpr uint32_t b_tcK_words = tcK * 2;
    uint32_t k_word = r / i_ratio;
    uint32_t elem   = r % i_ratio;
    uint32_t k_blk  = k_word / b_tcK_words;
    uint32_t kw_in  = k_word % b_tcK_words;
    uint32_t n_blk  = c / tcN;
    uint32_t n_in   = c % tcN;
    constexpr uint32_t blk_words = tcN * b_tcK_words;
    uint32_t word_off = (k_blk * n_steps + n_blk) * blk_words
                      + (kw_in * tcN + n_in);
    return word_off * i_ratio + elem;
  }

  // Cooperative-load index into per-warp sparse A_smem_w for an (r, c) target
  // in the row-major compressed-A view (r ∈ [0, xtileM), c ∈ [0, tileK/2)).
  // Sparse A is K/2 compressed; same per-block shape as dense A but only
  // K_STEPS/2 half-k blocks. Caller passes a per-warp pointer.
  static __attribute__((always_inline)) uint32_t a_sp_blockmajor_idx(uint32_t r, uint32_t c) {
    constexpr uint32_t sparse_blk_elems = tcM * tcK * i_ratio;
    uint32_t half_k_blk = c / (tcK * i_ratio);
    uint32_t k_in_elem  = c % (tcK * i_ratio);
    uint32_t m_blk      = r / tcM;
    uint32_t i_in       = r % tcM;
    return (half_k_blk * m_steps + m_blk) * sparse_blk_elems
         + i_in * (tcK * i_ratio) + k_in_elem;
  }

  static constexpr uint32_t NRC = NRC_;

  // Sparse metadata constants (WGMMA geometry, NOT wmma geometry).
  // Each TCU_LD covers one NT-word slot; one TCU_LD is issued per K-tile,
  // so wg_meta_total_bytes = NT*4. Unused SRAM cells are packed with zero
  // to keep the load shape uniform.
  static constexpr uint32_t sp_rtl_i_ratio       = 32 / It::bits;
  static constexpr uint32_t sparse_k_steps       = (k_steps > 1) ? (k_steps / 2) : 1;
  static constexpr uint32_t wg_meta_banks        = m_steps * sparse_k_steps;
  static constexpr uint32_t wg_meta_row_bits     = tcK * 2 * sp_rtl_i_ratio;
  static constexpr uint32_t wg_meta_stride_words = (tcM * wg_meta_row_bits + 31) / 32;
  static constexpr uint32_t wg_meta_stride_bytes = wg_meta_stride_words * 4;
  static constexpr uint32_t wg_meta_total_bytes  = NT * 4;
  // an async sparse WGMMA's metadata (wgmma_sp_meta): each bank's used words
  static constexpr uint32_t wg_sp_meta_bytes     = wg_meta_banks * wgmma_sp_meta_row_words(tcM, tcK, It::bits) * 4;
  static constexpr uint32_t a_k_stride_sp        = tileK / 2;

  // ---- Delegated operations ----

  template <typename Frag, typename T>
  static __attribute__((always_inline)) void fill_fragment(Frag &dst, T value) {
    ctx_c::fill_fragment(dst, value);
  }

  // Element offset of the calling lane's first A element (see wmma_context::lane_offset).
  template <typename Frag, mem_layout layout = row_major>
  static __attribute__((always_inline)) size_t lane_offset(size_t ldm) {
    static_assert(Frag::Use == frag_use_t::matrix_a, "only matrix_a fragment can be loaded from registers in wgmma context");
    static_assert(layout == row_major, "wgmma block-major load only accepts row_major caller hint");
    uint32_t lane      = vx_thread_id();
    uint32_t i_in      = lane / tcK;
    uint32_t k_in_elem = (lane % tcK) * i_ratio;
    if (ldm == 0) {
      // Block-major: a single-K-step dense block holds fedpK elements per row
      constexpr uint32_t row_elems = (k_steps == 1 && !is_sparse) ? (fedpK * i_ratio) : (tcK * i_ratio);
      return i_in * row_elems + k_in_elem;
    }
    return i_in * ldm + k_in_elem;
  }

  // Load A fragment (NRA=4 config) from SMEM (RS path).
  // Layout selection via `ldm` (in elements):
  //   ldm == 0  → block-major (cooperative-load layout):
  //                 A_warp[(k_blk * m_steps + m_blk) * (tcM*tcK*i_ratio)
  //                        + i_in*(tcK*i_ratio) + k_in_elem]
  //   ldm != 0  → row-major with `ldm` elements per row:
  //                 A_warp[(m_blk*tcM + i_in)*ldm
  //                        + (k_blk*(tcK*i_ratio) + k_in_elem)]
  // Sparse: K is compressed by 2x → only sparse_k_steps = k_steps/2 K-blocks
  // exist; m_steps * sparse_k_steps registers carry A data, the remaining
  // ctx_a::sparse_regs slot is reserved for the metadata word.
  template <mem_layout src_layout = row_major, typename Frag>
  static __attribute__((always_inline)) void load_matrix_sync(Frag &dst, const void *src, size_t ldm) {
    load_matrix_sync<src_layout>(dst, src, ldm, lane_offset<Frag, src_layout>(ldm));
  }

  template <mem_layout src_layout = row_major, typename Frag>
  static __attribute__((always_inline)) void load_matrix_sync(Frag &dst, const void *src, size_t ldm, size_t lane_off) {
    static_assert(Frag::Use == frag_use_t::matrix_a, "only matrix_a fragment can be loaded from registers in wgmma context");
    static_assert(src_layout == row_major, "wgmma block-major load only accepts row_major caller hint");
    static_assert(tcM * tcK == NT, "wgmma block-major load assumes canonical config (TC_M*TC_K == NT)");

    constexpr uint32_t k_row_elems = tcK * i_ratio;
    constexpr uint32_t sparse_blk_elems = tcM * k_row_elems;

    auto load_reg = [&](uint32_t m_blk, uint32_t k_blk) {
      size_t elem_off;
      if (ldm == 0) {
        // Block-major SMEM: blocks contiguous, k-block outer.
        constexpr uint32_t block_elems = is_sparse ? sparse_blk_elems : a_blk_elems;
        elem_off = (k_blk * m_steps + m_blk) * block_elems + lane_off;
      } else {
        // Row-major SMEM: standard row*ldm + col.
        elem_off = (m_blk * tcM) * ldm + k_blk * k_row_elems + lane_off;
      }
      return *reinterpret_cast<const vreg_t*>(
                 reinterpret_cast<const input_t*>(src) + elem_off);
    };

    if constexpr (is_sparse) {
      constexpr uint32_t sp_k_steps_local = sparse_k_steps;
      constexpr uint32_t a_regs           = m_steps * sp_k_steps_local;
      detail::unroll_for<a_regs>([&](auto r) {
        uint32_t m_blk = r / sp_k_steps_local;
        uint32_t k_blk = r % sp_k_steps_local;
        dst.data[r] = load_reg(m_blk, k_blk);
      });
    } else {
      detail::unroll_for<Frag::NR>([&](auto r) {
        uint32_t m_blk = r / a_reg_k_steps;
        uint32_t k_blk = r % a_reg_k_steps;
        if constexpr (k_steps == 1) {
          size_t elem_off;
          if (ldm == 0) {
            elem_off = m_blk * a_blk_elems + k_blk * k_row_elems + lane_off;
          } else {
            elem_off = (m_blk * tcM) * ldm + k_blk * k_row_elems + lane_off;
          }
          dst.data[r] = *reinterpret_cast<const vreg_t*>(
                           reinterpret_cast<const input_t*>(src) + elem_off);
        } else {
          dst.data[r] = load_reg(m_blk, k_blk);
        }
      });
    }
  }

  // TCU_LD-based metadata load.
  // Single warp-level instruction; issues a multi-lane load and writes
  // the response directly into TCU metadata SRAM. No FP registers participate.
  // The `frag` parameter is retained for API compatibility; nothing is
  // written to it. The sparse scoreboard hazard serializes a subsequent
  // wmma_sp/wgmma_sp behind this TCU_LD.
  template <typename Frag>
  static __attribute__((always_inline)) void load_sp_metadata(Frag& frag, const void* meta_sp_ptr) {
    static_assert(Frag::Use == frag_use_t::matrix_a, "sparse metadata load is only valid for matrix_a fragment");
    (void)frag;
    uintptr_t addr = reinterpret_cast<uintptr_t>(meta_sp_ptr);
    // .insn r CUSTOM-1, funct3=2, funct7=2, rd=slot, rs1=base, rs2=fmt
    //   rs2[4:0] = fmt_s (input format id) — immediate-style, no register read.
    //   rd[3:0]  = slot selector — immediate-style, no GPR writeback.
    __asm__ volatile (".insn r %[insn], 2, 2, x0, %[base], x%[fmt]"
      :
      : [insn]"i"(RISCV_CUSTOM0),
        [base]"r"(addr),
        [fmt]"i"(It::id)
      : "memory"
    );
  }

  template <typename Frag>
  static __attribute__((always_inline)) void load_mx_metadata(Frag& frag, const void* meta_mx_ptr) {
    ctx_c::load_mx_metadata(frag, meta_mx_ptr);
  }

  // Store accumulator with n-major register layout: r = n * m_steps + m
  template <mem_layout dst_layout = row_major, typename Frag>
  static __attribute__((always_inline)) void store_matrix_sync(void *dst, const Frag &src, size_t ldm) {
    static_assert(Frag::Use == frag_use_t::accumulator, "only accumulator fragment can be stored");
    uint32_t lane = vx_thread_id();
    uint32_t base_row = lane / tcN;
    uint32_t base_col = lane % tcN;
    auto base = reinterpret_cast<output_t*>(dst) + base_row * ldm + base_col;
    if constexpr (ldst_matrix && dst_layout == row_major) {
      // one vx_stm per 8-register chunk; chunk q holds columns 4q..4q+3
      constexpr uint32_t chunk_bytes = 4 * tcN * sizeof(output_t);
      static_assert((chunk_bytes % 32) == 0, "a chunk's column offset must fold into the immediate");
      uintptr_t g[2];
      g[0] = reinterpret_cast<uintptr_t>(base);
      g[1] = g[0] + tcM * ldm * sizeof(output_t);
      detail::unroll_for<Frag::NR / 8>([&](auto q) {
        constexpr uint32_t chunk = decltype(q)::value;
        float v[8];
        detail::unroll_for<8>([&](auto r) {
          v[r] = src.data[chunk * 8 + r];
        });
        detail::ldst_matrix_ops<ldst_matrix>::template stm<chunk * 8, 8, 2, 28,
            int32_t(chunk * chunk_bytes) | detail::LDM_WG_C>(v, g);
      });
      return;
    }
    detail::unroll_for<Frag::NR>([&](auto r) {
      uint32_t block_m = r % m_steps;       // n-major: m is inner
      uint32_t block_n = r / m_steps;       // n-major: n is outer
      uint32_t elem_row = block_m * tcM;
      uint32_t elem_col = block_n * tcN;
      if constexpr (dst_layout == col_major) {
        std::swap(elem_row, elem_col);
      }
      auto ptr = base + elem_row * ldm + elem_col;
      if constexpr (sizeof(vreg_t) == sizeof(output_t)) {
        *reinterpret_cast<vreg_t*>(ptr) = src.data[r];
      } else {
        vreg_t tmp(src.data[r]);
        *ptr = *reinterpret_cast<const output_t*>(&tmp);
      }
    });
  }

  // ---- WGMMA sync intrinsic ----
  // SS: wgmma_sync(fragD, desc_a, desc_b, fragC) — any NRC
  // RS: wgmma_sync(fragD, fragA,  desc_b, fragC) — NRC <= 16

  template <typename OpA, typename OpB, typename FragD, typename FragC>
  static __attribute__((always_inline)) void wgmma_sync(FragD &frag_d,
                                                         const OpA &op_a,
                                                         const OpB &op_b,
                                                         const FragC &frag_c) {
    wgmma_issue<0>(frag_d, op_a, op_b, frag_c);
  }

  // Returns once the warp's sync WGMMAs into frag have completed, so their
  // shared-memory operands may be overwritten: issue alone does not order
  // those reads. The uops retire in order and the last writes frag's last register.
  template <typename Frag>
  static __attribute__((always_inline)) void wgmma_sync_wait(const Frag &frag) {
    __asm__ volatile ("fmv.x.w zero, %0" :: "f"(frag.data[Frag::NR - 1]) : "memory");
  }

#ifdef VX_CFG_TCU_ASYNC_ENABLE
  // ---- Async WGMMA ----
  // As PTX wgmma.fence / mma_async / commit_group / wait_group:
  //   wgmma_arrive(desc_a, desc_b)  WG_ARRIVE: all four warps of the warpgroup
  //                                 execute it before a batch of async WGMMAs;
  //                                 it returns at the warpgroup's turn. The
  //                                 descriptors are the batch's first A and B.
  //   wgmma_async<commit, zc>(...)  async WGMMA (SS, dense, non-MX); commit
  //                                 closes the warp's open group after it;
  //                                 zc computes D = A x B, reading no C.
  //   wgmma_commit()                WG_COMMIT: closes the open group.
  //   wgmma_wait<N>(frag)           WG_WAIT N: returns once at most N of the
  //                                 warp's committed groups are incomplete,
  //                                 then fences frag.
  // The accumulator registers belong to the tensor core from an async WGMMA
  // until the wgmma_wait that covers it: the warp does not read or write them
  // in between. A later async WGMMA on the same accumulator chains behind it.
  static constexpr int wgmma_async_flags(bool commit, bool zc) {
    return (1 << 4) | (zc ? (1 << 3) : 0) | (cd_nregs_code << 1) | (commit ? 1 : 0);
  }

  static __attribute__((always_inline)) void wgmma_arrive(smem_matrix_desc desc_a,
                                                          smem_matrix_desc desc_b) {
    // in a0/a1, where the batch's first WGMMA reads them
    register uint32_t ra __asm__("a0") = desc_a.value;
    register uint32_t rb __asm__("a1") = desc_b.value;
    __asm__ volatile(".insn r %[insn], 5, 2, x0, %[a], %[b]" ::[insn] "i"(RISCV_CUSTOM0), [a] "r"(ra), [b] "r"(rb) : "memory");
  }

  template <bool commit = false, bool zc = false, typename FragD, typename FragC>
  static __attribute__((always_inline)) void wgmma_async(FragD &frag_d,
                                                         smem_matrix_desc desc_a,
                                                         smem_matrix_desc desc_b,
                                                         const FragC &frag_c) {
    static_assert(((It::id >> 3) & 0x3) != 0x1, "an async WGMMA takes no MX format");
    wgmma_issue<wgmma_async_flags(commit, zc)>(frag_d, desc_a, desc_b, frag_c);
  }

  // Async WGMMA step form: A and B are the warp's previous async WGMMA's
  // descriptors one K step on (tileK along K; a block-major operand's next
  // tileK slab), so it reads no register; only after an async WGMMA of the
  // same batch.
  template <bool commit = false, typename FragD, typename FragC>
  static __attribute__((always_inline)) void wgmma_async_step(FragD &frag_d, const FragC &frag_c) {
    static_assert(((It::id >> 3) & 0x3) != 0x1, "an async WGMMA takes no MX format");
    static_assert(FragC::NR == NRC_ && FragD::NR == NRC_, "C/D fragment size mismatch");
    // a sparse step is the async sparse WGMMA's step form
    constexpr int kF3 = is_sparse ? 7 : 6;
    constexpr int flags = (is_sparse ? (1 << 4) : 0) | (cd_nregs_code << 1) | (commit ? 1 : 0);
    if constexpr (NRC_ == 32) {
      register float fd0 __asm__("f0") = frag_c.data[0];
      register float fd1 __asm__("f1") = frag_c.data[1];
      register float fd2 __asm__("f2") = frag_c.data[2];
      register float fd3 __asm__("f3") = frag_c.data[3];
      register float fd4 __asm__("f4") = frag_c.data[4];
      register float fd5 __asm__("f5") = frag_c.data[5];
      register float fd6 __asm__("f6") = frag_c.data[6];
      register float fd7 __asm__("f7") = frag_c.data[7];
      register float fd8 __asm__("f8") = frag_c.data[8];
      register float fd9 __asm__("f9") = frag_c.data[9];
      register float fd10 __asm__("f10") = frag_c.data[10];
      register float fd11 __asm__("f11") = frag_c.data[11];
      register float fd12 __asm__("f12") = frag_c.data[12];
      register float fd13 __asm__("f13") = frag_c.data[13];
      register float fd14 __asm__("f14") = frag_c.data[14];
      register float fd15 __asm__("f15") = frag_c.data[15];
      register float fd16 __asm__("f16") = frag_c.data[16];
      register float fd17 __asm__("f17") = frag_c.data[17];
      register float fd18 __asm__("f18") = frag_c.data[18];
      register float fd19 __asm__("f19") = frag_c.data[19];
      register float fd20 __asm__("f20") = frag_c.data[20];
      register float fd21 __asm__("f21") = frag_c.data[21];
      register float fd22 __asm__("f22") = frag_c.data[22];
      register float fd23 __asm__("f23") = frag_c.data[23];
      register float fd24 __asm__("f24") = frag_c.data[24];
      register float fd25 __asm__("f25") = frag_c.data[25];
      register float fd26 __asm__("f26") = frag_c.data[26];
      register float fd27 __asm__("f27") = frag_c.data[27];
      register float fd28 __asm__("f28") = frag_c.data[28];
      register float fd29 __asm__("f29") = frag_c.data[29];
      register float fd30 __asm__("f30") = frag_c.data[30];
      register float fd31 __asm__("f31") = frag_c.data[31];
      __asm__ volatile(".insn r %[insn], %[f3], 2, x%[fmd], x%[fms], x%[flags]"
                       : "+f"(fd0), "+f"(fd1), "+f"(fd2), "+f"(fd3),
                         "+f"(fd4), "+f"(fd5), "+f"(fd6), "+f"(fd7),
                         "+f"(fd8), "+f"(fd9), "+f"(fd10), "+f"(fd11),
                         "+f"(fd12), "+f"(fd13), "+f"(fd14), "+f"(fd15),
                         "+f"(fd16), "+f"(fd17), "+f"(fd18), "+f"(fd19),
                         "+f"(fd20), "+f"(fd21), "+f"(fd22), "+f"(fd23),
                         "+f"(fd24), "+f"(fd25), "+f"(fd26), "+f"(fd27),
                         "+f"(fd28), "+f"(fd29), "+f"(fd30), "+f"(fd31)
                       : [insn] "i"(RISCV_CUSTOM0), [f3] "i"(kF3), [fmd] "i"(Ot::id), [fms] "i"(It::id), [flags] "i"(flags));
      frag_d.data = {fd0, fd1, fd2, fd3, fd4, fd5, fd6, fd7, fd8, fd9, fd10, fd11, fd12, fd13, fd14, fd15, fd16, fd17, fd18, fd19, fd20, fd21, fd22, fd23, fd24, fd25, fd26, fd27, fd28, fd29, fd30, fd31};
    } else if constexpr (NRC_ == 16) {
      register float fd0 __asm__("f0") = frag_c.data[0];
      register float fd1 __asm__("f1") = frag_c.data[1];
      register float fd2 __asm__("f2") = frag_c.data[2];
      register float fd3 __asm__("f3") = frag_c.data[3];
      register float fd4 __asm__("f4") = frag_c.data[4];
      register float fd5 __asm__("f5") = frag_c.data[5];
      register float fd6 __asm__("f6") = frag_c.data[6];
      register float fd7 __asm__("f7") = frag_c.data[7];
      register float fd8 __asm__("f8") = frag_c.data[8];
      register float fd9 __asm__("f9") = frag_c.data[9];
      register float fd10 __asm__("f10") = frag_c.data[10];
      register float fd11 __asm__("f11") = frag_c.data[11];
      register float fd12 __asm__("f12") = frag_c.data[12];
      register float fd13 __asm__("f13") = frag_c.data[13];
      register float fd14 __asm__("f14") = frag_c.data[14];
      register float fd15 __asm__("f15") = frag_c.data[15];
      __asm__ volatile(".insn r %[insn], %[f3], 2, x%[fmd], x%[fms], x%[flags]"
                       : "+f"(fd0), "+f"(fd1), "+f"(fd2), "+f"(fd3),
                         "+f"(fd4), "+f"(fd5), "+f"(fd6), "+f"(fd7),
                         "+f"(fd8), "+f"(fd9), "+f"(fd10), "+f"(fd11),
                         "+f"(fd12), "+f"(fd13), "+f"(fd14), "+f"(fd15)
                       : [insn] "i"(RISCV_CUSTOM0), [f3] "i"(kF3), [fmd] "i"(Ot::id), [fms] "i"(It::id), [flags] "i"(flags));
      frag_d.data = {fd0, fd1, fd2, fd3, fd4, fd5, fd6, fd7, fd8, fd9, fd10, fd11, fd12, fd13, fd14, fd15};
    } else {
      register float fd0 __asm__("f0") = frag_c.data[0];
      register float fd1 __asm__("f1") = frag_c.data[1];
      register float fd2 __asm__("f2") = frag_c.data[2];
      register float fd3 __asm__("f3") = frag_c.data[3];
      register float fd4 __asm__("f4") = frag_c.data[4];
      register float fd5 __asm__("f5") = frag_c.data[5];
      register float fd6 __asm__("f6") = frag_c.data[6];
      register float fd7 __asm__("f7") = frag_c.data[7];
      __asm__ volatile(".insn r %[insn], %[f3], 2, x%[fmd], x%[fms], x%[flags]"
                       : "+f"(fd0), "+f"(fd1), "+f"(fd2), "+f"(fd3),
                         "+f"(fd4), "+f"(fd5), "+f"(fd6), "+f"(fd7)
                       : [insn] "i"(RISCV_CUSTOM0), [f3] "i"(kF3), [fmd] "i"(Ot::id), [fms] "i"(It::id), [flags] "i"(flags));
      frag_d.data = {fd0, fd1, fd2, fd3, fd4, fd5, fd6, fd7};
    }
  }

  // An async sparse WGMMA reads its wg_sp_meta_bytes of metadata at the
  // warp's metadata pointer in shared memory and moves the pointer past it:
  // point it at the batch's first WGMMA's metadata.
  static __attribute__((always_inline)) void wgmma_sp_meta(const void *meta) {
    static_assert(is_sparse, "wgmma_sp_meta needs a sparse configuration");
    __asm__ volatile(".insn r %[insn], 2, 2, x%[sel], %[base], x%[fmt]"
                     :
                     : [insn] "i"(RISCV_CUSTOM0), [sel] "i"(tcu_ld_sp_meta_ptr), [base] "r"(meta), [fmt] "i"(It::id)
                     : "memory");
  }

  static __attribute__((always_inline)) void wgmma_commit() {
    __asm__ volatile(".insn r %0, 3, 2, x0, x0, x0" ::"i"(RISCV_CUSTOM0) : "memory");
  }

  template <uint32_t N>
  static __attribute__((always_inline)) void wgmma_wait() {
    static_assert(N < 32, "wgmma_wait: N fits the rd field");
    __asm__ volatile(".insn r %0, 4, 2, x%1, x0, x0" ::"i"(RISCV_CUSTOM0), "i"(N) : "memory");
  }

  // The compiler moves no access to `frag` across this point.
  template <typename Frag>
  static __attribute__((always_inline)) void fence_operand(Frag &frag) {
    fence_operand_all(frag, std::make_index_sequence<Frag::NR>{});
  }

  template <uint32_t N, typename Frag>
  static __attribute__((always_inline)) void wgmma_wait(Frag &frag) {
    wgmma_wait<N>();
    fence_operand(frag);
  }
#endif // VX_CFG_TCU_ASYNC_ENABLE

private:
#ifdef VX_CFG_TCU_ASYNC_ENABLE
  template <size_t I, typename Frag>
  static __attribute__((always_inline)) void fence_operand_one(Frag &frag) {
    __asm__ volatile("" : "+f"(frag.data[I])::"memory");
  }
  template <typename Frag, size_t... Is>
  static __attribute__((always_inline)) void fence_operand_all(Frag &frag, std::index_sequence<Is...>) {
    (fence_operand_one<Is>(frag), ...);
  }
#endif

  // Issues one WGMMA. async_flags is the async rs2 encoding, 0 for sync.
  template <int async_flags, typename OpA, typename OpB, typename FragD, typename FragC>
  static __attribute__((always_inline)) void wgmma_issue(FragD &frag_d,
                                                         const OpA &op_a,
                                                         const OpB &op_b,
                                                         const FragC &frag_c) {
    static_assert(FragC::NR == NRC_, "C fragment size mismatch");
    static_assert(FragD::NR == NRC_, "D fragment size mismatch");
    static_assert(FragC::Use == frag_use_t::accumulator, "C must be accumulator");
    static_assert(FragD::Use == frag_use_t::accumulator, "D must be accumulator");
    static_assert(NRC_ == 8 || NRC_ == 16 || NRC_ == 32,
                  "wgmma_sync supports NRC = 8, 16, or 32");

    constexpr bool a_is_smem = is_smem_desc<OpA>::value;
    constexpr bool b_is_smem = is_smem_desc<OpB>::value;

    if constexpr (!a_is_smem) {
      static_assert((OpA::Use == frag_use_t::matrix_a), "A operand must be matrix_a fragment");
      static_assert(NRC_ <= 16, "A-from-reg requires NRC <= 16");
    }
    static_assert(b_is_smem, "B must be smem_matrix_desc (SR mode is not supported)");

    if constexpr (a_is_smem) {
      assert(smem_desc_valid(op_a, false) && "WGMMA A descriptor breaks the TCU alignment rule (vx_make_smem_desc)");
    }
    assert(smem_desc_valid(op_b, true) && "WGMMA B descriptor breaks the TCU alignment rule (vx_make_smem_desc)");

    static_assert(async_flags == 0 || a_is_smem, "an async WGMMA takes A from shared memory");
    // an async sparse WGMMA has its own funct3, without the async flag
    constexpr bool sp_async = is_sparse && (async_flags != 0);
    constexpr int kF3 = sp_async ? 7 : 1;
    constexpr int flags = sp_async ? (async_flags & 0xf) : (async_flags != 0) ? async_flags : wgmma_flags<a_is_smem>();

    // --- SS path: both from smem ---
    if constexpr (a_is_smem && b_is_smem) {
      register uint32_t ra __asm__("a0") = op_a.value;
      register uint32_t rb __asm__("a1") = op_b.value;

      if constexpr (NRC_ == 32) {
        register float fd0  __asm__("f0")  = frag_c.data[0];
        register float fd1  __asm__("f1")  = frag_c.data[1];
        register float fd2  __asm__("f2")  = frag_c.data[2];
        register float fd3  __asm__("f3")  = frag_c.data[3];
        register float fd4  __asm__("f4")  = frag_c.data[4];
        register float fd5  __asm__("f5")  = frag_c.data[5];
        register float fd6  __asm__("f6")  = frag_c.data[6];
        register float fd7  __asm__("f7")  = frag_c.data[7];
        register float fd8  __asm__("f8")  = frag_c.data[8];
        register float fd9  __asm__("f9")  = frag_c.data[9];
        register float fd10 __asm__("f10") = frag_c.data[10];
        register float fd11 __asm__("f11") = frag_c.data[11];
        register float fd12 __asm__("f12") = frag_c.data[12];
        register float fd13 __asm__("f13") = frag_c.data[13];
        register float fd14 __asm__("f14") = frag_c.data[14];
        register float fd15 __asm__("f15") = frag_c.data[15];
        register float fd16 __asm__("f16") = frag_c.data[16];
        register float fd17 __asm__("f17") = frag_c.data[17];
        register float fd18 __asm__("f18") = frag_c.data[18];
        register float fd19 __asm__("f19") = frag_c.data[19];
        register float fd20 __asm__("f20") = frag_c.data[20];
        register float fd21 __asm__("f21") = frag_c.data[21];
        register float fd22 __asm__("f22") = frag_c.data[22];
        register float fd23 __asm__("f23") = frag_c.data[23];
        register float fd24 __asm__("f24") = frag_c.data[24];
        register float fd25 __asm__("f25") = frag_c.data[25];
        register float fd26 __asm__("f26") = frag_c.data[26];
        register float fd27 __asm__("f27") = frag_c.data[27];
        register float fd28 __asm__("f28") = frag_c.data[28];
        register float fd29 __asm__("f29") = frag_c.data[29];
        register float fd30 __asm__("f30") = frag_c.data[30];
        register float fd31 __asm__("f31") = frag_c.data[31];

        __asm__ volatile (".insn r %[insn], %[f3], 2, x%[fmd], x%[fms], x%[flags]"
          : "+f"(fd0),  "+f"(fd1),  "+f"(fd2),  "+f"(fd3),
            "+f"(fd4),  "+f"(fd5),  "+f"(fd6),  "+f"(fd7),
            "+f"(fd8),  "+f"(fd9),  "+f"(fd10), "+f"(fd11),
            "+f"(fd12), "+f"(fd13), "+f"(fd14), "+f"(fd15),
            "+f"(fd16), "+f"(fd17), "+f"(fd18), "+f"(fd19),
            "+f"(fd20), "+f"(fd21), "+f"(fd22), "+f"(fd23),
            "+f"(fd24), "+f"(fd25), "+f"(fd26), "+f"(fd27),
            "+f"(fd28), "+f"(fd29), "+f"(fd30), "+f"(fd31)
          : [insn]"i"(RISCV_CUSTOM0), [f3]"i"(kF3), [fmd]"i"(Ot::id), [fms]"i"(It::id), [flags]"i"(flags), "r"(ra), "r"(rb)
        );

        frag_d.data = {
          fd0,  fd1,  fd2,  fd3,  fd4,  fd5,  fd6,  fd7,
          fd8,  fd9,  fd10, fd11, fd12, fd13, fd14, fd15,
          fd16, fd17, fd18, fd19, fd20, fd21, fd22, fd23,
          fd24, fd25, fd26, fd27, fd28, fd29, fd30, fd31
        };
      } else if constexpr (NRC_ == 16) {
        register float fd0  __asm__("f0")  = frag_c.data[0];
        register float fd1  __asm__("f1")  = frag_c.data[1];
        register float fd2  __asm__("f2")  = frag_c.data[2];
        register float fd3  __asm__("f3")  = frag_c.data[3];
        register float fd4  __asm__("f4")  = frag_c.data[4];
        register float fd5  __asm__("f5")  = frag_c.data[5];
        register float fd6  __asm__("f6")  = frag_c.data[6];
        register float fd7  __asm__("f7")  = frag_c.data[7];
        register float fd8  __asm__("f8")  = frag_c.data[8];
        register float fd9  __asm__("f9")  = frag_c.data[9];
        register float fd10 __asm__("f10") = frag_c.data[10];
        register float fd11 __asm__("f11") = frag_c.data[11];
        register float fd12 __asm__("f12") = frag_c.data[12];
        register float fd13 __asm__("f13") = frag_c.data[13];
        register float fd14 __asm__("f14") = frag_c.data[14];
        register float fd15 __asm__("f15") = frag_c.data[15];

        __asm__ volatile (".insn r %[insn], %[f3], 2, x%[fmd], x%[fms], x%[flags]"
          : "+f"(fd0),  "+f"(fd1),  "+f"(fd2),  "+f"(fd3),
            "+f"(fd4),  "+f"(fd5),  "+f"(fd6),  "+f"(fd7),
            "+f"(fd8),  "+f"(fd9),  "+f"(fd10), "+f"(fd11),
            "+f"(fd12), "+f"(fd13), "+f"(fd14), "+f"(fd15)
          : [insn]"i"(RISCV_CUSTOM0), [f3]"i"(kF3), [fmd]"i"(Ot::id), [fms]"i"(It::id), [flags]"i"(flags),
            "r"(ra), "r"(rb)
        );

        frag_d.data = {
          fd0,  fd1,  fd2,  fd3,  fd4,  fd5,  fd6,  fd7,
          fd8,  fd9,  fd10, fd11, fd12, fd13, fd14, fd15
        };
      } else { // NRC == 8
        register float fd0 __asm__("f0") = frag_c.data[0];
        register float fd1 __asm__("f1") = frag_c.data[1];
        register float fd2 __asm__("f2") = frag_c.data[2];
        register float fd3 __asm__("f3") = frag_c.data[3];
        register float fd4 __asm__("f4") = frag_c.data[4];
        register float fd5 __asm__("f5") = frag_c.data[5];
        register float fd6 __asm__("f6") = frag_c.data[6];
        register float fd7 __asm__("f7") = frag_c.data[7];

        __asm__ volatile (".insn r %[insn], %[f3], 2, x%[fmd], x%[fms], x%[flags]"
          : "+f"(fd0), "+f"(fd1), "+f"(fd2), "+f"(fd3),
            "+f"(fd4), "+f"(fd5), "+f"(fd6), "+f"(fd7)
          : [insn]"i"(RISCV_CUSTOM0), [f3]"i"(kF3), [fmd]"i"(Ot::id), [fms]"i"(It::id), [flags]"i"(flags),
            "r"(ra), "r"(rb)
        );

        frag_d.data = {fd0, fd1, fd2, fd3, fd4, fd5, fd6, fd7};
      }
    }
    // --- RS path: A from registers, B from smem (NRC <= 16, NRA = 4) ---
    else if constexpr (!a_is_smem && b_is_smem) {
      static_assert(OpA::NR == 4, "WGMMA RS requires NRA=4");
      register uint32_t rb __asm__("a1") = op_b.value;

      if constexpr (NRC_ == 16) {
        register float fd0  __asm__("f0")  = frag_c.data[0];
        register float fd1  __asm__("f1")  = frag_c.data[1];
        register float fd2  __asm__("f2")  = frag_c.data[2];
        register float fd3  __asm__("f3")  = frag_c.data[3];
        register float fd4  __asm__("f4")  = frag_c.data[4];
        register float fd5  __asm__("f5")  = frag_c.data[5];
        register float fd6  __asm__("f6")  = frag_c.data[6];
        register float fd7  __asm__("f7")  = frag_c.data[7];
        register float fd8  __asm__("f8")  = frag_c.data[8];
        register float fd9  __asm__("f9")  = frag_c.data[9];
        register float fd10 __asm__("f10") = frag_c.data[10];
        register float fd11 __asm__("f11") = frag_c.data[11];
        register float fd12 __asm__("f12") = frag_c.data[12];
        register float fd13 __asm__("f13") = frag_c.data[13];
        register float fd14 __asm__("f14") = frag_c.data[14];
        register float fd15 __asm__("f15") = frag_c.data[15];

        register float fa0 __asm__("f24") = op_a.data[0];
        register float fa1 __asm__("f25") = op_a.data[1];
        register float fa2 __asm__("f26") = op_a.data[2];
        register float fa3 __asm__("f27") = op_a.data[3];

        __asm__ volatile (".insn r %[insn], %[f3], 2, x%[fmd], x%[fms], x%[flags]"
          : "+f"(fd0),  "+f"(fd1),  "+f"(fd2),  "+f"(fd3),
            "+f"(fd4),  "+f"(fd5),  "+f"(fd6),  "+f"(fd7),
            "+f"(fd8),  "+f"(fd9),  "+f"(fd10), "+f"(fd11),
            "+f"(fd12), "+f"(fd13), "+f"(fd14), "+f"(fd15)
          : [insn]"i"(RISCV_CUSTOM0), [f3]"i"(kF3), [fmd]"i"(Ot::id), [fms]"i"(It::id), [flags]"i"(flags),
            "f"(fa0), "f"(fa1), "f"(fa2), "f"(fa3),
            "r"(rb)
        );

        frag_d.data = {
          fd0, fd1, fd2, fd3, fd4, fd5, fd6, fd7,
          fd8, fd9, fd10, fd11, fd12, fd13, fd14, fd15
        };
      } else { // NRC == 8
        register float fd0 __asm__("f0") = frag_c.data[0];
        register float fd1 __asm__("f1") = frag_c.data[1];
        register float fd2 __asm__("f2") = frag_c.data[2];
        register float fd3 __asm__("f3") = frag_c.data[3];
        register float fd4 __asm__("f4") = frag_c.data[4];
        register float fd5 __asm__("f5") = frag_c.data[5];
        register float fd6 __asm__("f6") = frag_c.data[6];
        register float fd7 __asm__("f7") = frag_c.data[7];

        register float fa0 __asm__("f24") = op_a.data[0];
        register float fa1 __asm__("f25") = op_a.data[1];
        register float fa2 __asm__("f26") = op_a.data[2];
        register float fa3 __asm__("f27") = op_a.data[3];

        __asm__ volatile (".insn r %[insn], %[f3], 2, x%[fmd], x%[fms], x%[flags]"
          : "+f"(fd0), "+f"(fd1), "+f"(fd2), "+f"(fd3),
            "+f"(fd4), "+f"(fd5), "+f"(fd6), "+f"(fd7)
          : [insn]"i"(RISCV_CUSTOM0), [f3]"i"(kF3), [fmd]"i"(Ot::id), [fms]"i"(It::id), [flags]"i"(flags),
            "f"(fa0), "f"(fa1), "f"(fa2), "f"(fa3),
            "r"(rb)
        );

        frag_d.data = {fd0, fd1, fd2, fd3, fd4, fd5, fd6, fd7};
      }
    }
  }
};

} // namespace tensor
} // namespace vortex
