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

public:
  // XLEN 64 packs two fragment words per register (XB = 8) in the dense
  // forms; the sparse forms keep one word per register.
  static constexpr bool packed = detail::tcu_packed_xlen && !is_sparse;

private:
  // Packed fragments move with vx_ldm/vx_stm where the compiler has the RV64
  // register-group builtins (the shapes then name the packed layout), and
  // with scalar loads and stores otherwise.
  static constexpr bool use_ldm = ldst_matrix && (!packed || detail::ldm_packed_available);

  template <frag_use_t U, typename T, uint32_t N>
  struct fragment_t {
    using Type = T;
    static constexpr frag_use_t Use = U;
    // The fragment's 32-bit words (data[0 .. NR-1]); packed, NR / 2 registers.
    static constexpr uint32_t NR = N;
    std::conditional_t<packed, detail::packed_words<N>, std::array<vreg_t, N>> data;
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
    __builtin_riscv_vx_tcu_ld(meta_sp_ptr, 0, It::id);
    if constexpr (sp_num_meta_loads == 2) {
      __builtin_riscv_vx_tcu_ld(reinterpret_cast<const float *>(meta_sp_ptr) + NT, 1, It::id);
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
    __builtin_riscv_vx_tcu_ld(meta_mx_ptr, (Frag::Use == frag_use_t::matrix_a) ? 16 : 17, It::id);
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
      dst.data[r] = fill_data;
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
    if constexpr (use_ldm && ldm_shape<Frag, src_layout>() != detail::LDM_NONE) {
      ldm_load<src_layout, 0>(dst, src, row * ldm + col, ldm);
    } else {
      load_fragment<src_layout>(dst, reinterpret_cast<const frag_elem_t<Frag> *>(src) + row * ldm + col, ldm);
    }
  }

  // k_off: a constant element offset from src, e.g. the next K tile of an
  // unrolled loop, which a vx_ldm takes in its immediate.
  template <mem_layout src_layout = row_major, int32_t k_off = 0, typename Frag>
  static __attribute__((always_inline)) void load_matrix_sync(Frag &dst, const void *src, size_t ldm, size_t lane_off) {
    if constexpr (use_ldm && ldm_shape<Frag, src_layout>() != detail::LDM_NONE) {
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
      col = (lane_in_blk % cfg::tcK) * (k_interleave ? 2 : 1) * i_ratio;
    } else if constexpr (Frag::Use == frag_use_t::matrix_b) {
      // Sparse B uses 2x tcK per block
      constexpr uint32_t b_tcK = is_sparse ? (cfg::tcK * 2) : cfg::tcK;
      constexpr uint32_t b_block_size = is_sparse ? cfg::b_block_size_sp : cfg::b_block_size;
      uint32_t block_idx = (b_block_size == NT) ? 0 : (lane / b_block_size);
      uint32_t lane_in_blk = (b_block_size == NT) ? lane : (lane % b_block_size);
      row = (lane_in_blk % b_tcK) * (k_interleave ? 2 : 1) * i_ratio;
      if constexpr (n_interleave) {
        col = 2 * (lane_in_blk / b_tcK) + block_idx;
      } else {
        col = (lane_in_blk / b_tcK) + (block_idx * cfg::tcN);
      }
    } else {
      row = lane / cfg::tcN;
      col = (lane % cfg::tcN) * (n_interleave ? 2 : 1);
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

  // ---- Packed fragments (XLEN 64, XB = 8) ----
  //
  // A packed register holds two words of today's fragment, which a packed
  // micro-op takes in two FEDP passes. Where a B register holds two
  // sub-blocks (NT 32, 8) and the format is not block-scaled, the passes run
  // along K: word q of A and B is k-step 2k' + q, word s of C n-step 2n' + s.
  // Elsewhere (NT 16, 4, the MX formats) they run along M: word p of A and C
  // is m-step 2m' + p, word q of B k-step 2k' + q. The register offsets keep
  // the three operands of a micro-op in different GPR banks. A packed
  // fragment's data[w] is the word the tensor core reads, word w % 2 of
  // register w / 2; the maps below place logical register r (A: m * k_steps
  // + k, B: k * b_sub_steps + n, C: m * n_steps + n) there.
  static constexpr bool pk_b2 = (b_sub_eff > 1); // two B sub-blocks a register (NT 32, 8)
  static constexpr bool kpair = packed && pk_b2 && !input_is_mx;
  // The K order of a packed fragment's words: within each pair of k-steps,
  // lane z's word q holds K word 2z + q, for A and B alike, so a word pair
  // along K is contiguous (one 64-bit load of a row-major A or a col-major
  // B). Block-scaled formats keep the K order their scales follow.
  static constexpr bool k_interleave = packed && !input_is_mx;
  // The N order with K pairing: within each pair of n-steps (a B register's
  // two sub-blocks), column j of n-step 2n' + s is column 2j + s, for B and C
  // alike, so a C register's two words are adjacent columns (one 64-bit
  // access of a row-major C).
  static constexpr bool n_interleave = kpair;

  static constexpr uint32_t pk_a_word(uint32_t r) {
    uint32_t m = r / cfg::k_steps, k = r % cfg::k_steps;
    if constexpr (kpair) {
      return 2 * (m * (cfg::k_steps / 2) + k / 2) + (k % 2);
    } else {
      uint32_t off = pk_b2 ? k : (2 * (m / 2) + k);
      return 2 * off + (m % 2);
    }
  }

  static constexpr uint32_t pk_b_word(uint32_t r) {
    uint32_t k = r / cfg::b_sub_steps, n = r % cfg::b_sub_steps;
    uint32_t off = 0;
    if constexpr (kpair) {
      off = (2 * n + k / 2 + 1) & 3;
    } else {
      off = pk_b2 ? (n + 2 * (k / 2)) : n;
    }
    return 2 * off + (k % 2);
  }

  static constexpr uint32_t pk_c_word(uint32_t r) {
    uint32_t m = r / cfg::n_steps, n = r % cfg::n_steps;
    if constexpr (kpair) {
      return 2 * (2 * m + ((n / 2) ^ m)) + (n % 2);
    } else {
      // NT 32/8 (the MX formats): a WG_C chunk's layout, so vx_ldm moves it with that shape
      constexpr uint32_t b1_off[4] = {1, 0, 2, 3};
      uint32_t off = pk_b2 ? n : b1_off[2 * (m / 2) + n];
      return 2 * off + (m % 2);
    }
  }

  // The fragment word holding logical register r: itself when unpacked.
  template <typename Frag>
  static constexpr uint32_t frag_word(uint32_t r) {
    if constexpr (!packed) {
      return r;
    } else if constexpr (Frag::Use == frag_use_t::matrix_a) {
      return pk_a_word(r);
    } else if constexpr (Frag::Use == frag_use_t::matrix_b) {
      return pk_b_word(r);
    } else {
      return pk_c_word(r);
    }
  }

  // The logical register in fragment word w (the inverse of frag_word).
  template <typename Frag>
  static constexpr uint32_t frag_logical(uint32_t w) {
    for (uint32_t r = 0; r < Frag::NR; ++r) {
      if (frag_word<Frag>(r) == w) {
        return r;
      }
    }
    return Frag::NR;
  }

  // Element offset of k-step kb from the lane's first element along K.
  static constexpr uint32_t k_elem_off(uint32_t kb, uint32_t k_words) {
    if constexpr (k_interleave) {
      return ((kb / 2) * 2 * k_words + (kb % 2)) * i_ratio;
    } else {
      return kb * k_words * i_ratio;
    }
  }

  // Row and column (before the layout swap) of logical register r's element
  // relative to the lane's first element, for a dense packed fragment.
  template <typename Frag>
  static constexpr void pk_elem(uint32_t r, uint32_t &row, uint32_t &col) {
    if constexpr (Frag::Use == frag_use_t::matrix_a) {
      row = (r / cfg::k_steps) * (cfg::a_sub_blocks * cfg::tcM);
      col = k_elem_off(r % cfg::k_steps, cfg::tcK);
    } else if constexpr (Frag::Use == frag_use_t::matrix_b) {
      row = k_elem_off(r / cfg::b_sub_steps, cfg::tcK);
      col = (r % cfg::b_sub_steps) * (cfg::b_sub_blocks * cfg::tcN);
    } else {
      uint32_t n = r % cfg::n_steps;
      row = (r / cfg::n_steps) * cfg::tcM;
      col = n_interleave ? ((n / 2) * 2 * cfg::tcN + (n % 2)) : (n * cfg::tcN);
    }
  }

  // Whether word r of a fragment loads as one 32-bit word at its element
  // (rather than packed from strided rows of a sub-word type).
  template <typename Frag, mem_layout layout>
  static constexpr bool pk_word_access() {
    if constexpr (Frag::Use == frag_use_t::matrix_a) {
      return layout == row_major || (sizeof(vreg_t) == sizeof(input_t) && !input_is_subbyte);
    } else if constexpr (Frag::Use == frag_use_t::matrix_b) {
      return layout == col_major || (sizeof(vreg_t) == sizeof(input_t) && !input_is_subbyte);
    } else {
      return sizeof(vreg_t) == sizeof(output_t);
    }
  }

  // Whether packed register o's two words are adjacent in memory, low word
  // first: one 64-bit access.
  template <typename Frag, mem_layout layout>
  static constexpr bool pk_contiguous(uint32_t o) {
    if (!pk_word_access<Frag, layout>()) {
      return false;
    }
    uint32_t r0 = 0, c0 = 0, r1 = 0, c1 = 0;
    pk_elem<Frag>(frag_logical<Frag>(2 * o), r0, c0);
    pk_elem<Frag>(frag_logical<Frag>(2 * o + 1), r1, c1);
    constexpr uint32_t word_elems = 4 / sizeof(frag_elem_t<Frag>);
    if (layout == col_major) {
      return c0 == c1 && r1 == r0 + word_elems; // rows and columns swapped
    }
    return r0 == r1 && c1 == c0 + word_elems;
  }

  template <mem_layout src_layout, typename Frag>
  static __attribute__((always_inline)) float pk_load_word(const frag_elem_t<Frag> *base, size_t ldm, uint32_t r) {
    uint32_t row = 0, col = 0;
    pk_elem<Frag>(r, row, col);
    if constexpr (src_layout == col_major) {
      std::swap(row, col);
    }
    auto ptr = base + row * ldm + col;
    if constexpr (Frag::Use == frag_use_t::accumulator) {
      if constexpr (sizeof(vreg_t) == sizeof(output_t)) {
        return *reinterpret_cast<const vreg_t *>(ptr);
      } else {
        vreg_t tmp(0);
        *reinterpret_cast<output_t *>(&tmp) = *ptr;
        return tmp;
      }
    } else if constexpr (pk_word_access<Frag, src_layout>()) {
      assert(reinterpret_cast<uintptr_t>(ptr) % alignof(vreg_t) == 0 && "pointer must be aligned to 4 bytes");
      return *reinterpret_cast<const vreg_t *>(ptr);
    } else {
      static_assert(!input_is_subbyte, "this layout is not supported for sub-byte inputs");
      return input_acessor_t::pack_row(ptr, ldm);
    }
  }

  // base already points at the calling lane's first element
  template <mem_layout dst_layout, typename Frag>
  static __attribute__((always_inline)) void store_fragment_packed(output_t *base, const Frag &src, size_t ldm) {
    detail::unroll_for<Frag::NR / 2>([&](auto o) {
      constexpr uint32_t off = decltype(o)::value;
      detail::unroll_for<2>([&](auto h) {
        constexpr uint32_t w = 2 * off + decltype(h)::value;
        if constexpr (decltype(h)::value == 1 && pk_contiguous<Frag, dst_layout>(off)) {
          return; // stored with word 0
        }
        uint32_t row = 0, col = 0;
        pk_elem<Frag>(frag_logical<Frag>(w), row, col);
        if constexpr (dst_layout == col_major) {
          std::swap(row, col);
        }
        auto ptr = base + row * ldm + col;
        if constexpr (pk_contiguous<Frag, dst_layout>(off)) {
          assert(reinterpret_cast<uintptr_t>(ptr) % 8 == 0 && "a packed word pair must be aligned to 8 bytes");
          *reinterpret_cast<uint64_t *>(ptr) = src.data.reg[off];
        } else if constexpr (sizeof(vreg_t) == sizeof(output_t)) {
          *reinterpret_cast<vreg_t *>(ptr) = src.data[w];
        } else {
          vreg_t tmp(src.data[w]);
          *ptr = *reinterpret_cast<const output_t *>(&tmp);
        }
      });
    });
  }

  // base already points at the calling lane's first element
  template <mem_layout src_layout, typename Frag>
  static __attribute__((always_inline)) void load_fragment_packed(Frag &dst, const frag_elem_t<Frag> *base, size_t ldm) {
    static_assert(NR_ == 8 && DK_ == 0, "packed fragments are defined on the 8-register tile");
    static_assert(pk_b2 || cfg::b_sub_blocks == 1, "unsupported B sub-block count");
    detail::unroll_for<Frag::NR / 2>([&](auto o) {
      constexpr uint32_t off = decltype(o)::value;
      if constexpr (pk_contiguous<Frag, src_layout>(off)) {
        uint32_t row = 0, col = 0;
        pk_elem<Frag>(frag_logical<Frag>(2 * off), row, col);
        if constexpr (src_layout == col_major) {
          std::swap(row, col);
        }
        auto ptr = base + row * ldm + col;
        assert(reinterpret_cast<uintptr_t>(ptr) % 8 == 0 && "a packed word pair must be aligned to 8 bytes");
        dst.data.reg[off] = *reinterpret_cast<const uint64_t *>(ptr);
      } else {
        dst.data[2 * off] = pk_load_word<src_layout, Frag>(base, ldm, frag_logical<Frag>(2 * off));
        dst.data[2 * off + 1] = pk_load_word<src_layout, Frag>(base, ldm, frag_logical<Frag>(2 * off + 1));
      }
    });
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
  // A packed fragment (XLEN 64) has the dense A, B and C shapes in the packed
  // layout. The block-scaled formats, whose words pair along M in the K order
  // their scales follow, have the AM and BM shapes and a WG_C chunk for C where
  // a B register holds two sub-blocks (NT 32, 8), and none elsewhere (scalar
  // loads).
  template <typename Frag, mem_layout layout>
  static constexpr int32_t ldm_shape() {
    if constexpr (NR_ != 8 || DK_ != 0 || (is_sparse && input_is_mx) || (packed && input_is_mx && !pk_b2)) {
      return detail::LDM_NONE;
    } else if constexpr (packed && input_is_mx) {
      if constexpr (Frag::Use == frag_use_t::matrix_a) {
        return (layout == row_major) ? detail::LDM_AM : detail::LDM_NONE;
      } else if constexpr (Frag::Use == frag_use_t::matrix_b) {
        return (layout == col_major) ? detail::LDM_BM : detail::LDM_NONE;
      } else {
        return (layout == row_major) ? detail::LDM_WG_C : detail::LDM_NONE;
      }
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
    // the immediate, share the adds. A packed context (XLEN 64) uses plain
    // adds: the asm keeps its operands in x0..x31, and with the RV64 group
    // builtins every other register of the group may sit in any window, so
    // the low-window pins only cost spills (2x2 warp tiles: 7 spills against
    // 3, and 94 loop instructions against 86, on a100).
    if constexpr (!packed && (geom::J == 4 || (geom::J > 1 && (!geom::is_a || is_sparse || input_is_mx)))) {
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
    constexpr int32_t imm = ldm_imm<Frag, off_bytes, ldm_shape<Frag, src_layout>()>();
    if constexpr (packed) {
      // the shape places each word in the packed register the MMA reads it from
      uint64_t v[geom::NR / 2];
      detail::ldst_matrix_ops<ldst_matrix>::template ldm_p<geom::NR / 2, geom::J, imm>(v, g);
      detail::unroll_for<geom::NR / 2>([&](auto r) {
        dst.data.reg[r] = v[r];
      });
    } else {
      float v[geom::NR];
      detail::ldst_matrix_ops<ldst_matrix>::template ldm<geom::FD, geom::NR, geom::J, geom::Q, imm>(v, g);
      detail::unroll_for<geom::NR>([&](auto r) {
        dst.data[ldm_idx<Frag>(r)] = v[r];
      });
    }
  }

  // base already points at the calling lane's first element
  template <mem_layout src_layout, typename Frag>
  static __attribute__((always_inline)) void load_fragment(Frag &dst, const frag_elem_t<Frag> *base, size_t ldm) {
    if constexpr (packed) {
      load_fragment_packed<src_layout>(dst, base, ldm);
    } else if constexpr (Frag::Use == frag_use_t::matrix_a) {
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
    static_assert(!packed || (NR_ == 8 && DK_ == 0), "packed fragments are defined on the 8-register tile");
    uint32_t block_row, block_col;
    lane_coords<Frag, dst_layout>(block_row, block_col);
    uint32_t m_stride = cfg::tcM;
    uint32_t n_stride = cfg::tcN;
    auto base = reinterpret_cast<output_t *>(dst) + block_row * ldm + block_col;
    if constexpr (use_ldm && ldm_shape<Frag, dst_layout>() != detail::LDM_NONE) {
      using geom = ldm_geom<Frag>;
      uintptr_t g[geom::J];
      ldm_group<Frag, 0>(g, dst, block_row * ldm + block_col, ldm);
      if constexpr (packed) {
        uint64_t v[4];
        detail::unroll_for<4>([&](auto r) {
          v[r] = src.data.reg[r];
        });
        detail::ldst_matrix_ops<ldst_matrix>::template stm_p<4, geom::J, ldm_shape<Frag, dst_layout>()>(v, g);
      } else {
        float v[8];
        detail::unroll_for<8>([&](auto r) {
          v[r] = src.data[rc_idx(r)];
        });
        detail::ldst_matrix_ops<ldst_matrix>::template stm<geom::FD, 8, geom::J, geom::Q, detail::LDM_C>(v, g);
      }
      return;
    }
    if constexpr (packed) {
      store_fragment_packed<dst_layout>(base, src, ldm);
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

    // vx_wmma names its fragments' register groups: the compiler allocates
    // them (C/D and B at 0 mod 4, A at 2 mod 4, each inside one window).
    if constexpr (packed) {
      // The packed registers go to the MMA as they are: their words are in
      // the order it reads them.
      static_assert(FragA::NR == 8 && FragC::NR == 8 && FragD::NR == 8, "packed WMMA fragments have 8 words");
      using g4_t = detail::reg_group_p_t<4>;
      g4_t c = detail::to_reg_group_p<4>(frag_c.data);
      g4_t a = detail::to_reg_group_p<4>(frag_a.data);
      g4_t d;
      if constexpr (FragB::NR == 8) {
        d = __builtin_riscv_vx_wmma8p(c, a, detail::to_reg_group_p<4>(frag_b.data), Ot::id, It::id, flags);
      } else {
        static_assert(FragB::NR == 4, "Unsupported number of registers for FragB");
        d = __builtin_riscv_vx_wmma4p(c, a, detail::to_reg_group_p<2>(frag_b.data), Ot::id, It::id, flags);
      }
      detail::from_reg_group_p<4>(frag_d.data, d);
    } else {
      typedef float frag8_t __attribute__((ext_vector_type(8)));
      typedef float frag4_t __attribute__((ext_vector_type(4)));
      frag8_t c, a, d;
      detail::unroll_for<8>([&](auto r) {
        c[r.value] = frag_c.data[rc_idx(r)];
        a[r.value] = frag_a.data[ra_idx(r)];
      });
      if constexpr (FragB::NR == 8) {
        frag8_t b;
        detail::unroll_for<8>([&](auto r) { b[r.value] = frag_b.data[rb_idx(r)]; });
        d = __builtin_riscv_vx_wmma8(c, a, b, Ot::id, It::id, flags);
      } else {
        static_assert(FragB::NR == 4, "Unsupported number of registers for FragB");
        frag4_t b;
        detail::unroll_for<4>([&](auto r) { b[r.value] = frag_b.data[rb_idx(r)]; });
        d = __builtin_riscv_vx_wmma4(c, a, b, Ot::id, It::id, flags);
      }
      detail::unroll_for<8>([&](auto r) { frag_d.data[rc_idx(r)] = d[r.value]; });
    }
  }
};

} // namespace tensor
} // namespace vortex
