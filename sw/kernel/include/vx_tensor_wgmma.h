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

#include <vx_tensor_wmma.h>

namespace vortex {
namespace tensor {

// =============================================================================
// WGMMA context — Warp-Group MMA with per-warp tiles larger than WMMA.
//
// Composes two wmma_context instantiations:
//   ctx_c: NR=NRC (accumulator/C/D config)
//   ctx_a: NR=NRA=4 (A register load config for RS mode)
//
// Provides: geometry constants, fragment types, fill, load, store, mma_async
// and its completion (commit, commit_groups).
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

  // XLEN 64 packs two words per register (dense forms): the accumulator's
  // packed register n holds today's registers 2n (m = 0) and 2n + 1 (m = 1),
  // and the register A fragment's packed register k today's registers k
  // (m = 0) and 2 + k (m = 1).
  static constexpr bool packed = ctx_c::packed;

  // A packed register A fragment of a row-major tile moves with one vx_ldm
  // (AMh, shape AM with imm[3]) where a B register holds two sub-blocks
  // (NT 32, 8, 2): its words pair rows m = 0, 1 at the plain lane addresses.
  static constexpr bool use_amh = packed && ldst_matrix && detail::ldm_packed_available && !is_sparse &&
                                  (wmma_config_t<NT>::b_sub_blocks > 1);

  // The word of a register A fragment that holds today's register r.
  static constexpr uint32_t a_word(uint32_t r) {
    return packed ? (2 * (r % 2) + r / 2) : r;
  }

  // Type trait for smem descriptors
  template <typename T>
  struct is_smem_desc : std::false_type {};
  template <>
  struct is_smem_desc<smem_matrix_desc> : std::true_type {};

  // The TCU requires one LMEM bank per thread.
  static constexpr uint32_t smem_bank_row_bytes = NT * (__riscv_xlen / 8);

  static bool smem_desc_valid(smem_matrix_desc desc, bool is_b) {
    uint32_t slice_words = wgmma_slice_words(is_b, is_sparse, tcK, fedpK);
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    // the swizzle follows the bank row itself, which need not be one bank per thread
    if (smem_desc_swizzled(desc.value)) {
      return smem_desc_check(desc.value, slice_words, swizzle_row_bytes,
                             is_sparse ? 0 : swizzle_columns, k_steps) == smem_desc_fault::none;
    }
#endif
    return smem_desc_check(desc.value, slice_words, smem_bank_row_bytes, 0) == smem_desc_fault::none;
  }

public:
  // Types
  using input_t = typename ctx_c::input_t;
  using output_t = typename ctx_c::output_t;

  // Fragments
  using fragment_acc = typename ctx_c::fragment_acc;
  using fragment_a = typename ctx_a::fragment_a;
  using fragment_b = typename ctx_c::fragment_b;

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
  static constexpr uint32_t xtileM = m_steps * tcM;
  static constexpr uint32_t xtileN = (NRC_ * NT) / xtileM;
  static constexpr uint32_t tileK = k_steps * fedpK * i_ratio;
  static constexpr uint32_t n_steps = xtileN / tcN;
#ifndef VX_CFG_TCU_UMMA_ENABLE
  // UMMA copies scale images across columns instead of using one warp load.
  static_assert(mx_warp_tile_scales_fit(It::id, It::bits, NT, xtileM, xtileN, tileK),
                "the MX scales of a warp tile must fit one metadata load (mx_scales_per_load): lower NRC");
#endif

#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
  // Swizzled SMEM layout (smem_swizzle): the K-slices in an LMEM bank row, 1
  // where this configuration has nothing to permute.
  static constexpr uint32_t swizzle_row_bytes = VX_CFG_LMEM_NUM_BANKS * (__riscv_xlen / 8);
  static constexpr uint32_t swizzle_columns =
      smem_swizzle_columns(fedpK * XB, swizzle_row_bytes, __riscv_xlen / 8);

  // Where the swizzled layout stores the element at row-major address `ptr`.
  template <typename T>
  static __attribute__((always_inline)) T *swizzle(T *ptr) {
    return reinterpret_cast<T *>(smem_swizzle(reinterpret_cast<uintptr_t>(ptr), fedpK * XB, swizzle_columns));
  }
#endif

  // Block-major SMEM constants.
  // BLOCK = micro-tile (tcM × tcK or tcK × tcN), measured in input_t element units.
  static constexpr uint32_t a_blk_elems = tcM * fedpK * i_ratio; // elements per A block
  static constexpr uint32_t a_warp_elems = xtileM * tileK;       // elements per warp's A slice
  static constexpr uint32_t b_blk_k = fedpK * i_ratio;           // K elements per B block
  static constexpr uint32_t b_blk_elems = b_blk_k * tcN;         // elements per B block

  // Cooperative-load index into A_smem for an (r, c) target in the
  // row-major-equivalent A view (r ∈ [0, cta_M), c ∈ [0, tileK)).
  // Block layout: k outermost, m next, then within-block (i × K-elem).
  static __attribute__((always_inline)) uint32_t a_blockmajor_idx(uint32_t r, uint32_t c) {
    uint32_t warp_idx = r / xtileM;
    uint32_t r_in_warp = r % xtileM;
    uint32_t m_blk = r_in_warp / tcM;
    uint32_t i_in = r_in_warp % tcM;
    uint32_t k_blk = c / (fedpK * i_ratio);
    uint32_t k_in = c % (fedpK * i_ratio);
    return warp_idx * a_warp_elems + (k_blk * m_steps + m_blk) * a_blk_elems + i_in * (fedpK * i_ratio) + k_in;
  }

  // Cooperative-load index into B_smem for an (r, c) target in the
  // row-major-equivalent B view (r ∈ [0, tileK_elem), c ∈ [0, xtileN)).
  // Within-block layout: N outer, K inner — each 32-bit word packs i_ratio
  // K-elements at one (j, k_word) cell, matching tcu_core's b_off + j*TC_K + k.
  static __attribute__((always_inline)) uint32_t b_blockmajor_idx(uint32_t r, uint32_t c) {
    uint32_t k_blk = r / b_blk_k;
    uint32_t r_in = r % b_blk_k;
    uint32_t n_blk = c / tcN;
    uint32_t n_in = c % tcN;
    return (k_blk * n_steps + n_blk) * b_blk_elems + n_in * b_blk_k + r_in;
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
    uint32_t elem = r % i_ratio;
    uint32_t k_blk = k_word / b_tcK_words;
    uint32_t kw_in = k_word % b_tcK_words;
    uint32_t n_blk = c / tcN;
    uint32_t n_in = c % tcN;
    constexpr uint32_t blk_words = tcN * b_tcK_words;
    uint32_t word_off = (k_blk * n_steps + n_blk) * blk_words + (kw_in * tcN + n_in);
    return word_off * i_ratio + elem;
  }

  // Cooperative-load index into per-warp sparse A_smem_w for an (r, c) target
  // in the row-major compressed-A view (r ∈ [0, xtileM), c ∈ [0, tileK/2)).
  // Sparse A is K/2 compressed; same per-block shape as dense A but only
  // K_STEPS/2 half-k blocks. Caller passes a per-warp pointer.
  static __attribute__((always_inline)) uint32_t a_sp_blockmajor_idx(uint32_t r, uint32_t c) {
    constexpr uint32_t sparse_blk_elems = tcM * tcK * i_ratio;
    uint32_t half_k_blk = c / (tcK * i_ratio);
    uint32_t k_in_elem = c % (tcK * i_ratio);
    uint32_t m_blk = r / tcM;
    uint32_t i_in = r % tcM;
    return (half_k_blk * m_steps + m_blk) * sparse_blk_elems + i_in * (tcK * i_ratio) + k_in_elem;
  }

  static constexpr uint32_t NRC = NRC_;

  // Sparse metadata constants (WGMMA geometry, NOT wmma geometry).
  // Each TCU_LD covers one NT-word slot; one TCU_LD is issued per K-tile,
  // so wg_meta_total_bytes = NT*4. Unused SRAM cells are packed with zero
  // to keep the load shape uniform.
  static constexpr uint32_t sp_rtl_i_ratio = 32 / It::bits;
  static constexpr uint32_t sparse_k_steps = (k_steps > 1) ? (k_steps / 2) : 1;
  static constexpr uint32_t wg_meta_banks = m_steps * sparse_k_steps;
  static constexpr uint32_t wg_meta_row_bits = tcK * 2 * sp_rtl_i_ratio;
  static constexpr uint32_t wg_meta_stride_words = (tcM * wg_meta_row_bits + 31) / 32;
  static constexpr uint32_t wg_meta_stride_bytes = wg_meta_stride_words * 4;
  static constexpr uint32_t wg_meta_total_bytes = NT * 4;
  static constexpr uint32_t a_k_stride_sp = tileK / 2;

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
    uint32_t lane = vx_thread_id();
    uint32_t i_in = lane / tcK;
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

  // k_off: a constant element offset from src, e.g. the next K slice of an
  // unrolled loop, which a vx_ldm takes in its immediate where it can.
  template <mem_layout src_layout = row_major, int32_t k_off = 0, typename Frag>
  static __attribute__((always_inline)) void load_matrix_sync(Frag &dst, const void *src_base, size_t ldm,
                                                              size_t lane_off) {
    static_assert(Frag::Use == frag_use_t::matrix_a, "only matrix_a fragment can be loaded from registers in wgmma context");
    static_assert(src_layout == row_major, "wgmma block-major load only accepts row_major caller hint");
    static_assert(tcM * tcK == NT, "wgmma block-major load assumes canonical config (TC_M*TC_K == NT)");
    // the AMh immediate holds byte offsets of whole k-step pairs (imm[11:4])
    constexpr int32_t k_off_bytes = k_off * int32_t(sizeof(input_t));
    constexpr bool amh_folds = (k_off_bytes % int32_t(2 * tcK * 4) == 0) && (k_off_bytes >= -2048) &&
                               (k_off_bytes <= 2032);
    const void *src = reinterpret_cast<const input_t *>(src_base) + k_off;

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
      return *reinterpret_cast<const vreg_t *>(
          reinterpret_cast<const input_t *>(src) + elem_off);
    };

    if constexpr (is_sparse) {
      constexpr uint32_t sp_k_steps_local = sparse_k_steps;
      constexpr uint32_t a_regs = m_steps * sp_k_steps_local;
      detail::unroll_for<a_regs>([&](auto r) {
        uint32_t m_blk = r / sp_k_steps_local;
        uint32_t k_blk = r % sp_k_steps_local;
        dst.data[r] = load_reg(m_blk, k_blk);
      });
    } else {
      if constexpr (use_amh) {
        static_assert(tcK == wmma_config_t<NT>::tcK && m_steps == 2 && a_reg_k_steps == 2,
                      "AMh moves the 2 x 2 register A fragment of the warp MMA's k-step");
        if (ldm != 0) {
          // row-major, packed: one vx_ldm of the two-k-step M-paired A (AMh),
          // packed register k = rows m = 0, 1 of k-step k
          uintptr_t g[2];
          g[0] = reinterpret_cast<uintptr_t>(reinterpret_cast<const input_t *>(amh_folds ? src_base : src) + lane_off);
          g[1] = g[0] + tcM * ldm * sizeof(input_t);
          uint64_t v[2];
          constexpr int32_t imm = (amh_folds ? k_off_bytes : 0) | detail::LDM_AMH;
          detail::ldst_matrix_ops<ldst_matrix>::template ldm_p<2, 2, imm>(v, g);
          dst.data.reg[0] = v[0];
          dst.data.reg[1] = v[1];
          return;
        }
      }
      detail::unroll_for<Frag::NR>([&](auto r) {
        uint32_t m_blk = r / a_reg_k_steps;
        uint32_t k_blk = r % a_reg_k_steps;
        constexpr uint32_t w = a_word(decltype(r)::value);
        if constexpr (k_steps == 1) {
          size_t elem_off;
          if (ldm == 0) {
            elem_off = m_blk * a_blk_elems + k_blk * k_row_elems + lane_off;
          } else {
            elem_off = (m_blk * tcM) * ldm + k_blk * k_row_elems + lane_off;
          }
          dst.data[w] = *reinterpret_cast<const vreg_t *>(
              reinterpret_cast<const input_t *>(src) + elem_off);
        } else {
          dst.data[w] = load_reg(m_blk, k_blk);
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
  static __attribute__((always_inline)) void load_sp_metadata(Frag &frag, const void *meta_sp_ptr) {
    static_assert(Frag::Use == frag_use_t::matrix_a, "sparse metadata load is only valid for matrix_a fragment");
    (void)frag;
    __builtin_riscv_vx_tcu_ld(meta_sp_ptr, 0, It::id);
  }

  template <typename Frag>
  static __attribute__((always_inline)) void load_mx_metadata(Frag &frag, const void *meta_mx_ptr) {
    ctx_c::load_mx_metadata(frag, meta_mx_ptr);
  }

  // Store accumulator with n-major register layout: r = n * m_steps + m
  template <mem_layout dst_layout = row_major, typename Frag>
  static __attribute__((always_inline)) void store_matrix_sync(void *dst, const Frag &src, size_t ldm) {
    static_assert(Frag::Use == frag_use_t::accumulator, "only accumulator fragment can be stored");
    uint32_t lane = vx_thread_id();
    uint32_t base_row = lane / tcN;
    uint32_t base_col = lane % tcN;
    auto base = reinterpret_cast<output_t *>(dst) + base_row * ldm + base_col;
    // At XLEN 64 the WG_C shape is the packed chunk: an unpacked (sparse)
    // accumulator there stores with scalar stores.
    constexpr bool stm_ok = packed ? detail::ldm_packed_available : !detail::tcu_packed_xlen;
    if constexpr (ldst_matrix && stm_ok && dst_layout == row_major) {
      // one vx_stm per 8-register chunk; chunk q holds columns 4q..4q+3
      // (packed, 4 registers: register n of the chunk holds its words 2n, 2n + 1)
      constexpr uint32_t chunk_bytes = 4 * tcN * sizeof(output_t);
      static_assert((chunk_bytes % 32) == 0, "a chunk's column offset must fold into the immediate");
      uintptr_t g[2];
      g[0] = reinterpret_cast<uintptr_t>(base);
      g[1] = g[0] + tcM * ldm * sizeof(output_t);
      detail::unroll_for<Frag::NR / 8>([&](auto q) {
        constexpr uint32_t chunk = decltype(q)::value;
        if constexpr (packed) {
          uint64_t v[4];
          detail::unroll_for<4>([&](auto r) {
            v[r] = src.data.reg[chunk * 4 + r];
          });
          detail::ldst_matrix_ops<ldst_matrix>::template stm_p<4, 2, int32_t(chunk * chunk_bytes) | detail::LDM_WG_C>(v, g);
        } else {
          float v[8];
          detail::unroll_for<8>([&](auto r) {
            v[r] = src.data[chunk * 8 + r];
          });
          detail::ldst_matrix_ops<ldst_matrix>::template stm<chunk * 8, 8, 2, 28,
                                                             int32_t(chunk * chunk_bytes) | detail::LDM_WG_C>(v, g);
        }
      });
      return;
    }
    detail::unroll_for<Frag::NR>([&](auto r) {
      uint32_t block_m = r % m_steps; // n-major: m is inner
      uint32_t block_n = r / m_steps; // n-major: n is outer
      uint32_t elem_row = block_m * tcM;
      uint32_t elem_col = block_n * tcN;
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

  // D = A x B + C, issued asynchronously: the warp continues once the last
  // micro-op has issued, and the issue slot's other warps run between them.
  // A is a fragment_a (RS, NRC <= 16) or a smem_matrix_desc (SS); B is a
  // smem_matrix_desc. D stays an ordinary scoreboarded register group: a read
  // of it waits for its result. Shared-memory operands must not be written
  // before a commit covering the MMA has completed (commit_groups, commit).
  template <typename OpA, typename OpB, typename FragD, typename FragC>
  static __attribute__((always_inline)) void mma_async(FragD &frag_d,
                                                       const OpA &op_a,
                                                       const OpB &op_b,
                                                       const FragC &frag_c) {
    wgmma_issue(frag_d, op_a, op_b, frag_c);
  }

  // WG_COMMIT: arrive on a.bar_id, without blocking the warp, once its
  // earlier MMAs have read their operands. Their results need no arrival.
  static __attribute__((always_inline)) void commit(arrival a) {
    __builtin_riscv_vx_wg_commit(a.bar_id, a.arg);
  }

  // commit_group / wait_group<N> over Depth local barriers.
  template <uint32_t Depth>
  using commit_groups = vortex::tensor::commit_groups<wgmma_context, Depth>;

private:
  template <typename OpA, typename OpB, typename FragD, typename FragC>
  static __attribute__((always_inline)) void wgmma_issue(FragD &frag_d,
                                                         const OpA &op_a,
                                                         const OpB &op_b,
                                                         const FragC &frag_c) {
    static_assert(FragC::NR == NRC_, "C fragment size mismatch");
    static_assert(FragD::NR == NRC_, "D fragment size mismatch");
    static_assert(FragC::Use == frag_use_t::accumulator, "C must be accumulator");
    static_assert(FragD::Use == frag_use_t::accumulator, "D must be accumulator");
    static_assert(NRC_ == 8 || NRC_ == 16 || NRC_ == 32,
                  "mma_async supports NRC = 8, 16, or 32");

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

    // vx_wgmma names its accumulator group in rd: the compiler allocates it
    // (any group aligned to its size, in any window), places a register A
    // fragment at x56..x59 and the descriptors in a0/a1, and encodes the
    // formats and flags.
    if constexpr (packed) {
      // The packed registers go to the MMA as they are.
      using acc_p_t = detail::reg_group_p_t<NRC_ / 2>;
      const acc_p_t c = detail::to_reg_group_p<NRC_ / 2>(frag_c.data);
      acc_p_t d;
      if constexpr (a_is_smem) {
        if constexpr (NRC_ == 8) {
          d = __builtin_riscv_vx_wgmma_ss_8p(c, op_a.value, op_b.value, It::id, Ot::id, is_sparse);
        } else if constexpr (NRC_ == 16) {
          d = __builtin_riscv_vx_wgmma_ss_16p(c, op_a.value, op_b.value, It::id, Ot::id, is_sparse);
        } else {
          d = __builtin_riscv_vx_wgmma_ss_32p(c, op_a.value, op_b.value, It::id, Ot::id, is_sparse);
        }
      } else {
        static_assert(OpA::NR == 4, "WGMMA RS requires NRA=4");
        const auto a = detail::to_reg_group_p<2>(op_a.data);
        if constexpr (NRC_ == 8) {
          d = __builtin_riscv_vx_wgmma_rs_8p(c, a, op_b.value, It::id, Ot::id, is_sparse);
        } else {
          d = __builtin_riscv_vx_wgmma_rs_16p(c, a, op_b.value, It::id, Ot::id, is_sparse);
        }
      }
      detail::from_reg_group_p<NRC_ / 2>(frag_d.data, d);
    } else {
      using acc_t = detail::reg_group_t<NRC_>;
      const acc_t c = detail::to_reg_group<NRC_>(frag_c.data);
      acc_t d;
      if constexpr (a_is_smem) {
        if constexpr (NRC_ == 8) {
          d = __builtin_riscv_vx_wgmma_ss_8(c, op_a.value, op_b.value, It::id, Ot::id, is_sparse);
        } else if constexpr (NRC_ == 16) {
          d = __builtin_riscv_vx_wgmma_ss_16(c, op_a.value, op_b.value, It::id, Ot::id, is_sparse);
        } else {
          d = __builtin_riscv_vx_wgmma_ss_32(c, op_a.value, op_b.value, It::id, Ot::id, is_sparse);
        }
      } else {
        static_assert(OpA::NR == 4, "WGMMA RS requires NRA=4");
        const auto a = detail::to_reg_group<4>(op_a.data);
        if constexpr (NRC_ == 8) {
          d = __builtin_riscv_vx_wgmma_rs_8(c, a, op_b.value, It::id, Ot::id, is_sparse);
        } else {
          d = __builtin_riscv_vx_wgmma_rs_16(c, a, op_b.value, It::id, Ot::id, is_sparse);
        }
      }
      detail::from_reg_group<NRC_>(frag_d.data, d);
    }
  }
};

} // namespace tensor
} // namespace vortex
