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

  // Type trait for smem descriptors
  template <typename T>
  struct is_smem_desc : std::false_type {};
  template <>
  struct is_smem_desc<smem_matrix_desc> : std::true_type {};

  // WGMMA flags encoding (rs2 field):
  //   bit 0     : is_sparse
  //   bits [2:1]: cd_nregs — 0=8, 1=16, 2=32
  //   bit 3     : a_from_smem
  //   bit 4     : reserved, must be 1 (decode ignores it; set so binaries
  //               built before the bit was retired keep one encoding)
  static constexpr int cd_nregs_code = (NRC_ == 8) ? 0 : (NRC_ == 16) ? 1
                                                                      : 2;

  template <bool a_is_smem>
  static constexpr int wgmma_flags() {
    return (is_sparse ? 1 : 0) | (cd_nregs_code << 1) | ((a_is_smem ? 1 : 0) << 3) | (1 << 4);
  }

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
#ifndef VX_CFG_TCU_TMEM_ENABLE
  // TMEM copies the scale image across columns instead of one warp metadata load.
  static_assert(mx_tile_scales_fit(It::id, It::bits, NT, xtileM, tileK) && mx_tile_scales_fit(It::id, It::bits, NT, xtileN, tileK),
                "the MX scales of a warp tile must fit one metadata load (4 per thread): lower NRC");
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
          dst.data[r] = *reinterpret_cast<const vreg_t *>(
              reinterpret_cast<const input_t *>(src) + elem_off);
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
  static __attribute__((always_inline)) void load_sp_metadata(Frag &frag, const void *meta_sp_ptr) {
    static_assert(Frag::Use == frag_use_t::matrix_a, "sparse metadata load is only valid for matrix_a fragment");
    (void)frag;
    uintptr_t addr = reinterpret_cast<uintptr_t>(meta_sp_ptr);
    // .insn r CUSTOM-1, funct3=2, funct7=2, rd=slot, rs1=base, rs2=fmt
    //   rs2[4:0] = fmt_s (input format id) — immediate-style, no register read.
    //   rd[3:0]  = slot selector — immediate-style, no GPR writeback.
    __asm__ volatile(".insn r %[insn], 2, 2, x0, %[base], x%[fmt]"
                     :
                     : [insn] "i"(RISCV_CUSTOM0),
                       [base] "r"(addr),
                       [fmt] "i"(It::id)
                     : "memory");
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
    __asm__ volatile(".insn r %0, 3, 2, x0, %1, %2" ::"i"(RISCV_CUSTOM0), "r"(a.bar_id), "r"(a.arg)
                     : "memory");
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

    constexpr int flags = wgmma_flags<a_is_smem>();

    // --- SS path: both from smem ---
    if constexpr (a_is_smem && b_is_smem) {
      register uint32_t ra __asm__("a0") = op_a.value;
      register uint32_t rb __asm__("a1") = op_b.value;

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

        __asm__ volatile(".insn r %[insn], 1, 2, x%[fmd], x%[fms], x%[flags]"
                         : "+f"(fd0), "+f"(fd1), "+f"(fd2), "+f"(fd3),
                           "+f"(fd4), "+f"(fd5), "+f"(fd6), "+f"(fd7),
                           "+f"(fd8), "+f"(fd9), "+f"(fd10), "+f"(fd11),
                           "+f"(fd12), "+f"(fd13), "+f"(fd14), "+f"(fd15),
                           "+f"(fd16), "+f"(fd17), "+f"(fd18), "+f"(fd19),
                           "+f"(fd20), "+f"(fd21), "+f"(fd22), "+f"(fd23),
                           "+f"(fd24), "+f"(fd25), "+f"(fd26), "+f"(fd27),
                           "+f"(fd28), "+f"(fd29), "+f"(fd30), "+f"(fd31)
                         : [insn] "i"(RISCV_CUSTOM0), [fmd] "i"(Ot::id), [fms] "i"(It::id), [flags] "i"(flags), "r"(ra), "r"(rb));

        frag_d.data = {
            fd0, fd1, fd2, fd3, fd4, fd5, fd6, fd7,
            fd8, fd9, fd10, fd11, fd12, fd13, fd14, fd15,
            fd16, fd17, fd18, fd19, fd20, fd21, fd22, fd23,
            fd24, fd25, fd26, fd27, fd28, fd29, fd30, fd31};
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

        __asm__ volatile(".insn r %[insn], 1, 2, x%[fmd], x%[fms], x%[flags]"
                         : "+f"(fd0), "+f"(fd1), "+f"(fd2), "+f"(fd3),
                           "+f"(fd4), "+f"(fd5), "+f"(fd6), "+f"(fd7),
                           "+f"(fd8), "+f"(fd9), "+f"(fd10), "+f"(fd11),
                           "+f"(fd12), "+f"(fd13), "+f"(fd14), "+f"(fd15)
                         : [insn] "i"(RISCV_CUSTOM0), [fmd] "i"(Ot::id), [fms] "i"(It::id), [flags] "i"(flags),
                           "r"(ra), "r"(rb));

        frag_d.data = {
            fd0, fd1, fd2, fd3, fd4, fd5, fd6, fd7,
            fd8, fd9, fd10, fd11, fd12, fd13, fd14, fd15};
      } else { // NRC == 8
        register float fd0 __asm__("f0") = frag_c.data[0];
        register float fd1 __asm__("f1") = frag_c.data[1];
        register float fd2 __asm__("f2") = frag_c.data[2];
        register float fd3 __asm__("f3") = frag_c.data[3];
        register float fd4 __asm__("f4") = frag_c.data[4];
        register float fd5 __asm__("f5") = frag_c.data[5];
        register float fd6 __asm__("f6") = frag_c.data[6];
        register float fd7 __asm__("f7") = frag_c.data[7];

        __asm__ volatile(".insn r %[insn], 1, 2, x%[fmd], x%[fms], x%[flags]"
                         : "+f"(fd0), "+f"(fd1), "+f"(fd2), "+f"(fd3),
                           "+f"(fd4), "+f"(fd5), "+f"(fd6), "+f"(fd7)
                         : [insn] "i"(RISCV_CUSTOM0), [fmd] "i"(Ot::id), [fms] "i"(It::id), [flags] "i"(flags),
                           "r"(ra), "r"(rb));

        frag_d.data = {fd0, fd1, fd2, fd3, fd4, fd5, fd6, fd7};
      }
    }
    // --- RS path: A from registers, B from smem (NRC <= 16, NRA = 4) ---
    else if constexpr (!a_is_smem && b_is_smem) {
      static_assert(OpA::NR == 4, "WGMMA RS requires NRA=4");
      register uint32_t rb __asm__("a1") = op_b.value;

      if constexpr (NRC_ == 16) {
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

        register float fa0 __asm__("f24") = op_a.data[0];
        register float fa1 __asm__("f25") = op_a.data[1];
        register float fa2 __asm__("f26") = op_a.data[2];
        register float fa3 __asm__("f27") = op_a.data[3];

        __asm__ volatile(".insn r %[insn], 1, 2, x%[fmd], x%[fms], x%[flags]"
                         : "+f"(fd0), "+f"(fd1), "+f"(fd2), "+f"(fd3),
                           "+f"(fd4), "+f"(fd5), "+f"(fd6), "+f"(fd7),
                           "+f"(fd8), "+f"(fd9), "+f"(fd10), "+f"(fd11),
                           "+f"(fd12), "+f"(fd13), "+f"(fd14), "+f"(fd15)
                         : [insn] "i"(RISCV_CUSTOM0), [fmd] "i"(Ot::id), [fms] "i"(It::id), [flags] "i"(flags),
                           "f"(fa0), "f"(fa1), "f"(fa2), "f"(fa3),
                           "r"(rb));

        frag_d.data = {
            fd0, fd1, fd2, fd3, fd4, fd5, fd6, fd7,
            fd8, fd9, fd10, fd11, fd12, fd13, fd14, fd15};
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

        __asm__ volatile(".insn r %[insn], 1, 2, x%[fmd], x%[fms], x%[flags]"
                         : "+f"(fd0), "+f"(fd1), "+f"(fd2), "+f"(fd3),
                           "+f"(fd4), "+f"(fd5), "+f"(fd6), "+f"(fd7)
                         : [insn] "i"(RISCV_CUSTOM0), [fmd] "i"(Ot::id), [fms] "i"(It::id), [flags] "i"(flags),
                           "f"(fa0), "f"(fa1), "f"(fa2), "f"(fa3),
                           "r"(rb));

        frag_d.data = {fd0, fd1, fd2, fd3, fd4, fd5, fd6, fd7};
      }
    }
  }
};

} // namespace tensor
} // namespace vortex
