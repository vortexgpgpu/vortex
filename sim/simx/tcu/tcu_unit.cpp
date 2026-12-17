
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

#include <VX_types.h>
#include "tcu_unit.h"
#include "tensor_cfg.h"
#include "fragment_layout.h"
#include <rvfloats.h>
#include <fedp.h>
#include "core.h"
#include "scheduler.h"
#include "local_mem.h"
#include "processor_impl.h"
#include "mem/memory.h"
#include "stack_interleave.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <type_traits>

using namespace vortex;

namespace vt = vortex::tensor;
using cfg    = vt::wmma_config_t<VX_CFG_NUM_THREADS>;
using wg_cfg = vt::wgmma_config_t<VX_CFG_NUM_THREADS, vt::fp32, vt::fp32>;
static constexpr uint32_t kFedpWords = wg_cfg::fedpK;
#ifdef VX_CFG_TCU_FEDP2K
static constexpr bool kFedp2K = true;
#else
static constexpr bool kFedp2K = false;
#endif

#ifdef VX_CFG_TCU_ASYNC_ENABLE
// Async WGMMA fragment groups (VX_tcu_uops): every k-step's fragments go in
// groups of consecutive fragments, fragment 0 alone (a WGMMA's first uop
// carries the descriptors on rs1/rs2), then three at a time, the last group
// one or two. A group reads C on rs1, rs2 and rs3 and writes its last
// fragment as the uop's rd.
static constexpr uint32_t kAsyncGroup = 3;
static uint32_t async_nrc(uint32_t cd_nregs) {
  return (cd_nregs == 0) ? 8 : (cd_nregs == 1) ? 16
                                               : 32;
}
static uint32_t async_groups(uint32_t nrc) {
  return 1 + (nrc - 1 + kAsyncGroup - 1) / kAsyncGroup;
}
static uint32_t async_group_size(uint32_t first, uint32_t nrc) {
  return (first == 0) ? 1 : std::min(kAsyncGroup, nrc - first);
}
#endif

// Dot-product pipeline depth of the configured tensor-PE type.
static constexpr uint32_t kFedpLatency = VX_CFG_TCU_LATENCY;
// End-to-end MMA uop cost: dispatch plus the dot-product pipeline (an
// unblocked result bypasses the landing queue).
static constexpr uint32_t kMmaLatency = 1 + kFedpLatency;
// The FEDP array holds tcM x tcN / kPeRatio dot products: a compute uop
// occupies it for kPeRatio cycles, one output slice per cycle.
static constexpr uint32_t kPeRatio = VX_CFG_TCU_PE_RATIO;
static_assert(kPeRatio != 0 && (kPeRatio & (kPeRatio - 1)) == 0
           && ((cfg::tcM * cfg::tcN) % kPeRatio) == 0,
              "VX_CFG_TCU_PE_RATIO must be a power of two that divides tcM x tcN");
#ifdef VX_CFG_TCU_WGMMA_ENABLE
static_assert(VX_CFG_LMEM_ENABLED, "TCU_WGMMA_ENABLE requires LMEM_ENABLE");
static_assert(VX_CFG_LMEM_LOG_SIZE <= vt::smem_desc_offset_bits,
              "LMEM exceeds the smem descriptor offset field");
#endif

static constexpr uint64_t kLineMask = ~uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);
// A row-major operand row's K-slice, and the rows one gather read covers.
static constexpr uint32_t kSegBytes = kFedpWords * 4;
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
static constexpr uint32_t kGatherRows = LocalMem::GATHER_ROWS;
#else
static constexpr uint32_t kGatherRows = 8;
#endif

// WGMMA tile-buffer geometry in 32-bit words.
static constexpr uint32_t kLmemBanks     = VX_CFG_LMEM_NUM_BANKS;
static constexpr uint32_t kBankRowWords  = kLmemBanks * (VX_CFG_XLEN / 32);
#ifdef VX_CFG_TCU_WGMMA_ENABLE
// A slice-aligned row-major K-slice then never straddles two bank rows.
static_assert((kBankRowWords % kFedpWords) == 0 && (kBankRowWords % (2 * cfg::tcK)) == 0,
              "a WGMMA K-slice must divide an LMEM bank row");
#endif
static constexpr uint32_t kBBlockWords  = kFedpWords * cfg::tcN;
static constexpr uint32_t kBBlockWordsSp = cfg::tcK * cfg::tcN * 2;
// One bank row holds kBSubBlocks consecutive dense B blocks.
static constexpr uint32_t kBSubBlocks =
    (VX_CFG_NUM_THREADS > kBBlockWords) ? (VX_CFG_NUM_THREADS / kBBlockWords) : 1;
// A sparse B block spanning two 32-bit bank rows takes two reads.
static constexpr bool kBSparseTwoFetch =
    (kBBlockWordsSp == 2 * kLmemBanks) && (VX_CFG_XLEN == 32);
// A block-major A stripe is m_steps blocks, each padded to whole bank rows.
static constexpr uint32_t a_stripe_reads(uint32_t block_words) {
  return (wg_cfg::m_steps * ((block_words + kLmemBanks - 1) / kLmemBanks) * kLmemBanks
          + kBankRowWords - 1) / kBankRowWords;
}
static constexpr uint32_t kAStripeReads   = a_stripe_reads(cfg::tcM * kFedpWords);
static constexpr uint32_t kAStripeReadsSp = a_stripe_reads(cfg::tcM * cfg::tcK);

inline uint64_t nan_box(uint32_t value) {
  return value | 0xffffffff00000000;
}

static inline uint8_t unpack_u8(uint32_t word, uint32_t idx) {
  return (word >> (idx * 8)) & 0xffu;
}

// FMA<It, Ot>: one multiply-add step into an Ot-typed accumulator (bit-packed
// in uint32): fp32 for float inputs, int32 for integer inputs.
template <typename It, typename Ot>
struct FMA {
  using itype = typename It::dtype;
  using otype = typename Ot::dtype;
  static uint32_t eval(itype a, itype b, uint32_t c) {
    otype fa = static_cast<otype>(a);
    otype fb = static_cast<otype>(b);
    otype fc = bit_cast<otype>(c);
    return bit_cast<uint32_t>(fa * fb + fc);
  }
};

// -- fp16 inputs --
template <> struct FMA<vt::fp16, vt::fp32> {
  static uint32_t eval(uint16_t a, uint16_t b, uint32_t c) {
    auto fa = rv_htof_s(a, 0, nullptr);
    auto fb = rv_htof_s(b, 0, nullptr);
    return rv_fadd_s(rv_fmul_s(fa, fb, 0, nullptr), c, 0, nullptr);
  }
};
// -- bf16 inputs --
template <> struct FMA<vt::bf16, vt::fp32> {
  static uint32_t eval(uint16_t a, uint16_t b, uint32_t c) {
    auto fa = rv_btof_s(a, 0, nullptr);
    auto fb = rv_btof_s(b, 0, nullptr);
    return rv_fadd_s(rv_fmul_s(fa, fb, 0, nullptr), c, 0, nullptr);
  }
};
// -- fp8 inputs --
template <> struct FMA<vt::fp8, vt::fp32> {
  static uint32_t eval(uint8_t a, uint8_t b, uint32_t c) {
    auto fa = rv_e4m3tof_s(a, 0, nullptr);
    auto fb = rv_e4m3tof_s(b, 0, nullptr);
    return rv_fadd_s(rv_fmul_s(fa, fb, 0, nullptr), c, 0, nullptr);
  }
};
// -- bf8 inputs --
template <> struct FMA<vt::bf8, vt::fp32> {
  static uint32_t eval(uint8_t a, uint8_t b, uint32_t c) {
    auto fa = rv_e5m2tof_s(a, 0, nullptr);
    auto fb = rv_e5m2tof_s(b, 0, nullptr);
    return rv_fadd_s(rv_fmul_s(fa, fb, 0, nullptr), c, 0, nullptr);
  }
};
// -- tf32 inputs --
template <> struct FMA<vt::tf32, vt::fp32> {
  static uint32_t eval(uint32_t a, uint32_t b, uint32_t c) {
    auto fa = rv_tf32tof_s(a, 0, nullptr);
    auto fb = rv_tf32tof_s(b, 0, nullptr);
    return rv_fadd_s(rv_fmul_s(fa, fb, 0, nullptr), c, 0, nullptr);
  }
};
// Float source formats the native TFR datapath reduces (exponent, mantissa bits).
template <typename It> struct TfrFormat { static constexpr bool valid = false; };
// align is the format class's aligned-window fraction bits.
template <>
struct TfrFormat<vt::fp16> {
  static constexpr bool valid = true;
  static constexpr int eb = 5, sb = 10, align = VX_CFG_TCU_ALIGN_BITS_FP16;
};
template <>
struct TfrFormat<vt::bf16> {
  static constexpr bool valid = true;
  static constexpr int eb = 8, sb = 7, align = VX_CFG_TCU_ALIGN_BITS_FP16;
};
template <>
struct TfrFormat<vt::fp8> {
  static constexpr bool valid = true;
  static constexpr int eb = 4, sb = 3, align = VX_CFG_TCU_ALIGN_BITS_FP8;
};
template <>
struct TfrFormat<vt::bf8> {
  static constexpr bool valid = true;
  static constexpr int eb = 5, sb = 2, align = VX_CFG_TCU_ALIGN_BITS_FP8;
};
template <>
struct TfrFormat<vt::tf32> {
  static constexpr bool valid = true;
  static constexpr int eb = 8, sb = 10, align = VX_CFG_TCU_ALIGN_BITS_TF32;
};

#ifdef VX_CFG_TCU_ROUND_MODE_RTZ
static constexpr int kTfrFrm = 1; // RTZ
#else
static constexpr int kTfrFrm = 0; // RNE
#endif
// The datapath window: W - 1 fraction bits.
static constexpr int kTfrW = VX_CFG_TCU_ALIGN_BITS_MAX + 1;
static_assert(kTfrW >= 25 && kTfrW <= 49, "VX_CFG_TCU_ALIGN_BITS_MAX must be 24..48");

// Generic FEDP, keyed on the output format.
//   * fp32 Ot on the native TFR datapath: its fixed-point reduction —
//     products aligned to the largest exponent in the configured window,
//     summed as integers, rounded once in the configured mode (the TfrFedp
//     model the RTL is checked against).
//   * fp32 Ot otherwise: accumulate Σ(a_k*b_k) in fp32 per register,
//     the register sums in order, c_val last (the DPI datapath's order).
//   * int32 Ot (integer inputs): exact integer accumulation.
template <typename It, typename Ot>
struct FEDP {
  using itype = typename It::dtype;
  static uint32_t eval(const reg_data_t *a_row, const reg_data_t *b_col, uint32_t c_val) {
    return eval_n(a_row, b_col, c_val, cfg::tcK);
  }

  static uint32_t eval_n(const reg_data_t *a_row, const reg_data_t *b_col, uint32_t c_val, uint32_t k_words) {
    constexpr uint32_t i_ratio = sizeof(uint32_t) / sizeof(itype);
    static_assert(i_ratio * sizeof(itype) == sizeof(uint32_t), "FEDP: tcK * i_ratio must be <= 32");
#ifdef VX_CFG_TCU_TYPE_TFR
    if constexpr (std::is_same_v<Ot, vt::fp32> && TfrFormat<It>::valid) {
      std::vector<uint32_t> a(k_words), b(k_words);
      for (uint32_t z = 0; z < k_words; ++z) {
        a[z] = a_row[z].u32;
        b[z] = b_col[z].u32;
      }
      TfrFedp fedp(TfrFormat<It>::eb, TfrFormat<It>::sb, kTfrFrm, kTfrW, false, false, TfrFormat<It>::align);
      float c;
      std::memcpy(&c, &c_val, sizeof(c));
      float d = fedp(a.data(), b.data(), c, k_words);
      uint32_t d_bits;
      std::memcpy(&d_bits, &d, sizeof(d_bits));
      return d_bits;
    } else
#endif
    if constexpr (std::is_same_v<Ot, vt::fp32>) {
      uint32_t acc = 0;
      for (uint32_t z = 0; z < k_words; ++z) {
        auto a = reinterpret_cast<const itype *>(&a_row[z].u32);
        auto b = reinterpret_cast<const itype *>(&b_col[z].u32);
        uint32_t prod = 0;
        for (uint32_t i = 0; i < i_ratio; ++i) {
          prod = FMA<It, vt::fp32>::eval(a[i], b[i], prod);
        }
        acc = rv_fadd_s(prod, acc, 0, nullptr);
      }
      return rv_fadd_s(c_val, acc, 0, nullptr);
    } else {
      static_assert(std::is_same_v<Ot, vt::int32>, "TCU output type must be fp32 (int32 for integer inputs)");
      uint32_t acc = c_val;
      for (uint32_t z = 0; z < k_words; ++z) {
        auto a = reinterpret_cast<const itype *>(&a_row[z].u32);
        auto b = reinterpret_cast<const itype *>(&b_col[z].u32);
        for (uint32_t i = 0; i < i_ratio; ++i) {
          acc = FMA<It, Ot>::eval(a[i], b[i], acc);
        }
      }
      return acc;
    }
  }
};

template <>
struct FEDP<vt::int4, vt::int32>{
  static uint32_t eval(const reg_data_t *a_row, const reg_data_t *b_col, uint32_t c_val) {
    return eval_n(a_row, b_col, c_val, cfg::tcK);
  }

  static uint32_t eval_n(const reg_data_t *a_row, const reg_data_t *b_col, uint32_t c_val, uint32_t k_words) {
    auto acc = bit_cast<int32_t>(c_val);
    for (uint32_t z = 0; z < k_words; ++z) {
      auto a = a_row[z].u32;
      auto b = b_col[z].u32;
      for (uint32_t i = 0; i < 8; ++i) { // 8 * 4 bits = 32 bits
        int32_t a_val = (a >> (i * 4)) & 0xF;
        int32_t b_val = (b >> (i * 4)) & 0xF;
        if (a_val & 0x8) {
          a_val |= 0xFFFFFFF0;
        }
        if (b_val & 0x8) {
          b_val |= 0xFFFFFFF0;
        }
        acc += a_val * b_val;
      }
    }
    return bit_cast<uint32_t>(acc);
  }
};

template <>
struct FEDP<vt::uint4, vt::int32>{
  static uint32_t eval(const reg_data_t *a_row, const reg_data_t *b_col, uint32_t c_val) {
    return eval_n(a_row, b_col, c_val, cfg::tcK);
  }

  static uint32_t eval_n(const reg_data_t *a_row, const reg_data_t *b_col, uint32_t c_val, uint32_t k_words) {
    auto acc = bit_cast<int32_t>(c_val);
    for (uint32_t z = 0; z < k_words; ++z) {
      auto a = a_row[z].u32;
      auto b = b_col[z].u32;
      for (uint32_t i = 0; i < 8; ++i) { // 8 * 4 bits = 32 bits
        int32_t a_val = (a >> (i * 4)) & 0xF;
        int32_t b_val = (b >> (i * 4)) & 0xF;
        acc += a_val * b_val;
      }
    }
    return bit_cast<uint32_t>(acc);
  }
};

using PFN_FEDP_N = uint32_t (*)(const reg_data_t*, const reg_data_t*, uint32_t, uint32_t);

static PFN_FEDP_N select_FEDP_N(uint32_t IT, uint32_t OT) {
  switch (OT) {
  case vt::fp32::id:
    switch (IT) {
    case vt::fp16::id:
      return FEDP<vt::fp16, vt::fp32>::eval_n;
    case vt::bf16::id:
      return FEDP<vt::bf16, vt::fp32>::eval_n;
    case vt::fp8::id:
      return FEDP<vt::fp8, vt::fp32>::eval_n;
    case vt::bf8::id:
      return FEDP<vt::bf8, vt::fp32>::eval_n;
    case vt::tf32::id:
      return FEDP<vt::tf32, vt::fp32>::eval_n;
    default:
      break;
    }
    break;
  case vt::int32::id:
    switch (IT) {
    case vt::int8::id:
      return FEDP<vt::int8, vt::int32>::eval_n;
    case vt::uint8::id:
      return FEDP<vt::uint8, vt::int32>::eval_n;
    case vt::int4::id:
      return FEDP<vt::int4, vt::int32>::eval_n;
    case vt::uint4::id:
      return FEDP<vt::uint4, vt::int32>::eval_n;
    default:
      break;
    }
    break;
  default:
    break;
  }
  std::cout << "Error: unsupported mma format: " << IT << " -> " << OT << "!" << std::endl;
  std::abort();
}

// Format-agnostic sparse gather: for each bword, iterate over its elem_count packed
// elements, collect those flagged by lo_mask/hi_mask respectively.
static inline uint32_t gather_sparse(uint32_t bword0, uint32_t bword1,
                                     uint32_t lo_mask, uint32_t hi_mask,
                                     uint32_t elem_bits) {
  uint32_t elem_count = 32 / elem_bits;
  uint32_t elem_mask  = (elem_bits < 32) ? ((1u << elem_bits) - 1u) : ~0u;
  assert((uint32_t)(__builtin_popcount(lo_mask) + __builtin_popcount(hi_mask)) == elem_count &&
         "gather_sparse: total selected elements must equal elem_count");
  uint32_t out = 0, k = 0;
  for (uint32_t i = 0; i < elem_count; ++i) {
    if (lo_mask & (1u << i))
      out |= ((bword0 >> (i * elem_bits)) & elem_mask) << (k++ * elem_bits);
  }
  for (uint32_t i = 0; i < elem_count; ++i) {
    if (hi_mask & (1u << i))
      out |= ((bword1 >> (i * elem_bits)) & elem_mask) << (k++ * elem_bits);
  }
  return out;
}

static inline uint32_t meta_num_cols(uint32_t fmt_s) {
  return vt::sparse_meta_num_cols(fmt_s, VX_CFG_NUM_THREADS);
}

static inline uint32_t meta_row_width(uint32_t elem_bits) {
  // Each K-step uses (32/elem_bits) meta bits per half (lo and hi), 2 halves per row.
  return cfg::tcK * 2 * (32 / elem_bits);
}

class TcuUnit::Impl {
public:

  struct lmem_desc_t {
    uint64_t base = 0;
    uint32_t ldm = 0;
    bool col_major = false;
    uint32_t swz = vt::smem_swizzle_none; // the slab's shared-memory swizzle
  };

  Impl(TcuUnit *simobject, Core *core, const Scheduler &sched)
      : simobject_(simobject)
      , core_(core)
      , sched_(sched)
      , sparse_meta_(VX_CFG_NUM_WARPS, std::vector<uint32_t>(kMetaBanks * kMaxMetaCols, 0))
#ifdef VX_CFG_TCU_MX_ENABLE
      , mx_meta_a_(VX_CFG_NUM_WARPS, std::vector<uint32_t>(VX_CFG_NUM_THREADS, 0))
      , mx_meta_b_(VX_CFG_NUM_WARPS, std::vector<uint32_t>(VX_CFG_NUM_THREADS, 0))
  #endif
      , perf_stats_() {
    exec_done_.fill(false);
    slices_.fill(0);
    in_wgmma_.fill(false);
    wgmma_desc_.fill({0, 0});
#ifdef VX_CFG_TCU_ASYNC_ENABLE
    step_taken_.fill(false);
    step_ok_.fill(false);
#endif
  }

  ~Impl() {}

  void reset() {
    // perf_stats_ survives: the MPM counters run from device reset.
    for (auto& sparse_meta : sparse_meta_) {
      std::fill(sparse_meta.begin(), sparse_meta.end(), 0);
    }
  #ifdef VX_CFG_TCU_MX_ENABLE
    for (auto& mx_meta : mx_meta_a_) {
      std::fill(mx_meta.begin(), mx_meta.end(), 0);
    }
    for (auto& mx_meta : mx_meta_b_) {
      std::fill(mx_meta.begin(), mx_meta.end(), 0);
    }
  #endif
    exec_done_.fill(false);
    slices_.fill(0);
    for (auto& due : result_due_) {
      due.clear();
    }
    in_wgmma_.fill(false);
    lmem_desc_.clear();
    wgmma_desc_.fill({0, 0});
#ifdef VX_CFG_TCU_ASYNC_ENABLE
    step_taken_.fill(false);
    step_ok_.fill(false);
    meta_ptr_.fill(0);
    wgmma_meta_.fill(0);
    meta_taken_.fill(false);
#endif
    cta_owner_a_.fill(-1);
  #ifdef VX_CFG_TCU_WGMMA_ENABLE
    abuf_.fill(abuf_slot_t{});
    bbuf_ = bbuf_slot_t{};
  #endif
#ifdef VX_CFG_TCU_STREAM_ENABLE
    for (auto &a : sa_) {
      a.fill(sslot_t{});
    }
    sb_.fill(sslot_t{});
    pa_.fill(spos_t{});
    pb_.fill(spos_t{});
    pred_.fill(spred_t{});
    te_.fill(1);
    te_g_ = 0;
    src_a_.fill(-1);
    src_b_.fill(-1);
#endif
    cur_block_ = 0;
#ifdef VX_CFG_TCU_ASYNC_ENABLE
    raised_.clear();
    unlock_pending_.fill(0);
    unlock_rr_.fill(0);
    this->async_reset();
#endif
  #ifdef TCU_META_ENABLE
    agu_.fill(agu_state_t{});
    agu_issue_rr_ = 0;
  #endif
  }

#ifdef VX_CFG_TCU_ASYNC_ENABLE
  // Warp releases (VX_tcu_ctl's registered pulse, VX_tcu_unlock_merge). The
  // releases for the warps of SFU block s (wid % NUM_SFU_BLOCKS) come from the
  // TCU blocks serving them and, with the RTU, from that SFU block. A sole
  // raiser drives the scheduler port; several merge behind a register that
  // sends one pending warp per cycle, round-robin.
  static constexpr uint32_t kTcuPerSfu = VX_CFG_NUM_TCU_BLOCKS / VX_CFG_NUM_SFU_BLOCKS;
  static_assert(VX_CFG_NUM_TCU_BLOCKS % VX_CFG_NUM_SFU_BLOCKS == 0, "TCU blocks must divide over SFU blocks");
  static constexpr bool kUnlockMerge = (kTcuPerSfu + VX_CFG_EXT_RTU_ENABLED) > 1;
  static constexpr uint32_t kUnlockDelay = 1; // the raiser's register

  std::vector<uint32_t> raised_;   // raised by the blocks this cycle
  std::vector<uint32_t> raised_q_; // raised last cycle: the raisers' registers
  std::array<uint64_t, VX_CFG_NUM_SFU_BLOCKS> unlock_pending_{};
  std::array<uint32_t, VX_CFG_NUM_SFU_BLOCKS> unlock_rr_{};

  void unlock_tick() {
    static_assert(VX_CFG_NUM_WARPS <= 64, "pending mask holds 64 warps");
    if (!kUnlockMerge) {
      for (auto wid : raised_) {
        simobject_->sched_unlock_out.send(wid, kUnlockDelay);
      }
      raised_.clear();
      return;
    }
    // the merge sees last cycle's raises (out of the raisers' registers) and
    // the SFU's, which arrive registered
    auto raise = [&](uint32_t wid) {
      auto &pending = unlock_pending_.at(wid % VX_CFG_NUM_SFU_BLOCKS);
      if ((pending >> wid) & 1) {
        std::cerr << "*** " << simobject_->name() << ": warp " << wid
                  << " released while a release is pending" << std::endl;
        std::abort();
      }
      pending |= (1ull << wid);
    };
    for (auto wid : raised_q_) {
      raise(wid);
    }
    raised_q_.swap(raised_);
    raised_.clear();
#ifdef VX_CFG_EXT_RTU_ENABLE
    auto &sfu_in = simobject_->sfu_unlock_in;
    while (!sfu_in.empty()) {
      raise(sfu_in.peek());
      sfu_in.pop();
    }
#endif
    for (uint32_t s = 0; s < VX_CFG_NUM_SFU_BLOCKS; ++s) {
      auto &pending = unlock_pending_.at(s);
      if (pending == 0)
        continue;
      auto &rr = unlock_rr_.at(s);
      for (uint32_t i = 0; i < VX_CFG_NUM_WARPS; ++i) {
        uint32_t wid = (rr + i) % VX_CFG_NUM_WARPS;
        if ((pending >> wid) & 1) {
          pending &= ~(1ull << wid);
          rr = (wid + 1) % VX_CFG_NUM_WARPS;
          simobject_->sched_unlock_out.send(wid, 1);
          break;
        }
      }
    }
  }

  // Warpgroup turn gate and groups (VX_tcu_turn, VX_tcu_ctl). Warp w is in
  // warpgroup w / ISSUE_WIDTH and is served by block w % ISSUE_WIDTH.
  static constexpr uint32_t kBlocks = VX_CFG_NUM_TCU_BLOCKS;
  static constexpr uint32_t kWgs = VX_CFG_NUM_WARPS / kBlocks;
  static constexpr uint32_t kAllBlocks = (1u << kBlocks) - 1;
  static constexpr uint32_t kGroups = 4; // TCU_ASYNC_GROUPS
  static_assert(VX_CFG_NUM_TCU_BLOCKS == VX_CFG_ISSUE_WIDTH, "a TCU block per issue slice");
  static_assert(kWgs <= 64, "read mask holds 64 warpgroups");

  struct async_warp_t {
    std::deque<uint64_t> res_due; // closed groups with results in flight: when the last leaves
    uint64_t last_due = 0;        // when the warp's latest result leaves
    uint32_t rd_pend = 0;         // closed groups not yet read at every block
    int32_t wait_n = -1;          // parked WG_WAIT N
    bool arrived = false;         // parked WG_ARRIVE
  };
  struct async_wg_t {
    uint32_t arrived = 0; // blocks whose warp accepted WG_ARRIVE
    uint32_t cta = 0;     // the arrived warps' CTA slot
#ifdef VX_CFG_TCU_STREAM_ENABLE
    std::array<uint32_t, kBlocks> desc_a{};
    uint32_t desc_b = 0;
    std::array<uint32_t, kBlocks> meta{};
#endif
    std::array<uint32_t, kBlocks> lead{}; // closes ahead of the slowest block
  };

  std::array<async_warp_t, VX_CFG_NUM_WARPS> aw_;
  std::array<async_wg_t, kWgs> awg_;
  std::array<uint32_t, kBlocks> phase_{};     // the head group's fragments out
  std::array<RegDataVec, kBlocks> part_data_; // the current one's result
  const RegDataVec zero_c_ = RegDataVec(VX_CFG_NUM_THREADS);

  // The fragment block b's head uop fires next: fragment phase_[b] of its
  // group, which starts at the uop's (step_m, step_n).
  struct frag_t {
    uint32_t m, n, phase, group;
  };
  frag_t head_frag(uint32_t b, const IntrTcuArgs &a) const {
    uint32_t first = a.step_n * wg_cfg::m_steps + a.step_m;
    uint32_t group = a.is_async ? async_group_size(first, async_nrc(a.cd_nregs)) : 1;
    uint32_t f = first + phase_.at(b);
    return {f % wg_cfg::m_steps, f / wg_cfg::m_steps, phase_.at(b), group};
  }

  bool turn_valid_ = false;
  uint32_t turn_wg_ = 0;
  uint32_t turn_ended_ = 0; // blocks past the turn's commit WGMMA
  // round-robin start of the owner CTA's grants and of the other CTAs' fills
  uint32_t grant_rr_own_ = 0;
  uint32_t grant_rr_fill_ = 0;
  // ping-pong: the owner CTA slot, and whether the last grant went past it
  bool owner_valid_ = false;
  uint32_t owner_ = 0;
  bool owner_miss_ = false;
  int32_t grant_q_ = -1;   // granted last cycle
  uint64_t rd_done_q_ = 0; // warpgroups read at every block last cycle
#ifdef VX_CFG_TCU_STREAM_ENABLE
  uint32_t pf_valid_ = 0; // blocks prefetching the turn's first tiles
#endif

  void async_reset() {
    aw_.fill(async_warp_t{});
    awg_.fill(async_wg_t{});
    turn_valid_ = false;
    turn_wg_ = 0;
    turn_ended_ = 0;
    grant_rr_own_ = 0;
    grant_rr_fill_ = 0;
    owner_valid_ = false;
    owner_ = 0;
    owner_miss_ = false;
    grant_q_ = -1;
    rd_done_q_ = 0;
#ifdef VX_CFG_TCU_STREAM_ENABLE
    pf_valid_ = 0;
#endif
    phase_.fill(0);
  }

  [[noreturn]] void async_error(const char *what, uint32_t wid) {
    std::cerr << "*** " << simobject_->name() << ": " << what << ", wid=" << wid << std::endl;
    std::abort();
  }

  // A group of warp wid closes at its block; its results are out at `due`.
  void async_close(uint32_t wid, uint64_t due) {
    auto &w = aw_.at(wid);
    w.res_due.push_back(due);
    ++w.rd_pend;
    ++awg_.at(wid / kBlocks).lead.at(wid % kBlocks);
#ifdef VX_CFG_TCU_STREAM_ENABLE
    ++te_.at(wid % kBlocks);
#endif
  }

  // A closing op waits at the block input while its warp has kGroups groups
  // with results in flight (VX_tcu_ctl).
  bool async_close_full(uint32_t wid) const {
    return aw_.at(wid).res_due.size() >= kGroups;
  }

  // The turn's batch is all at block b once it accepts the turn's commit
  // WGMMA (first uop) or WG_COMMIT.
  void async_turn_end(uint32_t b, uint32_t wid) {
    if (turn_valid_ && (wid / kBlocks) == turn_wg_) {
      turn_ended_ |= (1u << b);
    }
  }

  // An async WGMMA uop leaves block b; its result is out at `due`.
  void async_uop(uint32_t b, uint32_t wid, const IntrTcuArgs &args, uint64_t due) {
    if (args.is_first_uop) {
      if (!turn_valid_ || (wid / kBlocks) != turn_wg_ || ((turn_ended_ >> b) & 1)) {
        async_error("async WGMMA outside its warpgroup's turn", wid);
      }
#ifdef VX_CFG_TCU_STREAM_ENABLE
      pf_valid_ &= ~(1u << b);
#endif
      if (args.commit) {
        async_turn_end(b, wid);
      }
    }
    if (args.is_last_uop && args.commit) {
      this->async_close(wid, due);
    }
  }

  // Start of cycle: last cycle's registered grant and reads; groups whose
  // results have left.
  void async_begin(uint64_t now) {
    if (grant_q_ >= 0) {
      for (uint32_t b = 0; b < kBlocks; ++b) {
        uint32_t wid = grant_q_ * kBlocks + b;
        auto &w = aw_.at(wid);
        if (!w.arrived) {
          async_error("turn granted to a warp with no WG_ARRIVE", wid);
        }
        w.arrived = false;
        raised_.push_back(wid);
      }
      grant_q_ = -1;
    }
    for (uint32_t g = 0; g < kWgs; ++g) {
      if ((rd_done_q_ >> g) & 1) {
        for (uint32_t b = 0; b < kBlocks; ++b) {
          auto &w = aw_.at(g * kBlocks + b);
          if (w.rd_pend == 0) {
            async_error("group read at every block before it closed", g * kBlocks + b);
          }
          --w.rd_pend;
        }
      }
    }
    rd_done_q_ = 0;
    for (auto &w : aw_) {
      while (!w.res_due.empty() && w.res_due.front() < now) {
        w.res_due.pop_front();
      }
    }
  }

  // End of cycle: WG_WAIT releases, groups read at every block, the turn's
  // end and the next grant.
  void async_end() {
    for (uint32_t wid = 0; wid < VX_CFG_NUM_WARPS; ++wid) {
      auto &w = aw_.at(wid);
      if (w.wait_n >= 0 && w.rd_pend <= uint32_t(w.wait_n) && w.res_due.size() <= uint32_t(w.wait_n)) {
        w.wait_n = -1;
        raised_.push_back(wid);
      }
    }
    for (uint32_t g = 0; g < kWgs; ++g) {
      auto &lead = awg_.at(g).lead;
      if (std::all_of(lead.begin(), lead.end(), [](uint32_t l) { return l != 0; })) {
        for (auto &l : lead) {
          --l;
        }
        rd_done_q_ |= (1ull << g);
      }
    }
    if (!turn_valid_) {
      // Ping-pong: the owner CTA's fully arrived warpgroups first,
      // round-robin, else any CTA's, round-robin on their own pointer (the
      // owner's grants do not move it, so every warpgroup of the other CTAs
      // gets its fill turns); a CTA granted 2 turns in a row while the owner
      // had none ready becomes the owner (the first grant sets it).
      bool owner_hit = false;
      for (uint32_t g = 0; g < kWgs; ++g) {
        owner_hit |= owner_valid_ && awg_.at(g).arrived == kAllBlocks && awg_.at(g).cta == owner_;
      }
      auto &grant_rr = owner_hit ? grant_rr_own_ : grant_rr_fill_;
      for (uint32_t i = 0; i < kWgs; ++i) {
        uint32_t g = (grant_rr + i) % kWgs;
        if (awg_.at(g).arrived == kAllBlocks && (!owner_hit || awg_.at(g).cta == owner_)) {
          if (owner_hit) {
            owner_miss_ = false;
          } else if (!owner_valid_ || owner_miss_) {
            owner_valid_ = true;
            owner_ = awg_.at(g).cta;
            owner_miss_ = false;
          } else {
            owner_miss_ = true;
          }
          awg_.at(g).arrived = 0;
          grant_rr = (g + 1) % kWgs;
          turn_valid_ = true;
          turn_wg_ = g;
          turn_ended_ = 0;
          grant_q_ = g;
#ifdef VX_CFG_TCU_STREAM_ENABLE
          pf_valid_ = kAllBlocks;
          ++te_g_;
#endif
          DT(3, simobject_->name() << " turn: grant wg=" << g);
          break;
        }
      }
    } else if (turn_ended_ == kAllBlocks) {
      turn_valid_ = false;
#ifdef VX_CFG_TCU_STREAM_ENABLE
      pf_valid_ = 0;
#endif
    }
  }
#endif

#ifdef TCU_META_ENABLE
  // Each TCU block's AGU tracks one metadata load and writes each returned
  // lane straight into the block's metadata SRAM.
  static constexpr uint32_t kAguBeats =
      (VX_CFG_NUM_THREADS + VX_CFG_NUM_LSU_LANES - 1) / VX_CFG_NUM_LSU_LANES;

  struct agu_state_t {
    bool busy = false;
    bool complete = false;
    instr_trace_t* trace = nullptr;
    uint32_t wid = 0;
    uint32_t selector = 0;
    uint32_t next_beat = 0;
    uint32_t rsp_count = 0;
    std::array<uint64_t, VX_CFG_NUM_THREADS> addrs{};
  };
  std::array<agu_state_t, VX_CFG_NUM_TCU_BLOCKS> agu_;
  uint32_t agu_issue_rr_ = 0;

  void agu_start(uint32_t block, uint32_t wid, uint32_t selector,
                 uint64_t base_addr, instr_trace_t* trace) {
    assert((base_addr & 3) == 0 && "metadata base must be word-aligned");
    auto& agu = agu_.at(block);
    agu = agu_state_t{};
    agu.busy     = true;
    agu.trace    = trace;
    agu.wid      = wid;
    agu.selector = selector;
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      agu.addrs.at(t) = base_addr + uint64_t(t) * 4;
      // Metadata is read as a linear warp-wide tile, which an interleaved
      // per-thread stack cannot provide.
      if (StackInterleave::contains(agu.addrs.at(t))) {
        std::cout << "Error: TCU metadata inside the thread stack window: addr=0x"
                  << std::hex << agu.addrs.at(t) << std::dec << std::endl;
        std::abort();
      }
    }
  }

  LsuReq agu_make_req(uint32_t block, agu_state_t& agu) {
    LsuReq req(VX_CFG_NUM_LSU_LANES);
    req.op   = MemOp::LD;
    req.tag  = block * kAguBeats + agu.next_beat;
    req.wid  = agu.wid;
    req.cid  = agu.trace->cid;
    req.uuid = agu.trace->uuid;
    for (uint32_t i = 0; i < VX_CFG_NUM_LSU_LANES; ++i) {
      uint32_t idx = agu.next_beat * VX_CFG_NUM_LSU_LANES + i;
      if (idx >= VX_CFG_NUM_THREADS) {
        break;
      }
      req.mask.set(i);
      req.addrs.at(i) = agu.addrs.at(idx);
      req.tids.at(i)  = idx % VX_CFG_NUM_THREADS;
    }
    ++agu.next_beat;
    return req;
  }

  void agu_receive(const LsuRsp& rsp) {
    uint32_t block = (uint32_t)rsp.tag / kAguBeats;
    uint32_t beat = (uint32_t)rsp.tag % kAguBeats;
    auto& agu = agu_.at(block);
    for (uint32_t lane = 0; lane < rsp.mask.size(); ++lane) {
      if (!rsp.mask.test(lane)) {
        continue;
      }
      uint32_t idx = beat * VX_CFG_NUM_LSU_LANES + lane;
      assert(idx < VX_CFG_NUM_THREADS && rsp.data.at(lane));
      uint32_t off = agu.addrs.at(idx) & (VX_CFG_MEM_BLOCK_SIZE - 1);
      uint32_t word = 0;
      std::memcpy(&word, rsp.data.at(lane)->data() + off, 4);
      this->agu_write(agu, idx, word);
      ++agu.rsp_count;
    }
    if (agu.busy && !agu.complete && agu.rsp_count == VX_CFG_NUM_THREADS) {
      agu.complete = true;
    }
  }

  // A load's first request goes out in the cycle the AGU takes the load: the
  // channel's one-cycle delay is the AGU's busy register, whose output drives
  // the LSU scheduler's request queue directly.
  void agu_issue() {
    if (TCU_AGU_PORTS == 1) {
      // every block shares one port: round-robin one request per cycle
      if (!simobject_->agu_req_out.at(0).full()) {
        for (uint32_t offset = 0; offset < VX_CFG_NUM_TCU_BLOCKS; ++offset) {
          uint32_t block = (agu_issue_rr_ + offset) % VX_CFG_NUM_TCU_BLOCKS;
          auto& agu = agu_.at(block);
          if (!agu.busy || agu.next_beat >= kAguBeats) {
            continue;
          }
          simobject_->agu_req_out.at(0).send(this->agu_make_req(block, agu));
          agu_issue_rr_ = (block + 1) % VX_CFG_NUM_TCU_BLOCKS;
          break;
        }
      }
    } else {
      // each block issues on its own port
      for (uint32_t block = 0; block < VX_CFG_NUM_TCU_BLOCKS; ++block) {
        auto& agu = agu_.at(block);
        if (!agu.busy || agu.next_beat >= kAguBeats
         || simobject_->agu_req_out.at(block).full()) {
          continue;
        }
        simobject_->agu_req_out.at(block).send(this->agu_make_req(block, agu));
      }
    }
  }

  void agu_collect() {
    for (uint32_t p = 0; p < TCU_AGU_PORTS; ++p) {
      auto& rsp_in = simobject_->agu_rsp_in.at(p);
      if (rsp_in.empty()) {
        continue;
      }
      this->agu_receive(rsp_in.peek());
      rsp_in.pop();
    }
  }

  // A TCU_LD retires once its words are deposited into the metadata SRAM;
  // the AGU takes the next load the cycle after.
  void agu_retire(uint64_t now) {
    for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
      auto& agu = agu_.at(b);
      if (!agu.complete)
        continue;
      // The result is offered in the cycle its last fragment lands, as the
      // AGU's done flag; the lane gather adds the one register to commit.
      if (simobject_->Outputs.at(b).try_send(agu.trace, 0)) {
        result_due_.at(b).push_back(now);
        DT(3, simobject_->name() << " execute: op=" << TcuType::TCU_LD << ", " << *agu.trace);
        agu = agu_state_t{};
      }
    }
  }

#ifdef VX_CFG_TCU_SPARSE_ENABLE
  // The metadata SRAM cell (bank * kMaxMetaCols + col) of lane T's word of a
  // TCU_LD into slot slot_idx, or -1.
  static int32_t meta_cell(uint32_t slot_idx, uint32_t T) {
    // Map lane T to its (bank, col) metadata cell using the host pack layout:
    //   flat_store = slot*cols_per_load + T/BPS
    //   col  = flat_store / stores_per_col
    //   bank = (flat_store % stores_per_col)*BPS + T%BPS
    // Covers NT < kMetaBanks (stores_per_col > 1) as well as NT >= kMetaBanks.
    constexpr uint32_t BPS = cfg::banks_per_store;
    constexpr uint32_t SPC = cfg::stores_per_col;
    constexpr uint32_t CPL = cfg::meta_cols_per_load;
    uint32_t flat_store = slot_idx * CPL + T / BPS;
    uint32_t col = flat_store / SPC;
    uint32_t bank = (flat_store % SPC) * BPS + T % BPS;
    if (bank >= kMetaBanks || col >= kMaxMetaCols) {
      return -1;
    }
    return int32_t(bank * kMaxMetaCols + col);
  }
#endif

  // Write lane T's fetched word into the selected metadata SRAM.
  void agu_write(const agu_state_t& agu, uint32_t T, uint32_t word) {
    uint32_t wid = agu.wid;
  #ifdef VX_CFG_TCU_MX_ENABLE
    if (agu.selector & 0x10) {
      auto& dst = (agu.selector & 1) ? mx_meta_b_.at(wid) : mx_meta_a_.at(wid);
      dst.at(T) = word;
      return;
    }
  #endif
  #ifdef VX_CFG_TCU_SPARSE_ENABLE
    int32_t cell = meta_cell(agu.selector & 0xf, T);
    if (cell < 0) {
      return;
    }
    uint32_t bank = uint32_t(cell) / kMaxMetaCols;
    uint32_t col = uint32_t(cell) % kMaxMetaCols;
    sparse_meta_.at(wid).at(uint32_t(cell)) = word;
    // Trace: META_SRAM write (CSV: wid,bank,col,addr,value).
    if (const char* p = std::getenv("VORTEX_TCU_TRACE")) {
      if (p[0] == '1') {
        fprintf(stderr, "META_TRC,%u,%u,%u,0x%lx,0x%08x\n",
                wid, bank, col, (unsigned long)agu.addrs.at(T), word);
      }
    }
  #else
    __unused(T, word);
  #endif
  }
#endif // TCU_META_ENABLE

  void tick() {
    uint64_t now = SimPlatform::instance().cycles();
#ifdef VX_CFG_TCU_ASYNC_ENABLE
    this->async_begin(now);
#endif
  #ifdef TCU_META_ENABLE
    this->agu_collect();
  #endif
  #ifdef VX_CFG_TCU_WGMMA_ENABLE
    uint32_t wgmma_ready = this->tbuf_step();
    uint32_t setup_fired = 0;
  #endif

    // A result completing in a cycle the result port refuses it holds
    // admission for the cycle. The port refuses while the lane-gather buffer
    // is full and, in VX_tcu_block, while the AGU's TCU_LD result takes it.
    // An async WGMMA uop is admitted anyway; the result waits in the landing
    // queue (VX_tcu_core).
    std::array<bool, VX_CFG_NUM_TCU_BLOCKS> result_hold{};
    for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
      auto& due = result_due_.at(b);
      due.erase(std::remove_if(due.begin(), due.end(), [now](uint64_t t) { return t < now; }), due.end());
      bool completing = std::any_of(due.begin(), due.end(), [now](uint64_t t) { return t == now; });
      bool result_ready = true;
      auto& stall_in = simobject_->result_stall_in.at(b);
      while (!stall_in.empty()) {
        result_ready &= (stall_in.peek() != now);
        stall_in.pop();
      }
    #ifdef TCU_META_ENABLE
      result_ready &= !agu_.at(b).complete;
    #endif
      result_hold.at(b) = completing && !result_ready;
    }

#ifdef VX_CFG_TCU_ASYNC_ENABLE
    // Gang fire (VX_tcu_wgmma): the blocks take the turn's async compute uops
    // together or not at all, once every block presents one with its tile
    // buffers ready and an output slot. A control op retires beside the check.
    uint32_t gang_heads = 0;
    bool gang_all = true;
    for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
      auto &input = simobject_->Inputs.at(b);
      if (input.empty()) {
        gang_all = false;
        continue;
      }
      auto head = input.peek();
      auto head_type = std::get<TcuType>(head->op_type);
      auto head_args = std::get<IntrTcuArgs>(head->instr_ptr->get_args());
      if (tcu_is_ctl(head_type) || !head_args.is_async || (head_args.commit && head_args.is_last_uop && !exec_done_.at(b) && this->async_close_full(head->wid))) {
        gang_all = false;
        continue;
      }
      gang_heads |= (1u << b);
      bool tbuf_ready = exec_done_.at(b) || ((wgmma_ready >> b) & 1u);
      gang_all &= tbuf_ready && !simobject_->Outputs.at(b).full();
    }
    if (kPeRatio != 1) {
      gang_heads = 0; // a uop over several cycles: no gang
    }
#endif

    for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
      auto &due = result_due_.at(b);
      auto& input = simobject_->Inputs.at(b);
      if (input.empty())
        continue;
      auto trace = input.peek();
      auto tcu_type = std::get<TcuType>(trace->op_type);
      auto tpuArgs = std::get<IntrTcuArgs>(trace->instr_ptr->get_args());

#ifdef VX_CFG_TCU_ASYNC_ENABLE
      // A control op retires through the one-entry result register ahead of
      // the block (VX_tcu_ctl). WG_WAIT and WG_ARRIVE park their warp, which
      // the TCU releases instead of commit: WG_ARRIVE at its warpgroup's turn
      // grant, WG_WAIT N once at most N of its groups are incomplete.
      if (tcu_is_ctl(tcu_type)) {
        uint32_t wid = trace->wid;
        if (tcu_type == TcuType::WG_COMMIT && this->async_close_full(wid)) {
          continue;
        }
        if (simobject_->Outputs.at(b).try_send(trace, 1)) {
          auto &w = aw_.at(wid);
          switch (tcu_type) {
          case TcuType::WG_COMMIT:
            this->async_close(wid, std::max(w.last_due, now));
            this->async_turn_end(b, wid);
            break;
          case TcuType::WG_WAIT:
            trace->resume_warp = false;
            w.wait_n = std::min<int32_t>(tpuArgs.fmt_d, kGroups - 1);
            break;
          default: { // WG_ARRIVE
            trace->resume_warp = false;
            auto &wg = awg_.at(wid / kBlocks);
            if ((wg.arrived >> b) & 1) {
              this->async_error("second WG_ARRIVE before its turn", wid);
            }
            if (wg.arrived != 0 && wg.cta != trace->cta_id) {
              this->async_error("WG_ARRIVE joins a warpgroup of another CTA", wid);
            }
            wg.cta = trace->cta_id;
            wg.arrived |= (1u << b);
#ifdef VX_CFG_TCU_STREAM_ENABLE
            wg.desc_a.at(b) = trace->src_data.at(0).at(0).u32;
            wg.desc_b = trace->src_data.at(1).at(0).u32;
            wg.meta.at(b) = meta_ptr_.at(wid);
#endif
            w.arrived = true;
          } break;
          }
          DT(3, simobject_->name() << " execute: op=" << tcu_type << ", " << *trace);
          input.pop();
        }
        continue;
      }
      // The last uop of a commit WGMMA closes a group (as WG_COMMIT above).
      if (tpuArgs.is_async && tpuArgs.commit && tpuArgs.is_last_uop && !exec_done_.at(b) && this->async_close_full(trace->wid)) {
        continue;
      }
#endif

    #ifdef TCU_META_ENABLE
      // A TCU_LD leaves the input for the AGU once the AGU is free, so the ops
      // behind it run while its metadata is in flight; it retires from the AGU.
#ifdef VX_CFG_TCU_ASYNC_ENABLE
      if (tcu_type == TcuType::TCU_LD && tpuArgs.fmt_d == vt::tcu_ld_sp_meta_ptr) {
        if (simobject_->Outputs.at(b).try_send(trace, 1)) {
          uint64_t addr = trace->src_data.at(0).empty() ? 0 : trace->src_data.at(0).at(0).u64;
          meta_ptr_.at(trace->wid) = uint32_t(addr & ((uint64_t(1) << vt::smem_desc_offset_bits) - 1));
          DT(3, simobject_->name() << " execute: op=" << tcu_type << " (metadata pointer), " << *trace);
          input.pop();
        }
        continue;
      }
#endif
      if (tcu_type == TcuType::TCU_LD) {
        if (!agu_.at(b).busy) {
          // rs1 is a full-width address (.u64); use u64 to avoid truncation on XLEN=64.
          auto& rs1_data = trace->src_data[0];
          uint64_t base_addr = rs1_data.empty() ? 0 : rs1_data.at(0).u64;
          this->agu_start(b, trace->wid, tpuArgs.fmt_d, base_addr, trace);
          input.pop();
        }
        continue;
      }
    #endif

#ifdef VX_CFG_TCU_ASYNC_ENABLE
      if (((gang_heads >> b) & 1u) && !gang_all) {
        continue;
      }
#endif

      if (result_hold.at(b) && !tpuArgs.is_async) {
        continue;
      }

    #ifdef VX_CFG_TCU_WGMMA_ENABLE
      // A WGMMA compute uop fires once its tile-buffer operands are ready.
      if (tcu_is_wgmma(tcu_type) && !tpuArgs.is_setup_uop
       && !exec_done_.at(b) && !((wgmma_ready >> b) & 1u)) {
        continue;
      }
    #endif

#ifdef VX_CFG_TCU_ASYNC_ENABLE
      // A group uop (VX_tcu_ctl) runs its fragments in order. Each but the
      // last writes the register file straight away (no scoreboard entry);
      // the last is the uop itself.
      frag_t fr = tcu_is_wgmma(tcu_type) ? this->head_frag(b, tpuArgs) : frag_t{tpuArgs.step_m, tpuArgs.step_n, 0, 1};
      bool part = (fr.phase + 1 < fr.group);
#else
      [[maybe_unused]] constexpr bool part = false;
#endif

      // Execute once per trace; results persist across backpressure retries
      // via exec_done_[b].
      if (!exec_done_.at(b)) {
        uint32_t wid = trace->wid;
        uint32_t num_threads = VX_CFG_NUM_THREADS;
        auto& rs1_data = trace->src_data[0];
        auto& rs2_data = trace->src_data[1];
        auto& rs3_data = trace->src_data[2];
        trace->dst_data.assign(num_threads, reg_data_t{});
        auto& rd_data = trace->dst_data;

        if (!vt::tcu_output_valid(tpuArgs.fmt_s, tpuArgs.fmt_d)) {
          std::cerr << "*** TCU output format " << tpuArgs.fmt_d << " for input format " << tpuArgs.fmt_s
                    << " is not supported: the TCU returns fp32 (int32 for integer inputs)" << std::endl;
          std::abort();
        }

        switch (tcu_type) {
        case TcuType::WMMA:
        case TcuType::WMMA_SP:
          this->wmma(wid, tpuArgs.fmt_s, tpuArgs.fmt_d,
                     tpuArgs.step_m, tpuArgs.step_n, tpuArgs.step_k,
                     rs1_data, rs2_data, rs3_data, rd_data,
                     tcu_is_sparse(tcu_type));
          break;
      #ifdef VX_CFG_TCU_WGMMA_ENABLE
        case TcuType::WGMMA:
        case TcuType::WGMMA_SP: {
          uint32_t a_desc = rs1_data.empty() ? 0 : rs1_data.at(0).u32;
          uint32_t b_desc = rs2_data.empty() ? 0 : rs2_data.at(0).u32;
          cur_block_ = b;
          int32_t this_cta = (int32_t)sched_.warp(wid).cta_csrs.cta_id;
          // CTA lockstep invariant: no block may execute a WGMMA uop for a
          // different cta_id while another block is mid-WGMMA.
          if (!tpuArgs.is_setup_uop) {
            for (uint32_t k = 0; k < VX_CFG_NUM_TCU_BLOCKS; ++k) {
              if (k == b) continue;
              if (in_wgmma_.at(k) && cta_owner_a_.at(k) != this_cta) {
                std::cerr << "*** TCU CTA lockstep violation: block " << b
                          << " executing WGMMA cta_id=" << this_cta
                          << " while block " << k << " holds cta_id="
                          << cta_owner_a_.at(k) << std::endl;
                std::abort();
              }
            }
          }
#ifdef VX_CFG_TCU_ASYNC_ENABLE
          // ZC: the k0 uops read C as zero
          bool zero_c = tpuArgs.is_async && tpuArgs.zc && (tpuArgs.step_k == 0);
          // C: rs1 and rs2 for a group's leading fragments, rs3 for its last
          const RegDataVec &c_data = zero_c ? zero_c_ : (!part ? rs3_data : (fr.phase == 0 ? rs1_data : rs2_data));
          if (part) {
            part_data_.at(b).assign(num_threads, reg_data_t{});
          }
          cur_async_ = tpuArgs.is_async;
          this->wgmma(wid, tpuArgs.fmt_s, tpuArgs.fmt_d,
                      fr.m, fr.n, tpuArgs.step_k,
                      a_desc, b_desc, rs1_data, rs2_data, c_data,
                      part ? part_data_.at(b) : rd_data,
                      tcu_is_sparse(tcu_type),
                      tpuArgs.cd_nregs, tpuArgs.is_a_smem, tpuArgs.is_setup_uop);
#else
          this->wgmma(wid, tpuArgs.fmt_s, tpuArgs.fmt_d,
                      tpuArgs.step_m, tpuArgs.step_n, tpuArgs.step_k,
                      a_desc, b_desc, rs1_data, rs2_data, rs3_data, rd_data,
                      tcu_is_sparse(tcu_type),
                      tpuArgs.cd_nregs, tpuArgs.is_a_smem, tpuArgs.is_setup_uop);
#endif
          if (tpuArgs.is_setup_uop) {
            setup_fired |= (1u << b);
          } else {
            // The block owns its CTA from its first compute uop to its last.
            if (tpuArgs.is_first_uop) {
              in_wgmma_.at(b) = true;
              cta_owner_a_.at(b) = this_cta;
            }
            if (tpuArgs.is_last_uop && !part) {
              in_wgmma_.at(b) = false;
              cta_owner_a_.at(b) = -1;
            }
          }
        } break;
      #endif
        default:
          std::abort();
        }
        exec_done_.at(b) = true;
      }

      // A compute uop holds its input while its leading output slices go
      // through the FEDP array, under the admission conditions of its fire,
      // and leaves with the last one.
      if (kPeRatio > 1 && !tpuArgs.is_setup_uop && slices_.at(b) + 1 < kPeRatio) {
      #ifdef VX_CFG_TCU_WGMMA_ENABLE
        bool tbuf_ready = !tcu_is_wgmma(tcu_type) || ((wgmma_ready >> b) & 1u);
      #else
        bool tbuf_ready = true;
      #endif
        if (tbuf_ready && !simobject_->Outputs.at(b).full()) {
          ++slices_.at(b);
        }
        continue;
      }

#ifdef VX_CFG_TCU_ASYNC_ENABLE
      if (part) {
        if (!simobject_->Outputs.at(b).full()) {
          instr_trace_t part_trace(*trace);
          part_trace.dst_reg.idx -= fr.group - 1 - fr.phase;
          part_trace.dst_data = part_data_.at(b);
          core_->tcu_writeback(&part_trace);
          due.push_back(now + kMmaLatency);
          phase_.at(b) += 1;
          exec_done_.at(b) = false;
          slices_.at(b) = 0;
          DT(3, simobject_->name() << " execute: op=" << tcu_type << " (fragment " << fr.phase << " of " << fr.group << "), " << *trace);
        }
        continue;
      }
#endif

      if (simobject_->Outputs.at(b).try_send(trace, kMmaLatency)) {
        due.push_back(now + kMmaLatency);
#ifdef VX_CFG_TCU_ASYNC_ENABLE
        phase_.at(b) = 0;
        aw_.at(trace->wid).last_due = now + kMmaLatency;
        if (tpuArgs.is_async) {
#ifdef VX_CFG_TCU_STREAM_ENABLE
          if (tpuArgs.is_first_uop) {
            pred_.at(b).open = false;
          }
#endif
          this->async_uop(b, trace->wid, tpuArgs, now + kMmaLatency);
        } else if (turn_valid_ && !tpuArgs.is_setup_uop) {
          this->async_error("WMMA or sync WGMMA during an async turn", trace->wid);
        }
#endif
        exec_done_.at(b) = false;
        slices_.at(b) = 0;
#ifdef VX_CFG_TCU_ASYNC_ENABLE
        step_taken_.at(b) = false;
        meta_taken_.at(b) = false;
#endif
        DT(3, simobject_->name() << " execute: op=" << tcu_type << ", " << *trace);
        input.pop();
      }
    }

  #ifdef TCU_META_ENABLE
    this->agu_issue();
    this->agu_retire(now);
  #endif

#ifdef VX_CFG_TCU_ASYNC_ENABLE
    this->async_end();
    this->unlock_tick();
#endif

  #ifdef VX_CFG_TCU_WGMMA_ENABLE
    // A setup uop drops its block's A stripe and the shared B row at the end
    // of the cycle; uops firing alongside it still read the old contents.
    if (setup_fired != 0) {
      auto& tbuf = simobject_->tbuf();
      for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
        if ((setup_fired >> b) & 1u) {
          abuf_.at(b) = abuf_slot_t{};
          tbuf->invalidate_a(b);
        }
      }
      bbuf_ = bbuf_slot_t{};
      tbuf->invalidate_b();
    }
  #endif
  }

  // The tile buffers cannot fetch a descriptor that breaks the alignment rule,
  // so SimX must not read it from its exact address either.
  static void check_desc(uint32_t desc, bool is_b, bool is_sparse) {
    uint32_t slice_words = vt::wgmma_slice_words(is_b, is_sparse, cfg::tcK, kFedpWords);
    auto fault = vt::smem_desc_check(desc, slice_words, kBankRowWords * 4);
    if (fault == vt::smem_desc_fault::none) {
      return;
    }
    std::cerr << "*** WGMMA " << (is_b ? "B" : "A") << " descriptor 0x" << std::hex << desc << std::dec
              << " (offset " << vt::smem_desc_offset(desc) << " B, stride " << vt::smem_desc_stride(desc) << " B): ";
    switch (fault) {
    case vt::smem_desc_fault::block_base:
      std::cerr << "a block-major base must be aligned to an LMEM bank row (" << (kBankRowWords * 4) << " B)";
      break;
    case vt::smem_desc_fault::row_base:
      std::cerr << "a row-major base must be a multiple of the " << (slice_words * 4) << "-byte K-slice";
      break;
    default:
      std::cerr << "a row-major stride must be a multiple of the " << (slice_words * 4) << "-byte K-slice";
      break;
    }
    std::cerr << std::endl;
    std::abort();
  }

  // Decode a warp's WGMMA descriptors into LMEM base and row stride.
  void decode_descs(uint32_t wid, uint32_t fmt_s, bool is_a_smem, bool is_sparse, bool is_async = false) {
    uint32_t e_bits = elem_bits(fmt_s);
    uint32_t a_desc = wgmma_desc_[wid][0];
    uint32_t b_desc = wgmma_desc_[wid][1];
    if (is_a_smem) {
      check_desc(a_desc, false, is_sparse);
      lmem_desc_[wid][0] = {uint64_t(VX_MEM_LMEM_BASE_ADDR) + vt::smem_desc_offset(a_desc), vt::smem_desc_stride(a_desc) * 8 / e_bits, false,
                            vt::smem_desc_swizzle(a_desc)};
    }
    check_desc(b_desc, true, is_sparse);
    lmem_desc_[wid][1] = {uint64_t(VX_MEM_LMEM_BASE_ADDR) + vt::smem_desc_offset(b_desc), vt::smem_desc_stride(b_desc) * 8 / e_bits, false,
                          vt::smem_desc_swizzle(b_desc)};
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    // The tile buffers unswizzle the 128-byte mode of a row-major operand,
    // and of a sparse one only on the streaming path (async).
    for (uint32_t i = (is_a_smem ? 0 : 1); i < 2; ++i) {
      uint32_t desc = wgmma_desc_[wid][i];
      uint32_t swz = vt::smem_desc_swizzle(desc);
      if (swz != vt::smem_swizzle_none && (swz != vt::smem_swizzle_128B || vt::smem_desc_stride(desc) == 0 || (is_sparse && !is_async))) {
        std::cerr << "*** WGMMA " << (i ? "B" : "A") << " descriptor 0x" << std::hex << desc << std::dec
                  << ": only the 128-byte swizzle of a row-major operand (sparse: async) is implemented" << std::endl;
        std::abort();
      }
    }
#else
    __unused(is_async);
#endif
  }

#ifdef VX_CFG_TCU_WGMMA_ENABLE
  // A block's A buffer: one k-stripe.
  struct abuf_slot_t {
    bool     valid = false;
    bool     fetching = false;
    bool     first_refetched = false;
    uint32_t step_k = 0;
  };

  // The shared B buffer and its refill key.
  struct bbuf_slot_t {
    bool     valid = false;
    bool     fetching = false;
    bool     first_refetched = false;
    bool     kmajor = false;
    bool     sparse = false;
    uint64_t row = 0;       // block-major: LMEM address of the bank row
    int32_t  cta = -1;      // K-major: the (cta, step_k, step_n) block
    uint32_t step_k = 0;
    uint32_t step_n = 0;
    // K-major: the B descriptor. WGMMAs of one CTA at the same (step_k, step_n)
    // can read other B tiles (another stage, or another warpgroup), with or
    // without async WGMMA, so the descriptor is always part of the key.
    uint32_t desc = 0;

    bool same_row(const bbuf_slot_t& key) const {
      if (kmajor != key.kmajor || sparse != key.sparse) {
        return false;
      }
      if (kmajor) {
        if (desc != key.desc) {
          return false;
        }
        return cta == key.cta && step_k == key.step_k && step_n == key.step_n;
      }
      return row == key.row;
    }
  };

  // One block's WGMMA compute uop as the tile buffers see it.
  struct tbuf_req_t {
    bool     valid = false;
    uint32_t wid = 0;
    int32_t  cta = -1;
    bool     is_first_uop = false;
    bool is_last_uop = false;
    bool     is_sparse = false;
    bool     a_is_smem = false;
    uint32_t step_m = 0;
    uint32_t step_n = 0;
    uint32_t step_k = 0;
    uint32_t cd_nregs = 0;
    uint32_t fmt_s = 0;
    uint32_t desc_b = 0;
#ifdef VX_CFG_TCU_ASYNC_ENABLE
    uint32_t desc_a = 0;
    uint32_t meta = 0; // an async sparse WGMMA's metadata offset
    bool is_async = false;
    bool commit = false;
#endif

    // The A buffer forces a refetch on a WGMMA's first compute uop.
    bool first_compute() const {
      return step_m == 0 && step_n == 0 && step_k == 0;
    }
  };

#ifdef VX_CFG_TCU_STREAM_ENABLE
  // Streaming tile buffers (VX_tcu_abuf_stream, VX_tcu_bbuf_stream). An async
  // WGMMA operand that is a dense row-major slab in the 128-byte swizzle with
  // a 128-byte row stride (K-major for B) streams; every other operand, and
  // sync WGMMA, keeps the abuf/bbuf.
  //
  // A unit is what one slot holds: an A k-stripe (M_STEPS x tcM rows), or
  // kGatherRows K-major B rows (kGatherRows / tcN blocks). Its gather reads
  // take kGatherRows rows' slices, or with FEDP2K's 32-byte slices the 4 rows
  // of one parity in an 8-row group. A slot is keyed by (te, descriptor offset, unit): te is the
  // turn epoch, so a slot only serves the turn it was fetched in, whose
  // stages are stable from its WG_ARRIVE to its close.
  static constexpr uint32_t kSASlots = TcuTbuf::STREAM_A_SLOTS;
  static constexpr uint32_t kSBSlots = TcuTbuf::STREAM_B_SLOTS;
  static constexpr bool kSSeg32 = (kFedpWords == 8);
  static constexpr uint32_t kSARows = wg_cfg::m_steps * cfg::tcM;
  static constexpr uint32_t kSUnitRows = kGatherRows;
  static constexpr uint32_t kSBpu = kSUnitRows / cfg::tcN; // B blocks per unit
  static constexpr uint32_t kSRowBytes = 128;
  static constexpr uint32_t kSTargetPrio = 64;
  static_assert(!kSSeg32 || kSUnitRows == 8, "streaming tile buffers read 32-byte row slices from a 128-byte bank row");
  static_assert(kSARows % kSUnitRows == 0 && cfg::tcN <= kSUnitRows && (kSUnitRows % cfg::tcN) == 0,
                "streaming tile buffers gather groups of a bank row's worth of rows");

  struct sslot_t {
    bool live = false;
    bool done = false; // every read returned, as of the cycle's start
    uint32_t te = 0;
    uint32_t desc = 0; // descriptor offset
    uint32_t cdn = 0;
    uint32_t unit = 0;
    bool sp = false;   // a sparse WGMMA's unit
    uint32_t meta = 0; // and, for A, its metadata offset
  };

  // A block's last streaming position.
  struct spos_t {
    bool valid = false;
    uint32_t te = 0;
    uint32_t desc = 0;
    uint32_t cdn = 0;
    uint32_t unit = 0;
  };

  // A block's async WGMMAs, for the guess of its next one: within a turn,
  // the next descriptors are the current ones plus the last stride.
  struct spred_t {
    bool open = false; // the block's head is a WGMMA's first uop, already counted
    bool have = false;
    bool stride_ok = false;
    bool commit = false;
    uint32_t te = 0;
    uint32_t desc_a = 0;
    uint32_t desc_b = 0;
    uint32_t stride_a = 0;
    uint32_t stride_b = 0;
    uint32_t cdn = 0;
    bool sp = false;
    uint32_t meta = 0; // the metadata offset after the last WGMMA's
    uint32_t fmt = 0;
  };

  // The next WGMMA's descriptors at a block.
  struct starget_t {
    bool valid = false;
    uint32_t te = 0;
    uint32_t desc_a = 0;
    uint32_t desc_b = 0;
    uint32_t cdn = 0;
    bool sp = false;
    uint32_t meta = 0;
    uint32_t fmt = 0;
  };

  // A sparse B row holds a sparse block's two K-slices per 256 bytes, so a
  // gather read takes kSBRowsSp rows' slice pairs.
  static constexpr uint32_t kSBRowsSp = kSUnitRows / 2;
  static constexpr uint32_t kSBpuSp = (kSBRowsSp >= cfg::tcN) ? (kSBRowsSp / cfg::tcN) : 1;

  static bool stream_ok(uint32_t desc, bool b_sparse = false) {
    return vt::smem_desc_swizzle(desc) == vt::smem_swizzle_128B && vt::smem_desc_stride(desc) == (b_sparse ? 2 : 1) * kSRowBytes;
  }

  // An async sparse WGMMA streams both operands: a dense-shaped A k-stripe
  // with the WGMMA's metadata, and B rows 256 bytes apart.
  bool stream_sp_ok(uint32_t fmt_s) const {
    return !kSSeg32 && kSBRowsSp >= cfg::tcN && (kSBRowsSp % cfg::tcN) == 0 && (sp_meta_bytes(fmt_s) % LocalMem::GATHER_SEG_BYTES) == 0;
  }

  // A k-stripes per WGMMA.
  static uint32_t sa_units(bool sp) {
    return sp ? kSpKSteps : wg_cfg::k_steps;
  }

  static uint32_t s_nsteps(uint32_t cdn) {
    return xtile_n_of(cdn) / cfg::tcN;
  }

  static uint32_t sb_units(uint32_t cdn, bool sp = false) {
    return sp ? (s_nsteps(cdn) / kSBpuSp) : (wg_cfg::k_steps * s_nsteps(cdn) / kSBpu);
  }

  // B unit of a uop at (step_k, step_n).
  static uint32_t sb_unit(uint32_t cdn, uint32_t step_k, uint32_t step_n, bool sp) {
    return sp ? (step_n / kSBpuSp) : ((step_k * s_nsteps(cdn) + step_n) / kSBpu);
  }

  // The gather reads of a unit's rows, given each row's slice start before
  // the swizzle.
  static std::vector<TcuTbuf::LmemRead> stream_reads(const std::vector<uint64_t> &rows) {
    constexpr uint32_t kPer = kSSeg32 ? 4 : kSUnitRows;
    std::vector<TcuTbuf::LmemRead> reads;
    for (uint32_t g = 0; g < rows.size() / kPer; ++g) {
      TcuTbuf::LmemRead r;
      r.gather = true;
      for (uint32_t i = 0; i < kPer; ++i) {
        uint32_t row = kSSeg32 ? ((g >> 1) * 8 + (g & 1) + 2 * i) : (g * kPer + i);
        for (uint32_t c = 0; c < kSegBytes; c += LocalMem::GATHER_SEG_BYTES) {
          r.push_back(LocalMem::swizzle(rows.at(row) + c, vt::smem_swizzle_128B));
        }
      }
      reads.push_back(std::move(r));
    }
    return reads;
  }

  // A sparse WGMMA's k-stripe brings its metadata: bank rows of contiguous
  // segments, one gather read each.
  static std::vector<TcuTbuf::LmemRead> sa_reads(uint32_t desc_off, uint32_t k, bool sp = false, uint32_t meta = 0, uint32_t meta_bytes = 0) {
    uint64_t base = uint64_t(VX_MEM_LMEM_BASE_ADDR) + desc_off + k * kSegBytes;
    std::vector<uint64_t> rows;
    for (uint32_t r = 0; r < kSARows; ++r) {
      rows.push_back(base + r * kSRowBytes);
    }
    auto reads = stream_reads(rows);
    if (sp) {
      constexpr uint32_t kSeg = LocalMem::GATHER_SEG_BYTES;
      uint64_t mbase = uint64_t(VX_MEM_LMEM_BASE_ADDR) + meta;
      for (uint32_t off = 0; off < meta_bytes; off += kSUnitRows * kSeg) {
        TcuTbuf::LmemRead r;
        r.gather = true;
        for (uint32_t c = off; c < std::min(meta_bytes, off + kSUnitRows * kSeg); c += kSeg) {
          r.push_back(mbase + c);
        }
        reads.push_back(std::move(r));
      }
    }
    return reads;
  }

  static std::vector<TcuTbuf::LmemRead> sb_reads(uint32_t desc_off, uint32_t cdn, uint32_t u, bool sp = false) {
    if (sp) {
      // kSBpuSp blocks of tcN rows, 2 x kSRowBytes apart: each row's two
      // K-slices, in one gather read
      constexpr uint32_t kRowBytes = 2 * kSRowBytes;
      uint64_t base = uint64_t(VX_MEM_LMEM_BASE_ADDR) + desc_off + uint64_t(u) * kSBpuSp * cfg::tcN * kRowBytes;
      TcuTbuf::LmemRead r;
      r.gather = true;
      for (uint32_t row = 0; row < kSBpuSp * cfg::tcN; ++row) {
        for (uint32_t c = 0; c < 2 * kSegBytes; c += LocalMem::GATHER_SEG_BYTES) {
          r.push_back(LocalMem::swizzle(base + row * kRowBytes + c, vt::smem_swizzle_128B));
        }
      }
      return {r};
    }
    uint32_t n_steps = s_nsteps(cdn);
    uint32_t blk = u * kSBpu;
    uint64_t base = uint64_t(VX_MEM_LMEM_BASE_ADDR) + desc_off + (blk / n_steps) * kSegBytes + uint64_t(blk % n_steps) * cfg::tcN * kSRowBytes;
    std::vector<uint64_t> rows;
    for (uint32_t r = 0; r < kSUnitRows; ++r) {
      rows.push_back(base + r * kSRowBytes);
    }
    return stream_reads(rows);
  }

  static bool s_match(const sslot_t &sl, uint32_t te, uint32_t desc, uint32_t cdn, uint32_t unit, bool sp = false, uint32_t meta = 0) {
    return sl.live && sl.te == te && sl.desc == desc && sl.cdn == cdn && sl.unit == unit && sl.sp == sp && sl.meta == meta;
  }

  // A new async WGMMA at block b, seen at its first uop: learn the stride
  // from the block's previous WGMMA in the same turn.
  void s_learn(uint32_t b, const tbuf_req_t &r) {
    auto &p = pred_.at(b);
    if (!r.is_first_uop || p.open) {
      return;
    }
    uint32_t te = te_.at(b);
    if (p.have && p.te == te) {
      p.stride_a = r.desc_a - p.desc_a;
      p.stride_b = r.desc_b - p.desc_b;
      p.stride_ok = true;
    }
    p.have = true;
    p.open = true;
    p.te = te;
    p.desc_a = r.desc_a;
    p.desc_b = r.desc_b;
    p.cdn = r.cd_nregs;
    p.commit = r.commit;
    p.sp = r.is_sparse;
    p.meta = r.is_sparse ? (r.meta + sp_meta_bytes(r.fmt_s)) : 0;
    p.fmt = r.fmt_s;
  }

  // The block's next WGMMA: the guess while its current one leaves the batch
  // open, else the turn's first WGMMA from its WG_ARRIVE descriptors.
  starget_t s_target(uint32_t b) const {
    starget_t t;
    auto &p = pred_.at(b);
    if (p.have && p.te == te_.at(b) && !p.commit && p.stride_ok) {
      t.valid = true;
      t.te = p.te;
      t.desc_a = p.desc_a + p.stride_a;
      t.desc_b = p.desc_b + p.stride_b;
      t.cdn = p.cdn;
      t.sp = p.sp;
      t.meta = p.meta;
      t.fmt = p.fmt;
    } else if (turn_valid_ && ((pf_valid_ >> b) & 1)) {
      // a turn's first WGMMA is taken to be sparse as the block's last was
      auto &wg = awg_.at(turn_wg_);
      t.valid = true;
      t.te = te_g_;
      t.desc_a = wg.desc_a.at(b);
      t.desc_b = wg.desc_b;
      t.cdn = p.cdn;
      t.sp = p.sp;
      t.meta = p.sp ? wg.meta.at(b) : 0;
      t.fmt = p.fmt;
    }
    return t;
  }

  // One slot of a streaming buffer to fill: a free one, else (for a uop's
  // own unit) an idle slot that `keep` does not protect.
  template <typename Slots, typename Idle, typename Keep>
  static int32_t s_pick(const Slots &S, bool need, Idle idle, Keep keep) {
    for (uint32_t i = 0; i < S.size(); ++i) {
      if (!S[i].live && idle(i)) {
        return int32_t(i);
      }
    }
    if (need) {
      for (int32_t i = int32_t(S.size()) - 1; i >= 0; --i) {
        if (S[i].live && idle(i) && !keep(i)) {
          return i;
        }
      }
    }
    return -1;
  }

  // Block b's streaming A buffer. `r` is its uop's request, or null.
  bool sa_step(uint32_t b, const tbuf_req_t *r) {
    auto &tbuf = simobject_->tbuf();
    auto &S = sa_.at(b);
    auto &pos = pa_.at(b);
    uint32_t te = te_.at(b);
    starget_t tg = this->s_target(b);
    bool tg_ok = tg.valid && stream_ok(tg.desc_a) && (!tg.sp || stream_ok(tg.desc_b, true));
    uint32_t tg_off = vt::smem_desc_offset(tg.desc_a);
    uint32_t nd = r ? vt::smem_desc_offset(r->desc_a) : 0;
    uint32_t nk = r ? r->step_k : 0;
    bool nsp = r && r->is_sparse;
    uint32_t nm = nsp ? r->meta : 0;
    uint32_t nmb = nsp ? sp_meta_bytes(r->fmt_s) : 0;

    // The slots' keys against the other blocks', from the state at the
    // cycle's start and the position before this cycle's uop (RTL sk_key).
    for (uint32_t i = 0; i < kSASlots; ++i) {
      auto &sl = S[i];
      bool cur = pos.valid && sl.te == pos.te && sl.desc == pos.desc;
      tbuf->stream_key_a(b, i, sl.live, (cur ? 0 : kSTargetPrio) + sl.unit);
    }

    bool ready = false;
    src_a_.at(b) = -1;
    for (uint32_t i = 0; r && i < kSASlots; ++i) {
      if (s_match(S[i], te, nd, 0, nk, nsp, nm) && S[i].done) {
        ready = true;
        src_a_.at(b) = int32_t(i);
      }
    }
    if (r) {
      pos = {true, te, nd, 0, nk};
    }

    // Slots behind the block's position in its turn and not the next
    // WGMMA's are dropped, with their unsent reads.
    auto kept = [&](uint32_t i) {
      auto &sl = S[i];
      return (pos.valid && pos.te == te && sl.te == pos.te && sl.desc == pos.desc && sl.unit >= pos.unit) || (tg_ok && sl.te == tg.te && sl.desc == tg_off);
    };
    for (uint32_t i = 0; i < kSASlots; ++i) {
      if (S[i].live && !kept(i)) {
        S[i].live = false;
        tbuf->stream_drop_a(b, i);
      }
    }
    auto present = [&](uint32_t te_, uint32_t d, uint32_t u, bool sp, uint32_t m) {
      for (auto &sl : S) {
        if (s_match(sl, te_, d, 0, u, sp, m)) {
          return true;
        }
      }
      return false;
    };
    auto idle = [&](uint32_t i) { return !tbuf->stream_inflight_a(b, i); };
    auto exact = [&](uint32_t i) { return r && s_match(S[i], te, nd, 0, nk, nsp, nm); };

    // One fill: the uop's stripe, the WGMMA's next stripes, the next WGMMA's.
    int32_t slot = -1;
    uint32_t a_te = 0, a_off = 0, a_unit = 0, a_meta = 0, a_mb = 0;
    bool a_tg = false, a_sp = false;
    if (r && !present(te, nd, nk, nsp, nm)) {
      slot = s_pick(S, true, idle, exact);
      a_te = te, a_off = nd, a_unit = nk, a_sp = nsp, a_meta = nm, a_mb = nmb;
    }
    for (uint32_t u = nk + 1; r && slot < 0 && u < sa_units(nsp) && u < nk + kSASlots; ++u) {
      if (!present(te, nd, u, nsp, nm)) {
        slot = s_pick(S, false, idle, exact);
        a_te = te, a_off = nd, a_unit = u, a_sp = nsp, a_meta = nm, a_mb = nmb;
        break;
      }
    }
    for (uint32_t u = 0; tg_ok && slot < 0 && u < sa_units(tg.sp) && u < kSASlots; ++u) {
      if (!present(tg.te, tg_off, u, tg.sp, tg.meta)) {
        slot = s_pick(S, false, idle, exact);
        a_te = tg.te, a_off = tg_off, a_unit = u, a_tg = true, a_sp = tg.sp, a_meta = tg.meta, a_mb = tg.sp ? sp_meta_bytes(tg.fmt) : 0;
        break;
      }
    }
    if (slot >= 0) {
      S[slot] = sslot_t{true, false, a_te, a_off, 0, a_unit, a_sp, a_meta};
      tbuf->stream_fill_a(b, slot, sa_reads(a_off, a_unit, a_sp, a_meta, a_mb), (a_tg ? kSTargetPrio : 0) + a_unit);
      DT(3, simobject_->name() << " sabuf" << b << ": alloc slot=" << slot << ", te=" << a_te << ", off=0x" << std::hex
                               << a_off << std::dec << ", stripe=" << a_unit << (a_tg ? ", next WGMMA" : ""));
    }
    for (uint32_t i = 0; i < kSASlots; ++i) {
      auto &sl = S[i];
      bool cur = pos.valid && sl.te == pos.te && sl.desc == pos.desc;
      tbuf->stream_prio_a(b, i, (cur ? 0 : kSTargetPrio) + sl.unit);
    }
    return ready;
  }

  // The shared streaming B ring. `use` masks the blocks whose uop streams B.
  uint32_t sb_step(const std::array<tbuf_req_t, VX_CFG_NUM_TCU_BLOCKS> &reqs, uint32_t use) {
    auto &tbuf = simobject_->tbuf();
    auto &S = sb_;
    std::array<uint32_t, kBlocks> nd{}, nu{};
    int32_t rep = -1;
    for (uint32_t b = 0; b < kBlocks; ++b) {
      if (!((use >> b) & 1)) {
        continue;
      }
      auto &r = reqs.at(b);
      nd[b] = vt::smem_desc_offset(r.desc_b);
      nu[b] = sb_unit(r.cd_nregs, r.step_k, r.step_n, r.is_sparse);
      if (rep < 0) {
        rep = int32_t(b);
      }
    }
    // the next WGMMA of the lowest block that has one
    starget_t tg;
    for (uint32_t b = 0; b < kBlocks && !tg.valid; ++b) {
      tg = this->s_target(b);
    }
    bool tg_ok = tg.valid && stream_ok(tg.desc_b, tg.sp) && (!tg.sp || stream_ok(tg.desc_a));
    uint32_t tg_off = vt::smem_desc_offset(tg.desc_b);

    uint32_t ready = 0;
    for (uint32_t b = 0; b < kBlocks; ++b) {
      src_b_.at(b) = -1;
      if (!((use >> b) & 1)) {
        continue;
      }
      auto &r = reqs.at(b);
      for (uint32_t i = 0; i < kSBSlots; ++i) {
        if (s_match(S[i], te_.at(b), nd[b], r.cd_nregs, nu[b], r.is_sparse) && S[i].done) {
          ready |= (1u << b);
          src_b_.at(b) = int32_t(i);
        }
      }
      pb_.at(b) = {true, te_.at(b), nd[b], r.cd_nregs, nu[b]};
    }

    // Slots behind every block's position in its turn and not the next
    // WGMMA's are dropped, with their unsent reads.
    auto kept = [&](uint32_t i) {
      auto &sl = S[i];
      for (uint32_t b = 0; b < kBlocks; ++b) {
        auto &pos = pb_.at(b);
        if (pos.valid && pos.te == te_.at(b) && sl.te == pos.te && sl.desc == pos.desc && sl.cdn == pos.cdn && sl.unit >= pos.unit) {
          return true;
        }
      }
      return tg_ok && sl.te == tg.te && sl.desc == tg_off && sl.cdn == tg.cdn && sl.sp == tg.sp;
    };
    for (uint32_t i = 0; i < kSBSlots; ++i) {
      if (S[i].live && !kept(i)) {
        S[i].live = false;
        tbuf->stream_drop_b(i);
      }
    }
    auto present = [&](uint32_t te, uint32_t d, uint32_t cdn, uint32_t u, bool sp) {
      for (auto &sl : S) {
        if (s_match(sl, te, d, cdn, u, sp)) {
          return true;
        }
      }
      return false;
    };
    auto idle = [&](uint32_t i) { return !tbuf->stream_inflight_b(i); };
    auto exact = [&](uint32_t i) {
      for (uint32_t b = 0; b < kBlocks; ++b) {
        if (((use >> b) & 1) && s_match(S[i], te_.at(b), nd[b], reqs.at(b).cd_nregs, nu[b], reqs.at(b).is_sparse)) {
          return true;
        }
      }
      return false;
    };

    // One fill: a uop's unit (lowest block first), the lowest block's next
    // units, the next WGMMA's first units.
    int32_t slot = -1;
    sslot_t key;
    bool k_tg = false;
    for (uint32_t b = 0; slot < 0 && b < kBlocks; ++b) {
      auto &r = reqs.at(b);
      if (((use >> b) & 1) && !present(te_.at(b), nd[b], r.cd_nregs, nu[b], r.is_sparse)) {
        slot = s_pick(S, true, idle, exact);
        key = sslot_t{true, false, te_.at(b), nd[b], r.cd_nregs, nu[b], r.is_sparse};
      }
    }
    if (rep >= 0) {
      auto &r = reqs.at(rep);
      uint32_t te = te_.at(rep);
      for (uint32_t u = nu[rep] + 1; slot < 0 && u < sb_units(r.cd_nregs, r.is_sparse) && u < nu[rep] + kSBSlots; ++u) {
        if (!present(te, nd[rep], r.cd_nregs, u, r.is_sparse)) {
          slot = s_pick(S, false, idle, exact);
          key = sslot_t{true, false, te, nd[rep], r.cd_nregs, u, r.is_sparse};
          break;
        }
      }
    }
    for (uint32_t u = 0; tg_ok && slot < 0 && u < sb_units(tg.cdn, tg.sp) && u < kSBSlots; ++u) {
      if (!present(tg.te, tg_off, tg.cdn, u, tg.sp)) {
        slot = s_pick(S, false, idle, exact);
        key = sslot_t{true, false, tg.te, tg_off, tg.cdn, u, tg.sp};
        k_tg = true;
        break;
      }
    }
    if (slot >= 0) {
      S[slot] = key;
      tbuf->stream_fill_b(slot, sb_reads(key.desc, key.cdn, key.unit, key.sp), (k_tg ? kSTargetPrio : 0) + key.unit);
      DT(3, simobject_->name() << " sbbuf: alloc slot=" << slot << ", te=" << key.te << ", off=0x" << std::hex
                               << key.desc << std::dec << ", unit=" << key.unit << (k_tg ? ", next WGMMA" : ""));
    }
    for (uint32_t i = 0; i < kSBSlots; ++i) {
      auto &sl = S[i];
      bool cur = false;
      for (auto &pos : pb_) {
        cur |= pos.valid && sl.te == pos.te && sl.desc == pos.desc && sl.cdn == pos.cdn;
      }
      tbuf->stream_prio_b(i, (cur ? 0 : kSTargetPrio) + sl.unit);
    }
    return ready;
  }

  // End of cycle: a slot whose reads have all returned serves from the next.
  void s_done() {
    auto &tbuf = simobject_->tbuf();
    for (uint32_t b = 0; b < kBlocks; ++b) {
      for (uint32_t i = 0; i < kSASlots; ++i) {
        auto &sl = sa_.at(b)[i];
        sl.done = sl.live && !tbuf->stream_filling_a(b, i);
      }
    }
    for (uint32_t i = 0; i < kSBSlots; ++i) {
      sb_[i].done = sb_[i].live && !tbuf->stream_filling_b(i);
    }
  }
#endif

  // Evaluate the A/B tile buffers for the uops at the head of each block
  // and return the blocks whose WGMMA compute uop may fire.
  //
  // The B buffer holds one bank row and refills when the key of the lowest
  // block with a uop changes; a block whose (desc_b, step_k, step_n) differs
  // from that block's waits. Each A buffer holds its block's k-stripe.
  // Refills start from the buffer state at the beginning of the cycle, and a
  // refill that completes this cycle serves from the next.
  uint32_t tbuf_step() {
    auto& tbuf = simobject_->tbuf();

    std::array<tbuf_req_t, VX_CFG_NUM_TCU_BLOCKS> reqs;
    int32_t rep = -1;
    for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
      auto& input = simobject_->Inputs.at(b);
      // A uop requests its tiles for as long as it holds the block's input,
      // through its last output slice and any wait for the result side.
      if (input.empty()) {
        continue;
      }
      auto trace = input.peek();
      auto tcu_type = std::get<TcuType>(trace->op_type);
      if (!tcu_is_wgmma(tcu_type)) {
        continue;
      }
      auto tpuArgs = std::get<IntrTcuArgs>(trace->instr_ptr->get_args());
      if (tpuArgs.is_setup_uop) {
        continue;
      }
      uint32_t wid = trace->wid;
      int32_t cta = (int32_t)sched_.warp(wid).cta_csrs.cta_id;
      // CTA lockstep: wait while another block is mid-WGMMA for another CTA.
      bool cta_conflict = false;
      for (uint32_t k = 0; k < VX_CFG_NUM_TCU_BLOCKS; ++k) {
        if (k != b && in_wgmma_.at(k) && cta_owner_a_.at(k) != cta) {
          cta_conflict = true;
          break;
        }
      }
      if (cta_conflict) {
        continue;
      }

      bool is_sparse = (tcu_type == TcuType::WGMMA_SP);
      bool needs_setup = kFedp2K && !tpuArgs.is_a_smem && !is_sparse;
      if (tpuArgs.is_first_uop && !needs_setup) {
#ifdef VX_CFG_TCU_ASYNC_ENABLE
        if (tpuArgs.is_step) {
          // The step form: the warp's previous descriptors, one K step on,
          // taken once per WGMMA.
          if (!step_taken_.at(b)) {
            if (!step_ok_.at(wid)) {
              this->async_error("WGMMA step without a previous async WGMMA in the batch", wid);
            }
            wgmma_desc_[wid][0] = desc_step(wgmma_desc_[wid][0], false, tpuArgs.cd_nregs, is_sparse);
            wgmma_desc_[wid][1] = desc_step(wgmma_desc_[wid][1], true, tpuArgs.cd_nregs, is_sparse);
            step_taken_.at(b) = true;
          }
        } else
#endif
        {
          // The first compute uop carries the live descriptors.
          if (tpuArgs.is_a_smem) {
            wgmma_desc_[wid][0] = trace->src_data.at(0).at(0).u32;
          }
          wgmma_desc_[wid][1] = trace->src_data.at(1).at(0).u32;
#ifdef VX_CFG_TCU_ASYNC_ENABLE
          step_ok_.at(wid) = tpuArgs.is_async;
#endif
        }
        this->decode_descs(wid, tpuArgs.fmt_s, tpuArgs.is_a_smem, is_sparse, tpuArgs.is_async);
#ifdef VX_CFG_TCU_ASYNC_ENABLE
        // An async sparse WGMMA takes its metadata at the warp's pointer,
        // once, and moves the pointer past it.
        if (is_sparse && tpuArgs.is_async && !meta_taken_.at(b)) {
          wgmma_meta_.at(wid) = meta_ptr_.at(wid);
          meta_ptr_.at(wid) += sp_meta_bytes(tpuArgs.fmt_s);
          meta_taken_.at(b) = true;
        }
#endif
      }

      auto& req = reqs.at(b);
      req.valid        = true;
      req.wid          = wid;
      req.cta          = cta;
      req.is_first_uop = tpuArgs.is_first_uop;
      req.is_last_uop = tpuArgs.is_last_uop;
      req.is_sparse    = is_sparse;
      req.a_is_smem    = tpuArgs.is_a_smem;
      req.step_m       = tpuArgs.step_m;
      req.step_n       = tpuArgs.step_n;
      req.step_k       = tpuArgs.step_k;
#ifdef VX_CFG_TCU_ASYNC_ENABLE
      {
        // a group uop requests the tiles of the fragment it fires next
        frag_t fr = this->head_frag(b, tpuArgs);
        req.step_m = fr.m;
        req.step_n = fr.n;
        req.is_last_uop = tpuArgs.is_last_uop && (fr.phase + 1 == fr.group);
      }
#endif
      req.cd_nregs     = tpuArgs.cd_nregs;
      req.fmt_s        = tpuArgs.fmt_s;
      req.desc_b       = wgmma_desc_[wid][1];
#ifdef VX_CFG_TCU_ASYNC_ENABLE
      req.desc_a = wgmma_desc_[wid][0];
      req.meta = wgmma_meta_.at(wid);
      req.is_async = tpuArgs.is_async;
      req.commit = tpuArgs.commit;
#endif
      if (rep < 0) {
        rep = b;
      }
    }

#ifdef VX_CFG_TCU_STREAM_ENABLE
    // Async uops with streaming operands take the streaming buffers; the
    // abuf/bbuf serve the rest.
    uint32_t sa_use = 0;
    uint32_t sb_use = 0;
    for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
      auto &r = reqs.at(b);
      if (!r.valid || !r.is_async) {
        continue;
      }
      if (r.a_is_smem && stream_ok(r.desc_a)) {
        sa_use |= (1u << b);
      }
      if (stream_ok(r.desc_b, r.is_sparse)) {
        sb_use |= (1u << b);
      }
      if (r.is_sparse && (!stream_sp_ok(r.fmt_s) || ((sa_use & sb_use) >> b & 1) == 0)) {
        this->async_error("an async sparse WGMMA needs A and B in the 128-byte swizzle, A rows 128 and B rows 256 bytes apart", r.wid);
      }
      this->s_learn(b, r);
    }
    std::array<bool, VX_CFG_NUM_TCU_BLOCKS> sa_ready{};
    for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
      sa_ready.at(b) = this->sa_step(b, ((sa_use >> b) & 1) ? &reqs.at(b) : nullptr);
    }
    uint32_t sb_ready = this->sb_step(reqs, sb_use);
    rep = -1;
    for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
      if (reqs.at(b).valid && !((sb_use >> b) & 1)) {
        rep = int32_t(b);
        break;
      }
    }
#endif

    // Shared B buffer, keyed by the lowest block with a uop.
    bool bbuf_ready = true;
    if (rep >= 0) {
      auto& r = reqs.at(rep);
      bbuf_slot_t key = this->bbuf_key(r);
      // A WGMMA's first uops refetch its B row once, whatever the layout.
      bool resident = bbuf_.valid && bbuf_.same_row(key) && (!r.is_first_uop || bbuf_.first_refetched);
      if (resident) {
        ++perf_stats_.tbuf_cache_hits;
      } else {
        bbuf_ready = false;
        ++perf_stats_.tbuf_stalls;
        if (!bbuf_.fetching) {
          bool first_refetched = bbuf_.first_refetched;
          bbuf_ = key;
          bbuf_.fetching = true;
          bbuf_.first_refetched = first_refetched;
          DT(3, simobject_->name() << " bbuf: alloc desc_b=0x" << std::hex << r.desc_b
                << std::dec << ", sparse=" << r.is_sparse << ", step_k=" << r.step_k
                << ", step_n=" << r.step_n << ", row=0x" << std::hex << key.row
                << std::dec << ", wid=" << r.wid);
          // A dense K-major block keeps its row reads in flight together.
          bool b_pipelined = (lmem_desc_[r.wid][1].ldm != 0) && !r.is_sparse;
          tbuf->fill_b(this->b_refill(r), b_pipelined ? cfg::tcN : 1);
        }
      }
    }

    // Per-block A buffers.
    std::array<bool, VX_CFG_NUM_TCU_BLOCKS> abuf_ready;
    for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
      auto& r = reqs.at(b);
      auto& slot = abuf_.at(b);
      abuf_ready.at(b) = true;
      if (!r.valid || !r.a_is_smem) {
        continue;
      }
#ifdef VX_CFG_TCU_STREAM_ENABLE
      if ((sa_use >> b) & 1) {
        continue;
      }
#endif
      bool resident = slot.valid && slot.step_k == r.step_k && (!r.first_compute() || slot.first_refetched);
      if (resident) {
        continue;
      }
      abuf_ready.at(b) = false;
      ++perf_stats_.tbuf_stalls;
      if (!slot.fetching) {
        slot.valid    = false;
        slot.fetching = true;
        slot.step_k   = r.step_k;
        tbuf->fill_a(b, this->a_refill(r));
      }
    }

    uint32_t ready_mask = 0;
    for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
      auto& r = reqs.at(b);
      if (!r.valid) {
        continue;
      }
#ifdef VX_CFG_TCU_STREAM_ENABLE
      if ((sa_use >> b) & 1) {
        abuf_ready.at(b) = sa_ready.at(b);
      }
      if ((sb_use >> b) & 1) {
        if (abuf_ready.at(b) && ((sb_ready >> b) & 1)) {
          ready_mask |= (1u << b);
        }
        continue;
      }
#endif
      auto& p = reqs.at(rep);
      bool key_match = (vt::smem_desc_offset(r.desc_b) == vt::smem_desc_offset(p.desc_b))
                    && r.step_k == p.step_k
                    && r.step_n == p.step_n
                    && r.cd_nregs == p.cd_nregs;
      if (abuf_ready.at(b) && bbuf_ready && key_match) {
        ready_mask |= (1u << b);
      }
    }

    // Buffer state for the next cycle.
    if (bbuf_.fetching && !tbuf->filling_b()) {
      bbuf_.fetching = false;
      bbuf_.valid = true;
      if (rep >= 0 && reqs.at(rep).is_first_uop) {
        bbuf_.first_refetched = true;
      }
    } else if (rep >= 0 && bbuf_ready && reqs.at(rep).is_last_uop) {
      bbuf_.first_refetched = false;
    }
    for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
      auto& r = reqs.at(b);
      auto& slot = abuf_.at(b);
      if (slot.fetching && !tbuf->filling_a(b)) {
        slot.fetching = false;
        slot.valid = true;
        if (r.valid && r.first_compute()) {
          slot.first_refetched = true;
        }
      } else if (r.valid && abuf_ready.at(b) && !r.first_compute()) {
        slot.first_refetched = false;
      }
    }
#ifdef VX_CFG_TCU_STREAM_ENABLE
    this->s_done();
#endif

    return ready_mask;
  }

#ifdef VX_CFG_TCU_ASYNC_ENABLE
  // One WGMMA K step of a descriptor in its own layout: tileK elements of a
  // row-major operand (2 tcK words), or a whole tileK slab of a block-major
  // one. The offset field wraps on its own.
  static uint32_t desc_step(uint32_t desc, bool is_b, uint32_t cd_nregs, bool is_sparse = false) {
    // a sparse A holds half of tileK
    uint32_t step = cfg::tcK * ((is_sparse && !is_b) ? 1 : 2) * sizeof(uint32_t);
    if (vt::smem_desc_stride(desc) == 0) {
      step *= is_b ? xtile_n_of(cd_nregs) : wg_cfg::xtileM;
    }
    uint32_t mask = (1u << vt::smem_desc_offset_bits) - 1;
    return (desc & ~mask) | ((desc + step) & mask);
  }
#endif

  static uint32_t xtile_n_of(uint32_t cd_nregs) {
    // NRC: cd_nregs 0/1/2 → 8/16/32; xtileN = NRC * NT / xtileM.
    uint32_t nrc = (cd_nregs == 0) ? 8 : (cd_nregs == 1) ? 16 : 32;
    return (nrc * VX_CFG_NUM_THREADS) / wg_cfg::xtileM;
  }

  // Refill key of the B row serving `req`. Block-major B is keyed by the
  // bank row holding the (step_k, step_n) block; K-major B by the block.
  bbuf_slot_t bbuf_key(const tbuf_req_t& req) {
    const auto& sd_b = lmem_desc_[req.wid][1];
    bbuf_slot_t key;
    key.kmajor = (sd_b.ldm != 0);
    key.sparse = req.is_sparse;
    if (key.kmajor) {
      key.cta    = req.cta;
      key.step_k = req.step_k;
      key.step_n = req.step_n;
      key.desc = req.desc_b;
    } else {
      uint32_t n_steps = xtile_n_of(req.cd_nregs) / cfg::tcN;
      uint32_t blk = req.step_k * n_steps + req.step_n;
      uint32_t blk_bytes = req.is_sparse ? (kBBlockWordsSp * 4) : (kBBlockWords * 4);
      uint32_t blks_per_row = req.is_sparse ? 1 : kBSubBlocks;
      key.row = sd_b.base + uint64_t(blk / blks_per_row) * blks_per_row * blk_bytes;
    }
    return key;
  }

  // LMEM reads that refill the B buffer for `req`: one bank row for a
  // block-major row (two when a sparse block spans two rows); in K-major
  // layout one per N-row of a sparse block and one per bank row the N-rows
  // of a dense block span (consecutive rows sharing a bank row read at once).
  std::vector<TcuTbuf::LmemRead> b_refill(const tbuf_req_t& req) {
    const auto& sd_b = lmem_desc_[req.wid][1];
    uint32_t e_bits  = elem_bits(req.fmt_s);
    uint32_t ratio   = 32 / e_bits;
    uint32_t xtile_n = xtile_n_of(req.cd_nregs);
    uint32_t n_steps = xtile_n / cfg::tcN;
    uint32_t k_words = req.is_sparse ? cfg::tcK : kFedpWords;
    bool kmajor = (sd_b.ldm != 0);

    // (step_k, step_n) blocks this refill brings in.
    uint32_t blk = req.step_k * n_steps + req.step_n;
    uint32_t blks = (kmajor || req.is_sparse) ? 1 : kBSubBlocks;
    uint32_t first_blk = blk - (blk % blks);
    // A gather read takes the block's tcN row segments at once.
    bool gather = gather_ok(sd_b, e_bits, req.is_sparse) && (cfg::tcN <= kGatherRows);

    std::vector<uint64_t> lines;
    for (uint32_t bi = first_blk; bi < first_blk + blks; ++bi) {
      uint32_t step_k = bi / n_steps;
      uint32_t step_n = bi % n_steps;
      for (uint32_t j = 0; j < cfg::tcN; ++j) {
        uint32_t col = step_n * cfg::tcN + j;
        for (uint32_t z = 0; z < k_words; ++z) {
          uint32_t k_elem = (step_k * k_words + z) * ratio * (req.is_sparse ? 2 : 1);
          uint32_t k_elems = req.is_sparse ? (2 * ratio) : ratio;
          for (uint32_t e = 0; e < k_elems; ++e) {
            uint64_t off = elem_offset(sd_b, k_elem + e, col, e_bits, xtile_n,
                                       true, req.is_sparse, false);
            uint64_t addr = LocalMem::swizzle(sd_b.base + off * e_bits / 8, sd_b.swz);
            lines.push_back(gather ? (addr & ~uint64_t(kSegBytes - 1)) : (addr & kLineMask));
          }
        }
      }
    }

    if (gather) {
      return gather_reads(std::move(lines), cfg::tcN);
    }
    uint32_t num_reads = kmajor ? cfg::tcN
                       : (req.is_sparse && kBSparseTwoFetch) ? 2 : 1;
    if (kmajor && !req.is_sparse && sd_b.swz == vt::smem_swizzle_none) {
      // A row joins the current read when all its k_words lie in that read's
      // bank row; otherwise it starts the next read. Swizzled rows are read
      // one at a time (VX_tcu_bbuf).
      constexpr uint64_t kBankRowBytes = uint64_t(kBankRowWords) * 4;
      uint32_t k_elem = req.step_k * k_words * ratio;
      uint64_t read_row = ~uint64_t(0);
      num_reads = 0;
      for (uint32_t j = 0; j < cfg::tcN; ++j) {
        uint64_t off = elem_offset(sd_b, k_elem, req.step_n * cfg::tcN + j, e_bits, xtile_n,
                                   true, false, false);
        uint64_t first = sd_b.base + off * e_bits / 8;
        uint64_t row = first / kBankRowBytes;
        uint64_t last_row = (first + k_words * 4 - 1) / kBankRowBytes;
        if (row != read_row || last_row != read_row) {
          ++num_reads;
          read_row = row;
        }
      }
    }
    return split_reads(std::move(lines), num_reads);
  }

  // LMEM reads that refill a block's A buffer with the k-stripe of `req`:
  // one per bank row of a block-major stripe, one per row in row-major.
  std::vector<TcuTbuf::LmemRead> a_refill(const tbuf_req_t& req) {
    const auto& sd_a = lmem_desc_[req.wid][0];
    uint32_t e_bits  = elem_bits(req.fmt_s);
    uint32_t ratio   = 32 / e_bits;
    uint32_t xtile_n = xtile_n_of(req.cd_nregs);
    uint32_t k_words = req.is_sparse ? cfg::tcK : kFedpWords;

    // A gather read takes kGatherRows rows' segments at once.
    constexpr uint32_t kRows = wg_cfg::m_steps * cfg::tcM;
    bool gather = gather_ok(sd_a, e_bits, req.is_sparse) && (kRows % kGatherRows) == 0;

    std::vector<uint64_t> lines;
    for (uint32_t row = 0; row < kRows; ++row) {
      for (uint32_t z = 0; z < k_words; ++z) {
        uint32_t k_elem = (req.step_k * k_words + z) * ratio;
        for (uint32_t e = 0; e < ratio; ++e) {
          uint64_t off = elem_offset(sd_a, row, k_elem + e, e_bits, xtile_n,
                                     false, false, req.is_sparse);
          uint64_t addr = LocalMem::swizzle(sd_a.base + off * e_bits / 8, sd_a.swz);
          lines.push_back(gather ? (addr & ~uint64_t(kSegBytes - 1)) : (addr & kLineMask));
        }
      }
    }

    if (gather) {
      return gather_reads(std::move(lines), kGatherRows);
    }
    uint32_t num_reads = (sd_a.ldm != 0) ? (wg_cfg::m_steps * cfg::tcM)
                       : req.is_sparse ? kAStripeReadsSp : kAStripeReads;
    return split_reads(std::move(lines), num_reads);
  }

  // The tile buffers gather a dense row-major operand in the 128-byte swizzle
  // whose rows are 128 bytes apart and whose K-slice is one swizzle chunk:
  // consecutive rows' slices then sit in distinct chunk columns, and one LMEM
  // access returns kGatherRows of them (VX_tcu_abuf, VX_tcu_bbuf).
  static bool gather_ok(const lmem_desc_t &sd, uint32_t e_bits, bool is_sparse) {
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    return (sd.swz == vt::smem_swizzle_128B) && !is_sparse && (kSegBytes == LocalMem::GATHER_SEG_BYTES) && (uint64_t(sd.ldm) * e_bits / 8 == 128);
#else
    (void)sd;
    (void)e_bits;
    (void)is_sparse;
    return false;
#endif
  }

  // A refill's row segments, in row order, as gather reads of `rows_per_read`
  // rows each.
  static std::vector<TcuTbuf::LmemRead> gather_reads(std::vector<uint64_t> segs,
                                                     uint32_t rows_per_read) {
    segs.erase(std::unique(segs.begin(), segs.end()), segs.end());
    std::vector<TcuTbuf::LmemRead> reads;
    for (uint32_t i = 0; i < segs.size(); i += rows_per_read) {
      TcuTbuf::LmemRead r;
      r.gather = true;
      for (size_t j = i; j < std::min<size_t>(segs.size(), i + rows_per_read); ++j) {
        r.push_back(segs[j]);
      }
      reads.push_back(std::move(r));
    }
    return reads;
  }

  // Spread a refill's distinct lines over the hardware's read count.
  static std::vector<TcuTbuf::LmemRead> split_reads(std::vector<uint64_t> lines,
                                                    uint32_t num_reads) {
    std::sort(lines.begin(), lines.end());
    lines.erase(std::unique(lines.begin(), lines.end()), lines.end());
    uint32_t n = lines.size();
    if (n == 0) {
      return {};
    }
    std::vector<TcuTbuf::LmemRead> reads(num_reads);
    for (uint32_t i = 0; i < num_reads; ++i) {
      if (n >= num_reads) {
        reads.at(i).assign(lines.begin() + (uint64_t(i) * n) / num_reads,
                           lines.begin() + (uint64_t(i + 1) * n) / num_reads);
      } else {
        reads.at(i).push_back(lines.at(i % n));
      }
    }
    return reads;
  }
#endif // VX_CFG_TCU_WGMMA_ENABLE


  void wmma(uint32_t wid,
            uint32_t fmt_s,
            uint32_t fmt_d,
            uint32_t step_m,
            uint32_t step_n,
            uint32_t step_k,
            const RegDataVec& rs1_data,
            const RegDataVec& rs2_data,
            const RegDataVec& rs3_data,
            RegDataVec& rd_data,
            bool is_sparse) {
    if (is_sparse) {
      if (!vt::sparse_format_supported(fmt_s)) {
        std::cout << "Error: WMMA_SP unsupported input format: "
                  << vt::fmt_string(fmt_s) << " (id=" << fmt_s
                  << ")." << std::endl;
        std::abort();
      }
      if ((VX_CFG_NUM_THREADS % cfg::b_block_size_sp) != 0) {
        std::cout << "Error: VX_CFG_NUM_THREADS must be divisible by sparse B block size" << std::endl;
        std::abort();
      }
    }

    uint32_t a_off = (step_m % cfg::a_sub_blocks) * cfg::a_block_size;
    uint32_t b_off = is_sparse
                   ? (step_n % cfg::b_sub_blocks_sp) * cfg::b_block_size_sp
                   : (step_n % cfg::b_sub_blocks)    * cfg::b_block_size;

    // WMMA occupies the low half of a widened FEDP and zeros the unused half.
    reg_data_t a_tile[cfg::tcM * kFedpWords] = {};
    for (uint32_t i = 0; i < cfg::tcM; ++i) {
      for (uint32_t z = 0; z < cfg::tcK; ++z) {
        a_tile[i * kFedpWords + z] = rs1_data.at(a_off + i * cfg::tcK + z);
      }
    }

    reg_data_t b_tile[cfg::tcM * cfg::tcN * kFedpWords] = {};
    if (is_sparse) {
      constexpr uint32_t kCompression = 2;
      uint32_t ebits = elem_bits(fmt_s);
      uint32_t meta_bits = 32 / ebits;
      uint32_t bank = step_m * (cfg::k_steps / 2) + step_k;
      auto meta_bit = [&](uint32_t bit_idx) {
        return (sparse_meta_.at(wid).at(bank * kMaxMetaCols + bit_idx / 32) >> (bit_idx % 32)) & 1u;
      };
      for (uint32_t i = 0; i < cfg::tcM; ++i) {
        uint32_t row_base = i * meta_row_width(ebits);
        for (uint32_t j = 0; j < cfg::tcN; ++j) {
          uint32_t j_sp = cfg::sym_sparse ? (j % (cfg::tcN / 2)) : j;
          for (uint32_t z = 0; z < cfg::tcK; ++z) {
            uint32_t b_idx = b_off + j_sp * cfg::tcK * kCompression + z * kCompression;
            uint32_t lo = 0, hi = 0;
            for (uint32_t b = 0; b < meta_bits; ++b) {
              lo |= meta_bit(row_base + meta_bits * z + b) << b;
              hi |= meta_bit(row_base + meta_bits * (cfg::tcK + z) + b) << b;
            }
            b_tile[(i * cfg::tcN + j) * kFedpWords + z].u32 =
                gather_sparse(rs2_data.at(b_idx).u32, rs2_data.at(b_idx + 1).u32, lo, hi, ebits);
          }
        }
      }
    } else {
      for (uint32_t i = 0; i < cfg::tcM; ++i) {
        for (uint32_t j = 0; j < cfg::tcN; ++j) {
          for (uint32_t z = 0; z < cfg::tcK; ++z) {
            b_tile[(i * cfg::tcN + j) * kFedpWords + z] = rs2_data.at(b_off + j * cfg::tcK + z);
          }
        }
      }
    }

    fedp_tile(wid, step_m, step_n, step_k, fmt_s, fmt_d,
              a_tile, b_tile, rs3_data, rd_data,
              is_sparse, kFedpWords, cfg::tcK,
              cfg::k_steps * cfg::tcK);
  }

  void wgmma(uint32_t wid,
             uint32_t fmt_s,
             uint32_t fmt_d,
             uint32_t step_m,
             uint32_t step_n,
             uint32_t step_k,
             uint32_t a_desc,
             uint32_t b_desc,
             const RegDataVec& rs1_data,
             const RegDataVec& rs2_data,
             const RegDataVec& rs3_data,
             RegDataVec& rd_data,
             bool is_sparse,
             uint32_t cd_nregs,
             uint32_t is_a_smem,
             uint32_t is_setup_uop) {
    if (is_sparse && !vt::sparse_format_supported(fmt_s)) {
      std::cout << "Error: WGMMA_SP unsupported input format: "
                << vt::fmt_string(fmt_s) << " (id=" << fmt_s << ")" << std::endl;
      std::abort();
    }

    uint32_t ratio   = elem_ratio(fmt_s);
    uint32_t k_words = is_sparse ? cfg::tcK : kFedpWords;

    // Decode smem descriptors (B always from smem, A optionally).
    if (is_setup_uop) {
      wgmma_desc_[wid][0] = a_desc;
      wgmma_desc_[wid][1] = b_desc;
      this->decode_descs(wid, fmt_s, is_a_smem, is_sparse);
      uint32_t nrc = (cd_nregs == 0) ? 8 : (cd_nregs == 1) ? 16 : 32;
      cur_xtile_n_ = (nrc * VX_CFG_NUM_THREADS) / wg_cfg::xtileM;
      return;
    }

    lmem_desc_t sd_a = lmem_desc_[wid][0];
    lmem_desc_t sd_b = lmem_desc_[wid][1];
    // load_lmem_word distinguishes A from B by descriptor base.
    cur_a_desc_base_ = is_a_smem ? sd_a.base : ~uint64_t(0);
    cur_is_sparse_ = is_sparse;
    // NRC: cd_nregs 0/1/2 → 8/16/32; xtileN = NRC * NT / xtileM.
    {
      uint32_t nrc = (cd_nregs == 0) ? 8 : (cd_nregs == 1) ? 16 : 32;
      cur_xtile_n_ = (nrc * VX_CFG_NUM_THREADS) / wg_cfg::xtileM;
    }

    reg_data_t a_tile[cfg::tcM * kFedpWords] = {};
    for (uint32_t i = 0; i < cfg::tcM; ++i) {
      uint32_t a_row_idx = step_m * cfg::tcM + i;
      for (uint32_t z = 0; z < k_words; ++z) {
        if (is_a_smem) {
          uint32_t k_elem = (step_k * k_words + z) * ratio;
          a_tile[i * k_words + z].u32 =
              load_lmem_word(sd_a, a_row_idx, k_elem, fmt_s, false, false);
        } else {
          if (z < cfg::tcK) {
            a_tile[i * k_words + z] = rs1_data.at(i * cfg::tcK + z);
          } else {
            a_tile[i * k_words + z] = rs2_data.at(i * cfg::tcK + (z - cfg::tcK));
          }
        }
      }
    }

    reg_data_t b_tile[cfg::tcM * cfg::tcN * kFedpWords] = {};
    if (is_sparse) {
      uint32_t ebits       = elem_bits(fmt_s);
      uint32_t rtl_i_ratio = 32 / ebits;
      uint32_t meta_row_w  = k_words * 2 * rtl_i_ratio;
      // Bank encoding {step_m, step_k_half}: m=1 → bank (cfg::k_steps/2).
      uint32_t wg_bank = step_m * (cfg::k_steps / 2) + step_k;
      // Metadata: a sync WGMMA's in the SRAM, loaded by TCU_LD; an async one's
      // in its A stream slot, at its metadata offset.
      const std::vector<uint32_t> *meta_words = &sparse_meta_.at(wid);
#if defined(VX_CFG_TCU_STREAM_ENABLE) && defined(VX_CFG_TCU_SPARSE_ENABLE)
      std::vector<uint32_t> async_meta;
      if (cur_async_) {
        auto &tbuf = simobject_->tbuf();
        int32_t slot = src_a_.at(cur_block_);
        if (slot < 0) {
          this->async_error("async sparse WGMMA without its A stream slot", wid);
        }
        async_meta.assign(kMetaBanks * kMaxMetaCols, 0);
        uint64_t mbase = uint64_t(VX_MEM_LMEM_BASE_ADDR) + wgmma_meta_.at(wid);
        uint32_t row_words = sp_meta_row_words(fmt_s);
        for (uint32_t w = 0; w < sp_meta_bytes(fmt_s) / 4; ++w) {
          // word w: bank (step_m, sparse step_k) w / row_words, column w % row_words
          uint32_t sb = w / row_words;
          uint32_t bank = (sb / kSpKSteps) * (cfg::k_steps / 2) + (sb % kSpKSteps);
          int32_t cell = (bank < kMetaBanks && (w % row_words) < kMaxMetaCols) ? int32_t(bank * kMaxMetaCols + w % row_words) : -1;
          uint64_t addr = mbase + 4 * w;
          auto line = tbuf->stream_read_a(cur_block_, uint32_t(slot), addr);
          if (!line) {
            std::cout << "Error: TCU metadata miss at 0x" << std::hex << addr << std::dec << std::endl;
            std::abort();
          }
          uint32_t off = addr & (VX_CFG_MEM_BLOCK_SIZE - 1);
          uint32_t word;
          std::memcpy(&word, line->data() + off, sizeof(word));
          if (cell >= 0) {
            async_meta.at(uint32_t(cell)) = word;
          }
        }
        meta_words = &async_meta;
      }
#endif
      auto meta_bit_wg = [&](uint32_t bit_idx) -> uint32_t {
        uint32_t word_idx = wg_bank * kMaxMetaCols + bit_idx / 32;
        uint32_t word_val = meta_words->at(word_idx);
        // Trace: META_RD (CSV: wid,step_m,step_k,bank,value).
        if (const char* p = std::getenv("VORTEX_TCU_TRACE")) {
          if (p[0] == '1' && (bit_idx % 32) == 0) {
            fprintf(stderr, "META_RD,%u,%u,%u,%u,0x%08x\n",
                    wid, step_m, step_k, wg_bank, word_val);
          }
        }
        return (word_val >> (bit_idx % 32)) & 1u;
      };
      for (uint32_t i = 0; i < cfg::tcM; ++i) {
        uint32_t row_base = i * meta_row_w;
        for (uint32_t j = 0; j < cfg::tcN; ++j) {
          uint32_t b_col_idx = step_n * cfg::tcN + j;
          for (uint32_t z = 0; z < k_words; ++z) {
            uint32_t lo = 0, hi = 0;
            for (uint32_t b = 0; b < rtl_i_ratio; ++b) {
              lo |= meta_bit_wg(row_base + rtl_i_ratio * z              + b) << b;
              hi |= meta_bit_wg(row_base + rtl_i_ratio * (k_words + z) + b) << b;
            }
            constexpr uint32_t kCompression = 2;
            uint32_t k_elem_b0 = (step_k * k_words + z) * ratio * kCompression;
            uint32_t bword0 = load_lmem_word(sd_b, k_elem_b0,         b_col_idx, fmt_s, true, true);
            uint32_t bword1 = load_lmem_word(sd_b, k_elem_b0 + ratio, b_col_idx, fmt_s, true, true);
            uint32_t gathered = gather_sparse(bword0, bword1, lo, hi, ebits);
            b_tile[(i * cfg::tcN + j) * k_words + z].u32 = gathered;
            // Trace: B-gather (CSV: wid,step_m,step_n,i,lane,bword0,bword1,lo,hi,gathered).
            if (const char* p = std::getenv("VORTEX_TCU_TRACE")) {
              if (p[0] == '1') {
                fprintf(stderr, "GATHER,%u,%u,%u,%u,%u,0x%08x,0x%08x,%u,%u,0x%08x\n",
                        wid, step_m, step_n, i, j*k_words+z,
                        bword0, bword1, lo, hi, gathered);
              }
            }
          }
        }
      }
    } else {
      for (uint32_t i = 0; i < cfg::tcM; ++i) {
        for (uint32_t j = 0; j < cfg::tcN; ++j) {
          uint32_t b_col_idx = step_n * cfg::tcN + j;
          for (uint32_t z = 0; z < k_words; ++z) {
            uint32_t k_elem = (step_k * k_words + z) * ratio;
            b_tile[(i * cfg::tcN + j) * k_words + z].u32 =
                load_lmem_word(sd_b, k_elem, b_col_idx, fmt_s, true, false);
          }
        }
      }
    }

    fedp_tile(wid, step_m, step_n, step_k, fmt_s, fmt_d,
              a_tile, b_tile, rs3_data, rd_data,
              is_sparse, k_words, k_words,
              wg_cfg::k_steps * wg_cfg::fedpK);
    __unused(b_desc);
  }

  const PerfStats& perf_stats() const {
  #ifdef VX_CFG_TCU_WGMMA_ENABLE
    // lmem_reads: total MemReq traffic from TcuTbuf (abuf + bbuf).
    perf_stats_.lmem_reads = simobject_->tbuf()->reads();
  #endif
    return perf_stats_;
  }

private:
  uint32_t elem_bits(uint32_t fmt_s) const {
    switch (fmt_s) {
    case vt::fp32::id:
    case vt::tf32::id:
    case vt::int32::id:
      return 32;
    case vt::fp16::id:
    case vt::bf16::id:
      return 16;
    case vt::fp8::id:
    case vt::bf8::id:
    case vt::int8::id:
    case vt::uint8::id:
    case vt::mxfp8::id:
    case vt::mxbf8::id:
      return 8;
    case vt::int4::id:
    case vt::uint4::id:
    case vt::mxfp4::id:
    case vt::nvfp4::id:
    case vt::lnsf4::id:
      return 4;
    default:
      std::abort();
    }
  }

  uint32_t elem_ratio(uint32_t fmt_s) const {
    return 32 / elem_bits(fmt_s);
  }

  uint32_t mx_tile_scale_blocks(uint32_t fmt_s, uint32_t tile_k_words) const {
    uint32_t logical_tile_k = tile_k_words * elem_ratio(fmt_s);
    uint32_t block_size = vt::mx_scale_block_size(fmt_s);
    return std::max(1u, (logical_tile_k + block_size - 1) / block_size);
  }

  static uint8_t meta_byte(const std::vector<uint32_t>& words, uint32_t index) {
    return (words.at(index / 4) >> (8 * (index & 0x3))) & 0xff;
  }

  uint32_t eval_mx_fedp(uint32_t wid, uint32_t fmt_s, uint32_t fmt_d,
                        uint32_t step_m, uint32_t step_n, uint32_t step_k,
                        uint32_t i, uint32_t j, const reg_data_t* a_row,
                        const reg_data_t* b_col, uint32_t c_val, bool is_sparse,
                        uint32_t fedp_words, uint32_t tile_k_words) const {
#ifndef VX_CFG_TCU_MX_ENABLE
    __unused(wid, fmt_s, fmt_d, step_m, step_n, step_k, i, j, a_row, b_col,
             is_sparse, fedp_words, tile_k_words);
    return c_val;
#else
    uint32_t ratio = elem_ratio(fmt_s);
    uint32_t scale_blocks_k = mx_tile_scale_blocks(fmt_s, tile_k_words);
    uint32_t block_size = vt::mx_scale_block_size(fmt_s);
    auto scale_a = [&](uint32_t elem_k) {
      uint32_t row = step_m * cfg::tcM + i;
      return meta_byte(mx_meta_a_.at(wid), row * scale_blocks_k + elem_k / block_size);
    };
    auto scale_b = [&](uint32_t elem_k) {
      uint32_t col = step_n * cfg::tcN + j;
      return meta_byte(mx_meta_b_.at(wid), col * scale_blocks_k + elem_k / block_size);
    };

    if (fmt_d == vt::fp32::id) {
#ifdef VX_CFG_TCU_TYPE_TFR
      // The native datapath: the TfrFedp model, with each lane's (16 bits of
      // a register) scales taken at its first element.
      {
        int eb = 0, sb = 0;
        auto scale = TfrFedp::Scale::E8M0;
        if (fmt_s == vt::mxfp8::id) {
          eb = 4; sb = 3;
        } else if (fmt_s == vt::mxbf8::id) {
          eb = 5; sb = 2;
        } else if (fmt_s == vt::mxfp4::id) {
          eb = 2; sb = 1;
        } else if (fmt_s == vt::nvfp4::id) {
          eb = 2;
          sb = 1;
          scale = TfrFedp::Scale::UE4M3;
        } else if (fmt_s == vt::lnsf4::id) {
          eb = 2;
          sb = 1;
          scale = TfrFedp::Scale::LNS8;
        } else {
          std::abort();
        }
        uint32_t sparse_ratio = is_sparse ? 2 : 1;
        std::vector<uint32_t> a(fedp_words), b(fedp_words);
        std::vector<uint8_t> sf_a(2 * fedp_words), sf_b(2 * fedp_words);
        for (uint32_t z = 0; z < fedp_words; ++z) {
          a[z] = a_row[z].u32;
          b[z] = b_col[z].u32;
        }
        for (uint32_t lane = 0; lane < 2 * fedp_words; ++lane) {
          uint32_t z = lane / 2;
          uint32_t e = (lane % 2) * (ratio / 2);
          uint32_t elem_k = ((step_k * fedp_words + z) * ratio + e) * sparse_ratio;
          sf_a[lane] = uint8_t(scale_a(elem_k));
          sf_b[lane] = uint8_t(scale_b(elem_k));
        }
        // The datapath's scale slots split its lanes evenly. Sized for the
        // build, not the uop: a 16-element block (8 compressed elements in
        // a sparse-capable build) spans 4 / sp lanes of 4-bit elements.
#ifdef VX_CFG_TCU_SPARSE_ENABLE
        constexpr uint32_t kSlotSparse = 2;
#else
        constexpr uint32_t kSlotSparse = 1;
#endif
        uint32_t slot_lanes = std::min<uint32_t>(4 / kSlotSparse, 2 * kFedpWords);
        uint32_t sf_slots = std::max<uint32_t>(1, (2 * fedp_words) / slot_lanes);
        TfrFedp fedp(eb, sb, kTfrFrm, kTfrW);
        float c;
        std::memcpy(&c, &c_val, sizeof(c));
        float d = fedp(a.data(), b.data(), c, fedp_words, sf_a.data(), sf_b.data(), scale, sf_slots,
                       VX_CFG_TCU_LNSF4_ANTILOG_BITS);
        uint32_t d_bits;
        std::memcpy(&d_bits, &d, sizeof(d_bits));
        return d_bits;
      }
#endif
      uint32_t acc = c_val;
      for (uint32_t z = 0; z < fedp_words; ++z) {
        for (uint32_t e = 0; e < ratio; ++e) {
          uint32_t sparse_ratio = is_sparse ? 2 : 1;
          uint32_t elem_k = ((step_k * fedp_words + z) * ratio + e) * sparse_ratio;
          uint32_t xa, xb;
          if (fmt_s == vt::mxfp8::id) {
            xa = rv_mxfp8tof_s((a_row[z].u32 >> (8 * e)) & 0xff, scale_a(elem_k), 0, nullptr);
            xb = rv_mxfp8tof_s((b_col[z].u32 >> (8 * e)) & 0xff, scale_b(elem_k), 0, nullptr);
          } else if (fmt_s == vt::mxbf8::id) {
            xa = rv_mxbf8tof_s((a_row[z].u32 >> (8 * e)) & 0xff, scale_a(elem_k), 0, nullptr);
            xb = rv_mxbf8tof_s((b_col[z].u32 >> (8 * e)) & 0xff, scale_b(elem_k), 0, nullptr);
          } else if (fmt_s == vt::mxfp4::id) {
            xa = rv_mxfp4tof_s((a_row[z].u32 >> (4 * e)) & 0xf, scale_a(elem_k), 0, nullptr);
            xb = rv_mxfp4tof_s((b_col[z].u32 >> (4 * e)) & 0xf, scale_b(elem_k), 0, nullptr);
          } else if (fmt_s == vt::nvfp4::id) {
            xa = rv_nvfp4tof_s((a_row[z].u32 >> (4 * e)) & 0xf, scale_a(elem_k), 0, nullptr);
            xb = rv_nvfp4tof_s((b_col[z].u32 >> (4 * e)) & 0xf, scale_b(elem_k), 0, nullptr);
          } else if (fmt_s == vt::lnsf4::id) {
            xa = rv_lnsf4tof_s((a_row[z].u32 >> (4 * e)) & 0xf, scale_a(elem_k), 0, nullptr);
            xb = rv_lnsf4tof_s((b_col[z].u32 >> (4 * e)) & 0xf, scale_b(elem_k), 0, nullptr);
          } else {
            std::abort();
          }
          acc = rv_fadd_s(rv_fmul_s(xa, xb, 0, nullptr), acc, 0, nullptr);
        }
      }
      return acc;
    }

    std::cout << "Error: unsupported MX mma format: " << fmt_s << " -> " << fmt_d << "!" << std::endl;
    std::abort();
#endif
  }

  // Element offset of one operand element from its descriptor base. A is
  // (row=M, col=K) and B is (row=K, col=N); `pack_along_row` selects B.
  static uint64_t elem_offset(const lmem_desc_t& desc, uint32_t row, uint32_t col,
                              uint32_t e_bits, uint32_t xtile_n,
                              bool pack_along_row, bool sparse_b,
                              bool sparse_a_layout) {
    uint32_t ratio = (e_bits >= 32) ? 1 : (32 / e_bits);
    uint64_t elem_off;
    if (desc.ldm == 0) {
      // Block-major SMEM. K dimension is along col for A (pack_along_row
      // false) and along row for B (pack_along_row true).
      uint32_t k_blk_dim = (sparse_a_layout && !pack_along_row)
                         ? (cfg::tcK * ratio)
                         : (kFedpWords * ratio);
      if (pack_along_row && sparse_b) {
        // Sparse B in flat (candidate-pair) layout: block-contiguous
        // K-word-major / N-inner order [kw_in*tcN + n_in].
        uint32_t b_tcK_words = cfg::tcK * 2;
        uint32_t k_word = row / ratio;
        uint32_t elem   = row % ratio;
        uint32_t k_blk  = k_word / b_tcK_words;
        uint32_t kw_in  = k_word % b_tcK_words;
        uint32_t n_blk  = col / cfg::tcN;
        uint32_t n_in   = col % cfg::tcN;
        uint32_t blk_words = cfg::tcN * b_tcK_words;
        uint32_t n_steps   = xtile_n / cfg::tcN;
        uint64_t word_off  = (k_blk * n_steps + n_blk) * blk_words
                           + (kw_in * cfg::tcN + n_in);
        elem_off = word_off * ratio + elem;
      } else if (pack_along_row) {
        // Dense B (block-major): r is K coord, c is N coord; N outer, K inner.
        uint32_t k_blk = row / k_blk_dim;
        uint32_t r_in  = row % k_blk_dim;
        uint32_t n_blk = col / cfg::tcN;
        uint32_t n_in  = col % cfg::tcN;
        uint32_t b_blk_elems = k_blk_dim * cfg::tcN;
        uint32_t n_steps     = xtile_n / cfg::tcN;
        elem_off = (k_blk * n_steps + n_blk) * b_blk_elems
                 + n_in * k_blk_dim + r_in;
      } else {
        // A: r is M coord, c is K coord.
        uint32_t m_blk = row / cfg::tcM;
        uint32_t i_in  = row % cfg::tcM;
        uint32_t k_blk = col / k_blk_dim;
        uint32_t k_in  = col % k_blk_dim;
        uint32_t a_blk_elems = cfg::tcM * k_blk_dim;
        elem_off = (k_blk * wg_cfg::m_steps + m_blk) * a_blk_elems
                 + i_in * k_blk_dim + k_in;
      }
    } else if (desc.col_major) {
      elem_off = uint64_t(col) * desc.ldm + row;
    } else if (pack_along_row) {
      // B: K-major (N-outer K-inner). row=K, col=N;
      // ldm = stride in elements between N rows.
      elem_off = uint64_t(col) * desc.ldm + row;
    } else {
      // A: row-major (M-outer K-inner). row=M, col=K.
      elem_off = uint64_t(row) * desc.ldm + col;
    }
    return elem_off;
  }

  // Gather one 32-bit operand word from a TCU line cache.
  // `read_line` is supplied by the caller and routes to the right per-role
  // buffer inside TcuTbuf (A → read_a, B → read_b). For sub-32-bit formats,
  // packs `ratio = 32 / e_bits` adjacent elements along the K direction
  // (col for A, row for B via pack_along_row).
  template <typename ReadLine>
  uint32_t gather_word(ReadLine read_line, const lmem_desc_t& desc,
                       uint32_t row, uint32_t col,
                       uint32_t fmt_s, bool pack_along_row, bool sparse_b,
                       bool sparse_a_layout) const {
    uint32_t e_bits  = elem_bits(fmt_s);
    uint32_t ratio   = (e_bits >= 32) ? 1 : (32 / e_bits);
    uint32_t result = 0;
    for (uint32_t r = 0; r < ratio; ++r) {
      uint32_t cur_row = pack_along_row ? (row + r) : row;
      uint32_t cur_col = pack_along_row ? col       : (col + r);
      uint64_t elem_off = elem_offset(desc, cur_row, cur_col, e_bits, cur_xtile_n_,
                                      pack_along_row, sparse_b, sparse_a_layout);
      uint64_t byte_addr = LocalMem::swizzle(desc.base + elem_off * e_bits / 8, desc.swz);
      auto line = read_line(byte_addr);
      if (!line) {
        std::cout << "Error: TCU buffer miss at 0x" << std::hex << byte_addr
                  << std::dec << std::endl;
        std::abort();
      }
      uint32_t off = byte_addr & (VX_CFG_MEM_BLOCK_SIZE - 1);
      if (e_bits == 32) {
        result = (uint32_t((*line)[off    ]))        |
                 (uint32_t((*line)[off + 1]) << 8)   |
                 (uint32_t((*line)[off + 2]) << 16)  |
                 (uint32_t((*line)[off + 3]) << 24);
        return result;
      } else if (e_bits == 16) {
        uint32_t val = uint32_t((*line)[off]) | (uint32_t((*line)[off + 1]) << 8);
        result |= (val & 0xFFFF) << (r * 16);
      } else if (e_bits == 8) {
        result |= uint32_t((*line)[off]) << (r * 8);
      } else if (e_bits == 4) {
        uint32_t val = (uint32_t((*line)[off]) >> (4 * (elem_off & 1))) & 0xf;
        result |= val << (r * 4);
      } else {
        std::abort();
      }
    }
    return result;
  }

  // Routes A reads through the current block's A buffer; B through the shared B buffer.
  // sparse_b selects the flat candidate-pair B layout.
  uint32_t load_lmem_word(const lmem_desc_t& desc, uint32_t row, uint32_t col,
                          uint32_t fmt_s, bool pack_along_row, bool sparse_b) const {
    auto& tbuf = simobject_->tbuf();
    uint32_t b = cur_block_;
    if (desc.base == cur_a_desc_base_) {
#ifdef VX_CFG_TCU_STREAM_ENABLE
      if (src_a_.at(b) >= 0) {
        uint32_t slot = uint32_t(src_a_.at(b));
        return gather_word([&](uint64_t addr) { return tbuf->stream_read_a(b, slot, addr); },
                           desc, row, col, fmt_s, pack_along_row, false, cur_is_sparse_);
      }
#endif
      return gather_word([&](uint64_t addr) { return tbuf->read_a(b, addr); },
                         desc, row, col, fmt_s, pack_along_row, false, cur_is_sparse_);
    }
#ifdef VX_CFG_TCU_STREAM_ENABLE
    if (src_b_.at(b) >= 0) {
      uint32_t slot = uint32_t(src_b_.at(b));
      return gather_word([&](uint64_t addr) { return tbuf->stream_read_b(slot, addr); },
                         desc, row, col, fmt_s, pack_along_row, sparse_b, false);
    }
#endif
    return gather_word([&](uint64_t addr) { return tbuf->read_b(addr); },
                       desc, row, col, fmt_s, pack_along_row, sparse_b, false);
  }

  static constexpr uint32_t kSparseKSteps = cfg::k_steps / 2;
  static constexpr uint32_t kMetaBanks = cfg::m_steps * kSparseKSteps;
  static constexpr uint32_t kMaxMetaCols = VX_CFG_NUM_THREADS / 2;
  static constexpr uint32_t kSpKSteps = std::max(1u, wg_cfg::k_steps / 2);
  // An async sparse WGMMA's metadata in shared memory (wgmma_sp_meta_row_words).
  uint32_t sp_meta_row_words(uint32_t fmt_s) const {
    return vt::wgmma_sp_meta_row_words(cfg::tcM, cfg::tcK, elem_bits(fmt_s));
  }
  uint32_t sp_meta_bytes(uint32_t fmt_s) const {
    return wg_cfg::m_steps * kSpKSteps * sp_meta_row_words(fmt_s) * 4;
  }

  // FEDP tile computation for both WMMA and WGMMA.
  // a_tile: [tcM][k_words] flat array of pre-loaded A operand words.
  // b_tile: [tcM][tcN][k_words] flat array of pre-loaded B operand words
  //         (for dense, each i-slice is identical; for sparse, already gathered).
  void fedp_tile(uint32_t wid,
                 uint32_t step_m, uint32_t step_n, uint32_t step_k,
                 uint32_t fmt_s, uint32_t fmt_d,
                 const reg_data_t* a_tile,
                 const reg_data_t* b_tile,
                 const RegDataVec& rs3_data,
                 RegDataVec& rd_data,
                 bool is_sparse,
                 uint32_t k_words = cfg::tcK,
                 uint32_t fedp_words = cfg::tcK,
                 uint32_t tile_k_words = cfg::k_steps * cfg::tcK) {
    PFN_FEDP_N fedp = vt::mx_scale_format(fmt_s) ? nullptr : select_FEDP_N(fmt_s, fmt_d);

    for (uint32_t i = 0; i < cfg::tcM; ++i) {
      for (uint32_t j = 0; j < cfg::tcN; ++j) {
        auto t = i * cfg::tcN + j;
        auto c_val = rs3_data.at(t).u32;
        auto a_row = &a_tile[i * k_words];
        auto b_col = &b_tile[(i * cfg::tcN + j) * k_words];

        uint32_t d_val = vt::mx_scale_format(fmt_s)
                       ? eval_mx_fedp(wid, fmt_s, fmt_d, step_m, step_n, step_k,
                                      i, j, a_row, b_col, c_val, is_sparse,
                                      fedp_words, tile_k_words)
                       : fedp(a_row, b_col, c_val, k_words);

        rd_data.at(t).u64 = nan_box(d_val);
        DTH(3, simobject_->name() << " FEDP"
            << ": wid=" << wid << ", i=" << i << ", j=" << j
            << ", m=" << step_m << ", n=" << step_n
            << ", k=" << step_k << std::hex
            << ", a0=0x" << a_row[0].u32 << ", b0=0x" << b_col[0].u32
            << ", c=0x" << c_val << ", d=0x" << d_val << std::dec << std::endl);
      }
    }
  }

  TcuUnit*   simobject_;
  Core*         core_;
  // Read for a warp's CTA id.
  const Scheduler &sched_;
  std::vector<std::vector<uint32_t>> sparse_meta_;
#ifdef VX_CFG_TCU_MX_ENABLE
  std::vector<std::vector<uint32_t>> mx_meta_a_;
  std::vector<std::vector<uint32_t>> mx_meta_b_;
#endif
  std::unordered_map<uint32_t, lmem_desc_t[2]> lmem_desc_;
  std::array<std::array<uint32_t, 2>, VX_CFG_NUM_WARPS> wgmma_desc_;
#ifdef VX_CFG_TCU_ASYNC_ENABLE
  // Per-block: the head uop's step form has taken its descriptors; reset on pop().
  std::array<bool, VX_CFG_NUM_TCU_BLOCKS> step_taken_{};
  std::array<bool, VX_CFG_NUM_WARPS> step_ok_{};
  // Per-warp metadata pointer (TCU_LD tcu_ld_sp_meta_ptr) and the current
  // async sparse WGMMA's metadata offset; per-block: the head took it.
  std::array<uint32_t, VX_CFG_NUM_WARPS> meta_ptr_{};
  std::array<uint32_t, VX_CFG_NUM_WARPS> wgmma_meta_{};
  std::array<bool, VX_CFG_NUM_TCU_BLOCKS> meta_taken_{};
#endif
  bool cur_async_ = false;
  mutable PerfStats perf_stats_;
  // Per-block guard: execute already happened for this trace; reset on pop().
  std::array<bool, VX_CFG_NUM_TCU_BLOCKS> exec_done_;
  // Output slices of the head uop already through the FEDP array.
  std::array<uint32_t, VX_CFG_NUM_TCU_BLOCKS> slices_;
  // Cycles at which each block's results sent so far become visible.
  std::array<std::vector<uint64_t>, VX_CFG_NUM_TCU_BLOCKS> result_due_;
  // True while a block is between its first and last WGMMA uop.
  std::array<bool, VX_CFG_NUM_TCU_BLOCKS> in_wgmma_;
  // Current block index, set before delegating to wgmma().
  uint32_t cur_block_ = 0;
  // A-descriptor base for the current wgmma(); distinguishes A from B in load_lmem_word.
  uint64_t cur_a_desc_base_ = ~uint64_t(0);
  bool cur_is_sparse_ = false;
  // xtileN for the active WGMMA (derived from NRC).
  uint32_t cur_xtile_n_ = 8;
  // CTA each block holds while mid-WGMMA (-1 = none).
  std::array<int32_t, VX_CFG_NUM_TCU_BLOCKS> cta_owner_a_{};
#ifdef VX_CFG_TCU_WGMMA_ENABLE
  std::array<abuf_slot_t, VX_CFG_NUM_TCU_BLOCKS> abuf_;
  bbuf_slot_t bbuf_;
#endif
#ifdef VX_CFG_TCU_STREAM_ENABLE
  std::array<std::array<sslot_t, kSASlots>, kBlocks> sa_;
  std::array<sslot_t, kSBSlots> sb_;
  std::array<spos_t, kBlocks> pa_; // each block's last streaming A position
  std::array<spos_t, kBlocks> pb_; // and B position
  std::array<spred_t, kBlocks> pred_;
  std::array<uint32_t, kBlocks> te_;   // a block's turn epoch: batch closes passed + 1
  uint32_t te_g_ = 0;                  // turn grants
  std::array<int32_t, kBlocks> src_a_; // streaming slot that serves the block's uop, -1: the abuf/bbuf
  std::array<int32_t, kBlocks> src_b_;
#endif
};

///////////////////////////////////////////////////////////////////////////////

op_string_t TcuUnit::op_string(TcuType tcu_type, IntrTcuArgs args) {
  bool is_sparse = tcu_is_sparse(tcu_type);
  switch (tcu_type) {
  case TcuType::WMMA:
  case TcuType::WMMA_SP:
    return {"WMMA." + std::string(is_sparse ? "SP." : "") + std::string(vt::fmt_string(args.fmt_s)) + "." + std::string(vt::fmt_string(args.fmt_d))
             + "." + std::to_string(args.step_m) + "." + std::to_string(args.step_n)
             + "." + std::to_string(args.step_k), ""};
  case TcuType::WGMMA:
  case TcuType::WGMMA_SP: {
    uint32_t nrc = (args.cd_nregs == 0) ? 8 : (args.cd_nregs == 1) ? 16 : 32;
    std::string src_mode = std::string(args.is_a_smem ? "S" : "R") + "S";
    return {"WGMMA." + std::string(is_sparse ? "SP." : "") + std::string(args.is_async ? (args.commit ? "ASYNC.COMMIT." : "ASYNC.") : "") + std::string(args.is_step ? "STEP." : "") + std::string(vt::fmt_string(args.fmt_s)) + "." + std::string(vt::fmt_string(args.fmt_d)) + "." + std::to_string(nrc) + "." + src_mode + "." + std::to_string(args.step_m) + "." + std::to_string(args.step_n), ""};
  }
  case TcuType::TCU_LD:
    return {"TCU_LD." + std::string((args.fmt_d & 0x10) ? "MX." : "SP.")
             + std::string(vt::fmt_string(args.fmt_s)) + ".slot" + std::to_string(args.fmt_d & 0xf), ""};
#ifdef VX_CFG_TCU_ASYNC_ENABLE
  case TcuType::WG_COMMIT:
    return {"WG_COMMIT", ""};
  case TcuType::WG_WAIT:
    return {"WG_WAIT." + std::to_string(args.fmt_d), ""};
  case TcuType::WG_ARRIVE:
    return {"WG_ARRIVE", ""};
#endif
  default:
    std::abort();
  }
}

///////////////////////////////////////////////////////////////////////////////

uint32_t TcuUopGen::uop_count(const Instr& instr) {
  if (instr.get_fu_type() != FUType::TCU)
    return 1;

  auto tcu_type = std::get<TcuType>(instr.get_op_type());
#ifdef VX_CFG_TCU_WGMMA_ENABLE
  auto args = std::get<IntrTcuArgs>(instr.get_args());
#endif

  if (tcu_is_wmma(tcu_type)) {
    using wmma = vt::wmma_config_t<VX_CFG_NUM_THREADS>;
    bool is_sparse = tcu_is_sparse(tcu_type);
    // Metadata SRAM is filled by a preceding TCU_LD instruction.
    uint32_t k_count = is_sparse ? (wmma::k_steps / 2) : wmma::k_steps;
    uint32_t mma_steps = (wmma::sym_sparse && is_sparse)
                       ? (wmma::m_steps * wmma::n_steps * wmma::k_steps)
                       : (wmma::m_steps * wmma::n_steps * k_count);
    return mma_steps;
  }

#ifdef VX_CFG_TCU_WGMMA_ENABLE
  if (tcu_is_wgmma(tcu_type)) {
    bool is_sparse = tcu_is_sparse(tcu_type);
    bool needs_setup = kFedp2K && !args.is_a_smem && !is_sparse;
    uint32_t nrc = (args.cd_nregs == 0) ? 8 : (args.cd_nregs == 1) ? 16 : 32;
    uint32_t k_count = is_sparse ? std::max(1u, wg_cfg::k_steps / 2) : wg_cfg::k_steps;
    uint32_t mma_uops = k_count * nrc;
#ifdef VX_CFG_TCU_ASYNC_ENABLE
    if (args.is_async) {
      return k_count * async_groups(nrc);
    }
#endif
    return mma_uops + needs_setup;
  }
#endif

  return 1;
}

///////////////////////////////////////////////////////////////////////////////

Instr::Ptr TcuUopGen::get(const Instr& macro_instr, uint32_t uop_index) {
  auto tcu_type = std::get<TcuType>(macro_instr.get_op_type());
  auto args = std::get<IntrTcuArgs>(macro_instr.get_args());
  uint64_t parent_uuid = macro_instr.get_uuid();
  uint64_t uop_uuid = make_uop_uuid(parent_uuid, uop_index);

  auto uop_instr = std::allocate_shared<Instr>(pool_, uop_uuid, FUType::TCU);
  uop_instr->set_parent_uuid(parent_uuid);
  uop_instr->set_fcsr_use(macro_instr.fcsr_reads(), macro_instr.fcsr_writes());

  if (tcu_is_wmma(tcu_type)) {
    using wmma = vt::wmma_config_t<VX_CFG_NUM_THREADS>;
    constexpr uint32_t rc_base = 0, ra_base = 10;
    constexpr uint32_t rb_base = (wmma::NRB == 4) ? 28 : 24;
    bool is_sparse = tcu_is_sparse(tcu_type);
    uint32_t fmt_s = args.fmt_s;
    uint32_t fmt_d = args.fmt_d;

    {
      // MMA uops.
      uint32_t mma_idx = uop_index;
      uint32_t k_count = is_sparse ? (wmma::k_steps / 2) : wmma::k_steps;

      if (wmma::sym_sparse && is_sparse) {
        // Issue every low-half uop before any high-half uop: the two halves of
        // one accumulator register are then half a macro apart, not back to
        // back, so the high half does not wait for the low half's writeback.
        {
          constexpr uint32_t half = (wmma::m_steps * wmma::n_steps * wmma::k_steps) / 2;
          mma_idx = (uop_index < half) ? (2 * uop_index) : (2 * (uop_index - half) + 1);
        }
        // Symmetric-sparse: flatten (m, n, k) into a single counter
        constexpr uint32_t lg_n = (wmma::n_steps > 1) ? log2ceil(wmma::n_steps) : 0;
        constexpr uint32_t lg_k = (wmma::k_steps > 1) ? log2ceil(wmma::k_steps) : 0;
        constexpr uint32_t step_bits = lg_n + lg_k;
        constexpr uint32_t step_mask = step_bits ? ((1u << step_bits) - 1) : 0;

        uint32_t n_sp = step_bits ? (mma_idx & step_mask) : 0;
        uint32_t m_sp = mma_idx >> step_bits;
        // n_sp encodes both actual N step (high bits) and lo/hi half (low lg_k bits).
        // Extract just the N step for accum indexing; n_sp is still used for B register selection.
        uint32_t actual_n = lg_k ? (n_sp >> lg_k) : n_sp;
        uint32_t reg_rs3 = rc_base + frag::rc_off_sym(m_sp, actual_n);
        uop_instr->set_op_type(TcuType::WMMA_SP);
        uop_instr->set_args(IntrTcuArgs{0, 0, fmt_s, fmt_d, m_sp, actual_n, 0, 0, 0, 0});
        uop_instr->set_dest_reg(reg_rs3, RegType::Float);
        uop_instr->set_src_reg(0, ra_base + m_sp, RegType::Float);
        uop_instr->set_src_reg(1, rb_base + n_sp, RegType::Float);
        uop_instr->set_src_reg(2, reg_rs3, RegType::Float);
        // Symmetric sparse: no k-loop, always wb=1 and always reads C from RF.
        // Even uops run the low half of each block's columns, odd uops the high half.
        ThreadMask tmask(VX_CFG_NUM_THREADS);
        bool hi_half = (mma_idx & 1);
        for (uint32_t lane = 0; lane < VX_CFG_NUM_THREADS; ++lane) {
          if (((lane % wmma::tcN) >= (wmma::tcN / 2)) == hi_half) {
            tmask.set(lane);
          }
        }
        uop_instr->set_tmask(tmask);
      } else {
        // Standard k-major triple loop (dense or non-sym sparse)
        uint32_t mn = wmma::m_steps * wmma::n_steps;
        uint32_t k = mma_idx / mn;
        uint32_t rem = mma_idx % mn;
        uint32_t m = rem / wmma::n_steps;
        uint32_t n = rem % wmma::n_steps;
        uint32_t reg_rs1, reg_rs2, reg_rs3;
        if (is_sparse) {
          // Sparse non-sym: A=identity, B and C permuted.
          uint32_t a_off = (m / wmma::a_sub_blocks) * k_count + k;
          reg_rs1 = ra_base + a_off;
          reg_rs2 = rb_base + frag::rb_off_sp(n, k);
          reg_rs3 = rc_base + frag::rc_off_sp(m, n);
        } else {
          reg_rs1 = ra_base + frag::ra_off(m, k);
          reg_rs2 = rb_base + frag::rb_off(n, k);
          reg_rs3 = rc_base + frag::rc_off(m, n);
        }
        uop_instr->set_op_type(is_sparse ? TcuType::WMMA_SP : TcuType::WMMA);
        uop_instr->set_args(IntrTcuArgs{0, 0, fmt_s, fmt_d, m, n, k, 0, 0, 0});
        uop_instr->set_dest_reg(reg_rs3, RegType::Float);
        uop_instr->set_src_reg(0, reg_rs1, RegType::Float);
        uop_instr->set_src_reg(1, reg_rs2, RegType::Float);
        uop_instr->set_src_reg(2, reg_rs3, RegType::Float);
      }
    }
  }
#ifdef VX_CFG_TCU_WGMMA_ENABLE
  else if (tcu_is_wgmma(tcu_type)) {
    constexpr uint32_t m_steps = wg_cfg::m_steps;
    constexpr uint32_t k_steps = wg_cfg::k_steps;
    constexpr uint32_t a_reg_k_steps = 2;
    uint32_t fmt_s = args.fmt_s;
    uint32_t fmt_d = args.fmt_d;
    bool is_sparse = tcu_is_sparse(tcu_type);
    bool is_a_smem = args.is_a_smem;
    bool needs_setup = kFedp2K && !is_a_smem && !is_sparse;
    uint32_t cd_nregs = args.cd_nregs;
    uint32_t k_count = is_sparse ? std::max(1u, k_steps / 2) : k_steps;
    uint32_t total = uop_count(macro_instr);
    constexpr uint32_t a0 = 10, a1 = 11;

    {
      uop_instr->set_op_type(is_sparse ? TcuType::WGMMA_SP : TcuType::WGMMA);

      if (needs_setup && uop_index == 0) {
        uop_instr->set_args(IntrTcuArgs{is_a_smem ? 1u : 0u, cd_nregs,
                                       fmt_s, fmt_d, 0, 0, 0, 1, 0, 1});
        uop_instr->set_src_reg(0, a0, RegType::Integer);
        uop_instr->set_src_reg(1, a1, RegType::Integer);
        uop_instr->set_fu_lock(true);
        uop_instr->set_fu_unlock(false);
        return uop_instr;
      }

      // MMA phase
      uint32_t mma_idx = uop_index - needs_setup;
      uint32_t ra_base = is_a_smem ? 10 : 24;

      // Loop order: m (inner) -> n (middle) -> k (outer). K-outer maximizes
      // per-block A-buffer reuse: each A_w[m,k] is consumed across the entire
      // (n,m) inner sweep, and each shared B[k,n] is consumed for m_steps
      // consecutive uops.
      uint32_t compute_total = total - needs_setup;
#ifdef VX_CFG_TCU_ASYNC_ENABLE
      // Async: uop u is group u % G of k-step u / G (async_groups)
      uint32_t group = 1;
      if (args.is_async) {
        uint32_t nrc = async_nrc(cd_nregs);
        uint32_t ng = async_groups(nrc);
        uint32_t g = uop_index % ng;
        uint32_t first_frag = (g == 0) ? 0 : 1 + (g - 1) * kAsyncGroup;
        group = async_group_size(first_frag, nrc);
        compute_total = k_count * nrc;
        mma_idx = (uop_index / ng) * nrc + first_frag;
      }
#endif
      uint32_t mn = compute_total / k_count;
      uint32_t k = mma_idx / mn;
      uint32_t rem = mma_idx % mn;
      uint32_t n = rem / m_steps;
      uint32_t m = rem % m_steps;
      uint32_t r = n * m_steps + m;

      bool first = (mma_idx == 0);
      bool last  = (uop_index == (total - 1));
      uop_instr->set_args(IntrTcuArgs{is_a_smem ? 1u : 0u, cd_nregs,
                                      fmt_s, fmt_d, m, n, k, first ? 1u : 0u, last ? 1u : 0u, 0,
                                      args.is_async, args.commit, args.zc, args.is_step});
#ifdef VX_CFG_TCU_ASYNC_ENABLE
      uop_instr->set_dest_reg(r + group - 1, RegType::Float);
#else
      uop_instr->set_dest_reg(r, RegType::Float);
#endif
      if (!is_a_smem) {
        uint32_t rs1_off = is_sparse ? m : (m * a_reg_k_steps + k);
        uop_instr->set_src_reg(0, ra_base + rs1_off, RegType::Float);
        if (needs_setup)
          uop_instr->set_src_reg(1, ra_base + rs1_off + 1, RegType::Float);
      } else if (first && !args.is_step) {
        uop_instr->set_src_reg(0, a0, RegType::Integer);
      }
      if (first && !needs_setup && !args.is_step)
        uop_instr->set_src_reg(1, a1, RegType::Integer);
#ifdef VX_CFG_TCU_ASYNC_ENABLE
      // a group reads C(r) on rs1 and C(r+1) on rs2 ahead of its last
      // fragment's on rs3; ZC: the k0 uops read no C
      bool zero_c = args.is_async && args.zc && (k == 0);
      if (!zero_c) {
        if (group >= 2)
          uop_instr->set_src_reg(0, r, RegType::Float);
        if (group == 3)
          uop_instr->set_src_reg(1, r + 1, RegType::Float);
        uop_instr->set_src_reg(2, r + group - 1, RegType::Float);
      }
#else
      uop_instr->set_src_reg(2, r, RegType::Float);
#endif
    }
    // fu_lock on first uop, fu_unlock on last uop
    uop_instr->set_fu_lock(uop_index == 0);
    uop_instr->set_fu_unlock(uop_index == (total - 1));
#ifdef VX_CFG_TCU_ASYNC_ENABLE
    // only the commit WGMMA is locked in its slot (VX_tcu_uops)
    if (args.is_async && !args.commit) {
      uop_instr->set_fu_lock(false);
      uop_instr->set_fu_unlock(false);
    }
#endif
  }
#endif

  return uop_instr;
}

///////////////////////////////////////////////////////////////////////////////

// A block's input buffer, two entries: the lane-dispatch output buffer, or,
// with TCU_ASYNC in a core with no backend slices, the block's input FIFO
// (VX_tcu_block).
static constexpr uint32_t TCU_IN_CAPACITY = 2;

TcuUnit::TcuUnit(const SimContext &ctx, const char *name, Core *core, const Scheduler &sched)
    : FuncUnit(ctx, name, core, core, TCU_IN_CAPACITY, 1u << log2ceil(VX_CFG_TCU_LATENCY + 1)) // landing-queue depth bounds results awaiting the consumer
#ifdef TCU_META_ENABLE
    , agu_req_out(this, TCU_AGU_PORTS)
    , agu_rsp_in(this, TCU_AGU_PORTS, 2)
#endif
#ifdef VX_CFG_TCU_ASYNC_ENABLE
    , sched_unlock_out(this)
#ifdef VX_CFG_EXT_RTU_ENABLE
    , sfu_unlock_in(this, VX_CFG_NUM_WARPS)
#endif
#endif
    , result_stall_in(this, VX_CFG_NUM_TCU_BLOCKS, 2)
    , impl_(new Impl(this, core, sched)) {
  // the lane-dispatch skid buffer's ready is registered
  for (auto &input : Inputs) {
    input.set_registered_ready(true);
  }
}

TcuUnit::~TcuUnit() {
  delete impl_;
}

void TcuUnit::set_tbuf(TcuTbuf::Ptr tbuf) {
  tbuf_ = std::move(tbuf);
}

const TcuTbuf::Ptr& TcuUnit::tbuf() const {
  return tbuf_;
}

void TcuUnit::on_reset() {
  impl_->reset();
}

void TcuUnit::on_tick() {
  impl_->tick();
}

const TcuUnit::PerfStats &TcuUnit::perf_stats() const {
	return impl_->perf_stats();
}

void TcuUnit::wmma(uint32_t wid,
                      uint32_t fmt_s,
                      uint32_t fmt_d,
                      uint32_t step_m,
                      uint32_t step_n,
                      uint32_t step_k,
                      const RegDataVec& rs1_data,
                      const RegDataVec& rs2_data,
                      const RegDataVec& rs3_data,
                      RegDataVec& rd_data,
                      bool is_sparse) {
  impl_->wmma(wid, fmt_s, fmt_d, step_m, step_n, step_k,
              rs1_data, rs2_data, rs3_data,
              rd_data,
              is_sparse);
}

void TcuUnit::wgmma(uint32_t wid,
                    uint32_t fmt_s,
                    uint32_t fmt_d,
                    uint32_t step_m,
                    uint32_t step_n,
                    uint32_t step_k,
                    uint32_t a_desc,
                    uint32_t b_desc,
                    const RegDataVec& rs1_data,
                    const RegDataVec& rs2_data,
                    const RegDataVec& rs3_data,
                    RegDataVec& rd_data,
                    bool is_sparse,
                    uint32_t cd_nregs,
                    uint32_t is_a_smem,
                    uint32_t is_setup_uop) {
  impl_->wgmma(wid, fmt_s, fmt_d, step_m, step_n, step_k, a_desc, b_desc,
               rs1_data, rs2_data, rs3_data, rd_data,
               is_sparse, cd_nregs, is_a_smem, is_setup_uop);
}
