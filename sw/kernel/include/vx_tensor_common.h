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
// The TCU fetches only aligned operands (smem_desc_check), checked by mma_async:
//   row-major (leading_bytes != 0): ptr and leading_bytes are multiples of the
//     operand's K-slice, fedpK words (sparse: tcK words for A, 2*tcK for B).
//     A multiple of one tile row (tileK elements, tileK/2 for sparse A) holds
//     in every configuration, so stepping a descriptor along K by tileK does.
//   block-major (leading_bytes == 0): ptr starts an LMEM bank row,
//     NUM_THREADS * XLEN/8 bytes.
//   swizzled (VX_CFG_TCU_SWIZZLE_ENABLE): a dense row-major operand whose every
//     element is stored at wgmma_context::swizzle() of its row-major address;
//     ptr is the row-major address. leading_bytes is a power-of-two number of
//     K-slices up to a bank row, and below a bank row the slices a WGMMA reads
//     from its first row lie below the stride, in a group of swizzle_columns
//     rows (smem_desc_check).
static inline __attribute__((always_inline)) smem_matrix_desc vx_make_smem_desc(const void *ptr, uint32_t leading_bytes,
                                                                                bool swizzled = false) {
  assert((leading_bytes % 4) == 0 && "smem descriptor stride must be a multiple of 4 bytes");
  size_t lmem_base = csr_read_nv(VX_CSR_LOCAL_MEM_BASE);
  uint32_t offset = static_cast<uint32_t>(static_cast<size_t>(reinterpret_cast<uintptr_t>(ptr)) - lmem_base);
  return {smem_desc_pack(offset, leading_bytes, swizzled)};
}

// The operands of a commit. Make them ahead of the MMAs the commit follows:
// the warp reaches code placed after an asynchronous MMA only once its last
// micro-op has issued.
struct arrival {
  uint32_t bar_id;
  uint32_t arg; // {phase, num_warps}
};

// An arrival on local barrier `bar_id`, which completes when `num_warps`
// arrivals and its expected transactions are in, as for vx_barrier_arrive.
// `phase` (0 or 1) is the barrier's phase while this generation is open; a
// barrier in the other phase is a program error the simulators report.
static inline __attribute__((always_inline)) arrival make_arrival(uint32_t bar_id, uint32_t num_warps, uint32_t phase) {
  return {bar_id, num_warps | (phase << 31)};
}

// Wait until the barrier's generation opened in `phase` completes. Unlike
// vx_barrier_wait it does not wait for the warp's own earlier instructions, so
// it neither drains the warp's MMAs nor orders its global-memory accesses.
static inline __attribute__((always_inline)) void barrier_wait(uint32_t bar_id, uint32_t phase) {
  __builtin_riscv_vx_wg_wait(bar_id, phase);
}

// Complete one generation of a local barrier and return the phase p the next one
// opens in: a barrier keeps its phase between CTAs and kernels. Generation g
// from here on opens in phase p ^ (g & 1). Every warp that shares the barrier
// calls this once, before its first use.
static inline __attribute__((always_inline)) uint32_t barrier_init(uint32_t bar_id, uint32_t num_warps) {
  int phase = vx_barrier_arrive(bar_id, num_warps);
  vx_barrier_wait(bar_id, phase);
  return static_cast<uint32_t>(phase) ^ 1;
}

// PTX wgmma.commit_group / wgmma.wait_group<N> on a ring of local barriers,
// for the asynchronous MMAs of Engine (Engine::commit arrives on a barrier).
//
// A group is the MMAs a member warp issued since its previous commit_group.
// Group g arrives on barrier g % Depth, so up to Depth groups are in flight.
// Every member commits the same sequence of groups, and group g's barrier
// completes once all members' group g have read their operands: as in PTX,
// where the group belongs to the warpgroup, a wait covers every member. The
// group's shared-memory operands may then be overwritten; its accumulators
// need no wait, because the scoreboard orders their reads.
// Before group g + Depth is committed, group g must have completed:
// wait_group<N> with N < Depth after each commit_group, or a wait on another
// barrier that implies it. The simulators report a premature reuse.
template <typename Engine, uint32_t Depth>
class commit_groups {
  static_assert(Depth >= 1 && Depth <= 32, "commit_groups: 1 to 32 barriers");

public:
  // Barriers first_id .. first_id + Depth - 1 of the CTA in slot `cta`: the
  // get_local_group_id() of the spawn header the kernel uses, as the two
  // spawn APIs number their CTA slots differently. `members` warps commit
  // groups; all `num_warps` warps that use the ring (members, and observers
  // that only wait, such as a producer warp) construct it once, before its
  // first use.
  commit_groups(uint32_t first_id, uint32_t cta, uint32_t members, uint32_t num_warps)
      : first_((first_id << 8) | cta)
      , members_(members)
      , slot_(0)
      , open_(0) {
    for (uint32_t i = 0; i < Depth; ++i) {
      open_ |= barrier_init(first_ + (i << 8), num_warps) << i;
    }
    init_ = open_;
    next_ = make_arrival(first_, members_, open_ & 1);
  }

  // Arrive once more on the open group, without closing it: for a ring whose
  // `members` counts more than one arrival per member warp.
  void commit_again() const {
    Engine::commit(next_);
  }

  // Close the group: every MMA this warp issued since its previous
  // commit_group. Does not block.
  void commit_group() {
    Engine::commit(next_);
    open_ ^= 1u << slot_;
    slot_ = (slot_ + 1 == Depth) ? 0 : slot_ + 1;
    next_ = make_arrival(first_ + (slot_ << 8), members_, (open_ >> slot_) & 1);
  }

  // Wait until at most N of this warp's committed groups have not read their
  // operands. Returns at once if fewer than N + 1 were committed.
  template <uint32_t N>
  void wait_group() const {
    static_assert(N < Depth, "wait_group<N>: the ring holds Depth groups");
    // The group committed N + 1 commits ago: its slot was toggled at that
    // commit, so its generation opened in the other phase. A slot never
    // committed waits on the completed initial generation.
    uint32_t i = slot_ + (Depth - 1 - N);
    i = (i >= Depth) ? i - Depth : i;
    barrier_wait(first_ + (i << 8), ((open_ >> i) & 1) ^ 1);
  }

  // Wait until group g (counted from 0) has read its operands, for any warp
  // that constructed the ring. Valid while g is one of the last Depth groups.
  void wait(uint32_t g) const {
    const uint32_t i = g % Depth;
    barrier_wait(first_ + (i << 8), ((init_ >> i) ^ (g / Depth)) & 1);
  }

private:
  uint32_t first_;   // barrier id of slot 0
  uint32_t members_; // arrivals per group
  uint32_t slot_;    // slot of the next group
  uint32_t open_;    // bit i: phase of slot i's open generation
  uint32_t init_;    // bit i: phase of slot i's first generation
  arrival next_;     // the next commit's operands, made ahead of the MMAs
};

namespace detail {

// A tensor-core register group (an accumulator, a register A fragment, a TMEM
// transfer) as the compiler's builtins take it: N float lanes, which the
// compiler allocates to an aligned group of N registers.
template <uint32_t N>
using reg_group_t = float __attribute__((ext_vector_type(N)));

// The group holding data[0 .. N-1].
template <uint32_t N, typename Array>
__attribute__((always_inline)) inline reg_group_t<N> to_reg_group(const Array &data) {
  reg_group_t<N> g;
#pragma unroll
  for (uint32_t i = 0; i < N; ++i) {
    g[i] = data[i];
  }
  return g;
}

// data[0 .. N-1] = the lanes of g.
template <uint32_t N, typename Array>
__attribute__((always_inline)) inline void from_reg_group(Array &data, reg_group_t<N> g) {
#pragma unroll
  for (uint32_t i = 0; i < N; ++i) {
    data[i] = g[i];
  }
}

// An XLEN-64 core packs two 32-bit fragment words per register (XB = 8): a
// dense WMMA or WGMMA fragment of N words takes N / 2 registers. Word 0 of a
// register is its bits 31:0, word 1 its bits 63:32.
inline constexpr bool tcu_packed_xlen = (__riscv_xlen == 64);

// The words of a packed fragment: N 32-bit words in N / 2 registers, word w in
// half w % 2 of register w / 2, which is the order the tensor core reads them
// in. data[w] reads and writes one word as a float, as an unpacked fragment's
// data[w] does.
template <uint32_t N>
struct packed_words {
  static_assert(N % 2 == 0, "a packed fragment has an even number of words");
  static constexpr uint32_t NREGS = N / 2;
  uint64_t reg[NREGS] = {};

  class word_ref {
  public:
    word_ref(uint64_t &r, uint32_t h)
        : r_(r)
        , h_(h) {}
    __attribute__((always_inline)) operator float() const {
      return __builtin_bit_cast(float, static_cast<uint32_t>(r_ >> (32 * h_)));
    }
    __attribute__((always_inline)) word_ref &operator=(float v) {
      uint64_t b = __builtin_bit_cast(uint32_t, v);
      r_ = h_ ? ((r_ & 0xffffffffull) | (b << 32)) : ((r_ & ~0xffffffffull) | b);
      return *this;
    }
    __attribute__((always_inline)) word_ref &operator=(const word_ref &o) {
      return *this = static_cast<float>(o);
    }
    __attribute__((always_inline)) word_ref &operator+=(float v) {
      return *this = static_cast<float>(*this) + v;
    }
    __attribute__((always_inline)) word_ref &operator-=(float v) {
      return *this = static_cast<float>(*this) - v;
    }
    __attribute__((always_inline)) word_ref &operator*=(float v) {
      return *this = static_cast<float>(*this) * v;
    }
    __attribute__((always_inline)) word_ref &operator/=(float v) {
      return *this = static_cast<float>(*this) / v;
    }

  private:
    uint64_t &r_;
    uint32_t h_;
  };

  __attribute__((always_inline)) word_ref operator[](uint32_t w) {
    return word_ref(reg[w / 2], w % 2);
  }
  __attribute__((always_inline)) float operator[](uint32_t w) const {
    return __builtin_bit_cast(float, static_cast<uint32_t>(reg[w / 2] >> (32 * (w % 2))));
  }
  static constexpr uint32_t size() { return N; }
};

// A packed register group as the compiler's XLEN-64 builtins take it.
template <uint32_t N>
using reg_group_p_t = uint64_t __attribute__((ext_vector_type(N)));

template <uint32_t N, uint32_t W>
__attribute__((always_inline)) inline reg_group_p_t<N> to_reg_group_p(const packed_words<W> &data) {
  static_assert(W == 2 * N, "group size mismatch");
  reg_group_p_t<N> g;
#pragma unroll
  for (uint32_t i = 0; i < N; ++i) {
    g[i] = data.reg[i];
  }
  return g;
}

template <uint32_t N, uint32_t W>
__attribute__((always_inline)) inline void from_reg_group_p(packed_words<W> &data, reg_group_p_t<N> g) {
  static_assert(W == 2 * N, "group size mismatch");
#pragma unroll
  for (uint32_t i = 0; i < N; ++i) {
    data.reg[i] = g[i];
  }
}

enum class frag_use_t { matrix_a,
                        matrix_b,
                        accumulator };

template <typename F, std::size_t... Is>
__attribute__((always_inline)) constexpr void unroll_for_impl(std::index_sequence<Is...>, F &&f) {
  (f(std::integral_constant<std::size_t, Is>{}), ...);
}

template <std::size_t N, typename F>
__attribute__((always_inline)) constexpr void unroll_for(F &&f) {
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
      auto src_u = *reinterpret_cast<const US *>(&src); // unsigned cast
      auto src_d = static_cast<UD>(src_u);              // zero-extend
      UD result_u(0);
      detail::unroll_for<count>([&](auto i) {
        result_u |= (src_d << (i * bits));
      });
      return *reinterpret_cast<const D *>(&result_u);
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
        auto src_u = *reinterpret_cast<const US *>(base); // unsigned cast
        auto src_d = static_cast<UD>(src_u);              // zero-extend
        result_u |= (src_d << (i * bits));
        base += ldm; // next row
      });
      return *reinterpret_cast<const D *>(&result_u);
    }
  }
};

template <typename D>
struct data_accessor_t<int4, D> {

  static __attribute__((always_inline)) D bit_fill(uint8_t src) {
    constexpr uint32_t count = sizeof(D);
    assert((src & 0xf0) == 0 && "src must be a 4-bit value");
    using UD = raw_unsigned_t<D>;
    uint8_t src_u8 = (src << 4) | src;    // pack 2 nibbles
    auto src_d = static_cast<UD>(src_u8); // zero-extend
    UD result_u(0);
    detail::unroll_for<count>([&](auto i) {
      result_u |= (src_d << (i * 8));
    });
    return *reinterpret_cast<const D *>(&result_u);
  }
};

template <typename D>
struct data_accessor_t<uint4, D> {

  static __attribute__((always_inline)) D bit_fill(uint8_t src) {
    constexpr uint32_t count = sizeof(D);
    assert((src & 0xf0) == 0 && "src must be a 4-bit value");
    using UD = raw_unsigned_t<D>;
    uint8_t src_u8 = (src << 4) | src;    // pack 2 nibbles
    auto src_d = static_cast<UD>(src_u8); // zero-extend
    UD result_u(0);
    detail::unroll_for<count>([&](auto i) {
      result_u |= (src_d << (i * 8));
    });
    return *reinterpret_cast<const D *>(&result_u);
  }
};

// vx_ldm/vx_stm fragment shapes; LDM_NONE marks a fragment without one
enum ldm_shape_t : int32_t {
  LDM_NONE = -1,
  LDM_A = VX_LDM_A,
  LDM_A_SP = VX_LDM_A_SP,
  LDM_B = VX_LDM_B,
  LDM_B_SP = VX_LDM_B_SP,
  LDM_C = VX_LDM_C,
  LDM_WG_C = VX_LDM_WG_C,
  LDM_AM = VX_LDM_AM,
  LDM_BM = VX_LDM_BM,
  LDM_AMH = VX_LDM_AM | VX_LDM_AM_HALF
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

#ifdef __VX_PACKED_LDM
  // Packed fragments (XLEN 64): NR registers of two fragment words each.
  template <uint32_t NR, uint32_t J, int32_t IMM>
  static __attribute__((always_inline)) void ldm_p(uint64_t (&v)[NR], const uintptr_t (&g)[J]) {
    vx_ldm_p<NR, J, IMM>(v, g);
  }

  template <uint32_t NR, uint32_t J, int32_t IMM>
  static __attribute__((always_inline)) void stm_p(const uint64_t (&v)[NR], const uintptr_t (&g)[J]) {
    vx_stm_p<NR, J, IMM>(v, g);
  }
#endif
};
#endif

// Whether vx_ldm/vx_stm can move packed fragments (the compiler has the RV64
// register-group builtins); otherwise packed fragments move with scalar
// loads and stores.
#ifdef __VX_PACKED_LDM
inline constexpr bool ldm_packed_available = true;
#else
inline constexpr bool ldm_packed_available = false;
#endif

// The immediate of a fragment access at byte offset off from the group: off
// folds in when it is a multiple of 8 and of the column span (the OR with
// the uops' column offsets is then an add).
template <int32_t off, uint32_t span>
inline constexpr bool ldm_folds = (off % 8 == 0) && (off % int32_t(span) == 0) && (off >= -2048) && (off <= 2040);
} // namespace detail

// The ldst_matrix flag of a context for this device: fragments move with
// vx_ldm/vx_stm where the device has them and the kernel can name their
// groups (see __VX_NO_PINNED_GROUPS in vx_intrinsics.h).
#if defined(VX_CFG_EXT_LDST_MATRIX_ENABLE) && !defined(__VX_NO_PINNED_GROUPS)
constexpr bool ldst_matrix_enabled = true;
#else
constexpr bool ldst_matrix_enabled = false;
#endif

// Hoist detail::frag_use_t into the enclosing tensor namespace
using detail::frag_use_t;
// Compile-time loop, e.g. over the K tiles of an unrolled K loop
using detail::unroll_for;

} // namespace tensor
} // namespace vortex
