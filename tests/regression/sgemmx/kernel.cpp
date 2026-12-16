#include "common.h"
#include <vx_intrinsics.h>
#include <vx_spawn2.h>

// C = alpha * A * B + beta * C; A is M x K, B K x N, C M x N, all row-major.
// A CTA computes a BM x BN tile through two shared-memory stages of BK-deep K
// tiles: while it computes on one stage, its threads load the next K tile into
// registers and store it into the other, with one barrier per tile. A is stored
// transposed ([k][m]); padded rows keep the copies and the fragment loads off
// each other's banks. A warp is an LM x LN grid of lanes (rows interleaved by
// ILV); each lane computes a 4 x 4 tile from 4 + 4 fragments, double-buffered
// in registers so the next k's loads overlap this k's FMAs. A lane's row m is
// lrow * AL + m * AE of the warp tile (columns alike): adjacent rows for quad
// fragment loads, else LM rows apart so a warp's scalar loads take adjacent words.

constexpr uint32_t BM = SGX_BM, BN = SGX_BN, BK = SGX_BK;
constexpr uint32_t PA = SGX_PA, PB = SGX_PB;
constexpr uint32_t LM = SGX_LM, LN = SGX_LN, ILV = SGX_ILV;
constexpr uint32_t WTM = 4 * LM, WTN = 4 * LN;
constexpr uint32_t AL = SGX_AL, AE = SGX_AE, BL = SGX_BL, BE = SGX_BE;
constexpr uint32_t kWarps = SGX_WARPS_M * SGX_WARPS_N;
constexpr uint32_t kOffB = BK * PA; // B's offset in a stage (elements)

#define UNROLL _Pragma("unroll")

// the copies move elements through integer registers, as the generated loop
// does, which leaves the FP registers to the accumulators and fragments
template <int S>
struct bits_of;
template <>
struct bits_of<4> {
  using type = uint32_t;
};
template <>
struct bits_of<8> {
  using type = uint64_t;
};
using bits_t = bits_of<sizeof(TYPE)>::type;

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t K = arg->K;
  const uint32_t N = arg->N;
  const uint32_t tid = threadIdx.x;
  const uint32_t bx = blockIdx.x;
  const uint32_t by = blockIdx.y;
  const uint32_t warp = tid / (LM * LN), lane = tid % (LM * LN);
  const uint32_t warp_m = warp % SGX_WARPS_M, warp_n = warp / SGX_WARPS_M;
  const uint32_t lrow = (lane / (LN * ILV)) * ILV + lane % ILV;
  const uint32_t lcol = (lane % (LN * ILV)) / ILV;
  const uint32_t bar_id = get_local_group_id();

  auto smem = reinterpret_cast<TYPE *>(__local_mem());
  auto A = reinterpret_cast<const TYPE *>(arg->A_addr);
  auto B = reinterpret_cast<const TYPE *>(arg->B_addr);
  TYPE acc[4][4];

#if SGX_GEN
  {
    // A: TPRA threads per tile row, at k = ac, ac + TPRA, ...; B: TPRB threads
    // per k row, in chunks of V elements TPRB * V apart
    const uint32_t ar = SGX_AROW(tid / SGX_TPRA), ac = tid % SGX_TPRA;
    const uint32_t br = tid / SGX_TPRB, bc = (tid % SGX_TPRB) * SGX_V;
    sgx_params_t p;
    p.fa = reinterpret_cast<uintptr_t>(smem + warp_m * WTM + lrow * AL);
    p.fb = reinterpret_cast<uintptr_t>(smem + kOffB + warp_n * WTN + lcol * BL);
    p.sa = reinterpret_cast<uintptr_t>(smem + ac * PA + ar);
    p.sb = reinterpret_cast<uintptr_t>(smem + kOffB + br * PB + bc);
    p.ga = reinterpret_cast<uintptr_t>(A + size_t(by * BM + ar) * K + ac);
    p.gb = reinterpret_cast<uintptr_t>(B + size_t(br) * N + bx * BN + bc);
    p.btile = uintptr_t(BK) * N * sizeof(TYPE);
    p.bar_id = bar_id;
    p.bar_n = kWarps;
    p.cnt = K / (2 * BK) - 1;
    sgx_mainloop(p, acc);
  }
#else
  {
    // the same two-stage pipeline in C++, for any TYPE
    constexpr uint32_t kThreads = SGX_THREADS;
    constexpr uint32_t kStage = SGX_STAGE;
#if SGX_COPY_MAP
    // the generated loop's copy map, one element (not a chunk) at a time
    constexpr uint32_t kEA = BM * BK / kThreads, kEB = BK * BN / kThreads;
    constexpr uint32_t TPRA = SGX_TPRA, TPRB = SGX_TPRB;
    const uint32_t ar = SGX_AROW(tid / TPRA), ac = tid % TPRA;
    const uint32_t br = tid / TPRB, bc = tid % TPRB;
    auto ga = reinterpret_cast<const bits_t *>(A + size_t(by * BM + ar) * K + ac);
    auto gb = reinterpret_cast<const bits_t *>(B + size_t(br) * N + bx * BN + bc);
    bits_t ra[kEA], rb[kEB];
    auto ldg = [&](uint32_t kt) __attribute__((always_inline)) {
      UNROLL for (uint32_t c = 0; c < kEA; ++c) {
        ra[c] = ga[kt * BK + c * TPRA];
      }
      UNROLL for (uint32_t c = 0; c < kEB; ++c) {
        rb[c] = gb[size_t(kt * BK) * N + c * TPRB];
      }
    };
    auto sts = [&](uint32_t st) __attribute__((always_inline)) {
      auto s = reinterpret_cast<bits_t *>(smem + st * kStage);
      UNROLL for (uint32_t c = 0; c < kEA; ++c) {
        s[(ac + c * TPRA) * PA + ar] = ra[c];
      }
      UNROLL for (uint32_t c = 0; c < kEB; ++c) {
        s[kOffB + br * PB + bc + c * TPRB] = rb[c];
      }
    };
#else
    // element i of the thread's share of a tile is idx = tid + i * kThreads in
    // row-major tile order
    constexpr uint32_t kEA = (BM * BK + kThreads - 1) / kThreads;
    constexpr uint32_t kEB = (BK * BN + kThreads - 1) / kThreads;
    auto gA = reinterpret_cast<const bits_t *>(A);
    auto gB = reinterpret_cast<const bits_t *>(B);
    bits_t ra[kEA], rb[kEB];
    auto ldg = [&](uint32_t kt) __attribute__((always_inline)) {
      UNROLL for (uint32_t i = 0; i < kEA; ++i) {
        uint32_t idx = tid + i * kThreads;
        if ((BM * BK) % kThreads == 0 || idx < BM * BK) {
          ra[i] = gA[size_t(by * BM + idx / BK) * K + kt * BK + idx % BK];
        }
      }
      UNROLL for (uint32_t i = 0; i < kEB; ++i) {
        uint32_t idx = tid + i * kThreads;
        if ((BK * BN) % kThreads == 0 || idx < BK * BN) {
          rb[i] = gB[size_t(kt * BK + idx / BN) * N + bx * BN + idx % BN];
        }
      }
    };
    auto sts = [&](uint32_t st) __attribute__((always_inline)) {
      auto s = reinterpret_cast<bits_t *>(smem + st * kStage);
      UNROLL for (uint32_t i = 0; i < kEA; ++i) {
        uint32_t idx = tid + i * kThreads;
        if ((BM * BK) % kThreads == 0 || idx < BM * BK) {
          s[(idx % BK) * PA + idx / BK] = ra[i];
        }
      }
      UNROLL for (uint32_t i = 0; i < kEB; ++i) {
        uint32_t idx = tid + i * kThreads;
        if ((BK * BN) % kThreads == 0 || idx < BK * BN) {
          s[kOffB + (idx / BN) * PB + idx % BN] = rb[i];
        }
      }
    };
#endif
    TYPE fa[2][4], fb[2][4];
    auto lds = [&](uint32_t buf, uint32_t st, uint32_t k) __attribute__((always_inline)) {
      const volatile TYPE *sa = smem + st * kStage + k * PA + warp_m * WTM + lrow * AL;
      const volatile TYPE *sb = smem + st * kStage + kOffB + k * PB + warp_n * WTN + lcol * BL;
      UNROLL for (uint32_t e = 0; e < 4; ++e) {
        fa[buf][e] = sa[e * AE];
        fb[buf][e] = sb[e * BE];
      }
    };
    UNROLL for (uint32_t m = 0; m < 4; ++m) {
      UNROLL for (uint32_t n = 0; n < 4; ++n) {
        acc[m][n] = TYPE(0);
      }
    }
    const uint32_t num_tiles = K / BK;
    ldg(0);
    sts(0);
    vx_barrier(bar_id, kWarps);
    lds(0, 0, 0);
    for (uint32_t kt = 0; kt < num_tiles; ++kt) {
      const uint32_t st = kt & 1;
      if (kt + 1 < num_tiles) {
        ldg(kt + 1);
      }
      UNROLL for (uint32_t kk = 0; kk < BK; ++kk) {
        if (kk < BK - 1) {
          lds((kk + 1) % 2, st, kk + 1);
        } else if (kt + 1 < num_tiles) {
          sts(1 - st);
          vx_barrier(bar_id, kWarps);
          lds((kk + 1) % 2, 1 - st, 0);
        }
        UNROLL for (uint32_t m = 0; m < 4; ++m) {
          UNROLL for (uint32_t n = 0; n < 4; ++n) {
            acc[m][n] += fa[kk % 2][m] * fb[kk % 2][n];
          }
        }
        // keeps each k's fragment loads in their k step
        __asm__ volatile("" ::: "memory");
      }
    }
  }
#endif

  const TYPE alpha = arg->alpha;
  const TYPE beta = arg->beta;
  auto C = reinterpret_cast<TYPE *>(arg->C_addr);
  const uint32_t row0 = by * BM + warp_m * WTM + lrow * AL;
  const uint32_t col0 = bx * BN + warp_n * WTN + lcol * BL;
  // C is read only when beta is not zero
  if (beta != TYPE(0)) {
    UNROLL for (uint32_t m = 0; m < 4; ++m) {
      TYPE *crow = C + size_t(row0 + m * AE) * N + col0;
      UNROLL for (uint32_t n = 0; n < 4; ++n) {
        crow[n * BE] = alpha * acc[m][n] + beta * crow[n * BE];
      }
    }
  } else {
    UNROLL for (uint32_t m = 0; m < 4; ++m) {
      TYPE *crow = C + size_t(row0 + m * AE) * N + col0;
      UNROLL for (uint32_t n = 0; n < 4; ++n) {
        crow[n * BE] = alpha * acc[m][n];
      }
    }
  }
}
