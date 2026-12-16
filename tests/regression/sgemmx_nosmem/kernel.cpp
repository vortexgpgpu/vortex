#include "common.h"
#include <vx_intrinsics.h>
#include <vx_spawn2.h>

// C = alpha * A * B + beta * C with no shared memory. B K x N and C M x N
// row-major; A stored K-major by the host (At[k][m], row pitch M). Each lane
// computes a 4 x 4 tile of C from 4 + 4 fragments loaded from global memory
// (through the L1), double-buffered in registers so the next k's loads
// overlap this k's FMAs. A warp is an LM x LN grid of lanes; a lane's row m is
// lrow * AL + m * AE of the warp tile (columns alike): adjacent rows for quad
// fragment loads, else LM rows apart so a warp's scalar loads take adjacent
// words. A CTA is WARPS_M x WARPS_N warps, with no barrier. Names avoid the
// generator's knob names (WARPS, WARPS_M, UK, LM, QUAD, GEN), which may arrive
// as -D macros.

constexpr uint32_t kBM = SGN_BM, kBN = SGN_BN, kUK = SGN_UK;
constexpr uint32_t kLM = SGN_LM, kLN = SGN_LN;
constexpr uint32_t kWTM = 4 * kLM, kWTN = 4 * kLN;
constexpr uint32_t kAL = SGN_AL, kAE = SGN_AE, kBL = SGN_BL, kBE = SGN_BE;

#define UNROLL _Pragma("unroll")

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t M = arg->M;
  const uint32_t N = arg->N;
  const uint32_t K = arg->K;
  const uint32_t tid = threadIdx.x;
  const uint32_t bx = blockIdx.x;
  const uint32_t by = blockIdx.y;
  const uint32_t warp = tid / (kLM * kLN), lane = tid % (kLM * kLN);
  const uint32_t warp_m = warp % SGN_WARPS_M, warp_n = warp / SGN_WARPS_M;
  const uint32_t lrow = lane / kLN, lcol = lane % kLN;
  const uint32_t row0 = by * kBM + warp_m * kWTM + lrow * kAL;
  const uint32_t col0 = bx * kBN + warp_n * kWTN + lcol * kBL;

  auto A = reinterpret_cast<const TYPE *>(arg->A_addr);
  auto B = reinterpret_cast<const TYPE *>(arg->B_addr);
  TYPE acc[4][4];
  (void)M;

#if SGN_GEN
  {
    sgn_params_t p;
    p.pa = reinterpret_cast<uintptr_t>(A + row0);
    p.na = uintptr_t(M) * sizeof(TYPE);
    p.pb = reinterpret_cast<uintptr_t>(B + col0);
    p.nb = uintptr_t(N) * sizeof(TYPE);
    // B's pointer after the last full loop iteration (the prologue loads k = 0 and steps to k = 1; each iteration steps UK rows)
    p.pend = p.pb + uintptr_t(K - kUK + 1) * N * sizeof(TYPE);
    sgn_mainloop(p, acc);
  }
#else
  {
    // the same double-buffered loop in C++ (compiler-allocated), for any TYPE
    TYPE fa[2][4], fb[2][4];
    auto lds = [&](uint32_t buf, uint32_t k) __attribute__((always_inline)) {
      UNROLL for (uint32_t e = 0; e < 4; ++e) {
        fa[buf][e] = A[size_t(k) * M + row0 + e * kAE];
        fb[buf][e] = B[size_t(k) * N + col0 + e * kBE];
      }
    };
    UNROLL for (uint32_t m = 0; m < 4; ++m) {
      UNROLL for (uint32_t n = 0; n < 4; ++n) {
        acc[m][n] = TYPE(0);
      }
    }
    lds(0, 0);
    for (uint32_t k0 = 0; k0 < K; k0 += kUK) {
      UNROLL for (uint32_t kk = 0; kk < kUK; ++kk) {
        if (k0 + kk + 1 < K) {
          lds((kk + 1) % 2, k0 + kk + 1);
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
  // C is read only when beta is not zero
  if (beta != TYPE(0)) {
    UNROLL for (uint32_t m = 0; m < 4; ++m) {
      TYPE *crow = C + size_t(row0 + m * kAE) * N + col0;
      UNROLL for (uint32_t n = 0; n < 4; ++n) {
        crow[n * kBE] = alpha * acc[m][n] + beta * crow[n * kBE];
      }
    }
  } else {
    UNROLL for (uint32_t m = 0; m < 4; ++m) {
      TYPE *crow = C + size_t(row0 + m * kAE) * N + col0;
      UNROLL for (uint32_t n = 0; n < 4; ++n) {
        crow[n * kBE] = alpha * acc[m][n];
      }
    }
  }
}
