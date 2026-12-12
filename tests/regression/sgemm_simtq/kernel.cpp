#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"
#if GEN
#if __riscv_xlen != 64
#error "GEN: the generated main loop takes its parameters as 64-bit register operands (XLEN 64)"
#endif
#include "sgemm_simt_gen.h"
#endif

constexpr uint32_t kWarpsM  = BM / WTM;
constexpr uint32_t kWarpsN  = BN / WTN;
constexpr uint32_t kThreads = kWarpsM * kWarpsN * 32;
constexpr uint32_t TM = IM * 4, TN = IN * 4;
constexpr uint32_t kPA    = BM + PAD;            // A tile pitch: [k][m], m contiguous
constexpr uint32_t kPB    = BN + PAD;            // B tile pitch: [k][n]
constexpr uint32_t kOffB  = BK * kPA;            // B's offset in a stage (floats)
constexpr uint32_t kStage = BK * (kPA + kPB);    // one stage (floats)
// Global loads: BK threads cover one row's K tile, one element each, so a pass
// of the CTA covers kRows rows (CUTLASS's PitchLinearStripminedThreadMap).
constexpr uint32_t kRows = kThreads / BK;
static_assert(kThreads % BK == 0 && BM % kRows == 0 && BN % kRows == 0, "global-load passes must tile the CTA");
constexpr uint32_t kItA = BM / kRows, kItB = BN / kRows;
static_assert(LM * LN == 32, "a warp is an LM x LN lane grid");

#define UNROLL _Pragma("unroll")

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t K   = arg->K;
  const uint32_t N   = arg->N;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid / 32, lane = tid % 32;
  const uint32_t warp_m = warp % kWarpsM, warp_n = warp / kWarpsM;
  // RowMajorInterleaved<ILV> lane grid
  const uint32_t lrow = (lane / (LN * ILV)) * ILV + lane % ILV;
  const uint32_t lcol = (lane % (LN * ILV)) / ILV;
  const uint32_t bar_id = get_local_group_id();
  const uint32_t bar_n  = kWarpsM * kWarpsN;

  auto smem_u = reinterpret_cast<uint32_t*>(__local_mem());
  auto smem_f = reinterpret_cast<const float*>(smem_u);

  // global-to-shared: element (row gr + i*kRows, k gk) of the K tile. Rows
  // 1 and 2 of each 4-row group trade places, so a 16-thread copy beat takes
  // rows 4p, 4p+2 (or 4p+1, 4p+3): at BK 8 its stores fall in 16 distinct
  // 8-byte bank words, where rows 2j, 2j+1 would share each word.
  static_assert(kRows % 4 == 0, "copy rows come in groups of 4");
  const uint32_t gk = tid % BK, grow = tid / BK;
  const uint32_t gr = (grow & ~3u) | ((grow & 1) << 1) | ((grow >> 1) & 1);
  auto gA = reinterpret_cast<const uint32_t*>(arg->A_addr) + size_t(blockIdx.y * BM + gr) * K + gk;
  auto gB = reinterpret_cast<const uint32_t*>(arg->B_addr) + size_t(blockIdx.x * BN + gr) * K + gk;
  const size_t gstep = size_t(kRows) * K;
  uint32_t* sA = smem_u + gk * kPA + gr;
  uint32_t* sB = smem_u + kOffB + gk * kPB + gr;
  // this lane's fragment columns in a stage
  const float* fA = smem_f + warp_m * WTM + lrow * 4;
  const float* fB = smem_f + kOffB + warp_n * WTN + lcol * 4;

  // staged in integer registers: the values only pass through
  uint32_t ra[kItA], rb[kItB];
  auto ldg = [&]() __attribute__((always_inline)) {
    UNROLL for (uint32_t i = 0; i < kItA; ++i) ra[i] = gA[i * gstep];
    UNROLL for (uint32_t i = 0; i < kItB; ++i) rb[i] = gB[i * gstep];
    gA += BK;
    gB += BK;
  };
  auto sts = [&](uint32_t st) __attribute__((always_inline)) {
    UNROLL for (uint32_t i = 0; i < kItA; ++i) sA[st + i * kRows] = ra[i];
    UNROLL for (uint32_t i = 0; i < kItB; ++i) sB[st + i * kRows] = rb[i];
  };

  float acc[TM][TN];
  UNROLL for (uint32_t m = 0; m < TM; ++m)
    UNROLL for (uint32_t n = 0; n < TN; ++n)
      acc[m][n] = 0.0f;

  constexpr uint32_t NB = FDB ? 2 : 1;
  float fa[NB][TM], fb[NB][TN];
  // a k row's fragments: sa, sb point at this lane's first column of the row
  auto lds = [&](uint32_t buf, const volatile float* sa, const volatile float* sb) __attribute__((always_inline)) {
    UNROLL for (uint32_t i = 0; i < IM; ++i)
      UNROLL for (uint32_t e = 0; e < 4; ++e)
        fa[buf][i * 4 + e] = sa[i * LM * 4 + e];
    UNROLL for (uint32_t j = 0; j < IN; ++j)
      UNROLL for (uint32_t e = 0; e < 4; ++e)
        fb[buf][j * 4 + e] = sb[j * LN * 4 + e];
  };
  // contracted to fmadd.s (__builtin_fmaf is a libcall under math-errno)
  auto mma = [&](uint32_t buf) __attribute__((always_inline)) {
    _Pragma("clang fp contract(fast)")
    UNROLL for (uint32_t m = 0; m < TM; ++m)
      UNROLL for (uint32_t n = 0; n < TN; ++n)
        acc[m][n] += fa[buf][m] * fb[buf][n];
  };

#if GEN
  {
    // hand-scheduled main loop: its accumulators land in the shared-memory C tile
    const uintptr_t sm = reinterpret_cast<uintptr_t>(smem_u);
    gen_params_t prm;
    prm.fa = reinterpret_cast<uintptr_t>(fA);
    prm.fb = reinterpret_cast<uintptr_t>(fB);
    prm.sa = reinterpret_cast<uintptr_t>(sA);
    prm.sb = reinterpret_cast<uintptr_t>(sB);
    prm.ga = reinterpret_cast<uintptr_t>(gA);
    prm.gb = reinterpret_cast<uintptr_t>(gB);
    prm.gstep = gstep * 4;
    prm.bar_id = bar_id;
    prm.bar_n = bar_n;
    prm.npairs = (K / BK) / GEN_TILES_PER_ITER;
    prm.cs = sm + ((warp_m * WTM + lrow * 4) * GEN_CP + warp_n * WTN + lcol * 4) * 4;
    gen_mainloop(prm);
    // The main loop's block holds most registers, so a value live across it is
    // spilled to the stack. The epilogue therefore takes the barrier id from the
    // block's operand, reads the CTA's constant CSRs again and its arguments from
    // memory, and keeps only the argument pointer live across the block.
    vx_barrier(prm.bar_id, bar_n);
    const uint32_t e_tid = csr_read(VX_CSR_CTA_THREAD_ID_X);
    const uint32_t e_bx  = csr_read(VX_CSR_CTA_BLOCK_ID_X);
    const uint32_t e_by  = csr_read(VX_CSR_CTA_BLOCK_ID_Y);
    const uint32_t e_N   = arg->N;
    const float alpha = arg->alpha;
    auto C = reinterpret_cast<float*>(arg->C_addr);
    auto cs = reinterpret_cast<const float*>(csr_read(VX_CSR_CTA_LMEM_ADDR));
    for (uint32_t idx = e_tid; idx < BM * BN; idx += kThreads) {
      uint32_t r = idx / BN, c = idx % BN;
      C[size_t(e_by * BM + r) * e_N + e_bx * BN + c] = alpha * cs[r * GEN_CP + c];
    }
    return;
  }
#endif
  const uint32_t NT = K / BK;
  // read and write stages, swapped at each K tile's barrier
  const float* rA = fA;
  const float* rB = fB;
  uint32_t wr = kStage;
  ldg();
  sts(0);
  vx_barrier(bar_id, bar_n);
  if (FDB) lds(0, rA, rB);

  for (uint32_t kt = 0; kt < NT; ++kt) {
    UNROLL for (uint32_t kk = 0; kk < BK; ++kk) {
      if (!FDB) lds(0, rA + kk * kPA, rB + kk * kPB);
      if (kk == BK - 1) {
        if (kt + 1 < NT) sts(wr);
        vx_barrier(bar_id, bar_n);
        int32_t d = (wr == 0) ? -int32_t(kStage) : int32_t(kStage);
        rA += d;
        rB += d;
        wr = kStage - wr;
      }
      if (FDB) {
        uint32_t nk = (kk + 1) % BK;
        lds((kk + 1) % 2, rA + nk * kPA, rB + nk * kPB);
      }
      if (kk == 0 && kt + 1 < NT) ldg();  // the next K tile, stored at kk = BK - 1
      mma(FDB ? kk % 2 : 0);
      // keeps each k's fragment loads in their k step: unconstrained, the
      // scheduler hoists a whole K tile's loads and spills them to the stack
      __asm__ volatile("" ::: "memory");
    }
  }

  const float alpha = arg->alpha;
  auto C = reinterpret_cast<float*>(arg->C_addr);
  const uint32_t row0 = blockIdx.y * BM + warp_m * WTM + lrow * 4;
  const uint32_t col0 = blockIdx.x * BN;
#if EPI
  // CUTLASS's SIMT epilogue: one accumulator row per pass goes through shared
  // memory, then the CTA writes those rows to global memory in row order.
  constexpr uint32_t kSlots = kWarpsM * LM;  // rows per pass
  float* cs = reinterpret_cast<float*>(smem_u);
  const uint32_t slot = warp_m * LM + lrow;
  vx_barrier(bar_id, bar_n);
  UNROLL for (uint32_t r = 0; r < TM; ++r) {
    UNROLL for (uint32_t j = 0; j < IN; ++j)
      UNROLL for (uint32_t e = 0; e < 4; ++e)
        cs[slot * BN + warp_n * WTN + j * LN * 4 + lcol * 4 + e] = acc[r][j * 4 + e];
    vx_barrier(bar_id, bar_n);
    const uint32_t mo = (r / 4) * LM * 4 + r % 4;
    UNROLL for (uint32_t q = 0; q < (kSlots * BN + kThreads - 1) / kThreads; ++q) {
      uint32_t idx = tid + q * kThreads;
      if ((kSlots * BN) % kThreads == 0 || idx < kSlots * BN) {
        uint32_t s = idx / BN, n = idx % BN;
        uint32_t grow = blockIdx.y * BM + (s / LM) * WTM + mo + (s % LM) * 4;
        C[size_t(grow) * N + col0 + n] = alpha * cs[idx];
      }
    }
    vx_barrier(bar_id, bar_n);
  }
#else
  UNROLL for (uint32_t i = 0; i < IM; ++i)
    UNROLL for (uint32_t e = 0; e < 4; ++e) {
      float* crow = C + size_t(row0 + i * LM * 4 + e) * N + col0 + warp_n * WTN + lcol * 4;
      UNROLL for (uint32_t j = 0; j < IN; ++j)
        UNROLL for (uint32_t f = 0; f < 4; ++f)
          crow[j * LN * 4 + f] = alpha * acc[i * 4 + e][j * 4 + f];
    }
#endif
  (void)row0;
}
