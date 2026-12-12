#include "common.h"
#include <vx_spawn2.h>
#include <vx_tensor.h>
#include <vx_intrinsics.h>

namespace vt = vortex::tensor;
using ctx = vt::wmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, false, 8, 0, vt::ldst_matrix_enabled>;

#ifdef WM
constexpr uint32_t kThreads   = WM * WN * VX_CFG_NUM_THREADS;
constexpr uint32_t kCtaM      = WM * ctx::tileM;
constexpr uint32_t kCtaN      = WN * ctx::tileN;
constexpr uint32_t kBK        = KT * ctx::tileK;
constexpr uint32_t kLD        = kBK + PAD;                         // smem row pitch
constexpr uint32_t kStage     = (kCtaM + kCtaN) * kLD;
constexpr uint32_t kVec       = sizeof(uint64_t) / sizeof(ctx::input_t);
constexpr uint32_t kRowChunks = kBK / kVec;                       // 8 B chunks per row
constexpr uint32_t kRowStep   = kThreads / kRowChunks;            // rows one pass covers
constexpr uint32_t kLoadsA    = kCtaM / kRowStep;
constexpr uint32_t kLoadsB    = kCtaN / kRowStep;
static_assert(kThreads % kRowChunks == 0, "a pass must cover whole rows");
static_assert(kCtaM % kRowStep == 0 && kCtaN % kRowStep == 0, "rows must split evenly over the passes");
static_assert((kLD * sizeof(ctx::input_t)) % 8 == 0, "row pitch must keep the 8 B copies aligned");

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto pA = reinterpret_cast<const ctx::input_t *>(arg->A_addr);
  auto pB = reinterpret_cast<const ctx::input_t *>(arg->B_addr);
  auto pC = reinterpret_cast<ctx::output_t *>(arg->C_addr);
  const uint32_t N = arg->N;
  const uint32_t K = arg->K;

  const uint32_t tid  = threadIdx.x;
  const uint32_t warp = tid / VX_CFG_NUM_THREADS;
  const uint32_t wm   = warp % WM;
  const uint32_t wn   = warp / WM;
  const uint32_t tile_row = blockIdx.y * kCtaM;
  const uint32_t tile_col = blockIdx.x * kCtaN;
  const uint32_t steps = K / kBK;  // even (host check)

  ctx::fragment_acc fragC;
  ctx::fragment_a fragA;
  ctx::fragment_b fragB;
  ctx::fill_fragment(fragC, 0);

  auto smem = reinterpret_cast<ctx::input_t *>(__local_mem());

  // This thread's 8 B chunk: column c of rows r0, r0 + kRowStep, ...; A rows
  // first, then B's (B is N x K, K-contiguous, as A).
  const uint32_t r0 = tid / kRowChunks;
  const uint32_t c  = (tid % kRowChunks) * kVec;
  const ctx::input_t* gA = pA + size_t(tile_row + r0) * K + c;
  intptr_t gBA = reinterpret_cast<intptr_t>(pB + size_t(tile_col + r0) * K + c)
               - reinterpret_cast<intptr_t>(gA);
  uintptr_t gstep = uintptr_t(kRowStep) * K * sizeof(ctx::input_t);
  const uint32_t sA = (r0 * kLD + c) * sizeof(ctx::input_t);
  uintptr_t sstep = kRowStep * kLD * sizeof(ctx::input_t);
  uint64_t ra[kLoadsA], rb[kLoadsB];

  const size_t a_lane_off = ctx::lane_offset<ctx::fragment_a>(kLD);
  const size_t b_lane_off = ctx::lane_offset<ctx::fragment_b, vt::col_major>(kLD);
  const uint32_t a_warp = wm * ctx::tileM * kLD;
  const uint32_t b_warp = (kCtaM + wn * ctx::tileN) * kLD;

  // The main loop runs two K blocks per iteration, one per stage, so each half
  // has fixed stage addresses; the A and B global row pointers are induction
  // variables of their own, and the row addresses advance by an add the
  // compiler cannot hoist: kept as per-row invariants they would not fit the
  // integer registers and spill.
  uintptr_t pa = reinterpret_cast<uintptr_t>(gA);
  uintptr_t pb = reinterpret_cast<uintptr_t>(gA) + gBA;
  const uintptr_t sbase = reinterpret_cast<uintptr_t>(smem);
  constexpr uintptr_t kStB = uintptr_t(kStage) * sizeof(ctx::input_t);
  constexpr uintptr_t kKB = uintptr_t(kBK) * sizeof(ctx::input_t);
  const uintptr_t sw0 = sbase + sA, sw1 = sbase + sA + kStB;
  auto load = [&]() __attribute__((always_inline)) {
    uintptr_t p = pa, q = pb;
    #pragma unroll
    for (uint32_t j = 0; j < kLoadsA; ++j) {
      if (j) __asm__("add %0, %0, %1" : "+r"(p) : "r"(gstep));
      ra[j] = *reinterpret_cast<const uint64_t*>(p);
    }
    #pragma unroll
    for (uint32_t j = 0; j < kLoadsB; ++j) {
      if (j) __asm__("add %0, %0, %1" : "+r"(q) : "r"(gstep));
      rb[j] = *reinterpret_cast<const uint64_t*>(q);
    }
  };
  auto store = [&](uintptr_t st) __attribute__((always_inline)) {
    uintptr_t p = st ? sw1 : sw0;
    #pragma unroll
    for (uint32_t j = 0; j < kLoadsA; ++j) {
      if (j) __asm__("add %0, %0, %1" : "+r"(p) : "r"(sstep));
      *reinterpret_cast<uint64_t*>(p) = ra[j];
    }
    #pragma unroll
    for (uint32_t j = 0; j < kLoadsB; ++j) {
      __asm__("add %0, %0, %1" : "+r"(p) : "r"(sstep));
      *reinterpret_cast<uint64_t*>(p) = rb[j];
    }
  };
  auto compute = [&](uintptr_t st) __attribute__((always_inline)) {
    auto cur = reinterpret_cast<const ctx::input_t*>(sbase + st);
    vt::unroll_for<KT>([&](auto kt) __attribute__((always_inline)) {
      constexpr int32_t k_off = decltype(kt)::value * ctx::tileK;
      ctx::load_matrix_sync<vt::row_major, k_off>(fragA, cur + a_warp, kLD, a_lane_off);
      ctx::load_matrix_sync<vt::col_major, k_off>(fragB, cur + b_warp, kLD, b_lane_off);
      ctx::mma_sync(fragC, fragA, fragB, fragC);
    });
  };
  // one stage with a next K block: fetch it, compute, store it, sync
  auto step = [&](uintptr_t cur, uintptr_t nxt) __attribute__((always_inline)) {
    __asm__("addi %0, %0, %1" : "+r"(pa) : "i"(kKB));
    __asm__("addi %0, %0, %1" : "+r"(pb) : "i"(kKB));
    load();
    compute(cur);
    store(nxt);
    __syncthreads();
  };
  load();
  store(0);
  __syncthreads();
  // pairs of stages, the last pair peeled (no fetch on its last)
  for (uint32_t s = 2; s < steps; s += 2) {
    step(0, kStB);
    step(kStB, 0);
  }
  step(0, kStB);
  compute(kStB);

  // each warp stores its tile
  auto store_tile = [&]() {
    auto pT = pC + size_t(tile_row + wm * ctx::tileM) * N + tile_col + wn * ctx::tileN;
    ctx::store_matrix_sync(pT, fragC, N);
  };
  store_tile();
}
#else
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto pA = reinterpret_cast<ctx::input_t *>(arg->A_addr);
  auto pB = reinterpret_cast<ctx::input_t *>(arg->B_addr);
  auto pC = reinterpret_cast<ctx::output_t *>(arg->C_addr);

  size_t N = arg->N;
  size_t K = arg->K;
  uint32_t cta_M = arg->cta_M;

  uint32_t tid = threadIdx.x;
  uint32_t num_threads = blockDim.x; // num_warps * VX_CFG_NUM_THREADS
  uint32_t warp_rank = tid / VX_CFG_NUM_THREADS;

  size_t tile_row = blockIdx.y * cta_M;
  size_t tile_col = blockIdx.x * ctx::tileN;

  // Two shared-memory stages, each A [cta_M x tileK] row-major then
  // B [tileK x tileN] col-major: the next K tile is copied into one while the
  // warps compute on the other, so each K step needs a single barrier.
  uint32_t a_size = cta_M * ctx::tileK;
  uint32_t b_size = ctx::tileK * ctx::tileN;
  auto smem = reinterpret_cast<ctx::input_t *>(__local_mem());

  auto load_stage = [&](size_t k, ctx::input_t* A_smem) __attribute__((always_inline)) {
    // Cooperatively load A tile [cta_M x tileK] from DRAM (row-major).
    for (size_t i = 0; i < a_size; i += num_threads) {
      size_t idx = i + tid;
      size_t r = idx / ctx::tileK;
      size_t c = idx % ctx::tileK;
      A_smem[r * ctx::tileK + c] = pA[(tile_row + r) * K + (k + c)];
    }
    // Cooperatively load B tile [tileK x tileN] from DRAM (col-major source)
    // and keep it col-major in shared memory: K-contiguous, each B fragment
    // register is one word rather than a gather across K rows.
    auto B_smem = A_smem + a_size;
    for (size_t i = 0; i < b_size; i += num_threads) {
      size_t idx = i + tid;
      size_t c = idx / ctx::tileK;
      size_t r = idx % ctx::tileK;
      B_smem[c * ctx::tileK + r] = pB[(tile_col + c) * K + (k + r)];
    }
  };

  ctx::fragment_a   fragA;
  ctx::fragment_b   fragB;
  ctx::fragment_acc fragC;
  ctx::fill_fragment(fragC, 0);

  size_t a_lane_off = ctx::lane_offset<ctx::fragment_a>(ctx::tileK);
  size_t b_lane_off = ctx::lane_offset<ctx::fragment_b, vt::col_major>(ctx::tileK);

  // One K step: copy the next tile into the other stage, which was last read
  // before the previous barrier, while computing on this one.
  auto step = [&](size_t k, ctx::input_t* A_smem, ctx::input_t* next) __attribute__((always_inline)) {
    if (k + ctx::tileK < K) {
      load_stage(k + ctx::tileK, next);
    }
    // Per-warp WMMA from shared memory.
    auto A_warp = A_smem + warp_rank * ctx::tileM * ctx::tileK;
    ctx::load_matrix_sync(fragA, A_warp, ctx::tileK, a_lane_off);
    ctx::load_matrix_sync<vt::col_major>(fragB, A_smem + a_size, ctx::tileK, b_lane_off);
    ctx::mma_sync(fragC, fragA, fragB, fragC);
    __syncthreads();
  };

  auto stage0 = smem;
  auto stage1 = smem + (a_size + b_size);
  load_stage(0, stage0);
  __syncthreads();

  // Two K steps per iteration, one per stage, so each stage's address is fixed
  // in the loop body rather than selected by a running index.
#if KUNROLL > 1
#pragma unroll KUNROLL
#endif
  for (size_t k = 0; k < K; k += 2 * ctx::tileK) {
    step(k, stage0, stage1);
    if (k + ctx::tileK < K) {
      step(k + ctx::tileK, stage1, stage0);
    }
  }

  // Each warp stores its (tileM x tileN) output tile.
  auto pTileC = pC + (tile_row + warp_rank * ctx::tileM) * N + tile_col;
  ctx::store_matrix_sync(pTileC, fragC, N);
}
#endif
