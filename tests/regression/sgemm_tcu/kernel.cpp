#include "common.h"
#include <vx_spawn2.h>
#include <vx_tensor.h>
#include <vx_intrinsics.h>
#include <type_traits>

namespace vt = vortex::tensor;
using ctx = vt::wmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, SPARSE != 0, 8, 0, vt::ldst_matrix_enabled>;

constexpr bool kSparse = SPARSE != 0;
constexpr bool kMX = ctx::input_is_mx;
// nvfp4 and lnsf4 scale the result by the product of the per-tensor scales
constexpr bool kTensorScale = std::is_same<vt::ITYPE, vt::nvfp4>::value || std::is_same<vt::ITYPE, vt::lnsf4>::value;

static_assert(ctx::tileM == sgemm_tile::cfg::tileM && ctx::tileN == sgemm_tile::cfg::tileN
              && ctx::tileK == sgemm_tile::cfg::tileK, "common.h tiles on the context's WMMA tile");
constexpr uint32_t kThreads   = kWM * kWN * VX_CFG_NUM_THREADS;
constexpr uint32_t kCtaM      = kWM * kTM * ctx::tileM;
constexpr uint32_t kCtaN      = kWN * kTN * ctx::tileN;
constexpr uint32_t kBK        = kKT * ctx::tileK;
constexpr uint32_t kAK        = kSparse ? kBK / 2 : kBK;           // A elements per staged row
constexpr uint32_t kLDA       = kAK + PAD;                         // smem row pitches
constexpr uint32_t kLD        = kBK + PAD;
constexpr uint32_t kStageA    = kCtaM * kLDA;
constexpr uint32_t kStage     = kStageA + kCtaN * kLD;
// The stage copy moves kCB bytes per thread and access. Without the wide loads
// and stores it moves 8 B through integer registers (a pair at XLEN 32) and
// holds the next K block in them while the warps compute. With them
// (VX_CFG_EXT_LDST_WIDE_ENABLE) it moves 16 B through an FP register quad, or
// 8 B through a pair where a quad would not stay aligned or the copies would
// not fit; the FP registers hold the fragments during the MMAs, so the copy
// follows them: at 128^3, 8 x 8 threads, it takes 10% fewer cycles than the
// integer copy (SimX, 2026-12-21). A sparse A row is half a B row, so A's
// threads cover twice B's rows per pass.
// copies of an operand's rows (k elements each, ld apart) per thread and
// stage at cb bytes each, 0 if they do not split evenly
constexpr uint32_t op_copies(uint32_t rows, uint32_t k, uint32_t ld, uint32_t cb) {
  const uint32_t row_bytes = k * sizeof(ctx::input_t);
  return ((ld * sizeof(ctx::input_t)) % cb != 0 || row_bytes % cb != 0 || kThreads % (row_bytes / cb) != 0
          || rows % (kThreads / (row_bytes / cb)) != 0)
           ? 0 : rows / (kThreads / (row_bytes / cb));
}
constexpr uint32_t copies(uint32_t cb) {
  return (op_copies(kCtaM, kAK, kLDA, cb) && op_copies(kCtaN, kBK, kLD, cb))
           ? op_copies(kCtaM, kAK, kLDA, cb) + op_copies(kCtaN, kBK, kLD, cb) : 0;
}
// FP register groups above the accumulator (f0-f7): 6 quads or 12 pairs; a
// copy that fits neither goes through the integer registers
#ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
constexpr uint32_t kWideCB = (copies(16) && copies(16) <= 6) ? 16 : (copies(8) && copies(8) <= 12) ? 8 : 0;
#else
constexpr uint32_t kWideCB = 0;
#endif
constexpr bool     kWide = kWideCB != 0;
constexpr uint32_t kCB   = kWide ? kWideCB : 8;
constexpr uint32_t kVec       = kCB / sizeof(ctx::input_t);
constexpr uint32_t kRowChunks = kBK / kVec;                       // kCB chunks per B row
constexpr uint32_t kRowStep   = kThreads / kRowChunks;            // B rows one pass covers
constexpr uint32_t kRowChunksA = kAK / kVec;
constexpr uint32_t kRowStepA  = kThreads / kRowChunksA;
constexpr uint32_t kLoadsA    = kCtaM / kRowStepA;
constexpr uint32_t kLoadsB    = kCtaN / kRowStep;
static_assert(kThreads % kRowChunks == 0 && kThreads % kRowChunksA == 0, "a pass must cover whole rows");
static_assert(kCtaM % kRowStepA == 0 && kCtaN % kRowStep == 0, "rows must split evenly over the passes");
static_assert((kLD * sizeof(ctx::input_t)) % kCB == 0 && (kLDA * sizeof(ctx::input_t)) % kCB == 0,
              "row pitches must keep the copies aligned");
// a pass moves A rows as far through A's global rows as B rows through B's
static_assert(kRowStepA * kAK == kRowStep * kBK, "A and B passes step alike in global memory");

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto pA = reinterpret_cast<const ctx::input_t *>(arg->A_addr);
  auto pB = reinterpret_cast<const ctx::input_t *>(arg->B_addr);
  auto pC = reinterpret_cast<ctx::output_t *>(arg->C_addr);
  const uint32_t N = arg->N;
  const uint32_t K = arg->K;

  const uint32_t tid  = threadIdx.x;
  const uint32_t warp = tid / VX_CFG_NUM_THREADS;
  const uint32_t wm   = warp % kWM;
  const uint32_t wn   = warp / kWM;
  const uint32_t tile_row = blockIdx.y * kCtaM;
  const uint32_t tile_col = blockIdx.x * kCtaN;
  const uint32_t steps = K / kBK;  // even (host check)

  ctx::fragment_acc fragC[kTM][kTN];
  ctx::fragment_a fragA[kTM];
  ctx::fragment_b fragB[kTN];
  vt::unroll_for<kTM * kTN>([&](auto t) __attribute__((always_inline)) {
    ctx::fill_fragment(fragC[t / kTN][t % kTN], 0);
  });

  auto smem = reinterpret_cast<ctx::input_t *>(__local_mem());

  // This thread's kCB chunk: column c of rows r0, r0 + kRowStep, ...; A rows
  // first, then B's (B is N x K, K-contiguous, as A). A sparse A row (K / 2
  // elements) takes its own column and rows.
  const uint32_t r0 = tid / kRowChunks;
  const uint32_t c  = (tid % kRowChunks) * kVec;
  const uint32_t ra0 = tid / kRowChunksA;
  const uint32_t ca  = (tid % kRowChunksA) * kVec;
  const uint32_t lda = kSparse ? K / 2 : K;
  const ctx::input_t* gA = pA + size_t(tile_row + ra0) * lda + ca;
  intptr_t gBA = reinterpret_cast<intptr_t>(pB + size_t(tile_col + r0) * K + c)
               - reinterpret_cast<intptr_t>(gA);
  uintptr_t gstep = uintptr_t(kRowStep) * K * sizeof(ctx::input_t);
  const uint32_t sA = (ra0 * kLDA + ca) * sizeof(ctx::input_t);
  [[maybe_unused]] const uint32_t sB = (kStageA + r0 * kLD + c) * sizeof(ctx::input_t);
  uintptr_t sstep = kRowStep * kLD * sizeof(ctx::input_t);
  [[maybe_unused]] uintptr_t sstepA = kRowStepA * kLDA * sizeof(ctx::input_t);

  const size_t a_lane_off = ctx::lane_offset<ctx::fragment_a>(kLDA);
  const size_t b_lane_off = ctx::lane_offset<ctx::fragment_b, vt::col_major>(kLD);
  const uint32_t a_warp = wm * kTM * ctx::tileM * kLDA;
  const uint32_t b_warp = kStageA + wn * kTN * ctx::tileN * kLD;

  // Per k-tile metadata: SPARSE, this warp's A rows' 2:4 metadata; MX, the
  // block scales of its A rows and B columns.
  [[maybe_unused]] const uint32_t num_k_tiles = K / ctx::tileK;
  [[maybe_unused]] const uint32_t a_tile = tile_row / ctx::tileM + wm * kTM;
  [[maybe_unused]] const uint32_t b_tile = tile_col / ctx::tileN + wn * kTN;
  [[maybe_unused]] auto pSp = reinterpret_cast<const uint32_t *>(arg->sp_meta_addr)
                            + size_t(a_tile) * num_k_tiles * ctx::meta_stride;
  [[maybe_unused]] auto pMxA = reinterpret_cast<const uint32_t *>(arg->mx_A_addr)
                             + size_t(a_tile) * num_k_tiles * VX_CFG_NUM_THREADS;
  [[maybe_unused]] auto pMxB = reinterpret_cast<const uint32_t *>(arg->mx_B_addr)
                             + size_t(b_tile) * num_k_tiles * VX_CFG_NUM_THREADS;
  // the next tile's metadata, one tile row (A) or column (B) further
  [[maybe_unused]] const size_t sp_tile = size_t(num_k_tiles) * ctx::meta_stride;
  [[maybe_unused]] const size_t mx_tile = size_t(num_k_tiles) * VX_CFG_NUM_THREADS;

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
  constexpr uintptr_t kKBA = uintptr_t(kAK) * sizeof(ctx::input_t);
  const uintptr_t sw0 = sbase + sA, sw1 = sbase + sA + kStB;
  [[maybe_unused]] const uintptr_t swB0 = sbase + sB, swB1 = sbase + sB + kStB;
  auto compute = [&](uintptr_t st) __attribute__((always_inline)) {
    auto cur = reinterpret_cast<const ctx::input_t*>(sbase + st);
    vt::unroll_for<kKT>([&](auto kt) __attribute__((always_inline)) {
      constexpr uint32_t t = decltype(kt)::value;
      constexpr int32_t k_off = t * ctx::tileK;
      if constexpr (kTM * kTN == 1) {
        if constexpr (kSparse) {
          ctx::load_sp_metadata(fragA[0], pSp + t * ctx::meta_stride);
        }
        if constexpr (kMX) {
          ctx::load_mx_metadata(fragA[0], pMxA + t * VX_CFG_NUM_THREADS);
          ctx::load_mx_metadata(fragB[0], pMxB + t * VX_CFG_NUM_THREADS);
        }
      }
      vt::unroll_for<kTM>([&](auto i) __attribute__((always_inline)) {
        ctx::load_matrix_sync<vt::row_major, kSparse ? k_off / 2 : k_off>(
            fragA[i], cur + a_warp + i * ctx::tileM * kLDA, kLDA, a_lane_off);
      });
      vt::unroll_for<kTN>([&](auto j) __attribute__((always_inline)) {
        ctx::load_matrix_sync<vt::col_major, k_off>(fragB[j], cur + b_warp + j * ctx::tileN * kLD, kLD, b_lane_off);
      });
      vt::unroll_for<kTM * kTN>([&](auto ij) __attribute__((always_inline)) {
        constexpr uint32_t i = decltype(ij)::value / kTN, j = decltype(ij)::value % kTN;
        // Several tiles: the metadata of tile i (A) and j (B) before their MMA;
        // the TCU holds one A and one B set, and A changes with the row.
        if constexpr (kTM * kTN > 1 && kSparse && j == 0) {
          ctx::load_sp_metadata(fragA[i], pSp + i * sp_tile + t * ctx::meta_stride);
        }
        if constexpr (kTM * kTN > 1 && kMX) {
          if constexpr (j == 0) {
            ctx::load_mx_metadata(fragA[i], pMxA + i * mx_tile + t * VX_CFG_NUM_THREADS);
          }
          if constexpr (kTN > 1 || i == 0) {
            ctx::load_mx_metadata(fragB[j], pMxB + j * mx_tile + t * VX_CFG_NUM_THREADS);
          }
        }
        ctx::mma_sync(fragC[i][j], fragA[i], fragB[j], fragC[i][j]);
      });
    });
    if constexpr (kSparse) {
      pSp += kKT * ctx::meta_stride;
    }
    if constexpr (kMX) {
      pMxA += kKT * VX_CFG_NUM_THREADS;
      pMxB += kKT * VX_CFG_NUM_THREADS;
    }
  };
#ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
  // copy j goes through FP group 8 + j * (kCB / 4) (kWide: they fit): every load,
  // then every store
  using wide_t = std::conditional_t<kCB == 16, vx_float4, vx_float2>;
  auto copy = [&](uintptr_t st) __attribute__((always_inline)) {
    wide_t ra[kLoadsA], rb[kLoadsB];
    uintptr_t p = pa, q = pb;
    vt::unroll_for<kLoadsA>([&](auto j) __attribute__((always_inline)) {
      constexpr uint32_t J = decltype(j)::value;
      if (J) __asm__("add %0, %0, %1" : "+r"(p) : "r"(gstep));
      if constexpr (kCB == 16) {
        ra[J] = vx_flw_q<8 + 4 * (J % 6)>(reinterpret_cast<const void *>(p));
      } else {
        ra[J] = vx_flw_d<8 + 2 * (J % 12)>(reinterpret_cast<const void *>(p));
      }
    });
    vt::unroll_for<kLoadsB>([&](auto j) __attribute__((always_inline)) {
      constexpr uint32_t J = decltype(j)::value;
      if (J) __asm__("add %0, %0, %1" : "+r"(q) : "r"(gstep));
      if constexpr (kCB == 16) {
        rb[J] = vx_flw_q<8 + 4 * ((kLoadsA + J) % 6)>(reinterpret_cast<const void *>(q));
      } else {
        rb[J] = vx_flw_d<8 + 2 * ((kLoadsA + J) % 12)>(reinterpret_cast<const void *>(q));
      }
    });
    uintptr_t d = st ? sw1 : sw0;
    vt::unroll_for<kLoadsA + kLoadsB>([&](auto j) __attribute__((always_inline)) {
      constexpr uint32_t J = decltype(j)::value;
      if constexpr (kSparse && J == kLoadsA) {
        d = st ? swB1 : swB0;
      } else if constexpr (kSparse && J < kLoadsA) {
        if (J) __asm__("add %0, %0, %1" : "+r"(d) : "r"(sstepA));
      } else {
        if (J) __asm__("add %0, %0, %1" : "+r"(d) : "r"(sstep));
      }
      if constexpr (kCB == 16) {
        vx_fsw_q<8 + 4 * (J % 6)>(reinterpret_cast<void *>(d), J < kLoadsA ? ra[J % kLoadsA] : rb[(J - kLoadsA) % kLoadsB]);
      } else {
        vx_fsw_d<8 + 2 * (J % 12)>(reinterpret_cast<void *>(d), J < kLoadsA ? ra[J % kLoadsA] : rb[(J - kLoadsA) % kLoadsB]);
      }
    });
  };
#endif
  uint64_t ra[kLoadsA], rb[kLoadsB];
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
      if (j) __asm__("add %0, %0, %1" : "+r"(p) : "r"(kSparse ? sstepA : sstep));
      *reinterpret_cast<uint64_t*>(p) = ra[j];
    }
    if constexpr (kSparse) {
      p = st ? swB1 : swB0;
    }
    #pragma unroll
    for (uint32_t j = 0; j < kLoadsB; ++j) {
      if (j || !kSparse) __asm__("add %0, %0, %1" : "+r"(p) : "r"(sstep));
      *reinterpret_cast<uint64_t*>(p) = rb[j];
    }
  };
  auto prologue = [&]() __attribute__((always_inline)) {
#ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
    if constexpr (kWide) {
      copy(0);
      return;
    }
#endif
    load();
    store(0);
  };
  // One stage with a next K block. The wide copy follows the MMAs: compute,
  // then copy the next block. The integer copy holds it across them: fetch it,
  // compute, store it. Then sync.
  auto step = [&](uintptr_t cur, uintptr_t nxt) __attribute__((always_inline)) {
#ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
    if constexpr (kWide) {
      compute(cur);
      __asm__("addi %0, %0, %1" : "+r"(pa) : "i"(kKBA));
      __asm__("addi %0, %0, %1" : "+r"(pb) : "i"(kKB));
      copy(nxt);
      __syncthreads();
      return;
    }
#endif
    __asm__("addi %0, %0, %1" : "+r"(pa) : "i"(kKBA));
    __asm__("addi %0, %0, %1" : "+r"(pb) : "i"(kKB));
    load();
    compute(cur);
    store(nxt);
    __syncthreads();
  };
#ifdef PROFILE_ENABLE
  __rdcycle_time t0 = vx_rdcycle_sync_begin();
#endif
  prologue();
  __syncthreads();
  // pairs of stages, the last pair peeled (no fetch on its last)
  for (uint32_t s = 2; s < steps; s += 2) {
    step(0, kStB);
    step(kStB, 0);
  }
  step(0, kStB);
  compute(kStB);
#ifdef PROFILE_ENABLE
  __rdcycle_time t1 = vx_rdcycle_sync_end();
  if (tid == 0) {
    auto pCycles = reinterpret_cast<uint32_t *>(arg->cycles_addr);
    pCycles[blockIdx.y * gridDim.x + blockIdx.x] = vx_rdcycle_sync_diff(t0, t1);
  }
#endif

  if constexpr (kTensorScale) {
    const float ts = arg->tensor_scale;
    vt::unroll_for<kTM * kTN>([&](auto t) __attribute__((always_inline)) {
      #pragma unroll
      for (uint32_t r = 0; r < ctx::fragment_acc::NR; ++r) {
        fragC[t / kTN][t % kTN].data[r] *= ts;
      }
    });
  }

  // each warp stores its tile
  auto pT = pC + size_t(tile_row + wm * kTM * ctx::tileM) * N + tile_col + wn * kTN * ctx::tileN;
  vt::unroll_for<kTM * kTN>([&](auto t) __attribute__((always_inline)) {
    constexpr uint32_t i = decltype(t)::value / kTN, j = decltype(t)::value % kTN;
    ctx::store_matrix_sync(pT + size_t(i * ctx::tileM) * N + j * ctx::tileN, fragC[i][j], N);
  });
}
