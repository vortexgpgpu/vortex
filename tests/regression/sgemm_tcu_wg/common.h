#ifndef _SGEMM_TCU_WG_COMMON_H_
#define _SGEMM_TCU_WG_COMMON_H_

#include <stdint.h>

// Warp-specialized ping-pong GEMM, the structure of CUTLASS's SM90
// KernelTmaWarpSpecializedPingpong. Producer warpgroups fill a ring of
// shared-memory stages; consumer warpgroups, each on its own output tile,
// take the CTA's tiles in turn with asynchronous WGMMAs, and their k loops
// alternate through two order barriers. With USE_DXA one producer warp stages
// every operand with DXA transfers (TMA); without, up to two producer
// warpgroups copy them through the LSU. A warpgroup is ISSUE_WIDTH warps. Two
// consumers need three warpgroups on the core; with two, one consumer runs
// beside the producer. At 32-thread warps and four issue slices, a consumer's
// tile is CUTLASS's 64 x 64 x 64 (32 accumulator registers).
//
// C = A x B with A M x K row-major and B N x K (K-contiguous), C row-major.
// MX input types (mxfp8, mxbf8, mxfp4, nvfp4, lnsf4) carry block scales the
// consumers load before each WGMMA, and nvfp4 and lnsf4 a per-tensor scale
// applied to the result. SPARSE=1 takes a 2:4 sparse A, compressed to K/2,
// and its metadata.
#ifndef WGMMA_NRC
#define WGMMA_NRC 32
#endif

#ifndef ITYPE
#define ITYPE fp16
#endif

#ifndef OTYPE
#define OTYPE fp32
#endif

#ifndef SPARSE
#define SPARSE 0
#endif

// MCAST=G (USE_DXA=1): G CTAs of one launch cluster, co-resident on a core,
// take output tiles in one column on consecutive rows, and the cluster's rank
// 0 multicasts each B stage to all of them with one DXA transfer (TMA
// multicast). The members' consumers release a stage together, on rings in
// rank 0's barrier slot, and each member fits its stages in 1/G of the local
// memory.
#ifndef MCAST
#define MCAST 1
#endif

// N_TILES: a consumer's tile is N_TILES WGMMA tiles wide, one accumulator
// each, their WGMMAs issued back to back with no barrier in between, so the
// warps of a warpgroup can run apart across WGMMAs on different B rows.
#ifndef N_TILES
#define N_TILES 1
#endif

// Row-major A and K-major B rows padded by *_PAD_K WGMMA K-slices (tileK
// elements), each operand starting *_OFF_K K-slices into its row: a
// descriptor whose base need not be bank-row aligned. Through DXA a pad comes
// from the host's padded global rows; the offsets need the LSU producer.
// B_PAD_E pads a K-major B row by elements beyond that, for strides between
// K-slice multiples (not swizzled).
#ifndef A_PAD_K
#define A_PAD_K 0
#endif
#ifndef A_OFF_K
#define A_OFF_K 0
#endif
#ifndef B_PAD_K
#define B_PAD_K 0
#endif
#ifndef B_OFF_K
#define B_OFF_K 0
#endif
#ifndef B_PAD_E
#define B_PAD_E 0
#endif

// The stage: kKSUB WGMMAs of K, CUTLASS's 64 at every warp size (the WGMMA
// tile's K changes with it). The ring: as CUTLASS sizes its stage count from
// shared memory (StageCountAutoCarveout), the most stages, a power of two up
// to four, that the local memory holds; if it cannot hold two stages of 64,
// the stage halves until it can; an explicit SWIZZLE also halves it until each
// swizzled row, padding included, is a power-of-two number of K-slices up to an
// LMEM bank row. -DKSUB and -DSTAGES override.
#include <tensor_cfg.h>
#include <lmem_slot.h>
namespace sgemm_wg_tile {
using cfg = vortex::tensor::wgmma_config_t<VX_CFG_NUM_THREADS, vortex::tensor::ITYPE,
                                           vortex::tensor::OTYPE, WGMMA_NRC>;
// a sparse A row holds half the K
constexpr uint32_t a_k_div = SPARSE ? 2 : 1;
constexpr uint32_t stage_bytes(uint32_t ksub) {
  return (VX_CFG_ISSUE_WIDTH * cfg::xtileM / a_k_div + N_TILES * cfg::xtileN) * ksub * cfg::tileK
       * uint32_t(sizeof(vortex::tensor::ITYPE::dtype));
}
constexpr uint32_t lmem_budget = VX_CFG_LMEM_SIZE / MCAST;
constexpr uint32_t fit_ksub(uint32_t ksub) {
  return (ksub <= 1 || 2 * stage_bytes(ksub) <= lmem_budget) ? ksub : fit_ksub(ksub / 2);
}
constexpr uint32_t row_bytes(uint32_t slices) {
  return slices * cfg::tileK * uint32_t(sizeof(vortex::tensor::ITYPE::dtype));
}
// a swizzled row: a power-of-two number of K-slices, padding included, up to
// an LMEM bank row
constexpr bool swizzle_row(uint32_t slices) {
  return (slices & (slices - 1)) == 0 && row_bytes(slices) <= vortex::lmem_bank_row_bytes();
}
constexpr bool swizzle_rows(uint32_t ksub, uint32_t mask, uint32_t pad_a, uint32_t pad_b) {
  return (!(mask & 1) || swizzle_row(ksub + pad_a)) && (!(mask & 2) || swizzle_row(ksub + pad_b));
}
constexpr uint32_t fit_row(uint32_t ksub, uint32_t mask, uint32_t pad_a, uint32_t pad_b) {
  return (ksub <= 1 || swizzle_rows(ksub, mask, pad_a, pad_b)) ? ksub : fit_row(ksub / 2, mask, pad_a, pad_b);
}
} // namespace sgemm_wg_tile
#ifdef KSUB
constexpr uint32_t kKSUB = KSUB;
#else
#if defined(SWIZZLE) && (SWIZZLE != 0)
constexpr uint32_t kKSUB = sgemm_wg_tile::fit_row(
    sgemm_wg_tile::fit_ksub((64 / sgemm_wg_tile::cfg::tileK) ? (64 / sgemm_wg_tile::cfg::tileK) : 1), SWIZZLE, A_PAD_K, B_PAD_K);
#else
constexpr uint32_t kKSUB = sgemm_wg_tile::fit_ksub((64 / sgemm_wg_tile::cfg::tileK) ? (64 / sgemm_wg_tile::cfg::tileK) : 1);
#endif
#endif

// 0: producer warpgroups copy A and B into each stage through the LSU.
// 1: a producer warp stages them with DXA transfers.
#ifndef USE_DXA
#define USE_DXA 0
#endif

// Operand layouts in a stage. By default A is row-major and B K-major, rows
// of the stage's K; A_BLOCKMAJOR / B_BLOCKMAJOR stage the TCU's block-major
// layout instead (descriptor stride 0; a sparse B takes the flat
// candidate-pair layout). The LSU producer writes either; DXA writes a
// block-major B.
#ifndef A_BLOCKMAJOR
#define A_BLOCKMAJOR 0
#endif
#ifndef B_BLOCKMAJOR
#define B_BLOCKMAJOR 0
#endif

// WGMMA_RS: A from registers (ctx::load_matrix_sync), B from shared memory;
// the register A fragment needs WGMMA_NRC <= 16. Without it both come from
// shared memory.
#ifdef WGMMA_RS
constexpr bool kRS = true;
#else
constexpr bool kRS = false;
#endif

// SWIZZLE, a mask of the operands staged in the WGMMA swizzled shared-memory
// layout (VX_CFG_TCU_SWIZZLE_ENABLE) and marked so in their descriptors: 1 A,
// 2 B. The tile buffers then read a bank row's worth of matrix rows per LMEM
// access. By default the DXA stages both where the configuration has the
// swizzle, each operand whose staged row can be swizzled (a row-major dense
// shared-memory A, a K-major dense B); the LSU producer's
// are not swizzled: at 512^3 on h100 its swizzled stores cost more than the
// gather saves.
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
constexpr bool kSwizzleFitsA = !SPARSE && !A_BLOCKMAJOR && !kRS && sgemm_wg_tile::swizzle_row(kKSUB + A_PAD_K);
constexpr bool kSwizzleFitsB = !SPARSE && !B_BLOCKMAJOR && B_PAD_E == 0 && sgemm_wg_tile::swizzle_row(kKSUB + B_PAD_K);
#else
constexpr bool kSwizzleFitsA = false;
constexpr bool kSwizzleFitsB = false;
#endif
#ifdef SWIZZLE
constexpr uint32_t kSwizzle = SWIZZLE;
#else
constexpr uint32_t kSwizzle = USE_DXA ? ((kSwizzleFitsA ? 1u : 0u) | (kSwizzleFitsB ? 2u : 0u)) : 0u;
#endif

// Consumer warpgroups per CTA: by default two where three warpgroups fit the
// core, else one.
#ifndef WG_CONS
#define WG_CONS (((VX_CFG_NUM_WARPS) / (VX_CFG_ISSUE_WIDTH)) >= 3 ? 2 : 1)
#endif
constexpr uint32_t kNumWG = VX_CFG_NUM_WARPS / VX_CFG_ISSUE_WIDTH;
static_assert(kNumWG >= 2, "a producer and a consumer warpgroup fit the core");
constexpr uint32_t kCons = WG_CONS;
// Producer warpgroups: the DXA producer is one warp of one warpgroup; the LSU
// producer takes up to two, as many as the consumers, from the warpgroups
// they leave free.
constexpr uint32_t kProdWG = USE_DXA ? 1 : ((kNumWG - kCons < kCons) ? kNumWG - kCons : kCons);
static_assert((kCons == 1 || kCons == 2) && kProdWG + kCons <= kNumWG, "one or two consumer warpgroups and the producers fit the core");

// LATE = cycles: each k-step one warp of each consumer warpgroup starts late,
// and the producer poisons a released stage before its reload, so a stage
// released before all its readers have read it gives a wrong result. The delay
// spins on mcycle, so the instruction count follows timing.
#ifndef LATE
#define LATE 0
#endif
// The LSU producer never runs a stage ahead of its consumers, so an early
// release could not reach a poisoned stage: LATE checks the DXA producer only.
static_assert(!(LATE && !USE_DXA), "LATE needs USE_DXA=1");
// POISON_COLUMN: each poison store's lanes hit one bank, so it replays a pass
// per lane and its last passes can still be in flight when the reload lands.
#ifndef POISON_COLUMN
#define POISON_COLUMN 0
#endif
static_assert(!(POISON_COLUMN && !LATE), "POISON_COLUMN needs LATE");

// RING_COMMITS = N: each consumer warp commits every group N times, so a
// group's barrier counts N arrivals per warp, more than the core has warps.
#ifndef RING_COMMITS
#define RING_COMMITS 1
#endif
static_assert(RING_COMMITS >= 1, "RING_COMMITS is at least 1");

// Persistent CTAs: 0 = one CTA per output tile; N = N CTAs per core, each
// looping over tiles with the stage ring running on across tiles.
#ifndef PERSIST
#define PERSIST 1
#endif

// TCU B-row residency checks (STAGES=1, LSU producer):
// B_RELAYOUT: even k-steps stage B K-major, odd ones block-major at a base
// one LMEM bank row short of a B tile further on, so the first bank row an odd
// step reads is the one the previous WGMMA's last B fetch was keyed on.
// B_RELAUNCH: the host runs the GEMM a second time in the same device session
// with new A and B, the block-major B tile one B row short of a B tile further
// on, so the first B row the second launch reads is the one the first
// launch's last B fetch was keyed on (one CTA, one tile).
#ifndef B_RELAYOUT
#define B_RELAYOUT 0
#endif
#ifndef B_RELAUNCH
#define B_RELAUNCH 0
#endif

// WGMMA_AB_ALIAS: B is read out of the CTA's staged A tile, its column n
// being A's row n, so the first warp's A descriptor and the B descriptor are
// the same: one CTA, its LSU producer staging A alone.
#ifdef WGMMA_AB_ALIAS
constexpr bool kABAlias = true;
#else
constexpr bool kABAlias = false;
#endif

// Bytes of local memory left unused below the stages (LMEM_PAD), so the stages
// and their descriptors sit above an LMEM offset, and above them
// (SMEM_PAD_BYTES): a footprint that is not a multiple of an LMEM bank row
// still gives every co-resident CTA a bank-row aligned base.
#ifndef LMEM_PAD
#define LMEM_PAD 0
#endif
#ifndef SMEM_PAD_BYTES
#define SMEM_PAD_BYTES 0
#endif

// The stage geometry, shared by the kernel and the host.
constexpr uint32_t kMcast = MCAST;
constexpr bool kSparse = SPARSE != 0;
constexpr bool kABlock = A_BLOCKMAJOR != 0;
constexpr bool kBBlock = B_BLOCKMAJOR != 0;
namespace sgemm_wg_tile {
using in_t = vortex::tensor::ITYPE::dtype;
}
// the sparse metadata row the TCU reserves after a warp's A rows
constexpr uint32_t kMetaBytes = VX_CFG_NUM_THREADS * 4;
constexpr uint32_t kWG = VX_CFG_ISSUE_WIDTH;   // warps per warpgroup
constexpr uint32_t kTK = sgemm_wg_tile::cfg::tileK; // a WGMMA's K
constexpr uint32_t BK = kKSUB * kTK;           // K per stage
// a consumer's tile
constexpr uint32_t kCtaM = kWG * sgemm_wg_tile::cfg::xtileM;
constexpr uint32_t kCtaN = N_TILES * sgemm_wg_tile::cfg::xtileN;
constexpr uint32_t kAK = kSparse ? BK / 2 : BK;    // A elements per staged row
constexpr uint32_t kTKA = kSparse ? kTK / 2 : kTK; // A elements per WGMMA row

// Shared-memory alignment: a block-major operand starts an LMEM bank row of
// NUM_THREADS words, and the swizzle's permutation repeats every period.
constexpr uint32_t kTcuRowBytes = VX_CFG_NUM_THREADS * (VX_CFG_XLEN / 8);
constexpr uint32_t kAlign = (vortex::lmem_slot_align() > kTcuRowBytes) ? vortex::lmem_slot_align() : kTcuRowBytes;
constexpr uint32_t align_up(uint32_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

// A stage: A, then B, each aligned. Row strides in elements.
constexpr uint32_t kLda = BK + A_PAD_K * kTK;
constexpr uint32_t kAOff = A_OFF_K * kTK;
constexpr uint32_t kLdb = BK + B_PAD_K * kTK + B_PAD_E;
constexpr uint32_t kBOff = B_OFF_K * kTK;
// a sparse A: one section per warp, its rows then the TCU's metadata row,
// aligned so the next warp's rows start a bank row
// (never swizzled: a bank row, not the swizzle period)
constexpr uint32_t kSecAlign = (VX_CFG_MEM_BLOCK_SIZE > kTcuRowBytes) ? VX_CFG_MEM_BLOCK_SIZE : kTcuRowBytes;
constexpr uint32_t kSecBytes = (sgemm_wg_tile::cfg::xtileM * kAK * sizeof(sgemm_wg_tile::in_t) + kMetaBytes + kSecAlign - 1)
                             / kSecAlign * kSecAlign;
constexpr uint32_t kSecElems = kSecBytes / sizeof(sgemm_wg_tile::in_t);
constexpr uint32_t kStageABytes = align_up(kSparse ? kWG * kSecBytes
                                                   : (kABlock ? kCtaM * BK : kCtaM * kLda) * sizeof(sgemm_wg_tile::in_t));
// B_RELAYOUT: the odd steps' block-major B one bank row short of a B tile on
constexpr uint32_t kBTile = kCtaN * BK;
constexpr uint32_t kRelayOff = B_RELAYOUT ? kBTile - kTcuRowBytes / sizeof(sgemm_wg_tile::in_t) : 0;
constexpr uint32_t kStageBBytes = align_up((kRelayOff + (kBBlock ? kBTile : kCtaN * kLdb)) * sizeof(sgemm_wg_tile::in_t));
constexpr uint32_t kStageBytes = kStageABytes + kStageBBytes;
constexpr uint32_t kStage = kStageBytes / sizeof(sgemm_wg_tile::in_t);
constexpr uint32_t kStageA = kStageABytes / sizeof(sgemm_wg_tile::in_t);

// The most stages, a power of two up to four, whose footprint (aligned stages
// and pads) leaves every one of MCAST co-resident CTAs an LMEM slot.
constexpr uint32_t fit_stages(uint32_t stages) {
  return (stages <= 1 || vortex::lmem_slot_pitch(LMEM_PAD + stages * kStageBytes + SMEM_PAD_BYTES) <= sgemm_wg_tile::lmem_budget)
       ? stages : fit_stages(stages / 2);
}
#ifdef STAGES
constexpr uint32_t kSTAGES = STAGES;
#else
constexpr uint32_t kSTAGES = fit_stages(4);
#endif

constexpr uint32_t kBankRowBytes = VX_CFG_LMEM_NUM_BANKS * (VX_CFG_XLEN / 8);
// -s: one LSU producer warpgroup feeding one consumer warpgroup, its warps on
// separate LSU blocks, each writing a column of its own bank. Only a build
// that asks for it (COLUMN_STORE) compiles the -s modes (kernel.cpp) and
// accepts -s; every other build compiles the GEMM alone, as before.
#if defined(COLUMN_STORE) && !USE_DXA && !defined(WGMMA_RS) && WG_CONS == 1
#define COLUMN_MODES 1
#elif defined(COLUMN_STORE)
#error "COLUMN_STORE needs the LSU producer (USE_DXA=0), shared operands and WG_CONS=1"
#else
#define COLUMN_MODES 0
#endif
constexpr bool kColumnFits = COLUMN_MODES && kWG <= VX_CFG_LMEM_NUM_BANKS
                          && kStageBytes >= VX_CFG_NUM_THREADS * kBankRowBytes;
// -s with two producer warps: a scratch column past the stages
constexpr uint32_t kColumnScratch = VX_CFG_NUM_THREADS * kBankRowBytes;

typedef struct {
  uint32_t M, N, K;
  uint64_t A_addr;
  uint64_t B_addr;
  uint64_t C_addr;
  uint64_t meta_A_addr; // MX: A's block scales; SPARSE: A's metadata
  uint64_t meta_B_addr; // MX: B's block scales
  float tensor_scale;   // nvfp4, lnsf4: A's per-tensor scale x B's
  uint32_t b_shift;     // B_RELAUNCH: the B tile's offset in its stage, in elements
  uint32_t store_mode;  // -s: the round (1 barrier, 2 fence and flag), 0 the plain GEMM
  uint64_t flag_addr;   // -s: per producer warp, stages published (-s2), then stages arrived
} kernel_arg_t;

#endif
