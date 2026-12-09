#include "common.h"
#include <vx_spawn2.h>

#include <vx_barrier.h>
#include <vx_cluster.h>
#include <vx_dxa.h>
#include <vx_intrinsics.h>
#include <vx_tensor.h>

namespace vt = vortex::tensor;
using ctx = vt::wgmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, false, WGMMA_NRC, vt::ldst_matrix_enabled>;

// DXA descriptor slots (programmed by the host): A, this rank's part of B,
// and the remote-arrive descriptor (vx_cluster.h).
constexpr uint32_t kDescA = 0;
constexpr uint32_t kDescB = 1;
constexpr uint32_t kDescN = 2;

// CTAs per cluster along M: they share each B tile, and each multicasts its
// 1 / CLUSTER_M of it to all of them.
constexpr uint32_t CM = CLUSTER_M;
static_assert(PPK && PERSIST, "the cluster kernel is the strength-reduced persistent ping-pong");
static_assert(CM == 1 || (VX_CFG_DXA_MCAST_XSM && (VX_CFG_SOCKET_SIZE % CM) == 0),
              "a spread cluster needs VX_CFG_DXA_MCAST_XSM and CLUSTER_M cores per socket");

constexpr uint32_t BK = KSUB * ctx::tileK; // K per stage

// Committed groups (stages) a consumer keeps in flight.
constexpr uint32_t kWaitN = 1;

// Barrier numbers: full[s] = stage s landed, empty[s] = every consumer warp is
// done reading it, order[c] = consumer c may start its next tile's k loop.
// Only the producer arrives on full[s], right after it registers the stage's
// transfers (PTX mbarrier.arrive.expect_tx), so its phase completes when the
// transfers complete. The consumers arrive on empty[s] without blocking and
// only the producer waits on it. The order barriers are CUTLASS's
// OrderedSequenceBarrier: a consumer starts its next tile once the other has
// issued its tile's last k-step, so it never waits on a full barrier more than
// one generation ahead.
constexpr uint32_t kBarFull = 1;
constexpr uint32_t kBarEmpty = 1 + STAGES;
constexpr uint32_t kBarOrder = 1 + 2 * STAGES;
// rempty[s] = every peer's consumers are done reading their stage s, counted
// as one remote-arrive event per peer; start = the grid-wide start barrier.
constexpr uint32_t kBarREmpty = 3 + 2 * STAGES;
constexpr uint32_t kBarStart = 3 + 3 * STAGES;
static_assert(STAGES > kWaitN && kBarStart + 1 <= VX_CFG_NUM_BARRIERS, "STAGES exceeds the barrier count");
static_assert(!SWZ || (B_KMAJOR && BK * sizeof(ctx::input_t) == 128),
              "SWZ needs B_KMAJOR and 128-byte stage rows (BK = 64 fp16)");
static_assert(!PPK || (B_KMAJOR && (STAGES & (STAGES - 1)) == 0), "PPK needs B_KMAJOR and a power-of-two STAGES");

// The stages' shared-memory swizzle, named by every descriptor.
constexpr uint32_t kSwz = SWZ ? vt::smem_swizzle_128B : vt::smem_swizzle_none;
// B's descriptor: K-major rows of BK elements, or block-major.
constexpr uint32_t kLdB = B_KMAJOR ? BK * sizeof(ctx::input_t) : 0;

// Stage s: A [cta_M x BK] row-major, then B: [cta_N x BK] row-major with
// B_KMAJOR, else [BK x xtileN] block-major (KSUB tileK-slabs back to back).
struct stage_layout_t {
  ctx::input_t *smem;
  uint32_t a_elems;
  uint32_t stage_elems;
  ctx::input_t *A(uint32_t s) const { return smem + s * stage_elems; }
  ctx::input_t *B(uint32_t s) const { return smem + s * stage_elems + a_elems; }
};

__kernel void kernel_main(kernel_arg_t *__UNIFORM__ arg) {
  const uint32_t N = arg->N;
  const uint32_t K = arg->K;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_rank = tid / VX_CFG_NUM_THREADS;
  constexpr uint32_t cta_M = VX_CFG_ISSUE_WIDTH * ctx::xtileM;
  constexpr uint32_t cta_N = ctx::xtileN;
  constexpr uint32_t part_N = cta_N / CM; // the B rows each rank multicasts
  static_assert(cta_N % (8 * CM) == 0, "a rank's B part is whole 128-byte swizzle periods");

  stage_layout_t L;
  L.smem = reinterpret_cast<ctx::input_t *>(__local_mem());
  L.a_elems = cta_M * BK;
  L.stage_elems = L.a_elems + BK * cta_N;

  const uint32_t slot = get_local_group_id();
  auto full_id = [=](uint32_t s) { return ((kBarFull + s) << 8) | slot; };
  auto empty_id = [=](uint32_t s) { return ((kBarEmpty + s) << 8) | slot; };
  auto order_id = [=](uint32_t w) { return ((kBarOrder + w) << 8) | slot; };
  auto rempty_id = [=](uint32_t s) { return ((kBarREmpty + s) << 8) | slot; };

  // One CTA per core: the cluster is the group of CM cores, and it walks the
  // cluster tiles cl, cl + ncl, ...; cluster tile t is CM output tiles
  // stacked along M that share one B tile, rank r taking the r-th.
  const uint32_t rank = vortex::cluster::spread_rank(CM);
  const uint32_t cl = vortex::cluster::spread_id(CM);
  const uint32_t ncl = vortex::cluster::spread_count(CM);
  const uint32_t tiles_x = N / cta_N;
  const uint32_t psteps = K / BK;
  const uint32_t ntiles = tiles_x * (arg->M / (cta_M * CM));
  const uint32_t my_tiles = (cl < ntiles) ? (ntiles - cl + ncl - 1) / ncl : 0;
  const uint32_t total = my_tiles * psteps; // ring steps

  constexpr uint32_t kStageBytes = (cta_M * BK + BK * cta_N) * sizeof(ctx::input_t);
  static_assert(kStageBytes % 256 == 0, "PPK: a stage is a multiple of 256 bytes");
  constexpr uint32_t kXs = kStageBytes / 256; // descriptor offset per x step
  constexpr uint32_t kXm = (STAGES - 1) << 8;  // x wraps over the ring
  // transfers completing a stage: A, and B in CM parts (one when CM = 1)
  constexpr uint32_t kFullTx = 1 + CM;
  const uint32_t __UNIFORM__ wr = warp_rank;
  const uint32_t __UNIFORM__ wgu = wr / VX_CFG_ISSUE_WIDTH;
  const uint32_t full0 = full_id(0);
  const uint32_t empty0 = empty_id(0);
  const uint32_t rempty0 = rempty_id(0);
  auto *scratch = reinterpret_cast<char *>(L.smem) + STAGES * kStageBytes;

  if (wr == 0) {
    // Arm the ring's first round, and with peers, the peers' release of it,
    // before any peer can send to this CTA.
    for (uint32_t s = 0; s < STAGES && s < total; ++s) {
      vx_barrier_expect_tx(full_id(s), kFullTx);
      vx_barrier_arrive(full_id(s), 1); // the producer's arrival (arrive.expect_tx)
      if (CM > 1 && s + STAGES < total) {
        vx_barrier_expect_tx(rempty_id(s), CM - 1);
        vx_barrier_arrive(rempty_id(s), 1); // the producer's arrival (arrive.expect_tx)
      }
    }
  }
  if (CM > 1) {
    // every CTA of the grid has armed its barriers
    vortex::gbarrier(kBarStart).arrive_and_wait();
  }

  if (wgu == 0) {
    if (wr == 0) {
      // the producer: a refill of stage x waits for this CTA's consumers
      // (empty), re-arms the stage, tells the peers it is free (they write
      // their B parts into it), then waits for the peers' consumers to free
      // theirs (rempty) before writing its own B part into them
      auto *sa0 = reinterpret_cast<char *>(L.A(0));
      auto *sb0 = reinterpret_cast<char *>(L.B(0)) + rank * part_N * BK * sizeof(ctx::input_t);
      const uint32_t mask = vortex::cluster::mask_all(CM);
      const uint32_t peers = vortex::cluster::mask_peers(CM, rank);
      uint32_t x = 0, p = 0, g = 0;
      for (uint32_t tt = 0; tt < my_tiles; ++tt) {
        const uint32_t t = cl + tt * ncl;
        const uint32_t trow = ((t / tiles_x) * CM + rank) * cta_M;
        const uint32_t tcol = (t % tiles_x) * cta_N + rank * part_N;
        for (uint32_t k = 0; k < K; k += BK, ++g) {
          if (g >= STAGES) {
            vx_barrier_wait(empty0 + x, p ^ 1);
            vx_barrier_expect_tx(full0 + x, kFullTx);
            vx_barrier_arrive(full0 + x, 1); // the producer's arrival (arrive.expect_tx)
            if (CM > 1) {
              vortex::cluster::arrive_remote(kDescN, rempty0 + x, scratch, peers, rank);
              vx_barrier_wait(rempty0 + x, p ^ 1);
              if (g + STAGES < total) {
                vx_barrier_expect_tx(rempty0 + x, CM - 1);
                vx_barrier_arrive(rempty0 + x, 1); // the producer's arrival (arrive.expect_tx)
              }
            }
          }
          const uint32_t off = x * kXs;
          vx_dxa_issue_2d_wg(kDescA, full0 + x, sa0 + off, k, trow);
          if (CM > 1) {
            vortex::cluster::multicast_2d(kDescB, full0 + x, sb0 + off, k, tcol, mask, rank);
          } else {
            vx_dxa_issue_2d_wg(kDescB, full0 + x, sb0 + off, k, tcol);
          }
          x = (x + 256) & kXm;
          p ^= (x == 0);
        }
      }
    }
    return;
  }
  // a consumer
  const uint32_t __UNIFORM__ c = wgu - 1;
  const uint32_t wm = wr % VX_CFG_ISSUE_WIDTH;
  const uint32_t da0 = vt::vx_make_smem_desc(L.A(0) + wm * ctx::xtileM * BK, BK * sizeof(ctx::input_t), kSwz).value;
  const uint32_t db0 = vt::vx_make_smem_desc(L.B(0), kLdB, kSwz).value;
  ctx::fragment_acc fragC;
  for (uint32_t j = c, i = 0; j < my_tiles; j += 2, ++i) {
    if (c == 1) {
      vx_barrier_wait(order_id(1), i & 1);
    } else if (i >= 1) {
      vx_barrier_wait(order_id(0), (i - 1) & 1);
    }
    // psteps % STAGES == 0: every tile starts at stage 0
    uint32_t x = 0;
    uint32_t ph = ((j * psteps) / STAGES) & 1;
    auto step = [&](auto first_v) __attribute__((always_inline)) {
      constexpr bool first = decltype(first_v)::value;
      vx_barrier_wait(full0 + x, ph);
      const uint32_t off = x * kXs;
      const vt::smem_matrix_desc da{da0 + off};
      const vt::smem_matrix_desc db{db0 + off};
      ctx::wgmma_arrive(da, db);
      vt::detail::unroll_for<KSUB>([&](auto kk_v) __attribute__((always_inline)) {
        constexpr uint32_t kk = decltype(kk_v)::value;
        if constexpr (kk == 0) {
          ctx::wgmma_async<kk + 1 == KSUB, first>(fragC, da, db, fragC);
        } else {
          ctx::wgmma_async_step<kk + 1 == KSUB>(fragC, fragC);
        }
      });
      ctx::wgmma_wait<kWaitN>();
      if constexpr (!first) {
        vx_barrier_arrive(empty0 + ((x - 256) & kXm), VX_CFG_ISSUE_WIDTH);
      }
      x = (x + 256) & kXm;
      ph ^= (x == 0);
    };
    step(std::true_type{});
    for (uint32_t ks = 1; ks < psteps; ++ks) {
      step(std::false_type{});
    }
    vx_barrier_arrive(order_id(1 - c), VX_CFG_ISSUE_WIDTH);
    ctx::wgmma_wait<0>(fragC);
    vx_barrier_arrive(empty0 + ((x - 256) & kXm), VX_CFG_ISSUE_WIDTH);
    {
      // re-read the CTA identity and the argument block (volatile reads)
      auto *a = reinterpret_cast<const kernel_arg_t *>(csr_read(VX_CSR_MSCRATCH));
      const uint32_t Nn = a->N;
      const uint32_t txs = Nn / cta_N;
      const uint32_t core = (uint32_t)csr_read(VX_CSR_CORE_ID);
      const uint32_t t = core / CM + j * ((uint32_t)vx_num_cores() / CM);
      const uint32_t wmr = ((uint32_t)csr_read(VX_CSR_CTA_THREAD_ID_X) / VX_CFG_NUM_THREADS) % VX_CFG_ISSUE_WIDTH;
      auto pT = reinterpret_cast<ctx::output_t *>(a->C_addr)
              + (((t / txs) * CM + core % CM) * cta_M + wmr * ctx::xtileM) * Nn + (t % txs) * cta_N;
      ctx::store_matrix_sync(pT, fragC, Nn);
    }
  }
}
