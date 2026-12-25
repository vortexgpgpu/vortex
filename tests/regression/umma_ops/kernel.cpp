#include "common.h"
#include <vx_spawn2.h>
#include <vx_tensor.h>
#include <vx_umma.h>
#include <vx_intrinsics.h>
#include <vx_barrier.h>

// The UMMA engine by itself: the CTA stages `slabs` K steps of A and
// B into shared memory once, and one warp then issues nothing but tc.mma, each
// a K step that reads its A and B from shared memory again and accumulates
// into the same TMEM columns. A tc.commit after the last op signals completion.
namespace vt = vortex::tensor;
namespace tm = vortex::tmem;
using ctx = vt::wgmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, false, UMMA_NRC>;
using wg_cfg = vt::wgmma_config_t<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, UMMA_NRC>;

// One K step: fedpK words per A row and per B column.
constexpr uint32_t kStepBytes = wg_cfg::fedpK * 4;

// The tc.commits on the done barrier, each one arrival beside the warps',
// and the count each carries (another count than the barrier's is a negative
// control for the tc.commit count check).
#ifndef UMMA_COMMITS
#define UMMA_COMMITS 1
#endif
#ifndef UMMA_COMMIT_COUNT
#define UMMA_COMMIT_COUNT (num_warps + UMMA_COMMITS)
#endif

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t tid = threadIdx.x;
  const uint32_t num_threads = blockDim.x;
  const uint32_t warp_rank = tid / VX_CFG_NUM_THREADS;
  const uint32_t num_warps = num_threads / VX_CFG_NUM_THREADS;
  const uint32_t cta = blockIdx.x;
  const uint32_t N = arg->N;
  const uint32_t slabs = arg->slabs;
  const uint32_t mode = arg->mode;

  const uint32_t cta_M = num_warps * ctx::xtileM;
  const uint32_t a_bytes = cta_M * kStepBytes;  // one slab of A
  const uint32_t b_bytes = N * kStepBytes;      // one slab of B
  const uint32_t src_words = slabs * (a_bytes + b_bytes) / 4;

  auto lmem = reinterpret_cast<uint8_t*>(__local_mem());
  auto tmem_slot = reinterpret_cast<volatile uint32_t*>(lmem);
  auto smem = reinterpret_cast<uint32_t*>(lmem + TMEM_SLOT_BYTES);
  auto src = reinterpret_cast<const uint32_t*>(arg->src_addr) + cta * src_words;

  const uint32_t cta_id = get_local_group_id();
  const uint32_t sync_bar = cta_id | (0 << 8);
  const uint32_t done_bar = cta_id | (1 << 8);

  const uint32_t a_cols = (mode == MODE_A_TMEM) ? slabs * wg_cfg::fedpK : 0;
  const uint32_t tmem_cols = tm::alloc_cols(N + a_cols);
  if (warp_rank == 0) {
    uint32_t col = tm::alloc(tmem_cols);
    if (vx_thread_id() == 0) {
      *tmem_slot = col;
    }
  }
  for (uint32_t i = tid; i < src_words; i += num_threads) {
    smem[i] = src[i];
  }
  vx_barrier(sync_bar, num_warps);
  const uint32_t taddr = *tmem_slot;
#ifdef TMEM_A_LAST
  const uint32_t a_col = taddr + tmem_cols - a_cols;
#else
  const uint32_t a_col = taddr + N;
#endif

  if (warp_rank == 0) {
    const uint32_t a_off = vt::smem_offset(smem);
    const uint32_t b_off = a_off + slabs * a_bytes;
    const uint32_t ldb = kStepBytes;
    const uint32_t b_step = b_bytes;
    const uint32_t n_frag = N / ctx::tcN;
    const uint32_t iters = arg->iters;
    const uint32_t cp_batch = arg->cp_batch;
    if (mode == MODE_A_TMEM) {
      for (uint32_t i = 0; i < iters; ++i) {
        uint32_t s = i & (slabs - 1);
        if ((s & (cp_batch - 1)) == 0) {
#ifdef UMMA_CP_OVERRUN
          const auto last_row = csr_read_nv(VX_CSR_LOCAL_MEM_BASE) + VX_CFG_LMEM_SIZE
                              - VX_CFG_LMEM_NUM_BANKS * (VX_CFG_XLEN / 8);
          vortex::umma::cp(a_col, reinterpret_cast<void*>(last_row), wg_cfg::fedpK);
#else
          vortex::umma::cp(a_col + s * wg_cfg::fedpK, reinterpret_cast<uint8_t*>(smem) + s * a_bytes,
                 cp_batch * wg_cfg::fedpK);
#endif
        }
        vortex::umma::mma(vt::make_idesc<vt::ITYPE>(n_frag, taddr, i == 0),
                tm::tmem_col{a_col + s * wg_cfg::fedpK},
                vt::smem_desc(b_off + s * b_step, ldb));
      }
    } else {
      for (uint32_t i = 0; i < iters; ++i) {
        uint32_t s = i & (slabs - 1);
        vortex::umma::mma(vt::make_idesc<vt::ITYPE>(n_frag, taddr, i == 0),
                vt::smem_desc(a_off + s * a_bytes, kStepBytes),
                vt::smem_desc(b_off + s * b_step, ldb));
      }
    }
    for (uint32_t c = 0; c < UMMA_COMMITS; ++c)
      vortex::umma::commit(done_bar, UMMA_COMMIT_COUNT);
  }
  vx_barrier(done_bar, num_warps + UMMA_COMMITS);

  // Warp r drains its block's lanes, M rows [r*xtileM, (r+1)*xtileM).
  const uint32_t lane = tm::warp_lane();
  auto pC = reinterpret_cast<ctx::output_t*>(arg->C_addr) + (cta * cta_M + lane) * N;
  for (uint32_t c = 0; c < N; c += ctx::xtileN) {
    ctx::fragment_acc fragC;
    tm::load<tm::FRAGMENT>(fragC, tm::make_taddr(lane, taddr + c));
    ctx::store_matrix_sync(pC + c, fragC, N);
  }

  vx_barrier(sync_bar, num_warps);
  if (warp_rank == 0) {
#ifdef TMEM_BAD_FREE
    tm::dealloc(taddr + TMEM_BAD_FREE, 32);
#elif !defined(TMEM_SKIP_FREE)
    tm::dealloc(taddr, tmem_cols);
#endif
  }
}
