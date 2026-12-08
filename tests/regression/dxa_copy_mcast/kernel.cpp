// dxa_copy_mcast — Intra-core DXA multicast copy test.
//
// `num_recv` single-warp CTAs co-resident on one core all fetch the SAME tile
// from GMEM via a single DXA multicast issued by CTA 0. Each receiver then
// writes its SMEM copy to a distinct dst region for host verification.

#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_dxa.h>
#include <vx_barrier.h>

#include "common.h"

constexpr uint32_t kDescSrc = 0;

__kernel void kernel_main(kernel_arg_t* arg) {
  const size_t   cta_id    = get_local_group_id();
  const size_t   tile_rows = arg->tile_rows;
  const size_t   tile_cols = arg->tile_cols;
  const uint32_t num_recv  = arg->num_recv;

  auto shmem = reinterpret_cast<TYPE*>(__local_mem());

  // Naming:
  //   local_bar — per-CTA bar (vortex::barrier); receives MY multicast event.
  //   group_bar — local-group-shared bar (vortex::group_barrier); K members
  //               rendezvous here so every receiver's expect_tx is visible
  //               before rank-0 fires the multicast.
  vortex::barrier        local_bar(0);
  vortex::group_barrier  group_bar(1, num_recv);
  const bool is_loader_warp = (get_sub_group_id() == 0);

  if (arg->mode == 0) {
    if (is_loader_warp) {
      // Helper bundles expect_tx + sync_and_issue so the mask <-> expect_tx
      // invariant cannot be violated by hand. Mask = (1<<num_recv) - 1.
      vortex::dxa_multicast_2d mc(kDescSrc, num_recv, local_bar, group_bar);
      mc.sync_and_issue(shmem, /*coord0=*/0, /*coord1=*/0);
    }
    // ALL warps of THIS CTA wait for the multicast release to land in LMEM.
    local_bar.arrive_and_wait();
  } else {
    // Absolute-rank masks: any issuer, any subset (single-warp CTAs).
    const uint32_t rank     = get_cluster_rank();
    const uint32_t issuer   = mc_issuer(arg->mode, num_recv);
    const uint32_t mask     = mc_mask(arg->mode, num_recv);
    const bool     receives = (mask >> rank) & 1u;
    const size_t   col      = threadIdx.x;
    for (size_t r = 0; r < tile_rows; ++r) {
      if (col < tile_cols) shmem[r * tile_cols + col] = MC_SENTINEL;
    }
    vx_fence();
    if (receives) local_bar.expect_tx(1);
    group_bar.arrive_and_wait();      // every receiver has armed its barrier
    if (rank == issuer) {
      vx_dxa_issue_2d_multicast_wg(kDescSrc, vx_dxa_mc_bar(local_bar.id(), issuer),
                                   shmem, 0, 0, mask);
    }
    if (receives) local_bar.arrive_and_wait();
    group_bar.arrive_and_wait();      // all receivers landed: no write in flight
  }

  // Store the received tile to dst region for host verification.
  // Layout: dst[cta_id * tile_elems + r * tile_cols + c]
  auto dst = reinterpret_cast<TYPE*>(arg->dst_addr);
  const size_t tile_elems = tile_rows * tile_cols;
  const size_t l_col = threadIdx.x;
  for (size_t r = 0; r < tile_rows; ++r) {
    if (l_col < tile_cols) {
      dst[cta_id * tile_elems + r * tile_cols + l_col] =
          shmem[r * tile_cols + l_col];
    }
  }

  (void)arg->src_addr;
  (void)arg->src_row_stride;
}
