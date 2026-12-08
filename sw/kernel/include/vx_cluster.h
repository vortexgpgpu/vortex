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

// Thread-block clusters spread over the cores of a socket, with DXA multicast
// to the cluster's CTAs (CUDA cluster launch + cp.async.bulk.tensor
// .multicast::cluster + a remote mbarrier arrive).
//
// Placement: a spread cluster of K CTAs runs one CTA per core on K
// consecutive cores of one socket (VX_CFG_SOCKET_SIZE a multiple of K), so
// every CTA sits in CTA slot 0 of its core. The host launches a persistent
// grid of one CTA per core and asks for more than half the LMEM, so a core
// holds one CTA. A CTA's rank is its core's index within the group of K cores.
//
// Multicast (needs VX_CFG_DXA_MCAST_XSM): cta_mask bit r names rank r; the
// data lands at the issuer's LMEM offset in every receiver, and the completion
// on the receiver's copy of the issuer's barrier, as with NVIDIA's ctaMask.
//
// Remote arrive: one transaction event on barrier `barrier_id` of every rank
// in `cta_mask`, carried by a DXA multicast of a box that lies wholly outside
// its tensor, so the DXA reads no memory and writes the descriptor's fill
// value to `scratch` in each receiver before completing. The descriptor
// `notify_desc` is a 1D tensor of one element of 4 bytes, box 1 (the host
// programs it once, vortex::dxa::program_1d(dev, slot, any_addr, 1, 1, 4)).
// A receiver counts the event with expect_tx(1) per sender, BEFORE the sender
// can issue it.

#include <vx_dxa.h>
#include <vx_intrinsics.h>

namespace vortex {
namespace cluster {

// The rank of this CTA in its spread cluster of `num_ctas` CTAs.
inline uint32_t spread_rank(uint32_t num_ctas) {
  return (uint32_t)vx_core_id() % num_ctas;
}

// The spread cluster this CTA belongs to, and how many the grid holds.
inline uint32_t spread_id(uint32_t num_ctas) {
  return (uint32_t)vx_core_id() / num_ctas;
}
inline uint32_t spread_count(uint32_t num_ctas) {
  return (uint32_t)vx_num_cores() / num_ctas;
}

// Every rank of a cluster of `num_ctas`, and every rank but `rank`.
inline uint32_t mask_all(uint32_t num_ctas) {
  return vx_dxa_group_mask(num_ctas);
}
inline uint32_t mask_peers(uint32_t num_ctas, uint32_t rank) {
  return vx_dxa_group_mask(num_ctas) & ~(1u << rank);
}

// A 2D box to the CTAs in cta_mask, issued by rank `rank`.
inline void multicast_2d(uint32_t desc_slot, uint32_t barrier_id,
                         const void *smem_addr, uint32_t coord0,
                         uint32_t coord1, uint32_t cta_mask, uint32_t rank) {
  vx_dxa_issue_2d_multicast_wg(desc_slot, vx_dxa_mc_bar(barrier_id, rank),
                               smem_addr, coord0, coord1, cta_mask);
}

// One transaction event on barrier_id of every CTA in cta_mask.
inline void arrive_remote(uint32_t notify_desc, uint32_t barrier_id,
                          const void *scratch, uint32_t cta_mask,
                          uint32_t rank) {
  vx_dxa_issue_1d_multicast_wg(notify_desc, vx_dxa_mc_bar(barrier_id, rank),
                               scratch, /*coord0=*/1, cta_mask);
}

} // namespace cluster
} // namespace vortex
