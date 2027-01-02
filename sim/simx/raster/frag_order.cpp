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

#include "frag_order.h"
#include "raster_unit.h"
#include <algorithm>
#include <cassert>
#include <util.h>

using namespace vortex;

void FragOrder::reset() {
  held_.reset();
  waiting_.reset();
  granted_.reset();
  for (auto &m : conflict_) {
    m.reset();
  }
  for (auto &m : older_) {
    m.reset();
  }
  release_reg_.valid = false;
}

// The footprint of a fragment warp: quad q's stamp is the lane words of
// lanes 4q..4q+3, and only the quads its launch packed count (its active-lane
// count, four per quad).
FragOrder::Footprint FragOrder::footprint(const FragLaunch &launch) {
  constexpr uint32_t kQuadLanes = VX_FRAG_QUAD_LANES;
  constexpr uint32_t kSigLog = 3;
  constexpr uint32_t kSigDim = 1u << kSigLog;
  constexpr uint32_t kPosMask = (1u << frag_stamp::kPosBits) - 1u;
  static_assert(kSigDim * kSigDim <= 64, "the footprint signature is at most 64 bits");
  const uint32_t quads = launch.lanes / kQuadLanes;
  Footprint fp;
  for (uint32_t q = 0; q < quads && q < VX_CFG_NUM_THREADS / kQuadLanes; ++q) {
    const auto stamp = frag_stamp::gather(launch.lane_words, q * kQuadLanes);
    uint32_t qy = uint32_t(stamp >> (frag_stamp::kPidBits + frag_stamp::kMaskBits)) & kPosMask;
    uint32_t qx = uint32_t(stamp >> (frag_stamp::kPidBits + frag_stamp::kMaskBits + frag_stamp::kPosBits)) & kPosMask;
    fp.sig |= uint64_t(1) << ((qy & (kSigDim - 1)) * kSigDim + (qx & (kSigDim - 1)));
    if (q == 0) {
      fp.x0 = fp.x1 = qx;
      fp.y0 = fp.y1 = qy;
    } else {
      fp.x0 = std::min(fp.x0, qx);
      fp.x1 = std::max(fp.x1, qx);
      fp.y0 = std::min(fp.y0, qy);
      fp.y1 = std::max(fp.y1, qy);
    }
  }
  return fp;
}

// Whether two fragment warps may cover a common pixel. A shared pixel is a
// shared quad, which lies in both boxes and sets the same signature bit, so a
// false here proves the warps disjoint.
bool FragOrder::overlap(const Footprint &a, const Footprint &b) {
#if defined(VX_DBG_FRAG_ORDER_MODE) && VX_DBG_FRAG_ORDER_MODE == 0
  (void)a;
  (void)b;
  return true; // known-bad test control: strict launch order
#elif defined(VX_DBG_FRAG_ORDER_MODE) && VX_DBG_FRAG_ORDER_MODE == 2
  (void)a;
  (void)b;
  return false; // known-bad test control: no ordering at all
#else
  return (a.sig & b.sig) != 0 && a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1;
#endif
}

void FragOrder::launch(uint32_t wid, const Footprint &fp) {
  assert(!held_.test(wid)); // the slot's previous warp released
  WarpMask conflict, older;
  for (uint32_t j = 0; j < VX_CFG_NUM_WARPS; ++j) {
    if (!held_.test(j)) {
      continue;
    }
    older.set(j);
    if (overlap(fp_[j], fp)) {
      conflict.set(j);
    }
  }
  fp_[wid] = fp;
  conflict_[wid] = conflict;
  older_[wid] = older;
  held_.set(wid);
}

void FragOrder::wait(uint32_t wid) {
  assert(held_.test(wid));
  assert(!waiting_.test(wid));
  ++perf_waits_;
  if (conflict_[wid].none()) {
    if (older_[wid].any()) {
      ++perf_skips_; // granted while an older ticket is still held
    }
    granted_.set(wid);
    return;
  }
  waiting_.set(wid);
}

void FragOrder::post_release(uint32_t wid) {
  if (VX_CFG_NUM_SFU_BLOCKS != 1) {
    this->release(wid);
    return;
  }
  assert(!release_reg_.valid); // the warp-control port takes one op per cycle
  release_reg_.valid = true;
  release_reg_.wid = wid;
}

void FragOrder::exit(uint32_t wid) {
  if (held_.test(wid)) {
    // an exit release does not drain the warp's stores (see release())
    for (uint32_t w = 0; w < VX_CFG_NUM_WARPS; ++w) {
      VX_ASSERT(!(waiting_.test(w) && conflict_[w].test(wid)),
                "fragment warp " << wid << " exited unreleased while waiting warp " << w << " depends on it");
    }
    this->release(wid);
  }
}

// An explicit release comes from a warp past its wait. A release at exit
// orders but does not drain the warp's stores (only FRAG_RELEASE does), so it
// must never be what admits a waiting warp: a merge another warp depends on
// ends with FRAG_RELEASE.
void FragOrder::release(uint32_t wid) {
  assert(held_.test(wid));
  held_.reset(wid);
  for (uint32_t w = 0; w < VX_CFG_NUM_WARPS; ++w) {
    older_[w].reset(wid);
    if (!conflict_[w].test(wid)) {
      continue;
    }
    conflict_[w].reset(wid);
    if (waiting_.test(w) && conflict_[w].none()) {
      waiting_.reset(w);
      granted_.set(w);
    }
  }
}

std::vector<uint32_t> FragOrder::tick(const std::vector<FragStart> &frag_starts) {
  // the launches, in the order the dispatcher fired them
  for (const FragStart &start : frag_starts) {
    this->launch(start.wid, footprint(start.launch));
  }
  if (release_reg_.valid) {
    release_reg_.valid = false;
    this->release(release_reg_.wid);
  }
  std::vector<uint32_t> resumed;
  for (uint32_t w = 0; granted_.any() && w < VX_CFG_NUM_WARPS; ++w) {
    if (granted_.test(w)) {
      granted_.reset(w);
      resumed.push_back(w);
    }
  }
  return resumed;
}
