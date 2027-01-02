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

#include "VX_types.h"
#include <cstdint>
#include <vx_gfx_abi.h>

namespace vortex {

// RasterStamp — one quad the rasterizer emits: pos_mask = (pos_y << (4 +
// kPosBits)) | (pos_x << 4) | coverage, positions in quads. A stamp with no
// coverage is a filler the packer skips.
struct RasterStamp {
  uint32_t pos_mask = 0;
  uint32_t pid      = 0;
  // Pixel p's sample coverage in bits [4p, 4p+4): all four samples under 4x
  // multisampling, bit 0 alone at one sample. A pixel's bit in pos_mask is set
  // when any of its samples is.
  uint32_t smask = 0;
  // The samples of smask that passed early-Z (all of them where it did not test).
  uint32_t zmask = 0;
};

// The fragment stamp a fragment launch carries: the quad's
// {zmask[4][4], pos_x, pos_y, mask[4][4], pid} with pid in the low bits, mask[p]
// being pixel p's sample coverage and zmask[p] its samples past early-Z (no
// zmask without early-Z built), striped across the quad's four lanes, lane
// `sub` holding slice `sub`. The FRAG_* CSRs gather the four slices back.
namespace frag_stamp {

constexpr uint32_t kPosBits = VX_RASTER_DIM_BITS - 1;
constexpr uint32_t kPidBits = VX_RASTER_PID_BITS;
constexpr uint32_t kMaskBits = 4 * 4;
constexpr uint32_t kZmaskBits = VX_CFG_RASTER_EARLYZ_ENABLED ? kMaskBits : 0;
constexpr uint32_t kZmaskShift = kPidBits + kMaskBits + 2 * kPosBits;
constexpr uint32_t kBits = kZmaskBits + 2 * kPosBits + kMaskBits + kPidBits;
constexpr uint32_t kLaneBits = kBits / VX_FRAG_QUAD_LANES;
static_assert(kBits % VX_FRAG_QUAD_LANES == 0, "the stamp must divide evenly across the quad's lanes");
static_assert(kBits <= 128 && kLaneBits < 32, "a stamp slice must fit a lane word");

using Stamp = unsigned __int128;

inline Stamp pack(const RasterStamp &s) {
  constexpr uint32_t pos_mask = (1u << kPosBits) - 1u;
  Stamp qx = (s.pos_mask >> 4) & pos_mask;
  Stamp qy = (s.pos_mask >> (4 + kPosBits)) & pos_mask;
  Stamp mask = s.smask & 0xffffu;
  Stamp zmask = kZmaskBits ? (s.zmask & 0xffffu) : 0u;
  Stamp pid = s.pid & ((uint32_t(1) << kPidBits) - 1);
  return pid | (mask << kPidBits) | (qy << (kPidBits + kMaskBits)) | (qx << (kPidBits + kMaskBits + kPosBits))
       | (zmask << kZmaskShift);
}

inline uint32_t lane_slice(Stamp stamp, uint32_t sub) {
  return uint32_t(stamp >> (sub * kLaneBits)) & ((uint32_t(1) << kLaneBits) - 1);
}

// The stamp of the quad that lane `lane` belongs to, from the warp's lane words.
template <typename Words>
Stamp gather(const Words &lane_words, uint32_t lane) {
  uint32_t base = lane & ~(VX_FRAG_QUAD_LANES - 1u);
  Stamp stamp = 0;
  for (uint32_t sub = 0; sub < VX_FRAG_QUAD_LANES; ++sub) {
    stamp |= Stamp(lane_words[base + sub] & ((uint32_t(1) << kLaneBits) - 1)) << (sub * kLaneBits);
  }
  return stamp;
}

// FRAG_MASK of lane `lane`: its pixel's sample coverage.
inline uint32_t frag_mask(Stamp stamp, uint32_t lane) {
  uint32_t sub = lane & (VX_FRAG_QUAD_LANES - 1u);
  return uint32_t(stamp >> (kPidBits + 4 * sub)) & 0xfu;
}

// FRAG_ZMASK of lane `lane`: the samples of its coverage that passed early-Z.
inline uint32_t frag_zmask(Stamp stamp, uint32_t lane) {
  uint32_t sub = lane & (VX_FRAG_QUAD_LANES - 1u);
  return kZmaskBits ? (uint32_t(stamp >> (kZmaskShift + 4 * sub)) & 0xfu) : frag_mask(stamp, lane);
}

// FRAG_POS of lane `lane`: its pixel in the quad, x in [15:0], y in [30:16],
// and bit 31 set when the primitive covers it (a helper lane otherwise).
inline uint32_t frag_pos(Stamp stamp, uint32_t lane) {
  constexpr uint32_t pos_mask = (1u << kPosBits) - 1u;
  uint32_t sub = lane & (VX_FRAG_QUAD_LANES - 1u);
  uint32_t qy = uint32_t(stamp >> (kPidBits + kMaskBits)) & pos_mask;
  uint32_t qx = uint32_t(stamp >> (kPidBits + kMaskBits + kPosBits)) & pos_mask;
  uint32_t x = 2 * qx + (sub & 1);
  uint32_t y = 2 * qy + (sub >> 1);
  uint32_t covered = (frag_mask(stamp, lane) != 0);
  return x | (y << 16) | (covered << 31);
}

inline uint32_t frag_pid(Stamp stamp) {
  return uint32_t(stamp) & ((uint32_t(1) << kPidBits) - 1);
}

} // namespace frag_stamp

class RasterCore;

} // namespace vortex
