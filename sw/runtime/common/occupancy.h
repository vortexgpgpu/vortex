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

#include <cstdint>

namespace vx {

// Warps of a kernel that a core's register file holds at once. A kernel's
// warp takes `regs` rows (x registers per thread; 0 = every register, the
// device's `set_regs` = VX_CAPS_NUM_RV_REGS, as is a count above it; rounded
// up to a multiple of 4) of one of `parts` operand
// collectors of `rows` rows each, and warps interleave across the collectors:
// warp w takes set w / parts of its collector and fits iff
// (w / parts + 1) * regs <= rows. So the first (rows / regs) * parts warp
// slots fit, at most `num_warps`. This is the rule of the CTA dispatcher
// (VX_cta_dispatch.sv warp_fits, SimX CtaDispatcher::fitting_warps) and the
// count VX_CSR_RESIDENT_WARPS reads. A device that does not report its
// register file (rows or parts 0) holds every warp.
inline uint64_t gpr_fit_warps(uint64_t num_warps, uint64_t rows, uint64_t parts,
                              uint64_t set_regs, uint64_t regs) {
  if (rows == 0 || parts == 0 || set_regs == 0) {
    return num_warps;
  }
  // the dispatcher's register count: 0, or a count above the set, is the
  // whole set; a count takes whole rows of 4
  const uint64_t r = (regs == 0 || regs > set_regs) ? set_regs : (regs + 3) / 4 * 4;
  const uint64_t fit = (rows / r) * parts;
  return (fit < num_warps) ? fit : num_warps;
}

} // namespace vx
