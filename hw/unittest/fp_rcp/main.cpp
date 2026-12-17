// Copyright © 2019-2026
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

// Bit-exact check of VX_fp_rcp against the shared golden model's RCP
// (sw/common/tfu.cpp): special values, every mantissa in the binades given on
// the command line (both signs), every exponent at a mantissa stride, and
// random inputs.
//
// usage: fp_rcp [binades] [stride] [num_random]
//   binades: comma-separated biased exponents swept over all 2^23 mantissas

#include "VVX_fp_rcp.h"
#include "tfu.h"
#include "vl_simulator.h"

#include <VX_types.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <vector>

using Device = VVX_fp_rcp;
using namespace vortex::tfu;

namespace {

constexpr int kLatency = VX_FP_RCP_LATENCY;

const uint32_t kSpecials[] = {
    0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007fffff, 0x807fffff,
    0x00400000, 0x00800000, 0x80800000, 0x00800001, 0x3f800000, 0xbf800000,
    0x3f7fffff, 0x3f800001, 0x3fffffff, 0x40000000, 0x7e800000, 0x7effffff,
    0x7f000000, 0xfeffffff, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000,
    0x7fc00000, 0xffc00000, 0x7fa00000, 0x7f800001, 0xff800001, 0x7fffffff};

} // namespace

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);

  std::vector<uint32_t> binades = {127, 253, 254};
  uint32_t stride = 4099;
  size_t num_random = 200000;
  if (argc > 1) {
    binades.clear();
    for (char *tok = std::strtok(argv[1], ","); tok; tok = std::strtok(nullptr, ",")) {
      binades.push_back(uint32_t(std::strtoul(tok, nullptr, 0)) & 0xff);
    }
  }
  if (argc > 2) {
    stride = uint32_t(std::strtoul(argv[2], nullptr, 0));
  }
  if (argc > 3) {
    num_random = std::strtoull(argv[3], nullptr, 0);
  }
  if (stride == 0) {
    stride = 1;
  }

  std::vector<uint32_t> reqs;
  for (uint32_t x : kSpecials) {
    reqs.push_back(x);
  }
  for (uint32_t e : binades) {
    for (uint32_t s = 0; s < 2; ++s) {
      for (uint32_t m = 0; m < (1u << 23); ++m) {
        reqs.push_back((s << 31) | (e << 23) | m);
      }
    }
  }
  for (uint32_t s = 0; s < 2; ++s) {
    for (uint32_t e = 0; e < 256; ++e) {
      for (uint32_t m = 0; m < (1u << 23); m += stride) {
        reqs.push_back((s << 31) | (e << 23) | m);
      }
      reqs.push_back((s << 31) | (e << 23) | 0x7fffff);
    }
  }
  std::mt19937 rng(0x72637066u);
  for (size_t i = 0; i < num_random; ++i) {
    reqs.push_back(uint32_t(rng()));
  }

  vl_simulator<Device> sim;
  uint64_t ticks = 0;
  sim->enable = 1;
  sim->dataa = 0;
  ticks = sim.reset(ticks);

  std::deque<uint32_t> inflight;
  size_t feed = 0, checked = 0, errors = 0;

  for (size_t c = 0; c < reqs.size() + kLatency; ++c) {
    if (feed < reqs.size()) {
      sim->dataa = reqs[feed];
      inflight.push_back(reqs[feed]);
      ++feed;
    }
    ticks = sim.step(ticks, 2);

    if (c >= size_t(kLatency - 1) && !inflight.empty()) {
      uint32_t x = inflight.front();
      inflight.pop_front();
      uint32_t got = sim->result;
      uint32_t exp = eval(FN_RCP, x);
      if (got != exp) {
        if (errors < 20) {
          printf("MISMATCH rcp x=%08x : got %08x expected %08x\n", x, got, exp);
        }
        ++errors;
      }
      ++checked;
    }
  }

  printf("fp_rcp: checked=%zu errors=%zu\n%s\n", checked, errors, errors ? "FAILED" : "PASSED");
  return errors ? 1 : 0;
}
