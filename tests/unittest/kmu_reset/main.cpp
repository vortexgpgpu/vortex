// Copyright © 2019-2026
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// A device reset returns the KMU's launch fields that VX_kmu resets to their
// defaults: the kernel's register count to a full set, its TMEM columns to
// none and its cluster to one CTA. A launch after it that programs only its
// grid takes those defaults; one after a launch reset (between two kernels)
// keeps what the last launch programmed, as the RTL's registers do.

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include <VX_types.h>
#include "constants.h"
#include "kmu/kmu.h"
#include "simobject.h"

using namespace vortex;

namespace {

[[noreturn]] void fail(const std::string &message) {
  std::cerr << "FAILED: " << message << std::endl;
  std::exit(1);
}

// The core's launch lane: takes every CTA the KMU sends and admits it.
class Lane : public SimObject<Lane> {
public:
  SimPortIn<kmu_req_t> in{this, 4, &Lane::take};
  SimPortOut<kmu_credit_t> credit_out{this};
  using SimObject<Lane>::SimObject;
  bool take(kmu_req_t &req) {
    ctas.push_back(req);
    credit_out.send({true, true});
    return true;
  }
  std::vector<kmu_req_t> ctas;
};

// Programs a grid of `ctas` one-warp CTAs and runs it to its last CTA.
std::vector<kmu_req_t> launch(Kmu &kmu, Lane &lane, uint32_t ctas) {
  kmu.dcr_write(VX_DCR_KMU_GRID_DIM_X, ctas);
  kmu.dcr_write(VX_DCR_KMU_GRID_DIM_Y, 1);
  kmu.dcr_write(VX_DCR_KMU_GRID_DIM_Z, 1);
  kmu.dcr_write(VX_DCR_KMU_BLOCK_DIM_X, 1);
  kmu.dcr_write(VX_DCR_KMU_BLOCK_DIM_Y, 1);
  kmu.dcr_write(VX_DCR_KMU_BLOCK_DIM_Z, 1);
  kmu.dcr_write(VX_DCR_KMU_BLOCK_SIZE, 1);
  lane.ctas.clear();
  kmu.start();
  for (uint32_t i = 0; i < 1000 && lane.ctas.size() < ctas; ++i) {
    SimPlatform::instance().tick();
  }
  if (lane.ctas.size() != ctas) {
    fail("a launch of " + std::to_string(ctas) + " CTAs issued " + std::to_string(lane.ctas.size()));
  }
  // The last admissions reach the KMU before the next reset, as a launch
  // ends only when its CTAs are done.
  for (uint32_t i = 0; i < 8; ++i) {
    SimPlatform::instance().tick();
  }
  return lane.ctas;
}

void expect(const std::vector<kmu_req_t> &ctas, uint32_t num_regs, uint32_t cluster_x, const char *when) {
  for (auto &cta : ctas) {
    if (cta.num_regs != num_regs || cta.cluster_dim[0] != cluster_x || cta.cluster_dim[1] != 1
        || cta.cluster_dim[2] != 1) {
      fail(std::string(when) + ": a CTA took " + std::to_string(cta.num_regs) + " registers and a cluster of "
           + std::to_string(cta.cluster_dim[0]) + ", expected " + std::to_string(num_regs) + " and "
           + std::to_string(cluster_x));
    }
  }
}

} // namespace

int main() {
  auto &platform = SimPlatform::instance();
  auto kmu = Kmu::Create("kmu", 1, 1);
  auto lane = Lane::Create("lane");
  kmu->bus_out.at(0).bind(&lane->in);
  lane->credit_out.bind(&kmu->credit_in.at(0));
  platform.reset();

  // A kernel that names 32 registers, in clusters of two CTAs.
  kmu->dcr_write(VX_DCR_KMU_NUM_REGS, 32);
  kmu->dcr_write(VX_DCR_KMU_CLUSTER_DIM_X, 2);
  kmu->dcr_write(VX_DCR_KMU_CLUSTER_DIM_Y, 1);
  kmu->dcr_write(VX_DCR_KMU_CLUSTER_DIM_Z, 1);
  expect(launch(*kmu, *lane, 2), 32, 2, "the programmed launch");

  // The next kernel, after a launch reset, keeps them.
  platform.reset_launch();
  expect(launch(*kmu, *lane, 2), 32, 2, "after a launch reset");

  // After a device reset, a launch that programs only its grid takes the
  // defaults: every register, one CTA per cluster.
  platform.reset();
  expect(launch(*kmu, *lane, 1), MAX_NUM_REGS, 1, "after a device reset");

  std::cout << "PASSED!" << std::endl;
  return 0;
}
