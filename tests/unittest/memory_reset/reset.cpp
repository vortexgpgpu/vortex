// SPDX-License-Identifier: Apache-2.0

#include "memory.h"
#include <iostream>

using namespace vortex;

int main() {
  auto config = DramSim::platform_config();
  config.num_channels = 1;
  config.block_size = 64;
  auto memory = Memory::Create("reset", Memory::Config{1, config});
  SimPortOut<MemReq> requests(memory.get());
  requests.bind(memory->mem_req_in[0]);
  auto &platform = SimPlatform::instance();
  platform.reset();
  auto payload = std::make_shared<mem_block_t>();
  std::weak_ptr<mem_block_t> retained = payload;
  requests.send(MemReq(MemOp::LD, 0, payload), 0);
  payload.reset();
  for (unsigned i = 0; i < 10; ++i) {
    platform.tick();
  }
  std::cout << "Accepted: " << memory->perf_stats().reads << " refs: " << retained.use_count() << "\n";
  if (memory->perf_stats().reads != 1 || retained.expired()) {
    return 1;
  }
  platform.reset();
  for (unsigned i = 0; i < 500; ++i) {
    platform.tick();
  }
  std::cout << "Read references after reset: " << retained.use_count() << '\n';
  return !retained.expired();
}
