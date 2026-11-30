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

// The C++ command processor's launch FSM retires every CMD_LAUNCH of a ring:
//  - on a backend busy from its start whose kernel is done before the CP's
//    next tick (busy never reads high), and
//  - on a backend whose busy rises some polls after the start.

#include "cmd_processor.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace vortex;

namespace {

constexpr uint64_t kRingBase   = 0x10000;
constexpr uint64_t kCmplAddr   = 0x100;
constexpr uint32_t kRingLog2   = 16;
constexpr uint8_t  kOpLaunch   = 0x06;
constexpr uint32_t kLaunchSize = 12;
constexpr uint32_t kLaunches   = 3;
constexpr int      kMaxTicks   = 10000;

struct Device {
  std::vector<uint8_t> mem = std::vector<uint8_t>(1u << 20, 0);
  uint32_t starts = 0;
  uint32_t polls_left = 0;   // polls the running kernel still reads busy
};

// Returns the number of launches the CP retired.
uint64_t run(bool busy_from_start, uint32_t busy_polls) {
  Device dev;
  CommandProcessor::Hooks h;
  h.dram_read = [&](uint64_t addr, void* dst, std::size_t bytes) {
    std::memcpy(dst, dev.mem.data() + addr, bytes);
  };
  h.dram_write = [&](uint64_t addr, const void* src, std::size_t bytes) {
    std::memcpy(dev.mem.data() + addr, src, bytes);
  };
  h.vortex_dcr_write = [](uint32_t, uint32_t) {};
  h.vortex_dcr_read = [](uint32_t, uint32_t) -> uint32_t { return 0; };
  h.vortex_start = [&]() {
    ++dev.starts;
    dev.polls_left = busy_polls;
  };
  h.vortex_busy = [&]() -> bool {
    if (dev.polls_left == 0) {
      return false;
    }
    --dev.polls_left;
    return true;
  };
  h.busy_from_start = busy_from_start;

  CommandProcessor cp(h);
  for (uint32_t i = 0; i < kLaunches; ++i) {
    dev.mem[kRingBase + i * kLaunchSize] = kOpLaunch;
  }
  cp.mmio_write(0x100, uint32_t(kRingBase));
  cp.mmio_write(0x104, uint32_t(kRingBase >> 32));
  cp.mmio_write(0x110, uint32_t(kCmplAddr));
  cp.mmio_write(0x114, uint32_t(kCmplAddr >> 32));
  cp.mmio_write(0x118, kRingLog2);
  cp.mmio_write(0x11C, 1);                        // queue enable
  cp.mmio_write(0x000, 1);                        // global enable
  cp.mmio_write(0x120, kLaunches * kLaunchSize);  // tail, then its commit
  cp.mmio_write(0x124, 0);

  for (int t = 0; t < kMaxTicks && cp.mmio_read(0x128) < kLaunches; ++t) {
    cp.tick();
  }
  uint64_t cmpl = 0;
  std::memcpy(&cmpl, dev.mem.data() + kCmplAddr, sizeof(cmpl));
  if (dev.starts != cmpl) {
    std::printf("FAILED: %u starts, %lu completions published\n",
                dev.starts, (unsigned long)cmpl);
    return 0;
  }
  return cp.mmio_read(0x128);
}

} // namespace

int main() {
  int errors = 0;
  struct Case { const char* name; bool busy_from_start; uint32_t busy_polls; };
  const Case cases[] = {
    {"busy from start, done before the next tick", true, 0},
    {"busy from start, done after 5 polls",        true, 5},
    {"busy rises late, done after 5 polls",        false, 5},
  };
  for (const auto& c : cases) {
    uint64_t retired = run(c.busy_from_start, c.busy_polls);
    if (retired != kLaunches) {
      std::printf("FAILED: %s: %lu of %u launches retired\n",
                  c.name, (unsigned long)retired, kLaunches);
      ++errors;
    }
  }
  if (errors != 0) {
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
