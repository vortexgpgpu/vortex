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

#include "kria_c.h"
#include "xrt_sim.h"

#include <VX_config.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

using namespace vortex;

namespace {

constexpr uint64_t PAGE_SIZE   = 4096;
constexpr uint64_t DEVICE_SIZE = 1ull << VX_CFG_PLATFORM_MEMORY_ADDR_WIDTH;

struct kria_device_t {
  xrt_sim sim;
  std::mutex mutex;
  std::map<uint64_t, uint64_t> host_mems;   // cp_addr -> size
  std::map<uint64_t, uint64_t> ranges;      // dev_addr -> size
};

kria_device_t* to_dev(kria_device_h hdev) {
  return reinterpret_cast<kria_device_t*>(hdev);
}

}

extern "C" {

kria_device_h kria_open(const char* /*path*/) {
  auto dev = new kria_device_t();
  if (dev->sim.init() != 0) {
    delete dev;
    return nullptr;
  }
  return dev;
}

int kria_close(kria_device_h hdev) {
  auto dev = to_dev(hdev);
  if (dev == nullptr) {
    return -1;
  }
  for (auto& it : dev->host_mems) {
    free(reinterpret_cast<void*>(it.first));
  }
  delete dev;
  return 0;
}

int kria_reg_write(kria_device_h hdev, uint32_t offset, uint32_t value) {
  auto dev = to_dev(hdev);
  if (dev == nullptr) {
    return -1;
  }
  return dev->sim.register_write(offset, value);
}

int kria_reg_read(kria_device_h hdev, uint32_t offset, uint32_t* value) {
  auto dev = to_dev(hdev);
  if (dev == nullptr || value == nullptr) {
    return -1;
  }
  return dev->sim.register_read(offset, value);
}

int kria_host_alloc(kria_device_h hdev, uint64_t size, void** host_ptr, uint64_t* cp_addr) {
  auto dev = to_dev(hdev);
  if (dev == nullptr || size == 0 || host_ptr == nullptr || cp_addr == nullptr) {
    return -1;
  }
  uint64_t asize = (size + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1);
  void* ptr = aligned_alloc(PAGE_SIZE, asize);
  if (ptr == nullptr) {
    return -1;
  }
  // The device's host port reaches device memory below DEVICE_SIZE, so a
  // host pointer there would alias it.
  if (reinterpret_cast<uint64_t>(ptr) < DEVICE_SIZE) {
    fprintf(stderr, "[KRIASIM] Error: host memory at %p falls inside the device "
                    "address space [0, 0x%llx)\n", ptr, (unsigned long long)DEVICE_SIZE);
    free(ptr);
    return -1;
  }
  memset(ptr, 0, asize);
  std::lock_guard<std::mutex> g(dev->mutex);
  dev->host_mems[reinterpret_cast<uint64_t>(ptr)] = asize;
  *host_ptr = ptr;
  *cp_addr  = reinterpret_cast<uint64_t>(ptr);
  return 0;
}

int kria_host_free(kria_device_h hdev, uint64_t cp_addr) {
  auto dev = to_dev(hdev);
  if (dev == nullptr) {
    return -1;
  }
  std::lock_guard<std::mutex> g(dev->mutex);
  auto it = dev->host_mems.find(cp_addr);
  if (it == dev->host_mems.end()) {
    return -1;
  }
  free(reinterpret_cast<void*>(cp_addr));
  dev->host_mems.erase(it);
  return 0;
}

int kria_map(kria_device_h hdev, uint64_t dev_addr, uint64_t size) {
  auto dev = to_dev(hdev);
  if (dev == nullptr) {
    return -1;
  }
  if (size == 0 || (dev_addr % PAGE_SIZE) != 0 || (size % PAGE_SIZE) != 0
   || dev_addr + size > DEVICE_SIZE) {
    fprintf(stderr, "[KRIASIM] Error: invalid device range [0x%llx, +0x%llx)\n",
            (unsigned long long)dev_addr, (unsigned long long)size);
    return -1;
  }
  std::lock_guard<std::mutex> g(dev->mutex);
  auto next = dev->ranges.lower_bound(dev_addr);
  if (next != dev->ranges.end() && next->first < dev_addr + size) {
    fprintf(stderr, "[KRIASIM] Error: device range [0x%llx, +0x%llx) overlaps a mapped one\n",
            (unsigned long long)dev_addr, (unsigned long long)size);
    return -1;
  }
  if (next != dev->ranges.begin()) {
    auto prev = std::prev(next);
    if (prev->first + prev->second > dev_addr) {
      fprintf(stderr, "[KRIASIM] Error: device range [0x%llx, +0x%llx) overlaps a mapped one\n",
              (unsigned long long)dev_addr, (unsigned long long)size);
      return -1;
    }
  }
  dev->ranges[dev_addr] = size;
  return 0;
}

int kria_irq_level(kria_device_h hdev, uint32_t line, uint32_t* level) {
  auto dev = to_dev(hdev);
  if (dev == nullptr || level == nullptr) {
    return -1;
  }
  return dev->sim.interrupt_level(line, level);
}

int kria_mem_write(kria_device_h hdev, uint64_t addr, uint64_t size, const void* data) {
  auto dev = to_dev(hdev);
  if (dev == nullptr || data == nullptr) {
    return -1;
  }
  return dev->sim.mem_write(0, addr, size, data);
}

int kria_mem_read(kria_device_h hdev, uint64_t addr, uint64_t size, void* data) {
  auto dev = to_dev(hdev);
  if (dev == nullptr || data == nullptr) {
    return -1;
  }
  return dev->sim.mem_read(0, addr, size, data);
}

int kria_unmap(kria_device_h hdev, uint64_t dev_addr) {
  auto dev = to_dev(hdev);
  if (dev == nullptr) {
    return -1;
  }
  std::lock_guard<std::mutex> g(dev->mutex);
  if (dev->ranges.erase(dev_addr) == 0) {
    fprintf(stderr, "[KRIASIM] Error: no device range is mapped at 0x%llx\n",
            (unsigned long long)dev_addr);
    return -1;
  }
  return 0;
}

}
