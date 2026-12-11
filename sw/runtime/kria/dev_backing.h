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

// Device-address backing of a Kria AFU (sw/driver/kria, VXK_IOC_MAP): the
// runtime's dev_mem_map/dev_mem_unmap on whole pages. Device allocations are
// cache-line granular, so two of them can share a page. Pages are counted per
// range that covers them; a backing range is only released once none of its
// pages is still in use. The owner supplies how a backing range is mapped and
// unmapped (the driver's ioctls, or the kriasim model's).

#pragma once

#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

namespace vortex {

class dev_backing_t {
public:
  static constexpr uint64_t kPageSize = 4096;

  using map_fn   = std::function<int(uint64_t addr, uint64_t size)>;
  using unmap_fn = std::function<int(uint64_t addr)>;

  dev_backing_t(map_fn map, unmap_fn unmap)
    : backing_map_(std::move(map)), backing_unmap_(std::move(unmap)) {}

  int map(uint64_t addr, uint64_t size) {
    if (size == 0) {
      return -1;
    }
    std::lock_guard<std::mutex> g(mu_);
    if (ranges_.count(addr) != 0) {
      printf("[VXDRV] Error: device range 0x%llx is already mapped\n",
             (unsigned long long)addr);
      return -1;
    }
    uint64_t first = addr / kPageSize;
    uint64_t last  = (addr + size + kPageSize - 1) / kPageSize;
    // Back every maximal run of pages nobody holds yet.
    std::vector<uint64_t> added;
    uint64_t p = first;
    while (p < last) {
      if (pages_.count(p) != 0) {
        ++p;
        continue;
      }
      uint64_t q = p;
      while (q < last && pages_.count(q) == 0) {
        ++q;
      }
      int err = backing_map_(p * kPageSize, (q - p) * kPageSize);
      if (err != 0) {
        for (auto b : added) {
          this->drop_backing(b);
        }
        return err;
      }
      backings_[p] = {q - p, 0};
      for (uint64_t i = p; i < q; ++i) {
        pages_[i] = {0, p};
      }
      added.push_back(p);
      p = q;
    }
    for (uint64_t i = first; i < last; ++i) {
      this->acquire_page(i);
    }
    ranges_[addr] = {first, last};
    return 0;
  }

  int unmap(uint64_t addr) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = ranges_.find(addr);
    if (it == ranges_.end()) {
      return -1;
    }
    auto r = it->second;
    ranges_.erase(it);
    return this->release_pages(r.first, r.last);
  }

private:
  struct page_t {
    uint32_t refs;
    uint64_t backing;   // first page of the backing range holding it
  };

  struct backing_t {
    uint64_t pages;
    uint64_t live;      // pages of the range with refs > 0
  };

  struct range_t {
    uint64_t first;
    uint64_t last;
  };

  void acquire_page(uint64_t p) {
    auto& pg = pages_.at(p);
    if (pg.refs++ == 0) {
      ++backings_.at(pg.backing).live;
    }
  }

  int release_pages(uint64_t first, uint64_t last) {
    int ret = 0;
    for (uint64_t i = first; i < last; ++i) {
      auto pit = pages_.find(i);
      if (pit == pages_.end() || pit->second.refs == 0) {
        continue;
      }
      if (--pit->second.refs != 0) {
        continue;
      }
      uint64_t b = pit->second.backing;
      if (--backings_.at(b).live != 0) {
        continue;
      }
      if (this->drop_backing(b) != 0) {
        ret = -1;
      }
    }
    return ret;
  }

  int drop_backing(uint64_t b) {
    auto it = backings_.find(b);
    for (uint64_t j = b; j < b + it->second.pages; ++j) {
      pages_.erase(j);
    }
    backings_.erase(it);
    return backing_unmap_(b * kPageSize);
  }

  map_fn                        backing_map_;
  unmap_fn                      backing_unmap_;
  std::mutex                    mu_;
  std::map<uint64_t, page_t>    pages_;
  std::map<uint64_t, backing_t> backings_;
  std::map<uint64_t, range_t>   ranges_;
};

} // namespace vortex
