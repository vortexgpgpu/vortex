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

#include <algorithm>
#include <cstdint>

namespace vortex {

// Launch prefetch (VX_launch_prefetch): once the icache is flushed, the first
// CTA presented to the core starts a read of `lines` lines from the line of its
// startup PC, within the PC's 4 KB page. Each line is read as its
// line_size / fill_size fills (fill_size: what one icache miss brings in, the
// line or the sector of a sectored cache), so every byte of the lines is
// filled. The core sends the reads on the icache port's flush input and drops
// their responses. A flush re-arms the unit and drops the reads not yet sent.
class LaunchPrefetch {
public:
  static constexpr uint64_t kPageSize = 4096;

  LaunchPrefetch(uint32_t lines, uint32_t line_size, uint32_t fill_size)
      : fills_(uint64_t(lines) * (line_size / fill_size))
      , line_size_(line_size)
      , fill_size_(fill_size) {}

  // device reset or a flush of the cache
  void arm() {
    armed_ = true;
    left_ = 0;
  }

  // a CTA presented to the core, with its launch address
  void trigger(uint64_t base) {
    if (!armed_) {
      return;
    }
    armed_ = false;
    next_ = base & ~uint64_t(line_size_ - 1);
    uint64_t page_end = (next_ | (kPageSize - 1)) + 1;
    left_ = std::min<uint64_t>(fills_, (page_end - next_) / fill_size_);
  }

  bool pending() const { return left_ != 0; }

  // the next fill to read; pop() once it is sent
  uint64_t addr() const { return next_; }

  void pop() {
    next_ += fill_size_;
    --left_;
  }

private:
  uint64_t fills_;
  uint32_t line_size_;
  uint32_t fill_size_;
  bool armed_ = true;
  uint64_t next_ = 0;
  uint64_t left_ = 0;
};

} // namespace vortex
