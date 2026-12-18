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

#pragma once

#include "types.h"
#include <algorithm>
#include <vector>

namespace vortex {

// VX_stream_xbar with a registered two-entry output buffer per output.
template <typename Pkt>
class StreamXbar {
public:
  static bool send(SimPortIn<Pkt> &dst, const Pkt &pkt, unsigned delay) {
    if (dst.full()) {
      return false;
    }
    dst.push(pkt, delay);
    return true;
  }

  template <typename Output>
  static bool send(Output &dst, const Pkt &pkt, unsigned delay) {
    return dst.try_send(pkt, delay);
  }

  static constexpr uint32_t kMaxFanout = 8;

  // Registered slice levels ahead of an output's join arbiter.
  static uint32_t tree_levels(uint32_t inputs) {
    uint32_t levels = 0;
    for (; inputs > kSliceThreshold; inputs = slice_count(inputs)) {
      ++levels;
    }
    return levels;
  }

  StreamXbar(SimObjectBase *owner, uint32_t inputs, uint32_t outputs, bool slice = true)
      : inputs_(inputs)
      , outputs_(outputs)
      , join_rr_(outputs)
      , requests_(outputs) {
    for (uint32_t n = inputs; slice && n > kSliceThreshold; n = slice_count(n)) {
      levels_.emplace_back(owner, n, outputs);
    }
    this->reset();
  }

  void reset() {
    // A round-robin arbiter first grants its input 0.
    for (auto &level : levels_) {
      for (uint32_t i = 0; i < level.last.size(); ++i) {
        level.last[i] = level.slice_size(i % level.slices) - 1;
      }
    }
    uint32_t join_inputs = levels_.empty() ? inputs_ : levels_.back().slices;
    std::fill(join_rr_.begin(), join_rr_.end(), join_inputs - 1);
  }

  // One cycle. `eligible(i, pkt)` holds input i's head back, `select(pkt)`
  // names its output, `taken(i, pkt)` runs when the input's head leaves it
  // and `convert(i, pkt)` gives the packet its output form. Returns whether
  // anything is left inside or on its way in.
  template <typename Inputs, typename Outputs, typename Eligible, typename Select, typename Taken, typename Convert>
  bool tick(Inputs &in, Outputs &out,
            Eligible &&eligible, Select &&select, Taken &&taken, Convert &&convert) {
    bool busy = false;
    for (auto &r : requests_) {
      r.clear();
    }
    for (uint32_t i = 0; i < inputs_; ++i) {
      auto &ch = in.at(i);
      busy |= (ch.size() != 0);
      if (ch.empty() || !eligible(i, ch.peek())) {
        continue;
      }
      requests_.at(select(ch.peek())).push_back(i);
    }
    for (uint32_t o = 0; o < outputs_; ++o) {
      const auto &reqs = requests_[o];
      auto accept = [&](uint32_t g, auto &dst, uint32_t &last, uint32_t lo) {
        auto &ch = in.at(g);
        if (send(dst, convert(g, ch.peek()), 1)) {
          taken(g, ch.peek());
          ch.pop();
          last = g - lo;
        }
      };
      if (levels_.empty()) {
        if (!reqs.empty()) {
          auto &last = join_rr_[o];
          accept(pick(reqs.begin(), reqs.end(), last, inputs_, 0), out.at(o), last, 0);
        }
        continue;
      }

      auto &top = levels_.back();
      busy |= transfer(top, o, 0, top.slices, out.at(o), join_rr_[o]);
      for (size_t l = levels_.size() - 1; l > 0; --l) {
        auto &prev = levels_[l - 1];
        auto &level = levels_[l];
        uint32_t base = o * level.slices;
        for (uint32_t s = 0; s < level.slices; ++s) {
          busy |= transfer(prev, o, s * kMaxFanout, level.slice_size(s),
                           level.buffers[base + s], level.last[base + s]);
        }
      }

      auto &leaves = levels_.front();
      uint32_t base = o * leaves.slices;
      // Requests arrive in input order, so the requests to one slice are contiguous.
      for (auto first = reqs.begin(); first != reqs.end();) {
        uint32_t s = *first / kMaxFanout;
        uint32_t lo = s * kMaxFanout;
        auto end = first + 1;
        while (end != reqs.end() && *end - lo < kMaxFanout) {
          ++end;
        }
        auto &last = leaves.last[base + s];
        accept(pick(first, end, last, leaves.slice_size(s), lo), leaves.buffers[base + s], last, lo);
        first = end;
      }
    }
    return busy;
  }

  uint32_t collisions() const {
    return std::count_if(requests_.begin(), requests_.end(), [](const auto &requests) {
      return requests.size() > 1;
    });
  }

private:
  static constexpr uint32_t kSliceThreshold = kMaxFanout + kMaxFanout / 2;

  static uint32_t slice_count(uint32_t inputs) {
    return inputs / kMaxFanout + (inputs % kMaxFanout != 0);
  }

  struct SliceLevel {
    uint32_t inputs;
    uint32_t slices;
    SimPortInArray<Pkt> buffers;
    std::vector<uint32_t> last;

    SliceLevel(SimObjectBase *owner, uint32_t inputs, uint32_t outputs)
        : inputs(inputs)
        , slices(slice_count(inputs))
        , buffers(owner, outputs * slices, 2)
        , last(outputs * slices) {
      for (auto &buf : buffers) {
        buf.set_registered_ready(true);
      }
    }

    uint32_t slice_size(uint32_t s) const {
      return std::min(kMaxFanout, inputs - s * kMaxFanout);
    }
  };

  template <typename Output>
  static bool transfer(SliceLevel &prev, uint32_t output, uint32_t lo, uint32_t size,
                       Output &dst, uint32_t &last) {
    bool busy = false;
    uint32_t base = output * prev.slices + lo;
    for (uint32_t k = 0; k < size; ++k) {
      uint32_t g = (last + 1 + k) % size;
      auto &buf = prev.buffers[base + g];
      busy |= (buf.size() != 0);
      if (!buf.empty()) {
        if (send(dst, buf.peek(), 1)) {
          buf.pop();
          last = g;
        }
        return true;
      }
    }
    return busy;
  }

  // Round-robin: the first request (ascending, offset by `lo`) after `last`.
  using RequestIter = std::vector<uint32_t>::const_iterator;
  static uint32_t pick(RequestIter first, RequestIter end, uint32_t last, uint32_t size, uint32_t lo) {
    uint32_t start = lo + (last + 1) % size;
    auto match = std::lower_bound(first, end, start);
    return match == end ? *first : *match;
  }

  uint32_t inputs_;
  uint32_t outputs_;
  std::vector<SliceLevel> levels_;
  std::vector<uint32_t> join_rr_;
  std::vector<std::vector<uint32_t>> requests_;
};

} // namespace vortex
