// Copyright © 2019-2023
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <VX_config.h>
#include <algorithm>
#include <bitmanip.h>
#include <cassert>
#include <deque>
#include <dram_sim.h>
#include <list>
#include <optional>
#include <utility>
#include <vector>

// The adapter is selected by the DRAM side only. Socket grouping
// (NOC_GROUP_SIZE) sits in front of the L2 and does not select it, so a
// grouping on/off comparison keeps the same DRAM front end.
#define VX_USE_DRAM_ADAPTER ((VX_CFG_PLATFORM_MEMORY_INTERLEAVE_SIZE > VX_CFG_PLATFORM_MEMORY_DATA_SIZE) || (VX_CFG_L3_SECTOR_SIZE > VX_CFG_PLATFORM_MEMORY_DATA_SIZE) || VX_CFG_L2_SLICE_BIND)

namespace vortex {

template <typename Response, typename Backend = DramSim>
class DramMemoryAdapter {
public:
  explicit DramMemoryAdapter(const DramSim::Config &config)
      : config_(config)
      , ports_(config.num_channels)
      , requests_(config.num_channels)
      , next_port_(config.num_channels)
      , addresses_(config.num_channels)
      , dram_(config) {}

  DramMemoryAdapter(const DramMemoryAdapter &) = delete;
  DramMemoryAdapter &operator=(const DramMemoryAdapter &) = delete;

  static uint32_t physical_port(const DramSim::Config &config, uint64_t addr) {
    if (config.slice_bind) {
      return config.locate(addr).channel;
    }
    uint64_t beat = addr / config.block_size;
#if !VX_CFG_PLATFORM_MEMORY_INTERLEAVE
    beat >>= VX_CFG_PLATFORM_MEMORY_ADDR_WIDTH - log2ceil(config.num_channels);
#endif
    return beat % config.num_channels;
  }

  bool can_accept(uint64_t addr) const {
    return dram_.can_accept(config_.locate(addr).channel);
  }

  // Several physical pins can target one mixed-interleave controller on the
  // same edge. Rotate only on a grant, including when the last credit is used.
  template <typename Request, typename Accept>
  void accept_requests(Request request, Accept accept) {
    for (uint32_t p = 0; p < ports_.size(); ++p) {
      if (request(p, addresses_[p])) {
        auto ch = config_.locate(addresses_[p]).channel;
        requests_[ch].push_back(p);
      }
    }
    for (uint32_t ch = 0; ch < requests_.size(); ++ch) {
      auto &pins = requests_[ch];
      auto p = std::lower_bound(pins.begin(), pins.end(), next_port_[ch]);
      for (size_t n = 0; n != pins.size() && dram_.can_accept(ch); ++n) {
        if (p == pins.end()) {
          p = pins.begin();
        }
        uint32_t grant = *p++;
        accept(grant, addresses_[grant]);
        next_port_[ch] = grant + 1;
      }
      pins.clear();
    }
  }

  void read(uint32_t port, uint64_t addr, Response response) {
    auto loc = config_.locate(addr);
    auto it = pending_.emplace(pending_.end(), this, port, std::move(response));
    it->self = it;
    dram_.send_request(loc.channel, loc.addr, false, [](void *arg) {
      auto& read = *static_cast<Read*>(arg);
      auto& output = read.adapter->ports_.at(read.port);
      if (output.offered || (!output.waiters.empty() && output.waiters.front() != &read)) {
        // A retry keeps its controller credit and priority among other
        // controllers trying to drive this pin.
        if (!read.waiting) {
          output.waiters.push_back(&read);
          read.waiting = true;
        }
        return false;
      }
      if (read.waiting) {
        output.waiters.pop_front();
      }
      // Only the tagged beat currently driving valid can leave the controller.
      output.offered.emplace(std::move(read.value));
      read.adapter->pending_.erase(read.self);
      return true; }, &*it);
  }

  void write(uint64_t addr) {
    auto loc = config_.locate(addr);
    dram_.send_request(loc.channel, loc.addr, true, nullptr, nullptr);
  }

  const Response *response(uint32_t port) const {
    const auto &output = ports_.at(port).offered;
    return output ? &*output : nullptr;
  }

  void pop_response(uint32_t port) {
    auto &output = ports_.at(port).offered;
    assert(output);
    output.reset();
  }

  void tick() { dram_.tick(); }

  void reset() {
    dram_.reset();
    pending_.clear();
    for (auto &output : ports_) {
      output = Port{};
    }
    std::fill(next_port_.begin(), next_port_.end(), 0);
  }

private:
  struct Read {
    DramMemoryAdapter *adapter;
    uint32_t port;
    Response value;
    typename std::list<Read>::iterator self;
    bool waiting = false;

    Read(DramMemoryAdapter *adapter, uint32_t port, Response value)
        : adapter(adapter)
        , port(port)
        , value(std::move(value)) {}
  };

  struct Port {
    std::optional<Response> offered;
    std::deque<Read *> waiters;
  };

  DramSim::Config config_;
  std::list<Read> pending_;
  std::vector<Port> ports_;
  std::vector<std::vector<uint32_t>> requests_;
  std::vector<uint32_t> next_port_;
  std::vector<uint64_t> addresses_;
  Backend dram_;
};

} // namespace vortex
