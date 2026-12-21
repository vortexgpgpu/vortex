// Copyright © 2026
// SPDX-License-Identifier: Apache-2.0

#include "memory.h"
#include "stream_xbar.h"
#include <array>
#include <iostream>
#include <set>

using namespace vortex;

namespace {

class SwitchFixture : public SimObject<SwitchFixture> {
public:
  SwitchFixture(const SimContext& ctx, const char* name, unsigned inputs)
    : SimObject(ctx, name), input(this, inputs), output(this, 1), xbar_(this, inputs, 1) {
    output[0].set_registered_ready(true);
  }

  SimPortInArray<MemRsp> input, output;
  unsigned accepted = 0;

protected:
  void on_tick() {
    xbar_.tick(input, output,
      [](unsigned, const MemRsp&) { return true; },
      [](const MemRsp&) { return 0u; },
      [&](unsigned, const MemRsp&) { ++accepted; },
      [](unsigned, const MemRsp& packet) { return packet; });
  }

private:
  StreamXbar<MemRsp> xbar_;
  friend class vortex::SimObject<SwitchFixture>;
};

bool stopped_capacity(unsigned inputs, unsigned expected) {
  auto fixture = SwitchFixture::Create("stopped-switch", inputs);
  auto& platform = SimPlatform::instance();
  platform.reset();
  for (unsigned cycle = 0; cycle < 60; ++cycle) {
    for (unsigned i = 0; i < inputs; ++i) {
      if (!fixture->input[i].full()) fixture->input[i].push(MemRsp(i), 0);
    }
    platform.tick();
  }
  std::cout << inputs << " switch inputs accepted " << fixture->accepted
            << " packets with the output stopped, expected " << expected << '\n';
  return fixture->accepted == expected;
}

class Receiver : public SimObject<Receiver> {
public:
  Receiver(const SimContext& ctx, const char* name) : SimObject(ctx, name), input(this, 2) {}
  static constexpr unsigned release_cycle = 4000;
  static constexpr unsigned requests_per_source = 240;
  SimPortInArray<MemRsp> input;
  std::array<unsigned, 3> completions{};
  std::set<unsigned> seen;
  bool valid = true;

protected:
  void on_tick() {
    auto cycle = SimPlatform::instance().cycles();
    if (cycle < release_cycle) {
      return;
    }
    for (unsigned source = 0; source < input.size(); ++source) {
      if (input[source].empty()) {
        continue;
      }
      const auto& rsp = input[source].peek();
      valid &= rsp.tag == rsp.uuid && rsp.hart_id == source && seen.insert(rsp.tag).second;
      if (cycle < release_cycle + 80) {
        ++completions[source ? 2 : rsp.tag % 2];
      }
      input[source].pop();
    }
  }
  friend class vortex::SimObject<Receiver>;
};

bool persistent_traffic(bool receiver_first) {
  auto config = DramSim::platform_config();
  config.num_channels = 4;
  config.interleave = config.block_size;
  config.slice_bind = false;
  config.latency = 1;
  config.queue_size = 0;
  Receiver::Ptr sink;
  if (receiver_first) {
    sink = Receiver::Create("sink");
  }
  auto memory = Memory::Create("memory", Memory::Config{2, config});
  if (!receiver_first) {
    sink = Receiver::Create("sink");
  }
  for (unsigned i = 0; i < sink->input.size(); ++i) {
    memory->mem_rsp_out[i]->bind(&sink->input[i]);
  }
  auto& platform = SimPlatform::instance();
  platform.reset();

  std::array<unsigned, 2> sent{};
  auto& input = *memory->mem_req_in[0];
  uint64_t last_grant = ~uint64_t{0};
  bool double_grant = false;
  input.pop_callback([&]() {
    double_grant |= (last_grant == platform.cycles());
    last_grant = platform.cycles();
  });

  for (unsigned cycle = 0; cycle < 11000 && sink->seen.size() < 2 * Receiver::requests_per_source; ++cycle) {
    for (unsigned source = 0; source < sent.size(); ++source) {
      // Keep a second head waiting so a grant followed by another peek is observable.
      for (unsigned offer = 0; offer < 2 && sent[source] < Receiver::requests_per_source; ++offer) {
        unsigned n = sent[source];
        unsigned pin = source ? 2 : n % 2;
        uint64_t addr = uint64_t(config.block_size) * (4 * n + pin);
        unsigned id = source * Receiver::requests_per_source + n;
        if (!memory->mem_req_in[source]->full()) {
          memory->mem_req_in[source]->push(MemReq(MemOp::LD, addr, nullptr, 0, id, source, id), 0);
          ++sent[source];
        }
      }
    }
    platform.tick();
  }
  input.pop_callback([]() {});
  const auto& counts = sink->completions;
  std::cout << "Receiver " << (receiver_first ? "before" : "after") << " memory received "
            << counts[0] << ", " << counts[1] << ", " << counts[2] << " replies in 80 ready clocks\n";
  return sink->valid && sink->seen.size() == 2 * Receiver::requests_per_source && !double_grant
      && counts[0] == 40 && counts[1] == 40 && counts[2] == 80;
}

unsigned admitted_writes(unsigned window) {
  auto config = DramSim::platform_config();
  config.num_channels = 1;
  config.sched_window = window;
  config.queue_size = 0;
  config.data_rate = config.core_clock * 2;
  DramSim dram(config);
  dram.reset();
  unsigned admitted = 0;
  for (unsigned i = 0; i < 64; ++i) {
    dram.send_request(0, 0, true, [](void *arg) {
      ++*static_cast<unsigned *>(arg);
      return true;
    }, &admitted);
  }
  for (unsigned i = 0; i < 100; ++i) {
    dram.tick();
  }
  return admitted;
}

bool stalled_latency(bool bound) {
  auto config = DramSim::platform_config();
  config.num_channels = 2;
  config.slice_bind = bound;
  config.interleave = 1024;
  auto memory = Memory::Create("stopped", Memory::Config{2, config});
  auto sink = Receiver::Create("stalled-sink");
  for (unsigned i = 0; i < 2; ++i) {
    memory->mem_rsp_out[i]->bind(&sink->input[i]);
  }
  auto &platform = SimPlatform::instance();
  platform.reset();
  memory->mem_req_in[0]->push(MemReq{}, 0);
  for (unsigned i = 0; i < 1000 && sink->input[0].empty(); ++i) {
    platform.tick();
  }
  if (sink->input[0].empty()) {
    return false;
  }
  auto start = memory->perf_stats().latency;
  for (unsigned i = 0; i < 17; ++i) {
    platform.tick();
  }
  auto delta = memory->perf_stats().latency - start;
  std::cout << "Bound " << bound << " latency during 17 stalled cycles: " << delta << '\n';
  sink->input[0].pop();
  platform.tick();
  auto drained = memory->perf_stats().latency;
  platform.tick();
  return delta == 17 && drained == start + 18 && drained == memory->perf_stats().latency;
}

} // namespace

int main() {
  auto narrow = admitted_writes(32);
  auto wide = admitted_writes(256);
  std::cout << "Admitted writes with 32/256 burst slots: " << narrow << "/" << wide << '\n';
  bool mixed = stalled_latency(false);
  bool bound = stalled_latency(true);
  return mixed && bound && narrow < wide && persistent_traffic(true) && persistent_traffic(false) && stopped_capacity(12, 2) && stopped_capacity(16, 6)
      && stopped_capacity(65, 20) && stopped_capacity(129, 42) ? 0 : 1;
}
