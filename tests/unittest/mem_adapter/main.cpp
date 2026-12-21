// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>
#include "dram_memory_adapter.h"

using namespace vortex;

namespace {

void require(bool ok, const char* message) {
  if (!ok) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

// The test chooses the order in which the DRAM controller offers completions.
// A refused callback continues to occupy a backend credit.
class ScriptedDram {
public:
  explicit ScriptedDram(const DramSim::Config& config) : config_(config) { active = this; }

  void reset() {
    requests.clear();
    completions.clear();
  }

  bool can_accept(uint32_t channel) const {
    auto pending = std::count_if(requests.begin(), requests.end(), [channel](const auto& request) {
      return request.channel == channel && !request.done;
    });
    return config_.queue_size == 0 || uint32_t(pending) < config_.queue_size;
  }

  void send_request(uint32_t channel, uint64_t addr, bool write, DramSim::ResponseCallback callback, void* arg) {
    require(can_accept(channel), "submitted to a full DRAM channel");
    require(write ? !callback && !arg : callback != nullptr, "incorrect DRAM callback for posted write or read");
    requests.push_back({channel, addr, write, callback, arg, false});
  }

  void tick() {
    for (auto id : completions) {
      auto& request = requests.at(id);
      require(!request.done, "backend repeated an accepted completion");
      request.done = !request.callback || request.callback(request.arg);
    }
    completions.clear();
  }

  struct Request {
    uint32_t channel;
    uint64_t addr;
    bool write;
    DramSim::ResponseCallback callback;
    void* arg;
    bool done;
  };
  inline static ScriptedDram* active = nullptr;
  std::vector<Request> requests;
  std::vector<unsigned> completions;

private:
  DramSim::Config config_;
};

struct Reply {
  uint64_t tag;
  std::array<uint8_t, 64> data;
};

Reply reply(unsigned id) {
  Reply result{};
  result.tag = (uint64_t{1} << 40) | (id * 37 + 9);
  for (unsigned i = 0; i < result.data.size(); ++i) {
    result.data[i] = uint8_t(13 * id + i);
  }
  return result;
}

using Adapter = DramMemoryAdapter<Reply, ScriptedDram>;

void check_offer(const Adapter& adapter, unsigned port, unsigned id) {
  auto* actual = adapter.response(port);
  auto expected = reply(id);
  require(actual && actual->tag == expected.tag && actual->data == expected.data, "response tag or payload changed");
}

DramSim::Config config_for(bool bound) {
  DramSim::Config config{};
  config.type = DramSim::Type::HBM2;
  config.num_channels = 2;
  config.block_size = 64;
  config.interleave = 256;
  config.slice_granule = 256;
  config.slice_bind = bound;
  config.queue_size = 3;
  return config;
}

// The unbound shim selects a physical port from the low or high beat bit.
// The DRAM controller can independently hash the same address to a different channel.
uint64_t address(const DramSim::Config& config, unsigned port, unsigned channel, unsigned ordinal) {
  if (config.slice_bind) {
    require(channel == port, "bound address generated for the wrong port");
    return config.bound_physical(channel, ordinal * config.block_size);
  }
  for (uint64_t local = 0; local < 4096; ++local) {
#if VX_CFG_PLATFORM_MEMORY_INTERLEAVE
    uint64_t beat = local * config.num_channels + port;
#else
    uint64_t beat = (uint64_t(port) << (VX_CFG_PLATFORM_MEMORY_ADDR_WIDTH - 1)) | local;
#endif
    const uint64_t addr = beat * config.block_size;
    if (config.locate(addr).channel != channel) {
      continue;
    }
    if (ordinal == 0) {
      return addr;
    }
    --ordinal;
  }
  std::abort();
}

void run(bool bound) {
  const auto config = config_for(bound);
  Adapter adapter(config);
  auto& dram = *ScriptedDram::active;
  auto issue = [&](unsigned id, unsigned port, unsigned channel, bool write) {
    uint64_t addr = address(config, port, channel, id);
    require(Adapter::physical_port(config, addr) == port, "incorrect physical port");
    require(adapter.can_accept(addr), "request unexpectedly blocked");
    if (write) {
      adapter.write(addr);
    } else {
      adapter.read(port, addr, reply(id));
    }
    const auto& accepted = dram.requests.at(id);
    require(accepted.addr == config.locate(addr).addr && accepted.channel == channel && accepted.write == write,
            "wrong address, channel, or operation submitted to DRAM");
    return addr;
  };

  issue(0, 0, 0, false);
  issue(1, 0, bound ? 0 : 1, false);
  issue(2, 1, 1, false);
  const uint64_t last = issue(3, 1, 1, true);
  issue(4, 1, bound ? 1 : 0, false);
  require(!adapter.can_accept(last), "full backend lane still ready");
  if (!bound) {
    require(!adapter.can_accept(address(config, 0, 1, 7)), "another physical port consumed the same final credit");
  }

  // The second read completes first. The earlier read then collides with
  // that occupied output, while the other output and a posted write complete.
  dram.completions = {1, 0, 2, 3};
  adapter.tick();
  check_offer(adapter, 0, 1);
  check_offer(adapter, 1, 2);
  require(dram.requests[1].done && !dram.requests[0].done && dram.requests[2].done && dram.requests[3].done,
          "completion did not reflect its output handshake");
  require(adapter.can_accept(last), "retired reads and write did not release backend credit");

  for (unsigned stall = 0; stall < 5; ++stall) {
    dram.completions = {0, 4};
    adapter.tick();
    check_offer(adapter, 0, 1);
    check_offer(adapter, 1, 2);
    require(!dram.requests[0].done && !dram.requests[4].done, "a stalled response advanced");
  }
  adapter.pop_response(1);
  dram.completions = {0, 4};
  adapter.tick();
  check_offer(adapter, 0, 1);
  check_offer(adapter, 1, 4);
  require(!dram.requests[0].done && dram.requests[4].done, "stalled port held up another port");
  adapter.pop_response(0);
  dram.completions = {0};
  adapter.tick();
  check_offer(adapter, 0, 0);
  check_offer(adapter, 1, 4);
  adapter.pop_response(0);
  adapter.pop_response(1);
  adapter.tick();
  require(!adapter.response(0) && !adapter.response(1), "duplicate or posted-write response");

  issue(5, 0, 0, false);
  issue(6, 1, 1, false);
  dram.completions = {6};
  adapter.tick();
  check_offer(adapter, 1, 6);
  adapter.reset();
  require(!adapter.response(0) && !adapter.response(1) && dram.requests.empty(),
          "reset retained an offered response or in-flight request");
  issue(0, 0, 0, false);
  dram.completions = {0};
  adapter.tick();
  check_offer(adapter, 0, 0);
  adapter.pop_response(0);
  std::cout << (bound ? "bound" : "unbound") << " completion order, stalled outputs, credits and reset passed\n";
}

void check_request_grants() {
  auto config = config_for(false);
  config.queue_size = 1;
  Adapter adapter(config);
  auto& dram = *ScriptedDram::active;
  std::array<uint64_t, 2> addresses{address(config, 0, 1, 0), address(config, 1, 1, 0)};
  std::vector<unsigned> grants;
  auto sample = [&]() {
    adapter.accept_requests([&](uint32_t pin, uint64_t& addr) {
      addr = addresses[pin];
      return true;
    }, [&](uint32_t pin, uint64_t addr) {
      require(addr == addresses[pin], "grant changed address");
      grants.push_back(pin);
      adapter.write(addr);
    });
  };

  for (unsigned i = 0; i < 8; ++i) {
    sample();
    require(grants.size() == i + 1 && grants.back() == i % 2, "one-credit ingress did not alternate ports");
    for (unsigned stall = 0; stall < 3; ++stall) {
      sample();
      require(grants.size() == i + 1, "request accepted while the controller was full");
      adapter.tick();
    }
    dram.completions = {i};
    adapter.tick();
  }
  addresses[0] = address(config, 0, 0, 0);
  sample();
  require(grants.size() == 10 && grants[8] != grants[9], "independent DRAM channels did not both accept");
}

void check_response_grants() {
  const auto config = config_for(false);
  Adapter adapter(config);
  auto& dram = *ScriptedDram::active;
  adapter.read(0, address(config, 0, 0, 0), reply(0));
  adapter.read(0, address(config, 0, 1, 0), reply(1));
  adapter.read(0, address(config, 0, 0, 1), reply(2));
  // Channel 1 meets the blocked pin first. Channel 0 retries first on
  // every subsequent edge, including the edge on which the pin reopens.
  dram.completions = {0, 1};
  adapter.tick();
  for (unsigned stall = 0; stall < 8; ++stall) {
    dram.completions = {2, 1};
    adapter.tick();
    check_offer(adapter, 0, 0);
    require(!dram.requests[1].done && !dram.requests[2].done, "stalled completions released their credits");
  }
  adapter.pop_response(0);
  dram.completions = {2, 1};
  adapter.tick();
  check_offer(adapter, 0, 1);
  require(!dram.requests[2].done, "a newer low-index completion overtook an older waiter");
  adapter.pop_response(0);
  dram.completions = {2};
  adapter.tick();
  check_offer(adapter, 0, 2);
  adapter.pop_response(0);
}

} // namespace

void test_split_read_responses();

int main() {
  test_split_read_responses();
  check_request_grants();
  check_response_grants();
  run(false);
  run(true);
}
