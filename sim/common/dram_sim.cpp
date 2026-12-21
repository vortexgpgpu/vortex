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

#include "dram_sim.h"
#include "addr_map.h"
#include "dram_bank_model.h"
#include "util.h"
#include <dram_timing.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <VX_config.h>
#include <deque>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

DISABLE_WARNING_PUSH
DISABLE_WARNING_UNUSED_PARAMETER
DISABLE_WARNING_MISSING_FIELD_INITIALIZERS
#include <base/base.h>
#include <base/request.h>
#include <base/config.h>
#include <frontend/frontend.h>
#include <memory_system/memory_system.h>
#include <dram_controller/plugin.h>
DISABLE_WARNING_POP

using namespace vortex;

#ifdef DRAM_CONTROLLER_TEST
extern bool force_windowed;
extern void observe_command(int command, const std::vector<int>& address);
#endif

namespace Ramulator {

// Tells the wrapper what the controller does not report: when a write leaves
// its buffer (its final command issues). Ramulator calls back only for reads.
class VortexDrainTracker : public IControllerPlugin, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IControllerPlugin, VortexDrainTracker, "VortexDrainTracker",
                                    "Counts the writes whose final command issued.")
public:
  uint64_t writes_retired = 0;

  // Trackers by memory system, claimed by the wrapper once connected.
  static std::unordered_map<const IMemorySystem*, VortexDrainTracker*>& registry() {
    static std::unordered_map<const IMemorySystem*, VortexDrainTracker*> trackers;
    return trackers;
  }

  void init() override {}

  void setup(IFrontEnd* /*frontend*/, IMemorySystem* memory_system) override {
    registry()[memory_system] = this;
  }

  void update(bool request_found, ReqBuffer::iterator& req_it) override {
#ifdef DRAM_CONTROLLER_TEST
    if (request_found) {
      observe_command(req_it->command, req_it->addr_vec);
    } else {
      observe_command(-1, {});
    }
#endif
    if (request_found && req_it->type_id == Request::Type::Write && req_it->command == req_it->final_command) {
      ++writes_retired;
    }
  }
};

}

namespace {

template <size_t B, size_t A>
void set_timing(YAML::Node timing, uint32_t data_rate, const dram_timing::clock_timing_t (&bus)[B],
                const dram_timing::ns_timing_t (&array)[A]) {
  timing["rate"] = data_rate;
  for (auto& t : bus) {
    timing[t.name] = t.clocks;
  }
  for (auto& t : array) {
    timing[t.name] = t.ns;
  }
}

}

// A DRAM backend: Ramulator, or the bank model (sim/common/dram_bank_model.h)
// with VORTEX_DRAM_MODEL=bank -- a choice of simulator, not of machine.
class DramSim::Impl {
public:
  virtual ~Impl() {}
  virtual void reset() = 0;
  virtual void tick() = 0;
  virtual bool can_accept(uint32_t channel) const = 0;
  virtual void send_request(uint32_t channel, uint64_t addr, bool is_write, ResponseCallback cb, void* arg) = 0;
};

namespace {

class BankDram : public DramSim::Impl {
public:
  explicit BankDram(const DramSim::Config &c)
      : sim_(DramBankSim::Config{c.type, c.num_channels, c.block_size, c.core_clock, c.data_rate,
                                 c.latency, c.queue_size, refresh_mode(), c.bank_groups, c.visit_bytes()},
             policy(c)) {}
  void reset() override { sim_.reset(); }
  void tick() override { sim_.tick(); }
  bool can_accept(uint32_t channel) const override { return sim_.can_accept(channel); }
  void send_request(uint32_t channel, uint64_t addr, bool is_write, DramSim::ResponseCallback cb,
                    void* arg) override {
    sim_.send_request(channel, addr, is_write, cb, arg);
  }

private:
  static DramBankModel::Config policy(const DramSim::Config &c) {
    const auto bursts = std::max(1u, c.block_size / dram_timing::kBurstSize);
    if (c.sched_window < bursts) {
      throw std::invalid_argument("bank scheduler window cannot hold a whole request");
    }
    DramBankModel::Config result{};
    result.read_queue = result.write_queue = c.sched_window;
    // The controller switches above 80% and back below 20%.
    result.wr_high = uint32_t(4ull * c.sched_window / 5 + 1);
    result.wr_low = uint32_t((uint64_t(c.sched_window) + 4) / 5);
    return result;
  }

  // VORTEX_DRAM_REFRESH=off|bank|all: refresh, which Ramulator here does not
  // model, per bank or all banks at once.
  static DramBankModel::Refresh refresh_mode() {
    const char* s = getenv("VORTEX_DRAM_REFRESH");
    return DramBankModel::Config::parse_refresh(s ? s : "");
  }

  DramBankSim sim_;
};

}

class RamulatorDram : public DramSim::Impl {
private:
  using Config = DramSim::Config;
  using Type = DramSim::Type;
  using ResponseCallback = DramSim::ResponseCallback;

  struct channel_t;

  // One request (a block); it completes when all its transactions have. Kept
  // in its channel's requests and reused once nothing refers to it.
  struct request_t {
    ResponseCallback callback;
    void* arg;
    uint32_t pending;
    channel_t* channel;
    uint32_t in_dram;  // its reads Ramulator holds, whose callbacks point here
    bool dropped;      // abandoned by reset(): those reads answer nothing
  };

  struct mem_tx_t {
    uint64_t addr;
    bool is_write;
    request_t* request;
  };

  struct mem_rsp_t {
    request_t* request;
    uint64_t ready_cycle;
  };

  // An independent controller and its device. It accepts one transaction per
  // DRAM cycle and returns its responses independently of the other channels;
  // write acknowledgements do not wait behind read data.
  //
  // A channel whose controller has been empty for longer than its longest
  // timing constraint stops ticking until the next transaction: such a tick
  // only advances the controller's clocks, and every constraint compares two
  // of them, so pausing all of them together changes no decision.
  struct channel_t {
    Ramulator::IFrontEnd* frontend;
    Ramulator::IMemorySystem* memory_system;
    Ramulator::VortexDrainTracker* tracker;
    std::queue<mem_tx_t> pending_txs;
    std::deque<mem_rsp_t> read_rsps;
    std::deque<mem_rsp_t> write_rsps;
    uint32_t inflight;
    std::deque<request_t> requests;  // every request made here; stable addresses
    std::vector<request_t*> free_requests;
    uint64_t accepted = 0;     // transactions the controller took
    uint64_t reads_done = 0;   // reads it returned
    uint64_t idle_cycles = 0;  // DRAM cycles since the controller emptied

    bool controller_empty() const {
      return accepted == reads_done + tracker->writes_retired;
    }
  };

  static constexpr uint32_t tx_size_ = dram_timing::kBurstSize;

  // Addresses above a channel's 8 Gb alias, which only affects row hits.
  static constexpr uint64_t channel_size_ = dram_timing::kChannelSize;

  Config config_;
  uint32_t row_visit_bits_;  // log2 of the bursts per row visit
  uint32_t bank_bits_;       // pseudo-channel, bank group and bank
  uint32_t column_bits_;     // bursts per row
  std::vector<channel_t> channels_;
  uint64_t cycle_;
  uint32_t settle_cycles_;
  // DRAM ticks owed, in units of 1/(2 x core_clock): each core cycle adds the
  // data rate, each DRAM tick (half the data rate) takes 2 x core_clock.
  uint64_t clock_credit_;

  // DRAM cycles after a channel's last command past which no timing
  // constraint binds. Each of Ramulator's constraints for these standards is a
  // sum of distinct scheduler timings plus at most 4 clocks, so their total
  // bounds every one. Refresh never issues (channel_config), so its timings
  // are left out.
  static uint32_t settle_cycles(const Config& config) {
    auto t = dram_timing::clocks(config.type, config.data_rate);
    return t.BL + t.CCDS + t.CCDL + t.CL + t.CWL + t.RCDRD + t.RCDWR + t.RP + t.RAS + t.RC + t.RTP + t.WR +
           t.RRDS + t.RRDL + t.FAW + t.WTRS + t.WTRL + 4;
  }

  static void set_hbm_device(YAML::Node dram, const Config& config) {
    // Ramulator's 8 Gb organization: 2 pseudo-channels x 4 bank groups x 4
    // banks, 1 KB rows; a 128-bit channel width with the 2n prefetch makes a
    // transaction one 32 B pseudo-channel burst.
    // HBM3E keeps that width as the address granularity only: its 32 B burst
    // is four clocks (dram_timing::hbm3e_bus_timing), a 64-bit channel's rate.
    dram["impl"] = (config.type == Type::HBM2) ? "HBM2" : "HBM3";
    dram["org"]["preset"] = (config.type == Type::HBM2) ? "HBM2_8Gb" : "HBM3_8Gb";
    dram["org"]["density"] = 8192;
    dram["org"]["channel"] = 1;
    dram["org"]["channel_width"] = 128;
    if (config.bank_groups != 4) {
      // More bank groups at the channel's size: the rows per bank shrink.
      dram["org"]["bankgroup"] = config.bank_groups;
      dram["org"]["row"] = (1 << 17) / config.bank_groups;
    }
    set_timing(dram["timing"], config.data_rate, dram_timing::hbm_bus(config.type), dram_timing::hbm_array_timing);
    if (config.type == Type::HBM3E) {
      dram["timing"]["nCCDL"] = dram_timing::hbm3e_ccdl(config.data_rate);
    }
  }

  static void set_gddr6_device(YAML::Node dram, const Config& config) {
    // One x16 channel of a 16 Gb device (8 Gb), 4 bank groups of 4 banks,
    // 2 KB pages. A 32 B burst is 16n prefetch on 16 pins; Ramulator's GDDR6
    // prefetches 8 columns, so its columns are 32 bits.
    dram["impl"] = "GDDR6";
    dram["org"]["dq"] = 32;
    dram["org"]["channel"] = 1;
    dram["org"]["bankgroup"] = 4;
    dram["org"]["bank"] = 4;
    dram["org"]["row"] = 1 << 15;
    dram["org"]["column"] = 512;
    dram["org"]["density"] = 8192;
    dram["org"]["channel_width"] = 32;
    set_timing(dram["timing"], config.data_rate, dram_timing::gddr6_bus_timing, dram_timing::gddr6_array_timing);
  }

  YAML::Node channel_config(uint32_t ch) const {
    YAML::Node config;
    config["Frontend"]["impl"] = "GEM5";
    auto memory_system = config["MemorySystem"];
    memory_system["impl"] = "GenericDRAM";
    memory_system["clock_ratio"] = 1;
    if (config_.type == Type::GDDR6) {
      set_gddr6_device(memory_system["DRAM"], config_);
    } else {
      set_hbm_device(memory_system["DRAM"], config_);
    }
    auto controller = memory_system["Controller"];
    bool use_generic = config_.sched_window == 32;
#ifdef DRAM_CONTROLLER_TEST
    use_generic &= !force_windowed;
#endif
    if (use_generic) {
      controller["impl"] = "Generic";
    } else {
      controller["impl"] = "Windowed";
      controller["read_buffer_size"] = config_.sched_window;
      controller["write_buffer_size"] = config_.sched_window;
    }
    controller["Scheduler"]["impl"] = "FRFCFS";
    // No refresh is modelled: Ramulator's refresh manager refreshes per rank
    // and these devices have no rank level. GPU controllers hide refresh with
    // per-bank refresh, for which Ramulator has no manager (and its HBM REFsb
    // lacks the bank's tRFCsb busy time); all-bank refresh would cost every
    // channel ~9% of its time instead.
    controller["RefreshManager"]["impl"] = "AllBank";
    controller["RowPolicy"]["impl"] = "OpenRowPolicy";
    YAML::Node drain_tracker;
    drain_tracker["ControllerPlugin"]["impl"] = "VortexDrainTracker";
    controller["plugins"].push_back(drain_tracker);
    // Per-command DRAM trace recording is a debugging aid only: it writes an
    // entry for every DRAM command and dominates simulation time (100s of MB
    // of I/O for even tiny workloads). Keep it opt-in via the DRAM_TRACE env
    // var so default simx/rtlsim runs stay fast.
    if (const char* trace_path = getenv("DRAM_TRACE")) {
      std::string path = trace_path[0] ? trace_path : "./trace/ramulator.log";
      YAML::Node trace_plugin;
      trace_plugin["ControllerPlugin"]["impl"] = "TraceRecorder";
      trace_plugin["ControllerPlugin"]["path"] = path + "." + std::to_string(ch);
      controller["plugins"].push_back(trace_plugin);
    }
    // Fields in the order dram_addr lays them out.
    memory_system["AddrMapper"]["impl"] = "RoBaRaCoCh";
    return config;
  }

  // The low bits keep visit_bytes() / 32 bursts together before advancing
  // the bank. Folding the row into the bank spreads power-of-two strides.
  uint64_t dram_addr(uint64_t addr) const {
    uint64_t tx = (addr & (channel_size_ - 1)) / tx_size_;
    uint64_t visit = tx & ((1u << row_visit_bits_) - 1);
    tx >>= row_visit_bits_;
    uint64_t bank = tx & ((1u << bank_bits_) - 1);
    tx >>= bank_bits_;
    uint64_t column = tx & ((1u << (column_bits_ - row_visit_bits_)) - 1);
    uint64_t row = tx >> (column_bits_ - row_visit_bits_);
    for (uint64_t r = row; r != 0; r >>= bank_bits_) {
      bank ^= r & ((1u << bank_bits_) - 1);
    }
    uint64_t t = (row << bank_bits_) | bank;
    t = (t << column_bits_) | (column << row_visit_bits_) | visit;
    return t * tx_size_;
  }

  // Retires the ready head responses of `rsps`; a request completes with its
  // last transaction.
  void drain(std::deque<mem_rsp_t>& rsps, channel_t& channel) {
    while (!rsps.empty()) {
      auto& rsp = rsps.front();
      if (rsp.ready_cycle > cycle_) {
        break;
      }
      auto& request = *rsp.request;
      if (request.pending == 1 && request.callback && !request.callback(request.arg)) {
        break;
      }
      if (--request.pending == 0) {
        --channel.inflight;
        channel.free_requests.push_back(&request);
      }
      rsps.pop_front();
    }
  }

  void issue(channel_t& channel) {
    if (channel.pending_txs.empty()) {
      return;
    }
    auto& tx = channel.pending_txs.front();
    auto req_type = tx.is_write ? Ramulator::Request::Type::Write : Ramulator::Request::Type::Read;
    std::function<void(Ramulator::Request&)> callback = nullptr;
    if (!tx.is_write) {
      // Two pointers: held inside the std::function, no allocation.
      callback = [this, request = tx.request](Ramulator::Request& /*dram_req*/) {
        ++request->channel->reads_done;
        --request->in_dram;
        if (request->dropped) {
          if (request->in_dram == 0) {
            request->channel->free_requests.push_back(request);
          }
          return;
        }
        request->channel->read_rsps.push_back({request, this->cycle_ + 1 + this->config_.latency});
      };
    }
    if (channel.frontend->receive_external_requests(req_type, tx.addr, 0, callback)) {
      ++channel.accepted;
      // Ramulator does not handle write responses, so we handle the callback ourselves.
      if (tx.is_write) {
        channel.write_rsps.push_back({tx.request, cycle_});
      } else {
        ++tx.request->in_dram;
      }
      channel.pending_txs.pop();
    }
  }

public:
  RamulatorDram(const Config& config)
    : config_(config)
    , channels_(config.num_channels)
    , settle_cycles_(settle_cycles(config)) {
    if (config.sched_window == 0 || config.sched_window > INT32_MAX) {
      throw std::invalid_argument("invalid DRAM scheduler window");
    }
    auto geometry = dram_timing::geometry(config.type, config.bank_groups, config.visit_bytes());
    row_visit_bits_ = geometry.log2_visit;
    bank_bits_ = geometry.bank_bits();
    column_bits_ = geometry.log2_row_bursts;
    for (uint32_t ch = 0; ch < config.num_channels; ++ch) {
      auto ramulator_config = this->channel_config(ch);
      auto& channel = channels_[ch];
      channel.frontend = Ramulator::Factory::create_frontend(ramulator_config);
      channel.memory_system = Ramulator::Factory::create_memory_system(ramulator_config);
      channel.frontend->connect_memory_system(channel.memory_system);
      channel.memory_system->connect_frontend(channel.frontend);
      auto& trackers = Ramulator::VortexDrainTracker::registry();
      channel.tracker = trackers.at(channel.memory_system);
      trackers.erase(channel.memory_system);
    }
    this->reset();
  }

  ~RamulatorDram() override {
    std::ofstream nullstream("ramulator.stats.log");
    auto original_buf = std::cout.rdbuf();
    std::cout.rdbuf(nullstream.rdbuf());
    for (auto& channel : channels_) {
      channel.frontend->finalize();
      channel.memory_system->finalize();
    }
    std::cout.rdbuf(original_buf);
  }

  void reset() override {
    cycle_ = 0;
    clock_credit_ = 0;
    for (size_t i = 0; i < channels_.size(); ++i) {
      auto& channel = channels_[i];
      // Ramulator has no queue reset. Allow each accepted burst a full
      // timing interval for precharge, activate, access and read return.
      const auto retired = channel.reads_done + channel.tracker->writes_retired;
      const auto pending = channel.accepted > retired ? channel.accepted - retired : 0;
      const uint64_t limit = pending * 4 * settle_cycles_;
      for (uint64_t ticks = 0; !channel.controller_empty(); ++ticks) {
        if (ticks >= limit) {
          throw std::runtime_error("DRAM reset timed out draining channel " + std::to_string(i)
                                   + " after " + std::to_string(ticks) + " DRAM ticks");
        }
        channel.memory_system->tick();
      }
      channel.pending_txs = std::queue<mem_tx_t>();
      channel.read_rsps.clear();
      channel.write_rsps.clear();
      channel.inflight = 0;
      // Ramulator is not reset: a read it still holds completes there, but
      // its requester was reset with this memory, so it answers nothing, as
      // the transactions dropped above. Its request is reused once Ramulator
      // has let go of it.
      channel.free_requests.clear();
      for (auto& request : channel.requests) {
        request.dropped = (request.in_dram != 0);
        if (!request.dropped) {
          channel.free_requests.push_back(&request);
        }
      }
      channel.idle_cycles = 0;
    }
  }

  void tick() override {
    ++cycle_;
    clock_credit_ += config_.data_rate;
    for (auto& channel : channels_) {
      this->drain(channel.read_rsps, channel);
      this->drain(channel.write_rsps, channel);
    }
    while (clock_credit_ >= 2 * config_.core_clock) {
      for (auto& channel : channels_) {
        if (channel.idle_cycles > settle_cycles_) {
          if (channel.pending_txs.empty()) {
            continue;
          }
          channel.idle_cycles = 0;
        }
        this->issue(channel);
        channel.memory_system->tick();
        if (channel.pending_txs.empty() && channel.controller_empty()) {
          ++channel.idle_cycles;
        } else {
          channel.idle_cycles = 0;
        }
      }
      clock_credit_ -= 2 * config_.core_clock;
    }
  }

  bool can_accept(uint32_t channel) const override {
    return (config_.queue_size == 0) || (channels_.at(channel).inflight < config_.queue_size);
  }

  void send_request(uint32_t channel, uint64_t addr, bool is_write, ResponseCallback response_cb, void* arg) override {
    // A block wider than a burst is several transactions.
    uint32_t n = (config_.block_size > tx_size_) ? (config_.block_size / tx_size_) : 1;
    uint64_t base = addr & ~uint64_t(config_.block_size - 1);
    auto& ch = channels_.at(channel);
    if (ch.free_requests.empty()) {
      ch.requests.emplace_back();
      ch.free_requests.push_back(&ch.requests.back());
    }
    request_t* request = ch.free_requests.back();
    ch.free_requests.pop_back();
    *request = request_t{response_cb, arg, n, &ch, 0, false};
    for (uint32_t i = 0; i < n; ++i) {
      ch.pending_txs.push({dram_addr(base + i * tx_size_), is_write, request});
    }
    ++ch.inflight;
  }
};

///////////////////////////////////////////////////////////////////////////////

#define DRAM_STR_(x) #x
#define DRAM_STR(x) DRAM_STR_(x)

DramSim::Config DramSim::platform_config() {
  // The enum's value macro, not its per-value companion: the simulators get
  // raw CONFIGS, where -DVX_CFG_PLATFORM_MEMORY_TYPE=<value> defines no
  // companion.
  const std::string type = DRAM_STR(VX_CFG_PLATFORM_MEMORY_TYPE);
  Config config;
  try {
    config.type = dram_timing::parse_standard(type);
  } catch (const std::invalid_argument&) {
    throw std::invalid_argument("dram_sim: unknown VX_CFG_PLATFORM_MEMORY_TYPE " + type);
  }
  config.num_channels = VX_CFG_PLATFORM_MEMORY_NUM_BANKS;
  config.block_size   = VX_CFG_PLATFORM_MEMORY_DATA_SIZE;
  config.core_clock   = VX_CFG_PLATFORM_CLOCK_RATE;
  config.data_rate    = VX_CFG_PLATFORM_MEMORY_DATA_RATE;
  config.latency      = VX_CFG_PLATFORM_MEMORY_LATENCY;
  config.queue_size   = VX_CFG_PLATFORM_MEMORY_QUEUE_SIZE;
  config.bank_groups = VX_CFG_PLATFORM_MEMORY_BANK_GROUPS;
  config.sched_window = VX_CFG_PLATFORM_MEMORY_SCHED_WINDOW;
  config.interleave = VX_CFG_PLATFORM_MEMORY_INTERLEAVE_SIZE;
  config.slice_bind = VX_CFG_L2_SLICE_BIND;
  config.slice_granule = VX_CFG_L2_SLICE_GRANULE;
  return config;
}

DramSim::Config::Location DramSim::Config::locate(uint64_t addr) const {
  if (slice_bind) {
    auto location = L2SliceMap(num_channels, slice_granule, block_size).locate(addr);
    return {location.channel, location.addr};
  }
  const uint32_t lg_block = log2ceil(block_size);
  if (!this->mixed()) {
    uint64_t block = addr >> lg_block;
    return {uint32_t(block % num_channels), (block / num_channels) << lg_block};
  }
  if (!ispow2(interleave) || !ispow2(num_channels)) {
    throw std::invalid_argument("dram_sim: a mixed interleave needs a power-of-two unit and channel count");
  }
  const uint32_t lg_unit = log2ceil(interleave);
  const uint32_t lg_ch = log2ceil(num_channels);
  const uint32_t bank_bits = dram_timing::geometry(type, bank_groups, this->visit_bytes()).bank_bits();
  const uint32_t bits = lg_ch + bank_bits;
  const uint64_t unit = addr >> lg_unit;
  const uint64_t up = unit >> bits;
  const uint64_t cb = (unit ^ ((up * 0x9E3779B97F4A7C15ull) >> (64 - bits))) & ((uint64_t(1) << bits) - 1);
  // The channel folds its rows onto the bank (dram_addr); folding the block
  // index here first leaves the hashed bank in place when a unit is a row.
  uint64_t bank = cb >> lg_ch;
  for (uint64_t x = up; x != 0; x >>= bank_bits) {
    bank ^= x & ((uint64_t(1) << bank_bits) - 1);
  }
  uint64_t offset = addr & (uint64_t(interleave) - 1) & ~(uint64_t(block_size) - 1);
  return {uint32_t(cb & (num_channels - 1)), (((up << bank_bits) | bank) << lg_unit) | offset};
}

uint64_t DramSim::Config::bound_physical(uint32_t channel, uint64_t addr) const {
  assert(slice_bind);
  return L2SliceMap(num_channels, slice_granule, block_size).physical(channel, addr);
}

static DramSim::Impl* make_backend(const DramSim::Config& config) {
  const char* model = getenv("VORTEX_DRAM_MODEL");
  if (model == nullptr || model[0] == '\0' || !strcmp(model, "ramulator")) {
    return new RamulatorDram(config);
  }
  if (!strcmp(model, "bank")) {
    return new BankDram(config);
  }
  throw std::invalid_argument(std::string("dram_sim: unknown VORTEX_DRAM_MODEL ") + model);
}

DramSim::DramSim(const Config& config)
  : impl_(make_backend(config))
{}

DramSim::~DramSim() {
  delete impl_;
}

void DramSim::reset() {
  impl_->reset();
}

void DramSim::tick() {
  impl_->tick();
}

bool DramSim::can_accept(uint32_t channel) const {
  return impl_->can_accept(channel);
}

void DramSim::send_request(uint32_t channel, uint64_t addr, bool is_write, ResponseCallback callback, void* arg) {
  impl_->send_request(channel, addr, is_write, callback, arg);
}
