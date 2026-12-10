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

// To-Do 10.4 (2026-12-05): the vx-l1fix DRAM model (shin0403/vortex f0d9b885e:
// sim/common/dram_sim.cpp = upstream 942e381aa and 127178d63 plus Euijun Chung's
// 299605e51, eb76d4b18, 997094cfd, 214cff19b and 1b82fc175), renamed DramSim ->
// DramSimV2. SimX compiles this file instead of dram_sim.cpp only when the build
// passes -DVX_CFG_DRAM_V2=1 (sim/simx/Makefile). Changes against the fork file:
//  - the defaults of the 9 configuration keys our VX_config.toml does not have
//    (the fork's generated VX_config.h lines 480-532 and 1096-1102); they are not
//    toml keys here, so that builds without the knob keep their machine (D27, D30);
//  - the bank-model backend (BankDram, dram_bank_model.h, VORTEX_DRAM_MODEL=bank,
//    VORTEX_DRAM_REFRESH) is not ported: VORTEX_DRAM_MODEL other than ramulator is
//    an error, so an environment variable cannot change the machine;
//  - GDDR6 and a scheduler window other than 32 need the fork's extension library
//    (libramulator-vortex), which is not built here: both are errors;
//  - L2 slice binding (VX_CFG_L2_SLICE_BIND) is not ported in memory_v2.cpp: an error;
//  - reset() reports on stderr the reads it drops (diagnostic only).
// RFC: vortex_dse/docs/261205_dram_v2_RFC.md.

#include "dram_sim_v2.h"
#include "addr_map.h"
#include "util.h"
#include <dram_timing.h>
#include <cstdlib>
#include <cstring>
#include <VX_config.h>
#include <iostream>

#if !defined(VX_CFG_DRAM_V2) || VX_CFG_DRAM_V2 != 1
#error "dram_sim_v2.cpp is the VX_CFG_DRAM_V2=1 model; sim/simx/Makefile selects it"
#endif

// Defaults of the keys the fork declares in VX_config.toml (see the note above).
#ifdef VX_CFG_PLATFORM_MEMORY_TYPE_HBM2
#undef VX_CFG_PLATFORM_MEMORY_TYPE
#define VX_CFG_PLATFORM_MEMORY_TYPE HBM2
#endif
#ifdef VX_CFG_PLATFORM_MEMORY_TYPE_HBM3
#undef VX_CFG_PLATFORM_MEMORY_TYPE
#define VX_CFG_PLATFORM_MEMORY_TYPE HBM3
#endif
#ifdef VX_CFG_PLATFORM_MEMORY_TYPE_HBM3E
#undef VX_CFG_PLATFORM_MEMORY_TYPE
#define VX_CFG_PLATFORM_MEMORY_TYPE HBM3E
#endif
#ifdef VX_CFG_PLATFORM_MEMORY_TYPE_GDDR6
#undef VX_CFG_PLATFORM_MEMORY_TYPE
#define VX_CFG_PLATFORM_MEMORY_TYPE GDDR6
#endif

#ifndef VX_CFG_PLATFORM_MEMORY_TYPE_HBM2
#ifndef VX_CFG_PLATFORM_MEMORY_TYPE_HBM3
#ifndef VX_CFG_PLATFORM_MEMORY_TYPE_HBM3E
#ifndef VX_CFG_PLATFORM_MEMORY_TYPE_GDDR6
#ifndef VX_CFG_PLATFORM_MEMORY_TYPE
#define VX_CFG_PLATFORM_MEMORY_TYPE HBM2
#define VX_CFG_PLATFORM_MEMORY_TYPE_HBM2
#endif
#endif
#endif
#endif
#endif

#ifndef VX_CFG_PLATFORM_MEMORY_DATA_RATE
#define VX_CFG_PLATFORM_MEMORY_DATA_RATE ((2) * (VX_CFG_PLATFORM_CLOCK_RATE))
#endif

#ifndef VX_CFG_PLATFORM_MEMORY_LATENCY
#define VX_CFG_PLATFORM_MEMORY_LATENCY 0
#endif

#ifndef VX_CFG_PLATFORM_MEMORY_QUEUE_SIZE
#define VX_CFG_PLATFORM_MEMORY_QUEUE_SIZE 0
#endif

#ifndef VX_CFG_PLATFORM_MEMORY_BANK_GROUPS
#define VX_CFG_PLATFORM_MEMORY_BANK_GROUPS 4
#endif

#ifndef VX_CFG_PLATFORM_MEMORY_SCHED_WINDOW
#define VX_CFG_PLATFORM_MEMORY_SCHED_WINDOW 32
#endif

#ifndef VX_CFG_PLATFORM_MEMORY_INTERLEAVE_SIZE
#define VX_CFG_PLATFORM_MEMORY_INTERLEAVE_SIZE VX_CFG_PLATFORM_MEMORY_DATA_SIZE
#endif
#ifndef VX_CFG_L2_SLICE_BIND
#define VX_CFG_L2_SLICE_BIND 0
#endif

#ifndef VX_CFG_L2_SLICE_GRANULE
#define VX_CFG_L2_SLICE_GRANULE 256
#endif

static_assert(VX_CFG_PLATFORM_MEMORY_SCHED_WINDOW == 32,
              "dram_sim_v2: a scheduler window other than 32 needs the fork's libramulator-vortex (not built)");
static_assert(!VX_CFG_L2_SLICE_BIND, "dram_sim_v2: L2 slice binding is not ported");
#include <deque>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

DISABLE_WARNING_PUSH
DISABLE_WARNING_UNUSED_PARAMETER
DISABLE_WARNING_MISSING_FIELD_INITIALIZERS
#include <base/base.h>
#include <base/request.h>
#include <base/config.h>
#include <frontend/frontend.h>
#include <memory_system/memory_system.h>
DISABLE_WARNING_POP

using namespace vortex;

#ifdef VX_CFG_DRAM_ADDR_TRACE
#include <cstdio>
#include <cstdlib>
// Diagnostic (-DVX_CFG_DRAM_ADDR_TRACE): every DRAM request as "<core cycle> <R|W> <byte addr hex>" to
// $DRAM_ADDR_TRACE. The DRAM model is shared by SimX and rtlsim, so both traces have the same format.
namespace {
FILE* dram_trace_file() {
  static FILE* f = []() -> FILE* { const char* p = std::getenv("DRAM_ADDR_TRACE"); return p ? std::fopen(p, "w") : nullptr; }();
  return f;
}
}
#endif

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

// A DRAM backend. The fork also has a bank model here (VORTEX_DRAM_MODEL=bank); it is not ported.
class DramSimV2::Impl {
public:
  virtual ~Impl() {}
  virtual void reset() = 0;
  virtual void tick() = 0;
  virtual bool can_accept(uint32_t channel) const = 0;
  virtual void send_request(uint32_t channel, uint64_t addr, bool is_write, ResponseCallback cb, void* arg) = 0;
};

class RamulatorDram : public DramSimV2::Impl {
private:
  using Config = DramSimV2::Config;
  using Type = DramSimV2::Type;
  using ResponseCallback = DramSimV2::ResponseCallback;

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
  struct channel_t {
    Ramulator::IFrontEnd* frontend;
    Ramulator::IMemorySystem* memory_system;
    std::queue<mem_tx_t> pending_txs;
    std::deque<mem_rsp_t> read_rsps;
    std::deque<mem_rsp_t> write_rsps;
    uint32_t inflight;
    std::deque<request_t> requests;  // every request made here; stable addresses
    std::vector<request_t*> free_requests;
  };

  static constexpr uint32_t tx_size_ = dram_timing::kBurstSize;

  // Addresses above a channel's 8 Gb alias, which only affects row hits.
  static constexpr uint64_t channel_size_ = dram_timing::kChannelSize;

  Config config_;
  uint32_t row_visit_bits_;  // bursts per row visit (minimalist open page, 128 B)
  uint32_t bank_bits_;       // pseudo-channel, bank group and bank
  uint32_t column_bits_;     // bursts per row
  std::vector<channel_t> channels_;
  uint64_t cycle_;
  // DRAM ticks owed, in units of 1/(2 x core_clock): each core cycle adds the
  // data rate, each DRAM tick (half the data rate) takes 2 x core_clock.
  uint64_t clock_credit_;
#ifdef VX_CFG_DRAM_ADDR_TRACE
  uint64_t trace_cycle_ = 0;
#endif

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
    // Ramulator's controller chooses among 32 read and 32 write bursts; the
    // windowed build of the same controller (third_party/Makefile) takes the
    // count, which a part fed by thousands of streams needs larger.
    if (config_.sched_window == 32) {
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

  // Ramulator address of a transaction. A row visit is four bursts, then the
  // next pseudo-channel, bank group and bank (minimalist open page), and the
  // bank is XORed with the row folded to the bank's width (permutation-based
  // interleaving), so streams a power of two apart open rows in different
  // banks.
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
    , channels_(config.num_channels) {
    if (config.type == Type::GDDR6 || config.sched_window != 32) {
      throw std::invalid_argument("dram_sim_v2: GDDR6 and a scheduler window other than 32 need the fork's "
                                  "libramulator-vortex, which is not built here");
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
    // Diagnostic: reads this reset abandons (none expected: the runtime flushes the caches
    // after each launch and the L2 flush waits for its fills).
    uint64_t lost_in_dram = 0, lost_queued = 0, lost_done = 0;
    for (auto& channel : channels_) {
      for (auto& request : channel.requests) {
        lost_in_dram += (request.in_dram != 0 && !request.dropped);
      }
      for (auto q = channel.pending_txs; !q.empty(); q.pop()) {
        lost_queued += !q.front().is_write;
      }
      lost_done += channel.read_rsps.size();
    }
    if (lost_in_dram + lost_queued + lost_done != 0) {
      std::cerr << "[dram_v2] reset at cycle " << cycle_ << " drops reads: " << lost_in_dram
                << " requests in Ramulator, " << lost_queued << " queued bursts, " << lost_done
                << " completed bursts" << std::endl;
    }
    cycle_ = 0;
    clock_credit_ = 0;
    for (auto& channel : channels_) {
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
    }
  }

  void tick() override {
  #ifdef VX_CFG_DRAM_ADDR_TRACE
    ++trace_cycle_;
  #endif
    ++cycle_;
    clock_credit_ += config_.data_rate;
    for (auto& channel : channels_) {
      this->drain(channel.read_rsps, channel);
      this->drain(channel.write_rsps, channel);
    }
    while (clock_credit_ >= 2 * config_.core_clock) {
      for (auto& channel : channels_) {
        this->issue(channel);
        channel.memory_system->tick();
      }
      clock_credit_ -= 2 * config_.core_clock;
    }
  }

  bool can_accept(uint32_t channel) const override {
    return (config_.queue_size == 0) || (channels_.at(channel).inflight < config_.queue_size);
  }

  void send_request(uint32_t channel, uint64_t addr, bool is_write, ResponseCallback response_cb, void* arg) override {
  #ifdef VX_CFG_DRAM_ADDR_TRACE
    if (FILE* f = dram_trace_file()) {
      // `addr` is the address within `channel`; with block interleaving (the default) the global byte
      // address is block (addr / block_size) of the channel, as both simulators map it.
    #if VX_CFG_PLATFORM_MEMORY_INTERLEAVE == 1
      uint64_t byte_addr = ((addr / config_.block_size) * config_.num_channels + channel) * config_.block_size
                         + (addr % config_.block_size);
    #else
      uint64_t byte_addr = addr;
    #endif
      std::fprintf(f, "%llu %c %llx\n", (unsigned long long)trace_cycle_, is_write ? 'W' : 'R', (unsigned long long)byte_addr);
    }
  #endif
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

DramSimV2::Config DramSimV2::platform_config() {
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
  config.bank_groups  = VX_CFG_PLATFORM_MEMORY_BANK_GROUPS;
  config.sched_window = VX_CFG_PLATFORM_MEMORY_SCHED_WINDOW;
  config.interleave   = VX_CFG_PLATFORM_MEMORY_INTERLEAVE_SIZE;
  config.slice_bind   = VX_CFG_L2_SLICE_BIND;
  config.slice_granule = VX_CFG_L2_SLICE_GRANULE;
  return config;
}

DramSimV2::Config::Location DramSimV2::Config::locate(uint64_t addr) const {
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

uint64_t DramSimV2::Config::bound_physical(uint32_t channel, uint64_t addr) const {
  assert(slice_bind);
  return L2SliceMap(num_channels, slice_granule, block_size).physical(channel, addr);
}

static DramSimV2::Impl* make_backend(const DramSimV2::Config& config) {
  const char* model = getenv("VORTEX_DRAM_MODEL");
  if (model == nullptr || model[0] == '\0' || !strcmp(model, "ramulator")) {
    return new RamulatorDram(config);
  }
  // The fork's bank model is not ported: refuse rather than run another machine silently.
  throw std::invalid_argument(std::string("dram_sim_v2: VORTEX_DRAM_MODEL ") + model + " is not supported");
}

DramSimV2::DramSimV2(const Config& config)
  : impl_(make_backend(config))
{}

DramSimV2::~DramSimV2() {
  delete impl_;
}

void DramSimV2::reset() {
  impl_->reset();
}

void DramSimV2::tick() {
  impl_->tick();
}

bool DramSimV2::can_accept(uint32_t channel) const {
  return impl_->can_accept(channel);
}

void DramSimV2::send_request(uint32_t channel, uint64_t addr, bool is_write, ResponseCallback callback, void* arg) {
  impl_->send_request(channel, addr, is_write, callback, arg);
}
