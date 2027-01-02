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

#include "memory.h"
#include <dram_memory_adapter.h>
#if VX_USE_DRAM_ADAPTER
#include "stream_xbar.h"
#endif
#include <VX_types.h>
#include <deque>
#include <dram_sim.h>
#include <iostream>
#include <list>
#include <queue>
#include <sstream>
#include <stdlib.h>
#include <unordered_map>
#include <vector>

#include "mem_block_pool.h"
#include "constants.h"
#include "types.h"
#include "debug.h"
#include "VX_config.h"

using namespace vortex;

static std::shared_ptr<mem_block_t> access_ram(RAM *ram, const MemReq &mem_req) {
  std::shared_ptr<mem_block_t> rsp_data;
  if (ram) {
    uint64_t line_addr = mem_req.addr & ~uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);
    // Cache fills/writebacks are simulator-internal traffic and
    // don't carry the kernel's intent (e.g. a write-back cache
    // reads a write-only buffer to fill the line on write-miss,
    // since memory buses lack per-region read/write permissions).
    // Suppress ACL for the duration; ACL still guards upload/download.
    ram->enable_acl(false);
    if (mem_req.is_write()) {
      // Apply byte-enabled write to RAM at request arrival.
      // IO_COUT-range bytes are tapped to the print buffer and
      // not stored in RAM.
      if (mem_req.data) {
        for (uint32_t b = 0; b < VX_CFG_MEM_BLOCK_SIZE; ++b) {
          if (mem_req.byteen & (1ull << b)) {
            uint8_t value = (*mem_req.data)[b];
            ram->write(&value, line_addr + b, 1);
          }
        }
      }
    } else {
      // Capture the line at request time; response carries it back.
      rsp_data = make_mem_block();
      ram->read(rsp_data->data(), line_addr, VX_CFG_MEM_BLOCK_SIZE);
    }
    ram->enable_acl(true);
  }
  return rsp_data;
}

#if VX_USE_DRAM_ADAPTER
namespace {

template <typename Packet>
struct RoutedMemoryPacket {
  Packet packet;
  uint32_t source;
};

} // namespace

class Memory::Impl {
private:
  using Adapter = DramMemoryAdapter<RoutedMemoryPacket<MemRsp>>;
  Memory *simobject_;
  Config config_;
  struct ResponsePin {
    Adapter &adapter;
    uint32_t pin;
    bool empty() const { return adapter.response(pin) == nullptr; }
    unsigned size() const { return !empty(); }
    const RoutedMemoryPacket<MemRsp> &peek() const { return *adapter.response(pin); }
    void pop() { adapter.pop_response(pin); }
  };
  struct ResponseRegister {
    ResponseRegister(Memory *owner, uint32_t source)
        : queue(owner, 2)
        , pin(*owner->mem_rsp_out.at(source)) {}

    bool try_send(const MemRsp &packet, unsigned delay) {
      const bool first = queue.size() == 0;
      if (queue.full()) {
        return false;
      }
      queue.push(packet, delay);
      if (first) {
        // The write to an empty output register drives the pin
        // at that edge, even if its consumer ticks before Memory.
        presented = pin.try_send(packet, delay);
      }
      return true;
    }

    bool tick() {
      const bool consumed = presented && pin.size() == 0;
      if (consumed) {
        queue.set_registered_ready(pin.held());
        queue.pop();
        presented = false;
      }
      if (!presented && !queue.empty()) {
        presented = pin.try_send(queue.peek(), 0);
      }
      return consumed;
    }

    SimPortIn<MemRsp> queue;
    SimPortOut<MemRsp> &pin;
    bool presented = false;
  };
  Adapter adapter_;
  std::unique_ptr<StreamXbar<RoutedMemoryPacket<MemReq>>> req_xbar_;
  std::unique_ptr<StreamXbar<MemRsp>> rsp_xbar_;
  SimPortInArray<MemReq> inputs_;
  SimPortOutArray<MemRsp> outputs_;
  SimPortInArray<RoutedMemoryPacket<MemReq>> req_buffers_;
  std::deque<ResponseRegister> rsp_buffers_;
  std::vector<ResponsePin> rsp_pins_;
  std::vector<bool> presented_;
  RAM *ram_;
  Memory::PreSendHook pre_send_hook_;
  PerfStats perf_stats_;
  uint64_t pending_reads_ = 0;
  std::deque<std::pair<uint32_t, MemRsp>> wr_acks_;

public:
  Impl(Memory *simobject, const Config &config)
      : simobject_(simobject)
      , config_(config)
      , adapter_(config.dram)
      , inputs_(simobject, config.num_ports)
      , outputs_(simobject, config.num_ports)
      , req_buffers_(simobject, !config.dram.slice_bind && config.num_ports > 1 ? config.dram.num_channels : 0)
      , presented_(config.num_ports, false)
      , ram_(nullptr) {
    for (uint32_t i = 0; i < config.num_ports; ++i) {
      simobject->mem_req_in.at(i) = &inputs_[i];
      simobject->mem_rsp_out.at(i) = &outputs_[i];
    }
    if (config.dram.slice_bind) {
      VX_ASSERT(config.num_ports == config.dram.num_channels && config.num_ports <= 64,
                "slice binding needs one port per DRAM channel and at most 64 channels");
      for (auto &lane : inputs_) {
        lane.set_registered_ready(true);
      }
      return;
    }
    if (config.num_ports > 1) {
      req_xbar_ = std::make_unique<StreamXbar<RoutedMemoryPacket<MemReq>>>(simobject, config.num_ports, config.dram.num_channels);
      for (auto &buffer : req_buffers_) {
        buffer.set_registered_ready(true);
      }
    }
    if (config.num_ports > 1 || config.dram.num_channels > 1) {
      rsp_xbar_ = std::make_unique<StreamXbar<MemRsp>>(simobject, config.dram.num_channels, config.num_ports);
      for (uint32_t i = 0; i < config.dram.num_channels; ++i) {
        rsp_pins_.push_back({adapter_, i});
      }

      for (uint32_t i = 0; i < config.num_ports; ++i) {
        rsp_buffers_.emplace_back(simobject, i);
      }
    }
  }

  const PerfStats &perf_stats() const { return perf_stats_; }

  void reset() {
    adapter_.reset();
    pending_reads_ = 0;
    wr_acks_.clear();
    if (req_xbar_) {
      req_xbar_->reset();
    }
    if (rsp_xbar_) {
      rsp_xbar_->reset();
      for (auto &out : rsp_buffers_) {
        out.presented = false;
        out.pin.track_taken();
      }
    }
    std::fill(presented_.begin(), presented_.end(), false);
  }

  void tick() {
    perf_stats_.latency += pending_reads_;
    while (!wr_acks_.empty()) {
      const auto &ack = wr_acks_.front();
      if (!outputs_[ack.first].try_send(ack.second, 1)) {
        break;
      }
      wr_acks_.pop_front();
    }
    if (rsp_buffers_.empty()) {
      for (uint32_t i = 0; i < config_.num_ports; ++i) {
        if (presented_[i] && outputs_[i].size() == 0) {
          --pending_reads_;
          adapter_.pop_response(i);
          presented_[i] = false;
        }
      }
    } else {
      for (auto &out : rsp_buffers_) {
        if (out.tick()) {
          --pending_reads_;
        }
      }
      rsp_xbar_->tick(rsp_pins_, rsp_buffers_, [](uint32_t, const auto &) { return true; }, [](const auto &rsp) { return rsp.source; }, [&](uint32_t pin, const auto &rsp) {
					__unused(pin, rsp);
					DT(3, simobject_->name() << " mem-rsp" << pin << ": " << rsp.packet); }, [](uint32_t, const auto &rsp) { return rsp.packet; });
    }
    if (req_xbar_) {
      req_xbar_->tick(inputs_, req_buffers_,
                      [](uint32_t, const auto &) { return true; },
                      [&](const MemReq &req) { return Adapter::physical_port(config_.dram, req.addr); },
                      [&](uint32_t, const MemReq &req) { pending_reads_ += !req.is_write(); },
                      [](uint32_t source, const MemReq &req) { return RoutedMemoryPacket<MemReq>{req, source}; });
      perf_stats_.bank_stalls += req_xbar_->collisions();
    }
    auto direct_source = [&](uint32_t pin) { return config_.num_ports == 1 ? 0u : pin; };
    adapter_.accept_requests([&](uint32_t pin, uint64_t &address) {
			if (req_buffers_.empty()) {
				auto& input = inputs_[direct_source(pin)];
				if (input.empty() || (input.peek().flags.strsp && wr_acks_.size() >= 4)) {
					return false;
				}
				address = input.peek().addr;
				return Adapter::physical_port(config_.dram, address) == pin;
			}
			if (req_buffers_[pin].empty() || (req_buffers_[pin].peek().packet.flags.strsp && wr_acks_.size() >= 4)) {
				return false;
			}
			address = req_buffers_[pin].peek().packet.addr;
			return true; }, [&](uint32_t i, uint64_t address) {
			const auto source = req_buffers_.empty() ? direct_source(i) : req_buffers_[i].peek().source;
			const auto& mem_req = req_buffers_.empty() ? inputs_[source].peek() : req_buffers_[i].peek().packet;
      auto rsp_data = access_ram(ram_, mem_req);

			if (pre_send_hook_) {
				pre_send_hook_(mem_req);
			}

			if (mem_req.is_write()) {
				if (mem_req.flags.strsp) {
          MemRsp ack{mem_req.tag, mem_req.hart_id, mem_req.uuid};
          ack.write_ack = true;
          if (!wr_acks_.empty() || !outputs_[source].try_send(ack, 1)) {
            wr_acks_.emplace_back(source, ack);
          }
        }
        ++perf_stats_.writes;
				adapter_.write(address);
			} else {
				++perf_stats_.reads;
        if (!req_xbar_) {
          ++pending_reads_;
        }
				adapter_.read(i, address, {MemRsp(mem_req.tag, mem_req.hart_id, mem_req.uuid, rsp_data), source});
			}

			DT(3, simobject_->name() << " mem-req" << i << ": " << mem_req);
			if (req_buffers_.empty()) {
				inputs_[source].pop();
			} else {
				req_buffers_[i].pop();
			} });
    adapter_.tick();
    if (rsp_buffers_.empty()) {
      for (uint32_t i = 0; i < config_.num_ports; ++i) {
        const auto *rsp = adapter_.response(i);
        if (!presented_[i] && rsp) {
          presented_[i] = outputs_[i].try_send(rsp->packet, 0);
          if (presented_[i]) {
            DT(3, simobject_->name() << " mem-rsp" << i << ": " << rsp->packet);
          }
        }
      }
    }
  }

  void attach_ram(RAM *ram) {
    ram_ = ram;
  }

  void set_pre_send_hook(Memory::PreSendHook hook) {
    pre_send_hook_ = std::move(hook);
  }
};
#else
class Memory::Impl {
private:
	// A completed read is not visible to the device the same cycle it leaves
	// the DRAM model: the platform stages the response and completes a
	// registered valid/ready handshake at the device boundary, adding two
	// cycles beyond the response register.
	static constexpr uint64_t RSP_BOUNDARY_DELAY = 3;

  // A write asking for a store response that no cache level answered is
  // answered as memory takes it (an acknowledgement queue of 4): the ack is
  // presented the next cycle and the write goes on without the request.
  static constexpr uint32_t WRSP_QUEUE = 4;
  std::deque<std::pair<uint32_t, MemRsp>> wr_acks_; // (bank, ack) not yet sent

	Memory*   simobject_;
	Config    config_;
	MemCrossBar::Ptr mem_xbar_;
	// Per DRAM channel: the crossbar's requests, and the responses back to it.
	SimPortInArray<MemReq>  bank_req_in_;
	SimPortOutArray<MemRsp> bank_rsp_out_;
	DramSim   dram_sim_;
	RAM*      ram_;
	Memory::PreSendHook pre_send_hook_;
	mutable PerfStats perf_stats_;
	Occupancy pending_reads_;
	struct DramCallbackArgs {
		Memory::Impl* memsim;
		MemReq request;
		uint32_t bank_id;
		std::shared_ptr<mem_block_t> rsp_data;  // captured at request time for reads
		std::list<DramCallbackArgs>::iterator self;
	};
	std::list<DramCallbackArgs> callbacks_;

public:
	Impl(Memory* simobject, const Config& config)
		: simobject_(simobject)
		, config_(config)
		, bank_req_in_(simobject, config.dram.num_channels, 2)
		, bank_rsp_out_(simobject, config.dram.num_channels)
		, dram_sim_(config.dram)
		, ram_(nullptr)
	{
		char sname[100];
		snprintf(sname, 100, "%s-xbar", simobject->name().c_str());
		mem_xbar_ = MemCrossBar::Create(sname, ArbiterType::RoundRobin, config.num_ports, config.dram.num_channels,
			[lg2_block_size = log2ceil(config.dram.block_size), num_banks = config.dram.num_channels](const MemCrossBar::ReqType& req) {
    	// Custom logic to calculate the output index using bank interleaving
			return (uint32_t)((req.addr >> lg2_block_size) & (num_banks-1));
		});
		for (uint32_t i = 0; i < config.num_ports; ++i) {
			simobject->mem_req_in.at(i) = &mem_xbar_->ReqIn.at(i);
			simobject->mem_rsp_out.at(i) = &mem_xbar_->RspOut.at(i);
		}
		for (uint32_t b = 0; b < config.dram.num_channels; ++b) {
			mem_xbar_->ReqOut.at(b).bind(&bank_req_in_.at(b));
			bank_rsp_out_.at(b).bind(&mem_xbar_->RspIn.at(b));
		}
	}

	~Impl() {}

	const PerfStats& perf_stats() const {
		perf_stats_.bank_stalls = mem_xbar_->collisions();
		perf_stats_.latency = pending_reads_.total();
		return perf_stats_;
	}

	// The counters are never cleared; a device reset drops the reads in
	// flight.
	void reset() {
		dram_sim_.reset();
		callbacks_.clear();
    wr_acks_.clear();
		if (!SimPlatform::instance().launch_resetting()) {
			pending_reads_.add(-int64_t(pending_reads_.value()));
		}
	}

	void tick() {
		dram_sim_.tick();

    while (!wr_acks_.empty()) {
      auto &ack = wr_acks_.front();
      if (!bank_rsp_out_.at(ack.first).try_send(ack.second, 1)) {
        break;
      }
      DT(3, simobject_->name() << " mem-wrsp" << ack.first << ": " << ack.second);
      wr_acks_.pop_front();
    }

		uint32_t num_banks = config_.dram.num_channels;
		uint32_t lg2_block_size = log2ceil(config_.dram.block_size);
		for (uint32_t i = 0; i < num_banks; ++i) {
      if (bank_req_in_.at(i).empty() || !dram_sim_.can_accept(i)) {
				continue;
      }

			auto& mem_req = bank_req_in_.at(i).peek();
      const bool wrsp = mem_req.is_write() && mem_req.flags.strsp;
      if (wrsp && wr_acks_.size() >= WRSP_QUEUE) {
        continue;
      }

      auto rsp_data = access_ram(ram_, mem_req);

			if (pre_send_hook_) {
				pre_send_hook_(mem_req);
			}

			// enqueue the request to the memory system
			auto pending = callbacks_.insert(callbacks_.end(), DramCallbackArgs{this, mem_req, i, rsp_data, {}});
			pending->self = pending;
			auto *req_args = &*pending;
      if (wrsp) {
        req_args->request.flags.strsp = 0;
        MemRsp ack{mem_req.tag, mem_req.hart_id, mem_req.uuid};
        ack.write_ack = true;
        if (wr_acks_.empty() && bank_rsp_out_.at(i).try_send(ack, 1)) {
          DT(3, simobject_->name() << " mem-wrsp" << i << ": " << ack);
        } else {
          wr_acks_.emplace_back(i, ack);
        }
      }
			uint64_t bank_addr = ((mem_req.addr >> lg2_block_size) / num_banks) << lg2_block_size;
			dram_sim_.send_request(
				i,
				bank_addr,
				mem_req.is_write(),
				[](void* arg)->bool {
					auto rsp_args = reinterpret_cast<const DramCallbackArgs*>(arg);
					if (rsp_args->request.is_write()) {
						rsp_args->memsim->callbacks_.erase(rsp_args->self);
						return true;
					} else {
								MemRsp mem_rsp{rsp_args->request.tag, rsp_args->request.hart_id, rsp_args->request.uuid};
						mem_rsp.data = rsp_args->rsp_data;
						if (rsp_args->memsim->bank_rsp_out_.at(rsp_args->bank_id).try_send(mem_rsp, RSP_BOUNDARY_DELAY)) {
							rsp_args->memsim->pending_reads_.add(-1);
							DT(3, rsp_args->memsim->simobject_->name() << " mem-rsp" << rsp_args->bank_id << ": " << mem_rsp);
							rsp_args->memsim->callbacks_.erase(rsp_args->self);
							return true;
						}
					}
					return false; // stall
				},
          req_args);

			DT(3, simobject_->name() << " mem-req" << i << ": " << mem_req);
			if (mem_req.is_write()) {
				++perf_stats_.writes;
			} else {
				++perf_stats_.reads;
				pending_reads_.add(+1);
			}
			bank_req_in_.at(i).pop();
		}
	}

	void attach_ram(RAM* ram) {
		ram_ = ram;
	}

	void set_pre_send_hook(Memory::PreSendHook hook) {
		pre_send_hook_ = std::move(hook);
	}
};
#endif

///////////////////////////////////////////////////////////////////////////////

Memory::Memory(const SimContext& ctx, const char* name, const Config& config)
	: SimObject<Memory>(ctx, name)
	, mem_req_in(config.num_ports)
	, mem_rsp_out(config.num_ports)
	, impl_(new Impl(this, config))
{}

Memory::~Memory() {
  delete impl_;
}

void Memory::on_reset() {
  impl_->reset();
}

void Memory::on_tick() {
  impl_->tick();
}

void Memory::attach_ram(RAM* ram) {
  impl_->attach_ram(ram);
}

void Memory::set_pre_send_hook(PreSendHook hook) {
  impl_->set_pre_send_hook(std::move(hook));
}

const Memory::PerfStats &Memory::perf_stats() const {
	return impl_->perf_stats();
}