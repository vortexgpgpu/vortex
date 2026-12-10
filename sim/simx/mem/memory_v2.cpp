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

// To-Do 10.4 (2026-12-05): Memory with the vx-l1fix DRAM model (DramSimV2,
// sim/common/dram_sim_v2.cpp). SimX compiles this file instead of memory.cpp only
// when the build passes -DVX_CFG_DRAM_V2=1 (sim/simx/Makefile); memory.h and
// processor.cpp are unchanged. Taken from the fork's sim/simx/mem/memory.cpp
// (shin0403/vortex f0d9b885e) on top of our memory.cpp:
//  - one DRAM channel per memory bank, chosen by DramSimV2::Config::locate();
//    a request waits while its channel is full (can_accept);
//  - a read response enters the crossbar RSP_BOUNDARY_DELAY = 3 cycles after the
//    DRAM model completes it (upstream 58d949a7a), not 1;
//  - kept from our tree: the acknowledgement of a write that carries
//    MemFlags::strsp (a11813209), which the fork does not have, with our delay 1;
//  - not ported: the fork's L2 slice binding path (needs SimChannel features our
//    tree does not have).
// RFC: vortex_dse/docs/261205_dram_v2_RFC.md.

#include <VX_types.h>
#include "memory.h"
#include <vector>
#include <queue>
#include <sstream>
#include <unordered_map>
#include <iostream>
#include <stdlib.h>
#include <dram_sim_v2.h>

#include "mem_block_pool.h"
#include "constants.h"
#include "types.h"
#include "debug.h"
#include "VX_config.h"

#if !defined(VX_CFG_DRAM_V2) || VX_CFG_DRAM_V2 != 1
#error "memory_v2.cpp is the VX_CFG_DRAM_V2=1 memory; sim/simx/Makefile selects it"
#endif
#if defined(VX_CFG_L2_SLICE_BIND) && VX_CFG_L2_SLICE_BIND
#error "memory_v2.cpp: L2 slice binding is not ported"
#endif

// Cycles from the DRAM model's completion of a read to its response entering the
// crossbar. The fork's value is 3 (58d949a7a); a different value is only for
// attributing the A/B (diagnostic sub-knob, no VX_config.toml line).
#ifndef VX_CFG_DRAM_V2_RSP_DELAY
#define VX_CFG_DRAM_V2_RSP_DELAY 3
#endif
static_assert(VX_CFG_DRAM_V2_RSP_DELAY >= 1, "VX_CFG_DRAM_V2_RSP_DELAY must be at least 1");

using namespace vortex;

class Memory::Impl {
private:
	// A completed read is not visible to the device the same cycle it leaves
	// the DRAM model: the platform stages the response and completes a
	// registered valid/ready handshake at the device boundary, adding two
	// cycles beyond the response register. (fork memory.cpp, 58d949a7a)
	static constexpr uint64_t RSP_BOUNDARY_DELAY = VX_CFG_DRAM_V2_RSP_DELAY;

	Memory*   simobject_;
	Config    config_;
	DramSimV2::Config dram_config_;
	MemCrossBar::Ptr mem_xbar_;
	DramSimV2 dram_sim_;
	RAM*      ram_;
	Memory::PreSendHook pre_send_hook_;
	mutable PerfStats perf_stats_;
	struct DramCallbackArgs {
		Memory::Impl* memsim;
		MemReq request;
		uint32_t bank_id;
		std::shared_ptr<mem_block_t> rsp_data;  // captured at request time for reads
	};

	// The memory configured for the platform, with the device's block size, as
	// the fork's processor.cpp builds it.
	static DramSimV2::Config dram_config(const Config& config) {
		auto dram = DramSimV2::platform_config();
		dram.block_size = config.block_size;
		return dram;
	}

public:
	Impl(Memory* simobject, const Config& config)
		: simobject_(simobject)
		, config_(config)
		, dram_config_(dram_config(config))
		, dram_sim_(dram_config_)
		, ram_(nullptr)
	{
		// The fork clocks the DRAM from its data rate; MEM_CLOCK_RATIO is the old model's knob.
		__assert(config.clock_ratio == 1, "VX_CFG_DRAM_V2: MEM_CLOCK_RATIO must be 1 (set the DRAM speed with VX_CFG_PLATFORM_MEMORY_DATA_RATE)");
		__assert(config.num_banks == dram_config_.num_channels, "VX_CFG_DRAM_V2: one DRAM channel per memory bank");
		__assert(!dram_config_.slice_bind, "VX_CFG_DRAM_V2: L2 slice binding is not ported");
		char sname[100];
		snprintf(sname, 100, "%s-xbar", simobject->name().c_str());
		mem_xbar_ = MemCrossBar::Create(sname, ArbiterType::RoundRobin, config.num_ports, config.num_banks,
			[dram = dram_config_](const MemCrossBar::ReqType& req) {
			return dram.locate(req.addr).channel;
		});
		for (uint32_t i = 0; i < config.num_ports; ++i) {
			simobject->mem_req_in.at(i).bind(&mem_xbar_->ReqIn.at(i));
			mem_xbar_->RspOut.at(i).bind(&simobject->mem_rsp_out.at(i));
		}
	}

	~Impl() {}

	const PerfStats& perf_stats() const {
		perf_stats_.bank_stalls = mem_xbar_->collisions();
		return perf_stats_;
	}

	void reset() {
		dram_sim_.reset();
	}

	void tick() {
		dram_sim_.tick();

		for (uint32_t i = 0; i < config_.num_banks; ++i) {
			if (mem_xbar_->ReqOut.at(i).empty())
				continue;
			if (!dram_sim_.can_accept(i))
				continue;

			auto& mem_req = mem_xbar_->ReqOut.at(i).peek();
			auto loc = dram_config_.locate(mem_req.addr);

			std::shared_ptr<mem_block_t> rsp_data;
			if (ram_) {
				uint64_t line_addr = mem_req.addr & ~uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);
				// Cache fills/writebacks are simulator-internal traffic and
				// don't carry the kernel's intent (e.g. a write-back cache
				// reads a write-only buffer to fill the line on write-miss,
				// since memory buses lack per-region read/write permissions).
				// Suppress ACL for the duration; ACL still guards upload/download.
				ram_->enable_acl(false);
				if (mem_req.is_write()) {
					// Apply byte-enabled write to RAM at request arrival.
					// IO_COUT-range bytes are tapped to the print buffer and
					// not stored in RAM.
					if (mem_req.data) {
						for (uint32_t b = 0; b < VX_CFG_MEM_BLOCK_SIZE; ++b) {
							if (mem_req.byteen & (1ull << b)) {
								uint8_t value = (*mem_req.data)[b];
								ram_->write(&value, line_addr + b, 1);
							}
						}
					}
				} else {
					// Capture the line at request time; response carries it back.
					rsp_data = make_mem_block();
					ram_->read(rsp_data->data(), line_addr, VX_CFG_MEM_BLOCK_SIZE);
				}
				ram_->enable_acl(true);
			}

			if (pre_send_hook_) {
				pre_send_hook_(mem_req);
			}

			// enqueue the request to the memory system
			auto req_args = new DramCallbackArgs{this, mem_req, i, rsp_data};
			dram_sim_.send_request(
				i,
				loc.addr,
				mem_req.is_write(),
				[](void* arg)->bool {
					auto rsp_args = reinterpret_cast<const DramCallbackArgs*>(arg);
					// Writes retire silently unless the requester opted into an
					// acknowledgement with MemFlags::strsp -- the same per-request
					// contract the caches (need_core_rsp) and LMEM already honour.
					// Without it a client that must order something *after* its writes
					// have landed has no way to observe when that happened.
					if (rsp_args->request.is_write() && !rsp_args->request.flags.strsp) {
						delete rsp_args;
						return true;
					} else if (rsp_args->request.is_write()) {
						MemRsp mem_rsp{rsp_args->request.tag, rsp_args->request.hart_id, rsp_args->request.uuid};
						if (rsp_args->memsim->mem_xbar_->RspIn.at(rsp_args->bank_id).try_send(mem_rsp)) {
							DT(3, rsp_args->memsim->simobject_->name() << " mem-wr-ack" << rsp_args->bank_id << ": " << mem_rsp);
							delete rsp_args;
							return true;
						}
					} else {
								MemRsp mem_rsp{rsp_args->request.tag, rsp_args->request.hart_id, rsp_args->request.uuid};
						mem_rsp.data = rsp_args->rsp_data;
						if (rsp_args->memsim->mem_xbar_->RspIn.at(rsp_args->bank_id).try_send(mem_rsp, RSP_BOUNDARY_DELAY)) {
							DT(3, rsp_args->memsim->simobject_->name() << " mem-rsp" << rsp_args->bank_id << ": " << mem_rsp);
							delete rsp_args;
							return true;
						}
					}
					return false; // stall
				},
				req_args
			);

			DT(3, simobject_->name() << " mem-req" << i << ": " << mem_req);
			mem_xbar_->ReqOut.at(i).pop();
		}
	}

	void attach_ram(RAM* ram) {
		ram_ = ram;
	}

	void set_pre_send_hook(Memory::PreSendHook hook) {
		pre_send_hook_ = std::move(hook);
	}
};

///////////////////////////////////////////////////////////////////////////////

Memory::Memory(const SimContext& ctx, const char* name, const Config& config)
	: SimObject<Memory>(ctx, name)
	, mem_req_in(config.num_ports, this)
	, mem_rsp_out(config.num_ports, this)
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