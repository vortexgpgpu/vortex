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

#include "cache.h"

namespace vortex {

class CacheCluster : public SimObject<CacheCluster> {
public:
	// The ports of the arbiters inside that carry each interface.
	std::vector<std::vector<SimPortIn<MemReq>*>> core_req_in;
	std::vector<std::vector<SimPortOut<MemRsp>*>> core_rsp_out;
	std::vector<SimPortOut<MemReq>*> mem_req_out;
	std::vector<SimPortIn<MemRsp>*> mem_rsp_in;

  CacheCluster(const SimContext &ctx,
               const char *name,
               uint32_t num_inputs,
               uint32_t num_units,
               const Cache::Config &cache_config, bool track_stores = false);
  ~CacheCluster();
  void bind_response_peer(unsigned port, SimPortIn<MemRsp> &peer);

  void bind_store_idle(uint32_t core, uint32_t port, SimPortIn<bool> &idle);

  Cache::PerfStats perf_stats() const;

  void flush_begin(uint32_t fence_op = VX_FENCE_ACQ | VX_FENCE_REL | VX_FENCE_SYS);
  bool flush_done() const;

private:
  std::vector<SimPortOut<bool> *> store_idle_;
  std::vector<Cache::Ptr> caches_;

  friend class SimObject<CacheCluster>;
};

}
