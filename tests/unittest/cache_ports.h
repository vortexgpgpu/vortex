#pragma once

#include "cache.h"

class CacheDriver : public vortex::SimObject<CacheDriver> {
public:
  void on_tick() {}
  CacheDriver(const vortex::SimContext& ctx, const char* name, const vortex::Cache::Config& config)
      : SimObject(ctx, name)
      , cache(vortex::Cache::Create(name, config))
      , core_req_in(this, config.num_inputs)
      , core_rsp_out(this, config.num_inputs)
      , mem_req_out(this, config.mem_ports)
      , mem_rsp_in(this, config.mem_ports) {
    for (unsigned i = 0; i < config.num_inputs; ++i) {
      core_req_in.at(i).bind(cache->core_req_in.at(i));
      cache->core_rsp_out.at(i)->bind(&core_rsp_out.at(i));
    }
    for (unsigned i = 0; i < config.mem_ports; ++i) {
      mem_rsp_in.at(i).bind(cache->mem_rsp_in.at(i));
      cache->mem_req_out.at(i)->bind(&mem_req_out.at(i));
    }
  }

  vortex::Cache::Ptr cache;
  vortex::SimPortOutArray<vortex::MemReq> core_req_in;
  vortex::SimPortInArray<vortex::MemRsp> core_rsp_out;
  vortex::SimPortInArray<vortex::MemReq> mem_req_out;
  vortex::SimPortOutArray<vortex::MemRsp> mem_rsp_in;
};
