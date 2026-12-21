#include "../cache_ports.h"
#include "mem_block_pool.h"
#include <cstdio>

using namespace vortex;

int main(int argc, char **argv) {
  if (argc != 2) {
    return 1;
  }
  Cache::Config config{};
  config.slice_granule = 256;
  config.size = 16384;
  config.L = config.S = config.W = 6;
  config.mem_ports = std::stoul(argv[1]);
  config.B = log2ceil(config.mem_ports);
  config.num_ways = 1;
  config.num_inputs = 2;
  config.addr_width = 32;
  config.is_llc = config.core_out_buf = config.nc_enable = true;
  config.core_req_skid = config.write_back = true;
  config.mshr_size = 16;
  config.mrsq_size = 4;
  config.latency = 2;
  auto cache = CacheDriver::Create("cache", config);
  auto &platform = SimPlatform::instance();
  platform.reset();
  unsigned tag = 0;
  unsigned accepted = 0;
  unsigned responses = 0;
  constexpr int warmup = 512;
  for (int cycle = -warmup; cycle < 100; ++cycle) {
    auto &in = cache->core_req_in.at(0);
    if ((cycle == 0 || cycle >= 32) && in.size() == 0) {
      MemReq req(cycle >= 32 ? MemOp::ST : MemOp::LD, 0, make_mem_block(), ~uint64_t{0}, accepted);
      req.flags.io = cycle >= 32;
      in.send(req, 0);
    }
    auto &fill = cache->mem_rsp_in.at(0);
    if (cycle == 16) {
      fill.send(MemRsp(tag, 0, 0, make_mem_block()), 0);
    }
    // A zero-delay send becomes visible during tick(), before the host polls.
    auto &out = cache->mem_req_out.at(0);
    if (!out.empty() && cycle < 32) {
      printf("mem req %d\n", int(out.head_cycle()) - warmup);
      tag = out.peek().tag;
      out.pop();
    }
    auto &response = cache->core_rsp_out.at(0);
    if (!response.empty()) {
      printf("core rsp %d\n", int(response.head_cycle()) - warmup);
      response.pop();
      ++responses;
    }
    // The input port may hold a request until the cache actually accepts it.
    bool pending = in.size() != 0;
    bool filling = fill.size() != 0;
    platform.tick();
    if (filling && fill.size() == 0) {
      printf("mem rsp %d\n", cycle);
    }
    if (pending && in.size() == 0) {
      printf("core req %d\n", cycle);
      ++accepted;
    }
  }
  return responses != 1 || accepted <= 1;
}
