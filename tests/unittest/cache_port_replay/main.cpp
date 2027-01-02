#include <string>
#include "stimulus.h"
#include "../cache_ports.h"
#include "mem_block_pool.h"

using namespace vortex;
using namespace port_replay;

// The SimX data cache with the fullgpu64 L1 geometry. Its outputs after the
// tick of cycle c are the RTL's outputs at cycle c + 1, and a request that
// leaves its input port during that tick was taken at cycle c.
class Model {
public:
  Model() {
    Cache::Config config{};
    config.size = cache_bytes;
    config.L = log2ceil(line_bytes);
    config.S = config.W = log2ceil(word_bytes);
    config.num_ways = num_ways;
    config.B = log2ceil(16);
    config.addr_width = 64;
    config.num_inputs = num_ports;
    config.mem_ports = mem_ports;
    config.mshr_size = mshr_size;
    config.latency = 6;
    config.repl_policy = 1;
    config.nc_enable = true;
    config.bank_hash = true;
    config.core_out_buf = true;
    config.read_merge = group_size;
    config.mrsq_size = 4;
    config.set_hash = true;
    cache_ = CacheDriver::Create("dcache", config);
    SimPlatform::instance().reset();
    // Let the tag stores initialize, as the RTL adapter does.
    for (unsigned i = 0; i < 2048; ++i) {
      SimPlatform::instance().tick();
    }
  }

  void request(unsigned port, const Req &r, unsigned tag) {
    if (sent_[port]) {
      return;
    }
    MemReq req(MemOp::LD, r.addr, nullptr, (uint64_t(1) << word_bytes) - 1, tag);
    if (r.fence != 0) {
      req.flags.flush = 1;
      req.flags.fence_op = r.fence;
    }
    cache_->core_req_in.at(port).send(req, 0);
    sent_[port] = true;
  }
  void idle(unsigned) {}

  void respond(unsigned mport, uint64_t tag) {
    if (fill_sent_[mport]) {
      return;
    }
    cache_->mem_rsp_in.at(mport).send(MemRsp(tag, 0, 0, make_mem_block()), 0);
    fill_sent_[mport] = true;
  }
  void mem_idle(unsigned) {}

  void step(Events& ev) {
    // Outputs of the previous tick are this cycle's RTL outputs.
    for (unsigned m = 0; m < mem_ports; ++m) {
      ev.mem_req[m] = mem_req_[m].valid;
      ev.mem_req_write[m] = mem_req_[m].write;
      ev.mem_req_addr[m] = mem_req_[m].addr;
      ev.mem_req_tag[m] = mem_req_[m].tag;
      mem_req_[m].valid = false;
    }
    for (unsigned p = 0; p < num_ports; ++p) {
      ev.core_rsp[p] = core_rsp_[p].valid;
      ev.core_rsp_tag[p] = core_rsp_[p].tag;
      core_rsp_[p].valid = false;
    }
    SimPlatform::instance().tick();
    for (unsigned p = 0; p < num_ports; ++p) {
      if (sent_[p] && cache_->core_req_in.at(p).size() == 0) {
        ev.accepted[p] = true;
        sent_[p] = false;
      }
      auto& out = cache_->core_rsp_out.at(p);
      if (!out.empty()) {
        core_rsp_[p] = {true, false, 0, unsigned(out.peek().tag)};
        out.pop();
        if (!out.empty()) {
          fail("two core responses on a port in one cycle");
        }
      }
    }
    for (unsigned m = 0; m < mem_ports; ++m) {
      if (fill_sent_[m] && cache_->mem_rsp_in.at(m).size() == 0) {
        ev.mem_rsp_taken[m] = true;
        fill_sent_[m] = false;
      }
      auto& out = cache_->mem_req_out.at(m);
      if (!out.empty()) {
        auto& req = out.peek();
        mem_req_[m] = {true, req.is_write(), req.addr, uint64_t(req.tag)};
        out.pop();
        if (!out.empty()) {
          fail("two memory requests on a port in one cycle");
        }
      }
    }
  }

private:
  struct Out {
    bool valid = false;
    bool write = false;
    uint64_t addr = 0;
    uint64_t tag = 0;
  };
  CacheDriver::Ptr cache_;
  bool sent_[num_ports] = {};
  bool fill_sent_[mem_ports] = {};
  Out core_rsp_[num_ports];
  Out mem_req_[mem_ports];
};

int main(int argc, char** argv) {
  Model model;
  return run(model, argc > 1 ? argv[1] : "sgemm");
}
