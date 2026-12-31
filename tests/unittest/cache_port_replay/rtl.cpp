#include <string>
#include "stimulus.h"
#include "VVX_cache_top.h"

using namespace port_replay;

// VX_cache_top with the fullgpu64 L1 geometry (hw/unittest/cache, PROJECT=
// cache_port_replay). Events are sampled before the rising edge.
class Model {
public:
  Model() {
    dut_.clk = 0;
    for (unsigned p = 0; p < num_ports; ++p) {
      dut_.core_req_valid[p] = 0;
      dut_.core_rsp_ready[p] = 1;
    }
    for (unsigned m = 0; m < mem_ports; ++m) {
      dut_.mem_req_ready[m] = 1;
      dut_.mem_rsp_valid[m] = 0;
    }
    dut_.reset = 1;
    for (unsigned i = 0; i < 4; ++i) {
      edge();
    }
    dut_.reset = 0;
    // Let the tag stores initialize.
    for (unsigned i = 0; i < 2048; ++i) {
      edge();
    }
  }
  ~Model() { dut_.final(); }

  void request(unsigned port, const Req &r, unsigned tag) {
    dut_.core_req_valid[port] = 1;
    dut_.core_req_rw[port] = 0;
    dut_.core_req_addr[port] = r.addr / word_bytes;
    dut_.core_req_byteen[port] = 0xffffffffu;
    // a flush token: is_flush, and its fence operation in the atomic's
    // operation field above amo_valid (mem_flush_attr)
    dut_.core_req_attr[port] = (r.fence != 0) ? (1u | (r.fence << 5)) : 0;
    dut_.core_req_tag[port] = tag;
  }
  void idle(unsigned port) { dut_.core_req_valid[port] = 0; }

  void respond(unsigned mport, uint64_t tag) {
    dut_.mem_rsp_valid[mport] = 1;
    dut_.mem_rsp_tag[mport] = tag;
  }
  void mem_idle(unsigned mport) { dut_.mem_rsp_valid[mport] = 0; }

  void step(Events& ev) {
    dut_.eval();
    for (unsigned p = 0; p < num_ports; ++p) {
      ev.accepted[p] = dut_.core_req_valid[p] && dut_.core_req_ready[p];
      ev.core_rsp[p] = dut_.core_rsp_valid[p];
      ev.core_rsp_tag[p] = unsigned(dut_.core_rsp_tag[p]);
    }
    for (unsigned m = 0; m < mem_ports; ++m) {
      ev.mem_req[m] = dut_.mem_req_valid[m];
      ev.mem_req_write[m] = dut_.mem_req_rw[m];
      ev.mem_req_addr[m] = uint64_t(dut_.mem_req_addr[m]) * word_bytes;
      ev.mem_req_tag[m] = uint64_t(dut_.mem_req_tag[m]);
      ev.mem_rsp_taken[m] = dut_.mem_rsp_valid[m] && dut_.mem_rsp_ready[m];
    }
    edge();
  }

private:
  void edge() {
    dut_.eval();
    dut_.clk = 1;
    dut_.eval();
    Verilated::threadContextp()->timeInc(1);
    dut_.clk = 0;
    dut_.eval();
    Verilated::threadContextp()->timeInc(1);
  }

  VVX_cache_top dut_;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Model model;
  return run(model, argc > 1 ? argv[1] : "sgemm");
}
