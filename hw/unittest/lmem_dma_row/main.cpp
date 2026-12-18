#include "VVX_lmem_unit_top.h"
#include "mem/local_mem.h"
#include <cstdio>

using namespace vortex;

class Driver : public SimObject<Driver> {
public:
  SimPortOut<LsuReq> read;
  SimPortOut<MemReq> write;
  SimPortIn<LsuRsp> response;
  SimPortIn<bool> ready;

  Driver(const SimContext &ctx, const char *name, LocalMem &mem)
      : SimObject(ctx, name), read(this), write(this), response(this), ready(this) {
    read.bind(&mem.ReqIn.at(0));
    write.bind(&mem.DmaInputs.at(0));
    mem.RspOut.at(0).bind(&response);
    mem.ReqReadyOut.at(0).bind(&ready);
  }

  void on_tick() {}
};

int main() {
  static_assert(LocalMem::DMA_ROW_SIZE == 32 && VX_CFG_MEM_BLOCK_SIZE == 64);
  auto mem = LocalMem::Create("lmem", LocalMem::Config{VX_CFG_LMEM_SIZE, 4, 1, 2, 3, 1});
  auto driver = Driver::Create("driver", *mem);
  auto &sim = SimPlatform::instance();
  VVX_lmem_unit_top rtl;
  rtl.rsp_ready = 1;
  rtl.req_mask = 1;
  rtl.dma_wr_rw = 1;
  rtl.dma_wr_byteen = 15;
  rtl.req_rw = 0;
  rtl.req_attr = 0;
  rtl.dma_req_valid = 0;
  bool pass = true;
  for (int wr = 0; wr <= 1; ++wr) {
    for (int rd = 0; rd <= 1; ++rd) {
      sim.reset();
      const uint8_t value = 42 + wr * 2 + rd;
      rtl.dma_wr_data[0] = value;
      int rtl_fire = -1, sim_fire = -1;
      for (int t = -4; t < 16; ++t) {
        rtl.reset = t < -2;
        rtl.req_addr = rd * 8;
        rtl.req_valid = t == 0;
        rtl.dma_wr_addr = wr;
        rtl.dma_wr_valid = t == 2;
        rtl.clk = 0;
        rtl.eval();
        if (rtl.rsp_valid && rtl.rsp_ready) {
          rtl_fire = t;
          pass &= wr != rd || uint8_t(rtl.rsp_data) == value;
        }
        rtl.clk = 1;
        rtl.eval();
        if (t == 0) {
          LsuReq req(2);
          req.mask.set(0);
          req.addrs[0] = rd * 32;
          driver->read.send(req);
        }
        if (t == 2) {
          // DXA sends block-aligned data with the destination encoded in byte enables.
          auto data = std::make_shared<mem_block_t>();
          (*data)[wr * 32] = value;
          driver->write.send(MemReq(MemOp::ST, 0, data, 15ull << (wr * 32)));
        }
        // LocalMem sends with zero latency on the response fire tick.
        sim.tick();
        if (!driver->response.empty()) {
          sim_fire = t;
          auto rsp = driver->response.pop();
          pass &= wr != rd || (*rsp.data.at(0))[rd * 32] == value;
        }
      }
      std::printf("DMA row %d LSU row %d response fire RTL=%d SimX=%d\n", wr, rd, rtl_fire, sim_fire);
      pass &= rtl_fire >= 0 && rtl_fire == sim_fire;
    }
  }
  return !pass;
}
