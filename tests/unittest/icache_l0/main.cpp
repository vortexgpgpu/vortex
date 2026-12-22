#include "icache_l0.h"
#include <cstdio>

using namespace vortex;

struct Driver : SimObject<Driver> {
  using SimObject::SimObject;
  void on_tick() {}
  SimPortOut<MemReq> fetch{this};
  SimPortIn<MemReq> reads{this};
  SimPortIn<MemRsp> response{this};
};

int main() {
  constexpr unsigned beats = 4;
  constexpr unsigned bytes = VX_CFG_L1_LINE_SIZE / beats;
  auto l0 = IcacheL0::Create("l0", 4, beats);
  auto driver = Driver::Create("driver");
  driver->fetch.bind(&l0->CoreReqIn);
  l0->MemReqOut.bind(&driver->reads);
  l0->CoreRspOut.bind(&driver->response);

  auto &platform = SimPlatform::instance();
  platform.reset();
  // No later fetch or response should be needed to wake the beat sequencer.
  driver->fetch.send(MemReq(MemOp::LD, bytes), 0);
  platform.tick();
  for (unsigned i = 0; i < beats; ++i) {
    platform.tick();
    if (driver->reads.empty() || driver->reads.pop().addr != ((i + 1) % beats) * bytes) {
      std::fprintf(stderr, "Missing or out-of-order L0 read at beat %u\n", i);
      return 1;
    }
  }
  return 0;
}
