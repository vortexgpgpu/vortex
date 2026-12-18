#include "kmu/kmu.h"
#include <cstdio>

using namespace vortex;

static size_t allocations;

extern "C" void *__real__Znwm(size_t size);
extern "C" void *__wrap__Znwm(size_t size) {
  ++allocations;
  return __real__Znwm(size);
}

class Sink : public SimObject<Sink> {
public:
  Sink(const SimContext &ctx, const char *name, Kmu &kmu)
      : SimObject(ctx, name), inputs(this, kmu.bus_out.size(), 1) {
    for (unsigned i = 0; i < inputs.size(); ++i) {
      kmu.bus_out.at(i).bind(&inputs.at(i));
    }
  }

  void on_tick() {}
  SimPortInArray<kmu_req_t> inputs;
};

int main() {
  auto kmu = Kmu::Create("kmu", 8, 2);
  auto sink = Sink::Create("sink", *kmu);
  auto &sim = SimPlatform::instance();
  sim.reset();
  kmu->dcr_write(VX_DCR_KMU_CORE_DISABLE0, 1);
  kmu->dcr_write(VX_DCR_KMU_GRID_DIM_X, 4096);
  kmu->dcr_write(VX_DCR_KMU_BLOCK_SIZE, 1);
  kmu->start();

  // Fill the blocked tree to exclude packet and link storage from the measurement.
  for (int i = 0; i < 64; ++i) {
    sim.tick();
  }
  if (!kmu->running() || !sink->inputs.at(0).empty() || sink->inputs.at(1).empty()) {
    return 1;
  }
  const auto before = allocations;
  for (int i = 0; i < 128; ++i) {
    sim.tick();
  }
  const auto count = allocations - before;
  std::printf("allocations during 128 stalled masked launch cycles: %zu\n", count);
  return count != 0;
}
