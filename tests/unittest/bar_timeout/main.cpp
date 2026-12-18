// SPDX-License-Identifier: Apache-2.0

#include "core.h"
#include "scheduler.h"
#include "cta_dispatcher.h"

using namespace vortex;

// Provide just the port owner for CTA dispatch. The fixture clocks the scheduler.
Core::Core(const SimContext &ctx, const char *name, uint32_t id, Socket *socket)
    : SimObject(ctx, name)
    , branch_ctl_in(this)
    , warp_ctl_in(this)
    , bar_unlock_in(this)
    , sched_unlock_in(this)
    , sched_csr_wr_in(this)
    , pending_alm_empty_out(this)
    , gbar_arrive_out(this)
    , gbar_resume_in(this)
    , core_id_(id)
    , socket_(socket)
    , impl_(nullptr) {}

Core::~Core() = default;
void Core::on_reset() {}
void Core::on_tick() {}

int main(int argc, char **argv) {
  const bool dxa = argc > 1 && std::string(argv[1]) == "dxa";
  const bool idle = argc > 1 && std::string(argv[1]) == "idle";
  auto core = Core::Create("core", 0, nullptr);
  auto scheduler = Scheduler::Create("scheduler", core.get());
  auto &barrier = scheduler->barrier_unit();
  auto &platform = SimPlatform::instance();
  SimPortIn<kmu_credit_t> credits(core.get(), 8);
  scheduler->cta_dispatcher()->credit_out.bind(&credits);
  barrier.unlock_out.bind(&core->bar_unlock_in);
  platform.reset();

  kmu_req_t cta{};
  cta.block_size = 1;
  for (unsigned d = 0; d < 3; ++d) {
    cta.block_dim[d] = cta.grid_dim[d] = cta.cluster_dim[d] = 1;
  }
  scheduler->cta_dispatcher()->bus_in.push(cta, 0);
  for (unsigned i = 0; i < 16; ++i) {
    scheduler->schedule_begin();
    scheduler->schedule_end();
    platform.tick();
  }
  if (!scheduler->active_warps().test(0)) {
    return 1;
  }
  scheduler->suspend(0);
  if (dxa) {
    barrier.req_in.push(BarReq{BarReq::ARRIVE, 0, 1, 0, true, 4}, 0);
  } else {
    barrier.req_in.push(BarReq{BarReq::WAIT, 0, 0, 0}, 0);
  }
  for (unsigned cycle = 0; cycle < 32; ++cycle) {
    if (!idle && cycle && cycle <= 24 && cycle % 6 == 0) {
      if (dxa) {
        barrier.release_in.send(0);
      } else {
        barrier.arrive_in.push(BarArrive{0, 4, 0, 0, false}, 0);
      }
    }
    scheduler->schedule_begin();
    scheduler->schedule_end();
    platform.tick();
    if (!core->bar_unlock_in.empty()) {
      return cycle >= 24 && core->bar_unlock_in.pop() == 0 ? 0 : 1;
    }
  }
  return 1;
}
