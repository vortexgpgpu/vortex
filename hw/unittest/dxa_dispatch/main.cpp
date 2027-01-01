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

// The DXA dispatcher's least-loaded pick (VX_CFG_DXA_PREFER_IDLE), four
// workers, each with one setup slot in front of one active transfer. Workers
// 2 and 3 sit out the first two checks (slot taken, transfer running):
// - two requests arrive back to back while worker 0 runs a transfer and
//   worker 1 is idle: the first goes to the idle worker 1, not behind
//   worker 0's transfer; the second to worker 0, the only free slot;
// - requests that each find both workers idle take turns from the last
//   worker picked (1, 0, 1 here), rather than all going to worker 0;
// - all four idle, worker 2's setup slot taken: after worker 1, the turn
//   goes to worker 3, the first free worker above it, then wraps to 0 and 1
//   and skips worker 2 (3, 0, 1, 3).

#include "VVX_dxa_dispatch_top.h"
#include "vl_simulator.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static vl_simulator<VVX_dxa_dispatch_top> sim;
static uint64_t tick = 0;

constexpr uint32_t kWorkers = 4;
constexpr uint32_t kSetup = 3;     // cycles a setup slot takes a request
constexpr uint32_t kTransfer = 20; // cycles a transfer runs

struct Worker {
  uint32_t setup = 0;  // setup cycles left
  bool staged = false; // set up, waiting for the running transfer to end
  uint32_t run = 0;    // transfer cycles left
  bool out = false;    // sits out: slot taken, transfer running
  bool hold = false;   // setup slot taken, no transfer
  bool ready() const { return setup == 0 && !staged && !out && !hold; }
  bool idle() const { return run == 0 && !out; }
  void take() { setup = kSetup; }
  void step() {
    if (run) {
      --run;
    }
    if (setup && --setup == 0) {
      staged = true;
    }
    if (staged && run == 0) {
      staged = false;
      run = kTransfer;
    }
  }
};

static Worker workers[kWorkers];

[[noreturn]] static void fail(const char *msg) {
  std::printf("FAILED: %s\n", msg);
  std::exit(1);
}

// One cycle with the request valid or not; returns the worker that took it,
// or -1.
static int cycle(bool valid) {
  sim->in_valid = valid;
  uint32_t idle = 0, ready = 0;
  for (uint32_t i = 0; i < kWorkers; ++i) {
    idle |= uint32_t(workers[i].idle()) << i;
    ready |= uint32_t(workers[i].ready()) << i;
  }
  sim->idle = idle;
  sim->out_ready = ready;
  sim->eval();
  int taken = -1;
  const uint32_t fire = sim->out_valid & ready;
  if (fire & (fire - 1)) {
    fail("a request went to two workers");
  }
  for (uint32_t i = 0; i < kWorkers; ++i) {
    if (fire & (1u << i)) {
      taken = int(i);
    }
  }
  if (valid && (taken >= 0) != bool(sim->in_ready)) {
    fail("the input ready disagrees with the worker that took the request");
  }
  tick = sim.step(tick, 2);
  for (auto &w : workers) {
    w.step();
  }
  if (taken >= 0) {
    workers[taken].take();
  }
  return taken;
}

// Presents one request until a worker takes it; returns that worker.
static int dispatch() {
  for (uint32_t n = 0; n < 100; ++n) {
    int taken = cycle(true);
    if (taken >= 0) {
      return taken;
    }
  }
  fail("a request was never taken");
}

static void drain() {
  for (uint32_t n = 0; n < 4 * (kSetup + kTransfer); ++n) {
    cycle(false);
  }
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  sim->in_valid = 0;
  sim->idle = (1u << kWorkers) - 1;
  sim->out_ready = (1u << kWorkers) - 1;
  tick = sim.reset(tick);
  tick = sim.step(tick, 2);
  cycle(false);

  // Worker 0 runs a transfer; worker 1 is idle. The dispatcher picks from
  // registered levels a cycle ahead, so it sees this after a few cycles.
  workers[2].out = true;
  workers[3].out = true;
  workers[0].run = 2 * kTransfer;
  for (uint32_t n = 0; n < 4; ++n) {
    cycle(false);
  }
  int first = dispatch();
  int second = dispatch();
  std::printf("busy worker 0: requests to workers %d, %d\n", first, second);
  if (first != 1) {
    fail("a request queued behind a running transfer while a worker was idle");
  }
  if (second != 0) {
    fail("the second request missed the only free setup slot");
  }

  // Both idle each time: turns from the last worker picked (worker 0).
  std::vector<int> turns;
  for (uint32_t n = 0; n < 3; ++n) {
    drain();
    turns.push_back(dispatch());
  }
  std::printf("both idle: requests to workers %d, %d, %d\n", turns[0], turns[1], turns[2]);
  if (turns != std::vector<int>{1, 0, 1}) {
    fail("equally loaded workers must take turns");
  }

  // All four idle, worker 2's slot taken: the turn after worker 1 is the
  // first free worker above it.
  workers[2].out = false;
  workers[3].out = false;
  workers[2].hold = true;
  turns.clear();
  for (uint32_t n = 0; n < 4; ++n) {
    drain();
    turns.push_back(dispatch());
  }
  std::printf("four idle, worker 2 held: requests to workers %d, %d, %d, %d\n", turns[0], turns[1], turns[2],
              turns[3]);
  if (turns != std::vector<int>{3, 0, 1, 3}) {
    fail("the turn goes to the first free worker above the last one picked");
  }

  std::printf("PASSED\n");
  return 0;
}
