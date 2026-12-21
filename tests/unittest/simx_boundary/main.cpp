// Copyright © 2019-2026
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// A boundary output (SimPortOut::set_boundary) crosses execution domains in
// place: parallel execution may cut there, and its back-pressure is a
// registered ready, the same on one thread or several. A producer in a
// socket-like domain sends a request whenever it holds a credit, at
// latency 2, to a reader in the uncore that takes one every third cycle; the
// reader answers each at latency 1 over a boundary output back. The test
// checks that:
// - with both outputs boundaries, two threads tick the two domains, while an
//   output left plain keeps the run on one thread, as before;
// - the producer sends at every cycle where fewer than the reader's capacity
//   requests are outstanding, a pop counting from the cycle after it;
// - one thread and two give the same send, pop and response cycles.

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "simobject.h"

using namespace vortex;

namespace {

constexpr uint32_t CAPACITY = 2;
constexpr uint32_t REQ_LATENCY = 2;
constexpr uint32_t POP_PERIOD = 3;
constexpr uint32_t CYCLES = 200;

[[noreturn]] void fail(const std::string &message) {
  std::cerr << "FAILED: " << message << std::endl;
  std::exit(1);
}

struct Trace {
  std::vector<uint64_t> sends; // cycles the producer sent a request
  std::vector<uint64_t> pops;  // cycles the reader took one
  std::vector<uint64_t> rsps;  // cycles the producer took a response
  std::thread::id producer_thread;
  std::thread::id reader_thread;
};

class Producer : public SimObject<Producer> {
public:
  SimPortOut<uint32_t> req_out{this};
  SimPortIn<uint32_t> rsp_in{this, CAPACITY};

  Producer(const SimContext &ctx, const char *name, Trace *trace)
      : SimObject<Producer>(ctx, name)
      , trace_(trace) {}

protected:
  void on_tick() {
    uint64_t cycle = SimPlatform::instance().cycles();
    trace_->producer_thread = std::this_thread::get_id();
    if (!rsp_in.empty()) {
      rsp_in.pop();
      trace_->rsps.push_back(cycle);
    }
    if (!req_out.full()) {
      req_out.send(next_++, REQ_LATENCY);
      trace_->sends.push_back(cycle);
    }
  }

  void on_reset() { next_ = 0; }

private:
  Trace *trace_;
  uint32_t next_ = 0;
  friend class SimObject<Producer>;
};

class Reader : public SimObject<Reader> {
public:
  SimPortIn<uint32_t> req_in{this, CAPACITY};
  SimPortOut<uint32_t> rsp_out{this};

  Reader(const SimContext &ctx, const char *name, Trace *trace)
      : SimObject<Reader>(ctx, name)
      , trace_(trace) {}

protected:
  void on_tick() {
    uint64_t cycle = SimPlatform::instance().cycles();
    trace_->reader_thread = std::this_thread::get_id();
    // Stay awake to pace the pops; the response port never backs up, since
    // the producer takes one a cycle.
    this->tick_wake();
    if (cycle % POP_PERIOD != 0 || req_in.empty() || rsp_out.full()) {
      return;
    }
    rsp_out.send(req_in.pop(), 1);
    trace_->pops.push_back(cycle);
  }

private:
  Trace *trace_;
  friend class SimObject<Reader>;
};

Trace run(uint32_t workers, bool boundary) {
  Trace trace;
  auto &platform = SimPlatform::instance();
  platform.initialize();
  platform.set_num_workers(workers);
  Reader::Ptr reader = Reader::Create("reader", &trace); // uncore, domain 0
  Producer::Ptr producer;
  {
    SimPlatform::DomainScope scope(platform.alloc_domain());
    producer = Producer::Create("producer", &trace);
  }
  producer->req_out.bind(&reader->req_in);
  reader->rsp_out.bind(&producer->rsp_in);
  if (boundary) {
    producer->req_out.set_boundary();
    reader->rsp_out.set_boundary();
  }
  platform.reset();
  for (uint32_t i = 0; i < CYCLES; ++i) {
    platform.tick();
  }
  platform.finalize();
  return trace;
}

// The registered-ready rule: a send at cycle c needs fewer than CAPACITY
// requests sent before c and not taken before c.
void check_credit_rule(const Trace &t) {
  size_t s = 0, p = 0, sent = 0, taken = 0;
  for (uint64_t c = 0; c < CYCLES; ++c) {
    while (p < t.pops.size() && t.pops[p] < c) {
      ++taken;
      ++p;
    }
    bool may_send = (sent - taken) < CAPACITY;
    bool did_send = (s < t.sends.size() && t.sends[s] == c);
    if (may_send != did_send) {
      fail("cycle " + std::to_string(c) + ": producer " + (did_send ? "sent" : "held") + " with " +
           std::to_string(sent - taken) + " requests outstanding");
    }
    if (did_send) {
      ++sent;
      ++s;
    }
  }
  if (t.pops.size() < CYCLES / POP_PERIOD - REQ_LATENCY) {
    fail("the reader took too few requests: " + std::to_string(t.pops.size()));
  }
  for (size_t i = 0; i < t.rsps.size(); ++i) {
    if (t.rsps[i] != t.pops[i] + 1) {
      fail("response " + std::to_string(i) + " arrived at cycle " + std::to_string(t.rsps[i]));
    }
  }
}

} // namespace

int main() {
  Trace plain = run(2, false);
  if (plain.producer_thread != plain.reader_thread) {
    fail("a plain cross-domain output must keep the run on one thread");
  }
  Trace serial = run(1, true);
  check_credit_rule(serial);
  Trace parallel = run(2, true);
  if (parallel.producer_thread == parallel.reader_thread) {
    fail("boundary outputs must let two threads tick the two domains");
  }
  check_credit_rule(parallel);
  if (parallel.sends != serial.sends || parallel.pops != serial.pops || parallel.rsps != serial.rsps) {
    fail("one thread and two disagree");
  }
  std::cout << "PASSED: " << serial.sends.size() << " requests, identical on one thread and two" << std::endl;
  return 0;
}
