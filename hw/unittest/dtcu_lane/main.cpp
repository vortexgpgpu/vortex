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

// Unit test of VX_mem_bus_prio_arb and VX_dtcu_fence (VX_dtcu_lane_top is the
// top).
//
// Arbiter. Every cycle the output is compared with a model of the rule: the
// lowest-numbered requester goes first, but a request of another requester is
// due once LIMIT requests of requester 0 have been accepted while it waited,
// and then only the due ones are served. After 2^HOLD cycles without an
// accepted request the hold gives way to one request of requester 0. A flush
// request of requester 0 is not held.
// Checked besides, without the model:
//  - the bound, for every requester: after LIMIT requests of requester 0 have
//    passed a waiting request, another one passes it only after 2^HOLD cycles
//    in which the cache took nothing (flushes aside). With a cache that takes
//    a request every 2^HOLD - 1 cycles none passes it, and in no phase without
//    refused requests does one wait much longer;
//  - a request of requester 0 that reached the output stays there until it is
//    accepted;
//  - no request is lost, duplicated or changed, and every response comes back
//    to the requester that asked, with its tag.
// In some phases the cache refuses a request of the other requesters until a few
// requests of requester 0 have been accepted after it was first offered: the
// circular wait that a hold without an end would turn into a deadlock.
//
// Fence. D stores enter one at a time and leave through the memory ports in
// any order. A write on the read port (the done flag) is accepted exactly in
// the cycles in which no store is left inside and the receiver is ready; reads
// pass whenever the receiver is ready.

#include "VVX_dtcu_lane_top.h"
#include <verilated.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <random>

#ifndef INPUTS
#define INPUTS 4
#endif
#ifndef LIMIT
#define LIMIT 8
#endif
#ifndef HOLD
#define HOLD 4
#endif

static const int NUM_PORTS = 2;
static const int SEL_BITS  = (INPUTS > 2) ? 2 : 1;

static uint64_t timestamp = 0;
static uint64_t g_cycle = 0;
static const char* g_phase = "reset";

double sc_time_stamp() {
  return timestamp;
}

#define CHECK(x, ...)                                                   \
  do {                                                                  \
    if (x)                                                              \
      break;                                                            \
    std::printf("FAILED: %s (line %d, cycle %llu, %s): ", #x, __LINE__, \
                (unsigned long long)g_cycle, g_phase);                  \
    std::printf(__VA_ARGS__);                                           \
    std::printf("\n");                                                  \
    std::exit(1);                                                       \
  } while (false)

struct Phase {
  const char* name;
  int cycles;
  int p_req[4];    // % chance per idle cycle that requester i presents a request
  int p_flush;     // % of the requests of requester 0 that are flushes
  int p_ready;     // % chance per cycle that the cache takes a request
  int p_rsp;       // % chance per cycle that a response is sent
  int p_rsp_ready; // % chance per cycle that a requester takes its response
  int p_store;     // % chance per cycle that a D store enters
  int p_leave;     // % chance per cycle and port that one leaves
  int p_read;      // % chance per idle cycle of a request on the read port
  int p_flag;      // % of these that are writes
  int p_tied;      // % of the requests of the other requesters that the cache refuses at first
  int period;      // > 0: the cache takes a request every so many cycles instead of p_ready
  int p_away;      // % chance per cycle that a waiting request of the other requesters is taken back for
                   // a while (the fence does this to the done flag)
};

struct Req {
  uint32_t data = 0;
  uint16_t tag = 0;
  bool flush = false;
  int  tied = 0;   // requests of requester 0 the cache wants to see before it takes this one
};

class Bench {
public:
  Bench() : rng_(4711) {
    top_ = new VVX_dtcu_lane_top();
    top_->in_valid = 0; top_->in_flush = 0; top_->in_rsp_ready = 0;
    top_->out_ready = 0; top_->out_rsp_valid = 0; top_->out_rsp_tag = 0; top_->out_rsp_data = 0;
    top_->store_in = 0; top_->store_out = 0; top_->rd_valid = 0; top_->rd_rw = 0; top_->rd_data = 0;
    top_->fo_ready = 0; top_->fo_rsp_valid = 0; top_->fo_rsp_data = 0;
    top_->reset = 1;
    for (int i = 0; i < 6; ++i) tick();
    top_->reset = 0;
  }

  ~Bench() { delete top_; }

  void run(const Phase& ph) {
    g_phase = ph.name;
    for (int i = 0; i < ph.cycles; ++i) step(ph, true);
    // drain: no new requests, everything moves
    Phase dr = ph;
    dr.p_ready = dr.p_rsp = dr.p_rsp_ready = dr.p_leave = 100;
    dr.p_tied = 0; dr.period = 0;
    for (int i = 0; i < INPUTS; ++i) req_[i].tied = 0;
    for (int i = 0; i < 20000 && busy(); ++i) step(dr, false);
    CHECK(!busy(), "the bench did not drain");
  }

  uint64_t accepted(int i) const { return n_acc_[i]; }
  uint64_t held() const { return n_held_; }
  uint64_t gave_way() const { return n_gave_way_; }
  uint64_t tied() const { return n_tied_; }
  uint64_t flags() const { return n_flag_; }
  uint64_t flag_waits() const { return n_flag_wait_; }
  uint64_t stores() const { return n_store_; }

private:
  int pct() { return int(rng_() % 100); }

  bool busy() const {
    for (int i = 0; i < INPUTS; ++i)
      if (val_[i] || away_[i] || !wait_[i].empty()) return true;
    return !rsp_.empty() || rsp_out_ || inside_ != 0 || rd_val_;
  }

  void step(const Phase& ph, bool fresh) {
    // ---- drive
    for (int i = 0; i < INPUTS; ++i) {
      if (away_[i]) {
        if (!fresh || pct() < 30) { away_[i] = false; val_[i] = true; }
      } else if (val_[i] && i != 0 && fresh && pct() < ph.p_away) {
        away_[i] = true; val_[i] = false;
      }
      if (!val_[i] && !away_[i] && fresh && pct() < ph.p_req[i] && wait_[i].size() < 1000) {
        req_[i].data = (uint32_t(i) << 30) | (next_++ & 0x3fffffffu);
        req_[i].tag = uint16_t(rng_());
        while (wait_[i].count(req_[i].tag)) ++req_[i].tag;
        req_[i].flush = (i == 0) && pct() < ph.p_flush;
        req_[i].tied = (i != 0 && pct() < ph.p_tied) ? LIMIT + 1 + int(rng_() % 3) : 0;
        n_tied_ += (req_[i].tied != 0);
        val_[i] = true;
      }
      set(top_->in_valid, i, val_[i]);
      set(top_->in_flush, i, val_[i] ? req_[i].flush : bool(rng_() & 1)); // garbage while not valid
      top_->in_data[i] = val_[i] ? req_[i].data : uint32_t(rng_());
      uint64_t sh = 16 * i;
      top_->in_tag = (top_->in_tag & ~(uint64_t(0xffff) << sh)) | (uint64_t(val_[i] ? req_[i].tag : uint16_t(rng_())) << sh);
      set(top_->in_rsp_ready, i, pct() < ph.p_rsp_ready);
    }
    const bool cache_ready = ph.period ? (g_cycle % ph.period == 0) : (pct() < ph.p_ready);
    top_->out_ready = cache_ready;
    if (!rsp_out_ && !rsp_.empty() && pct() < ph.p_rsp) {
      // any order
      size_t k = rng_() % rsp_.size();
      rsp_cur_ = rsp_[k];
      rsp_.erase(rsp_.begin() + long(k));
      rsp_out_ = true;
    }
    top_->out_rsp_valid = rsp_out_;
    top_->out_rsp_tag = rsp_out_ ? rsp_cur_.first : (uint32_t(rng_()) & 0x3ffff);
    top_->out_rsp_data = rsp_out_ ? rsp_cur_.second : uint32_t(rng_());

    // fence
    bool st_in = fresh && inside_ < 200 && pct() < ph.p_store;
    uint32_t st_out = 0; int n_out = 0;
    for (int p = 0; p < NUM_PORTS; ++p)
      if (n_out < int(inside_) && pct() < ph.p_leave) { st_out |= 1u << p; ++n_out; }
    top_->store_in = st_in;
    top_->store_out = st_out;
    if (!rd_val_ && fresh && pct() < ph.p_read) {
      rd_val_ = true; rd_rw_ = pct() < ph.p_flag; rd_data_ = uint32_t(rng_());
    }
    top_->rd_valid = rd_val_; top_->rd_rw = rd_val_ ? rd_rw_ : bool(rng_() & 1); top_->rd_data = rd_data_;
    top_->fo_ready = pct() < ph.p_ready;
    top_->fo_rsp_valid = rng_() & 1; top_->fo_rsp_data = uint32_t(rng_());
    top_->eval();

    // ---- arbiter against the model
    bool any = false, due[4] = {false, false, false, false}, any_due = false;
    for (int i = 0; i < INPUTS; ++i) {
      any |= val_[i];
      due[i] = (i != 0) && val_[i] && passed_[i] == LIMIT;
      any_due |= due[i];
    }
    const bool hold = any_due && !give_way_ && !(val_[0] && req_[0].flush);
    int grant = -1;
    for (int i = INPUTS - 1; i >= 0; --i)
      if (val_[i] && (!hold || due[i])) grant = i;
    CHECK(top_->out_valid == any, "output valid is %d with%s requests waiting", int(top_->out_valid), any ? "" : "out");
    if (any) {
      const Req& r = req_[grant];
      CHECK(top_->out_data == r.data && bool(top_->out_flush) == r.flush, "the output shows 0x%08x, expected requester %d with 0x%08x", uint32_t(top_->out_data), grant, r.data);
      CHECK(uint32_t(top_->out_tag) == ((uint32_t(r.tag) << SEL_BITS) | uint32_t(grant)), "tag 0x%x, expected requester %d and tag 0x%x", uint32_t(top_->out_tag), grant, r.tag);
      // the cache decides by what it is offered, in the same cycle
      if (r.tied != 0) { top_->out_ready = 0; top_->eval(); }
    }
    if (pending0_) { // requester 0 was at the output and was not accepted
      CHECK(grant == 0 && top_->out_data == pending0_data_, "a presented request of requester 0 was withdrawn");
    }
    for (int i = 0; i < INPUTS; ++i)
      if (val_[i])
        CHECK(get(top_->in_ready, i) == (i == grant && top_->out_ready), "requester %d: ready=%d, granted requester %d, cache ready=%d", i, int(get(top_->in_ready, i)), grant, int(top_->out_ready));
    const bool fire = any && top_->out_ready;
    pending0_ = any && grant == 0 && !fire;
    pending0_data_ = req_[0].data;
    if (hold && val_[0]) ++n_held_;

    // ---- the bound, measured on every waiting request
    if (fire && grant == 0) {
      for (int i = 1; i < INPUTS; ++i) {
        if (!val_[i]) continue;
        if (seen_[i] >= LIMIT && !req_[0].flush) {
          CHECK(quiet_ >= (1 << HOLD), "requester %d is passed by request %d of requester 0 after only %d cycles without an accepted request", i, seen_[i] + 1, quiet_);
          CHECK(ph.period == 0 || ph.period >= (1 << HOLD), "requester %d is passed by request %d of requester 0 although the cache takes a request every %d cycles", i, seen_[i] + 1, ph.period);
          ++n_gave_way_;
        }
        CHECK(ph.p_tied != 0 || ph.p_flush != 0 || seen_[i] < LIMIT + 32, "requester %d starves: %d requests of requester 0 have passed it", i, seen_[i] + 1);
        ++seen_[i];
        if (req_[i].tied > 0) --req_[i].tied;
      }
    }
    if (any && !fire) ++stuck_; else stuck_ = 0;
    CHECK(stuck_ < 3000, "nothing was accepted for %d cycles: deadlock", stuck_);

    // ---- responses
    for (int i = 0; i < INPUTS; ++i) {
      if (!get(top_->in_rsp_valid, i)) continue;
      const uint16_t tag = uint16_t(top_->in_rsp_tag >> (16 * i));
      auto it = wait_[i].find(tag);
      CHECK(it != wait_[i].end(), "requester %d: response with tag 0x%x that it did not ask for", i, tag);
      CHECK(it->second == ~uint32_t(top_->in_rsp_data[i]), "requester %d: response data 0x%08x for tag 0x%x", i, uint32_t(top_->in_rsp_data[i]), tag);
      if (get(top_->in_rsp_ready, i)) wait_[i].erase(it);
    }
    const bool rsp_fire = rsp_out_ && top_->out_rsp_ready;

    // ---- fence
    const bool pass = !rd_rw_ || inside_ == 0;
    CHECK(bool(top_->fo_valid) == (rd_val_ && pass), "read port: valid=%d with %u stores inside and rw=%d", int(top_->fo_valid), inside_, int(rd_rw_));
    if (rd_val_) {
      CHECK(bool(top_->rd_ready) == (pass && top_->fo_ready), "read port: ready=%d with %u stores inside, rw=%d, receiver ready=%d", int(top_->rd_ready), inside_, int(rd_rw_), int(top_->fo_ready));
      if (top_->fo_valid) CHECK(top_->fo_data == rd_data_ && bool(top_->fo_rw) == rd_rw_, "read port: the request changed on its way");
      if (rd_rw_ && !pass) ++n_flag_wait_;
    }
    CHECK(top_->rd_rsp_valid == top_->fo_rsp_valid && (!top_->rd_rsp_valid || top_->rd_rsp_data == top_->fo_rsp_data), "read port: response changed");
    const bool rd_fire = rd_val_ && pass && top_->fo_ready;

    // ---- clock edge, then the models follow
    bool was_valid[4];
    for (int i = 0; i < 4; ++i) was_valid[i] = val_[i];
    tick();
    if (fire) {
      const Req& r = req_[grant];
      wait_[grant][r.tag] = r.data;
      rsp_.push_back({(uint32_t(r.tag) << SEL_BITS) | uint32_t(grant), ~r.data});
      ++n_acc_[grant];
      val_[grant] = false;
    }
    if (give_way_ && (fire || !any_due)) give_way_ = false;
    else if (hold && !fire && hold_time_ == (1 << HOLD) - 1) give_way_ = true;
    hold_time_ = (hold && !fire) ? (hold_time_ + 1) & ((1 << HOLD) - 1) : 0;
    for (int i = 1; i < INPUTS; ++i) {
      if ((fire && grant == i) || !was_valid[i]) { passed_[i] = 0; seen_[i] = 0; }
      else if (fire && grant == 0 && passed_[i] < LIMIT) ++passed_[i];
    }
    quiet_ = fire ? 0 : quiet_ + 1;
    if (rsp_fire) rsp_out_ = false;
    inside_ += uint32_t(st_in) - uint32_t(n_out);
    n_store_ += st_in;
    if (rd_fire) { rd_val_ = false; n_flag_ += rd_rw_; }
  }

  template <typename T> static void set(T& v, int i, bool b) { v = T((v & ~(T(1) << i)) | (T(b) << i)); }
  template <typename T> static bool get(const T& v, int i) { return (v >> i) & 1; }

  void tick() {
    top_->clk = 1; top_->eval(); ++timestamp;
    top_->clk = 0; top_->eval(); ++timestamp;
    ++g_cycle;
  }

  VVX_dtcu_lane_top* top_;
  std::mt19937 rng_;

  Req  req_[4];
  bool val_[4] = {false, false, false, false};
  bool away_[4] = {false, false, false, false};
  std::map<uint16_t, uint32_t> wait_[4];            // accepted, response pending
  std::deque<std::pair<uint32_t, uint32_t>> rsp_;   // responses the cache will send
  std::pair<uint32_t, uint32_t> rsp_cur_;
  bool rsp_out_ = false;
  int  passed_[4] = {0, 0, 0, 0};  // the model's counters
  int  seen_[4] = {0, 0, 0, 0};    // requests of requester 0 accepted while the request waited
  bool give_way_ = false;
  int  hold_time_ = 0;
  int  quiet_ = 0;              // cycles since the cache took a request
  int  stuck_ = 0;
  bool pending0_ = false;
  uint32_t pending0_data_ = 0;
  uint32_t next_ = 1;

  uint32_t inside_ = 0;
  bool rd_val_ = false, rd_rw_ = false;
  uint32_t rd_data_ = 0;

  uint64_t n_gave_way_ = 0, n_tied_ = 0;
  uint64_t n_acc_[4] = {0, 0, 0, 0}, n_held_ = 0, n_flag_ = 0, n_flag_wait_ = 0, n_store_ = 0;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Verilated::randSeed(7);
  Verilated::randReset(2);
  // DTCU_RAND_RESET selects the initial values of registers without reset:
  // 0 = all zeros, 1 = all ones, 2 = random (seed DTCU_RAND_SEED)
  if (const char* e = std::getenv("DTCU_RAND_RESET")) Verilated::randReset(std::atoi(e));
  if (const char* e = std::getenv("DTCU_RAND_SEED")) Verilated::randSeed(std::atoi(e));

  std::printf("DTCU shared lane test: %d requesters, bypass limit %d\n", INPUTS, LIMIT);

  Bench bench;
  static const Phase phases[] = {
    // name                                   cycles  requests           flush rdy rsp rrdy store leave read flag tied period away
    {"light traffic",                          20000, { 20, 20, 20, 20},   5,  90, 50, 90,   10,  30,  30,  20,   0,  0,  0},
    {"requester 0 never pauses",               40000, {100, 30, 30, 30},   0,  60, 80, 90,   30,  30,  50,  50,   0,  0,  0},
    {"requester 0 never pauses, slow cache",   40000, {100, 90, 90, 90},   0,  10, 80, 90,   60,  31,  50,  50,   0,  0,  0},
    {"a request every 2^HOLD - 1 cycles",      40000, {100, 90, 90, 90},   0,   0, 80, 90,   60,  31,  50,  50,   0, (1 << HOLD) - 1, 0},
    {"everyone never pauses",                  40000, {100,100,100,100},   0, 100, 100, 100, 50,  40,  90,  30,   0,  0,  0},
    {"flushes among the requests",             40000, {100, 60, 60, 60},  30,  50, 80, 60,   20,  40,  90,  90,   0,  0,  0},
    {"responses held back",                    40000, { 60, 60, 60, 60},   5,  80, 90, 10,    5,   5,  90,  10,   0,  0,  0},
    {"requests taken back",                    40000, {100, 80, 80, 80},   2,  50, 80, 90,   20,  40,  50,  50,   0,  0, 10},
    {"refused until requester 0 moves on",     60000, {100, 60, 60, 60},   0,  80, 80, 90,   20,  40,  50,  50,  50,  0,  0},
    {"all refused until requester 0 moves on", 60000, { 70,100,100,100},   5,  80, 80, 90,   20,  40,  50,  50, 100,  0,  0},
  };
  for (const Phase& ph : phases) bench.run(ph);

  CHECK(bench.held() > 1000, "requester 0 was hardly ever held: the bound was not exercised");
  CHECK(bench.gave_way() > 100, "a hold hardly ever gave way: the circular wait was not exercised");
  CHECK(bench.flags() > 1000 && bench.flag_waits() > 1000, "the fence was not exercised");
  std::printf("PASSED! (requests accepted: %llu + %llu + %llu + %llu, requester 0 held for %llu cycles, %llu refused requests, the hold gave way %llu times; fence: %llu stores, %llu flags that waited %llu cycles; %llu cycles)\n",
              (unsigned long long)bench.accepted(0), (unsigned long long)bench.accepted(1), (unsigned long long)bench.accepted(2), (unsigned long long)bench.accepted(3),
              (unsigned long long)bench.held(), (unsigned long long)bench.tied(), (unsigned long long)bench.gave_way(), (unsigned long long)bench.stores(), (unsigned long long)bench.flags(),
              (unsigned long long)bench.flag_waits(), (unsigned long long)g_cycle);
  return 0;
}
