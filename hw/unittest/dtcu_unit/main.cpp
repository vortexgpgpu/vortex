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

// Unit test of the DTCU start path (VX_dtcu_unit_top is the top): three SFU
// units, the start bus arbiter, the engine switch and the descriptor queues
// of the two engines.
//
// The testbench plays three cores that execute DTENSOR.START instructions
// with random thread masks, and the control units that take descriptors out
// of the queues.
//
// Checked:
//  - an instruction with at least one active thread is submitted exactly
//    once, to the engine it names, with the address held by its first active
//    thread (low 48 bits of rs1); back-pressure on the result does not submit
//    it again;
//  - an instruction without an active thread is not submitted and returns 0;
//  - the ticket: the engine's running number, or 0 when its queue was full at
//    the start of the cycle (or when the engine is absent); it returns to the
//    core that submitted, in every lane, zero-extended;
//  - with several packets per instruction only the first packet submits and
//    the later ones carry the same ticket;
//  - the header of every packet comes back unchanged, packets stay in order;
//  - the queues hand out the accepted addresses in the order of acceptance.

#include "VVX_dtcu_unit_top.h"
#include <verilated.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <random>
#include <vector>

#ifndef LANES
#define LANES 32
#endif
#ifndef HAS_SOCKET
#define HAS_SOCKET 1
#endif

static const int      NUM_CORES   = 3;
static const int      NUM_WARPS   = 4;
static const int      MAX_PKTS    = 32 / LANES;
static const uint32_t LANE_MASK   = (LANES == 32) ? 0xffffffffu : ((1u << LANES) - 1);
static const uint32_t QUEUE_DEPTH[2] = {2, 8};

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

// rs1 of lane l as the wrapper builds it; the unit submits its low 48 bits
static uint64_t lane_addr(uint32_t base, uint32_t l) {
  uint64_t lo = uint32_t(base + l * 0x01000193u);
  uint64_t mid = uint16_t((base & 0xffff) ^ uint16_t(l * 0x9E37u));
  return (mid << 32) | lo;
}

struct Instr {
  uint32_t serial = 0;
  uint8_t  wid = 0;
  bool     engine = false;
  uint32_t base = 0;
  bool     submits = false;
  uint64_t addr = 0;
  bool     fired = false;     // seen at its engine
  uint32_t ticket = 0;        // valid once fired (0 for a non-submitting one)
};

struct Packet {
  Instr*   instr = nullptr;
  uint32_t tmask = 0;
  bool     sop = false, eop = false;
  uint32_t id = 0;
};

struct Phase {
  const char* name;
  int cycles;
  int p_start;     // % chance per idle cycle that a core starts a packet
  int p_res_ready; // % chance per cycle that a result port is ready
  int p_pop[2];    // % chance per cycle that a queue is popped
  int p_empty;     // % of instructions without an active thread
  int p_cluster;   // % of instructions that name the cluster engine
};

class Bench {
public:
  Bench() : rng_(12345) {
    top_ = new VVX_dtcu_unit_top();
    for (int c = 0; c < NUM_CORES; ++c) {
      drv_valid_[c] = false;
    }
    top_->exe_valid = 0;
    top_->res_ready = 0;
    top_->q_pop = 0;
    top_->reset = 1;
    for (int i = 0; i < 6; ++i) tick();
    top_->reset = 0;
  }

  ~Bench() {
    delete top_;
  }

  void run(const Phase& ph) {
    g_phase = ph.name;
    for (int i = 0; i < ph.cycles; ++i) step(ph, true);
    // drain: no new instructions, everything must come back
    Phase drain = ph;
    drain.p_res_ready = 100;
    int guard = 0;
    while (!all_idle()) {
      step(drain, false);
      CHECK(++guard < 5000, "packets did not drain");
    }
    for (auto& kv : wait_[0]) CHECK(false, "instruction %u never reached the socket engine", kv.second->serial);
    for (auto& kv : wait_[1]) CHECK(false, "instruction %u never reached the cluster engine", kv.second->serial);
  }

  uint64_t instrs() const { return n_instr_; }
  uint64_t submits() const { return n_submit_; }
  uint64_t rejected() const { return n_reject_; }
  uint64_t empties() const { return n_empty_; }
  uint64_t cycle() const { return g_cycle; }

private:
  int pct() { return int(rng_() % 100); }

  bool all_idle() {
    for (int c = 0; c < NUM_CORES; ++c) {
      if (drv_valid_[c] || !todo_[c].empty() || !sent_[c].empty()) return false;
    }
    return true;
  }

  void make_instr(int c, const Phase& ph) {
    Instr* in = new Instr();
    in->serial = ++n_instr_;
    in->wid = uint8_t(rng_() % NUM_WARPS);
    in->engine = pct() < ph.p_cluster;
    in->base = next_base_;
    next_base_ += 0x00010007u; // distinct addresses for every lane of every instruction

    std::vector<uint32_t> masks;
    if (pct() < ph.p_empty) {
      masks.push_back(0); // nobody is active: one packet with an empty mask
      ++n_empty_;
    } else {
      int n = 1 + int(rng_() % MAX_PKTS);
      for (int i = 0; i < n; ++i) {
        uint32_t m;
        switch (rng_() % 4) {
        case 0:  m = 1u << (rng_() % LANES); break;       // one thread
        case 1:  m = LANE_MASK; break;                    // all threads
        case 2:  m = LANE_MASK & ~((1u << (rng_() % LANES)) - 1); break; // upper threads only
        default: m = uint32_t(rng_()) & LANE_MASK; break;
        }
        if (m == 0) m = 1u << (LANES - 1);
        masks.push_back(m);
      }
    }
    in->submits = (masks[0] != 0);
    if (in->submits) {
      uint32_t lead = 0;
      while (!((masks[0] >> lead) & 1)) ++lead;
      in->addr = lane_addr(in->base, lead);
      CHECK(wait_[in->engine].count(in->addr) == 0, "test error: address reused");
      wait_[in->engine][in->addr] = in;
    } else {
      in->fired = true; // nothing to wait for
      in->ticket = 0;
    }
    for (size_t i = 0; i < masks.size(); ++i) {
      Packet p;
      p.instr = in;
      p.tmask = masks[i];
      p.sop = (i == 0);
      p.eop = (i + 1 == masks.size());
      p.id = ++next_id_;
      todo_[c].push_back(p);
    }
  }

  static uint64_t get48(const VlWide<3>& w, int e) {
    if (e == 0) return uint64_t(w[0]) | (uint64_t(w[1] & 0xffff) << 32);
    return uint64_t(w[1] >> 16) | (uint64_t(w[2]) << 16);
  }

  void step(const Phase& ph, bool generate) {
    // ---- drive
    uint32_t exe_valid = 0, exe_sop = 0, exe_eop = 0, exe_engine = 0, exe_wid = 0;
    for (int c = 0; c < NUM_CORES; ++c) {
      if (!drv_valid_[c]) {
        if (generate && todo_[c].empty() && pct() < ph.p_start) make_instr(c, ph);
        // packets of one instruction follow each other without a gap half of the time
        if (!todo_[c].empty() && (todo_[c].front().sop ? true : (pct() < 50))) {
          drv_[c] = todo_[c].front();
          todo_[c].pop_front();
          drv_valid_[c] = true;
        }
      }
      if (drv_valid_[c]) {
        const Packet& p = drv_[c];
        exe_valid |= 1u << c;
        exe_sop |= uint32_t(p.sop) << c;
        exe_eop |= uint32_t(p.eop) << c;
        exe_engine |= uint32_t(p.instr->engine) << c;
        exe_wid |= uint32_t(p.instr->wid) << (8 * c);
        top_->exe_tmask[c] = p.tmask;
        top_->exe_id[c] = p.id;
        top_->exe_base[c] = p.instr->base;
      } else {
        // an idle port carries anything
        top_->exe_tmask[c] = uint32_t(rng_());
        top_->exe_id[c] = uint32_t(rng_());
        top_->exe_base[c] = uint32_t(rng_());
        exe_engine |= uint32_t(rng_() & 1) << c;
        exe_wid |= uint32_t(rng_() % NUM_WARPS) << (8 * c);
      }
    }
    top_->exe_valid = exe_valid;
    top_->exe_sop = exe_sop;
    top_->exe_eop = exe_eop;
    top_->exe_engine = exe_engine;
    top_->exe_wid = exe_wid;

    uint32_t res_ready = 0;
    for (int c = 0; c < NUM_CORES; ++c) res_ready |= uint32_t(pct() < ph.p_res_ready) << c;
    top_->res_ready = res_ready;

    uint32_t q_pop = 0;
    for (int e = 0; e < 2; ++e) {
      if (!fifo_[e].empty() && pct() < ph.p_pop[e]) q_pop |= 1u << e;
    }
    top_->q_pop = q_pop;

    top_->eval();

    // ---- observe this cycle's handshakes
    for (int e = 0; e < 2; ++e) {
      // queue outputs show the state at the start of the cycle
      bool qv = (top_->q_valid >> e) & 1;
      CHECK(qv == !fifo_[e].empty(), "engine %d: q_valid=%d, model has %zu entries", e, int(qv), fifo_[e].size());
      if (qv) {
        uint64_t qa = get48(top_->q_addr, e);
        CHECK(qa == fifo_[e].front(), "engine %d: q_addr=0x%llx, expected 0x%llx", e, (unsigned long long)qa, (unsigned long long)fifo_[e].front());
      }
    }

    bool   accept[2] = {false, false};
    uint64_t acc_addr[2] = {0, 0};
    for (int e = 0; e < 2; ++e) {
      if (!((top_->eng_fire >> e) & 1)) continue;
      uint64_t a = get48(top_->eng_addr, e);
      auto it = wait_[e].find(a);
      CHECK(it != wait_[e].end(), "engine %d received address 0x%llx that no waiting instruction submitted (a second submission, a wrong lane or the wrong engine)", e, (unsigned long long)a);
      Instr* in = it->second;
      wait_[e].erase(it);
      CHECK(!in->fired, "instruction %u submitted twice", in->serial);
      in->fired = true;
      ++n_submit_;
      if (e == 0 && !HAS_SOCKET) {
        in->ticket = 0; // absent engine
        ++n_reject_;
      } else if (fifo_[e].size() < QUEUE_DEPTH[e]) {
        in->ticket = next_ticket_[e];
        next_ticket_[e] = (next_ticket_[e] == 0xffffffffu) ? 1 : next_ticket_[e] + 1;
        accept[e] = true;
        acc_addr[e] = a;
      } else {
        in->ticket = 0; // full at the start of the cycle
        ++n_reject_;
      }
    }

    for (int c = 0; c < NUM_CORES; ++c) {
      bool fire = drv_valid_[c] && ((top_->exe_ready >> c) & 1);
      if (fire) {
        sent_[c].push_back(drv_[c]);
        drv_valid_[c] = false;
        progress_ = g_cycle;
      }
    }

    for (int c = 0; c < NUM_CORES; ++c) {
      if (!((top_->res_valid >> c) & 1)) continue;
      // a result is checked when it is taken; until then it must not change
      uint32_t id = top_->res_id[c];
      uint32_t ticket = top_->res_ticket[c];
      if (res_seen_[c]) {
        CHECK(id == res_id_[c] && ticket == res_ticket_[c], "core %d: a waiting result changed", c);
      }
      res_seen_[c] = true;
      res_id_[c] = id;
      res_ticket_[c] = ticket;
      if (!((res_ready >> c) & 1)) continue;
      res_seen_[c] = false;

      CHECK(!sent_[c].empty(), "core %d: result without an executed packet", c);
      Packet p = sent_[c].front();
      sent_[c].pop_front();
      Instr* in = p.instr;
      CHECK(id == p.id, "core %d: result of packet %u, expected packet %u", c, id, p.id);
      CHECK(((top_->res_wid >> (8 * c)) & 0xff) == in->wid, "core %d: wid changed", c);
      CHECK((top_->res_tmask[c] & LANE_MASK) == p.tmask, "core %d: thread mask changed", c);
      CHECK(((top_->res_sop >> c) & 1) == uint32_t(p.sop) && ((top_->res_eop >> c) & 1) == uint32_t(p.eop), "core %d: sop/eop changed", c);
      CHECK(in->fired, "core %d: instruction %u returned before it reached its engine", c, in->serial);
      CHECK(ticket == in->ticket, "core %d: instruction %u (engine %d, %s packet) returned ticket %u, expected %u",
            c, in->serial, int(in->engine), p.sop ? "first" : "later", ticket, in->ticket);
      CHECK((top_->res_uniform >> c) & 1, "core %d: the lanes do not all hold the zero-extended ticket", c);
      if (p.eop) delete in;
      progress_ = g_cycle;
    }

    CHECK(all_idle() || g_cycle - progress_ < 3000, "no packet moved for 3000 cycles");

    // ---- clock edge, then the queue models follow
    tick();
    for (int e = 0; e < 2; ++e) {
      if ((q_pop >> e) & 1) fifo_[e].pop_front();
      if (accept[e]) fifo_[e].push_back(acc_addr[e]);
    }
  }

  void tick() {
    top_->clk = 1;
    top_->eval();
    ++timestamp;
    top_->clk = 0;
    top_->eval();
    ++timestamp;
    ++g_cycle;
  }

  VVX_dtcu_unit_top* top_;
  std::mt19937 rng_;

  std::deque<Packet> todo_[NUM_CORES];   // packets not yet offered
  std::deque<Packet> sent_[NUM_CORES];   // executed, result pending
  Packet   drv_[NUM_CORES];
  bool     drv_valid_[NUM_CORES];
  bool     res_seen_[NUM_CORES] = {false, false, false};
  uint32_t res_id_[NUM_CORES] = {0, 0, 0};
  uint32_t res_ticket_[NUM_CORES] = {0, 0, 0};

  std::map<uint64_t, Instr*> wait_[2];   // submitting instructions not yet seen at their engine
  std::deque<uint64_t> fifo_[2];         // descriptor queue models
  uint32_t next_ticket_[2] = {1, 1};

  uint32_t next_base_ = 0x40000100u;
  uint32_t next_id_ = 0;
  uint64_t n_instr_ = 0, n_submit_ = 0, n_reject_ = 0, n_empty_ = 0;
  uint64_t progress_ = 0;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Verilated::randSeed(7);
  Verilated::randReset(2);
  // DTCU_RAND_RESET selects the initial values of registers without reset:
  // 0 = all zeros, 1 = all ones, 2 = random (seed DTCU_RAND_SEED)
  if (const char* e = std::getenv("DTCU_RAND_RESET")) Verilated::randReset(std::atoi(e));
  if (const char* e = std::getenv("DTCU_RAND_SEED")) Verilated::randSeed(std::atoi(e));

  std::printf("DTCU start path test: %d lanes per packet (up to %d packets per instruction), socket engine %s\n",
              LANES, MAX_PKTS, HAS_SOCKET ? "present" : "absent");

  Bench bench;
  static const Phase phases[] = {
    // name                                      cycles start res  pop0 pop1 empty cluster
    {"one engine at a time, queues drained",      20000,  30, 100, {100, 100},  10,  50},
    {"both engines, slow queues (tickets of 0)",  40000,  60,  70, {3,   3},    10,  50},
    {"result back-pressure",                      40000,  60,  10, {30,  30},   10,  50},
    {"socket engine only",                        20000,  80,  50, {20,  20},   10,   0},
    {"cluster engine only",                       20000,  80,  50, {20,  20},   10, 100},
    {"mostly empty thread masks",                 20000,  80,  50, {20,  20},   80,  50},
    {"cores saturate the start bus",              40000, 100,  90, {50,  50},    0,  50},
  };
  for (const Phase& ph : phases) bench.run(ph);

  std::printf("PASSED! (%llu instructions: %llu submitted, %llu of them answered with ticket 0, %llu without an active thread; %llu cycles)\n",
              (unsigned long long)bench.instrs(), (unsigned long long)bench.submits(), (unsigned long long)bench.rejected(),
              (unsigned long long)bench.empties(), (unsigned long long)bench.cycle());
  return 0;
}
