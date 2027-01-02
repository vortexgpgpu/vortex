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

// Mirrors: VX_cache_cluster

#include "cache_cluster.h"
#include <deque>

using namespace vortex;

namespace {

// The arbiter of a read-merge pair of cache ports, which carry the two parts
// of one core request: both ports take their parts from the same core, one
// core's turn at a time, so a pair's parts reach the cache in the same order
// on both ports. A turn starts in round-robin order among the cores with a
// part on either port and ends once each port has passed that core's part. A
// port with no part gives up the turn, after waiting one cycle for a late part
// when the other port's part is a plain read, the only kind that merges, and
// the core's last turn with a plain read passed two; a core that sends single
// parts costs no wait. A core whose late part shows up the cycle after a turn
// that ended without waiting waits again, from its turn after the one that
// passes the late part; a part that comes later than the wait does not bring it
// back. Requests leave as the per-port arbiter's do: the core's index joins the
// tag, and a response returns to the core its tag names on the same port.
class PairMemArbiter : public SimObject<PairMemArbiter> {
public:
  // [port * num_inputs + input]
  SimPortInArray<MemReq> ReqIn;
  SimPortOutArray<MemRsp> RspOut;
  // [port]
  SimPortOutArray<MemReq> ReqOut;
  SimPortInArray<MemRsp> RspIn;

  PairMemArbiter(const SimContext &ctx,
                 const char *name,
                 uint32_t num_inputs,
                 uint32_t req_delay,
                 uint32_t rsp_delay)
      : SimObject<PairMemArbiter>(ctx, name)
      , ReqIn(this, 2 * num_inputs, 2)
      , RspOut(this, 2 * num_inputs)
      , ReqOut(this, 2)
      , RspIn(this, 2, 2)
      , num_inputs_(num_inputs)
      , req_delay_(req_delay)
      , rsp_delay_(rsp_delay)
      , lg2_inputs_(log2ceil(num_inputs))
      , arbiter_(ArbiterType::RoundRobin, 1u << lg2_inputs_) {
    assert(num_inputs > 1 && num_inputs <= 64);
  }

protected:
  void on_reset() {
    arbiter_.reset();
    turn_ = false;
    done_[0] = done_[1] = false;
    passed_[0] = passed_[1] = false;
    paired_.assign(num_inputs_, true);
    owed_.assign(num_inputs_, false);
    waited_ = false;
  }

  // Awake while a core's turn is open, and the cycle after one that passed a
  // single plain read.
  bool busy() const { return turn_ || (passed_[0] != passed_[1]); }

  void on_tick() {
    uint32_t n = num_inputs_;
    bool start = false;
    bool plain[2] = {false, false};
    if (!turn_) {
      if (!waited_ && (passed_[0] != passed_[1]) && is_plain_read(ReqIn[(passed_[0] ? n : 0) + cur_])) {
        owed_[cur_] = true; // the last turn's late part comes now
      }
      passed_[0] = passed_[1] = false;
      uint64_t requests = ReqIn.ready_mask(0, n) | ReqIn.ready_mask(n, n);
      if (requests != 0) {
        cur_ = arbiter_.select(requests);
        arbiter_.commit(cur_);
        turn_ = true;
        start = true;
        done_[0] = done_[1] = false;
        waited_ = paired_[cur_];
        for (uint32_t p = 0; p < 2; ++p) {
          plain[p] = is_plain_read(ReqIn[p * n + cur_]);
        }
      }
    }
    if (turn_) {
      for (uint32_t p = 0; p < 2; ++p) {
        auto &in = ReqIn[p * n + cur_];
        if (done_[p]) {
          continue;
        }
        if (in.empty()) {
          done_[p] = !start || !plain[p ^ 1] || !paired_[cur_];
          continue;
        }
        if (ReqOut[p].full()) {
          continue;
        }
        passed_[p] = is_plain_read(in);
        MemReq req = in.pop();
        req.tag = (req.tag << lg2_inputs_) | cur_;
        ReqOut[p].send(std::move(req), req_delay_);
        done_[p] = true;
      }
      if (done_[0] && done_[1]) {
        turn_ = false;
        if (passed_[0] || passed_[1]) {
          paired_[cur_] = (passed_[0] && passed_[1]) || owed_[cur_];
          owed_[cur_] = false;
        }
      }
    }
    uint32_t mask = (1u << lg2_inputs_) - 1;
    for (uint32_t p = 0; p < 2; ++p) {
      if (RspIn[p].empty()) {
        continue;
      }
      auto &rsp_out = RspOut[p * n + (RspIn[p].peek().tag & mask)];
      if (rsp_out.full()) {
        continue;
      }
      MemRsp rsp = RspIn[p].pop();
      rsp.tag >>= lg2_inputs_;
      rsp_out.send(std::move(rsp), rsp_delay_);
    }
  }

private:
  // A plain read: no write, flush, IO, local or atomic attribute.
  static bool is_plain_read(const SimPortIn<MemReq> &in) {
    if (in.empty()) {
      return false;
    }
    auto &req = in.peek();
    return req.op == MemOp::LD && !req.flags.flush && !req.flags.io && !req.flags.local;
  }

  uint32_t num_inputs_;
  uint32_t req_delay_;
  uint32_t rsp_delay_;
  uint32_t lg2_inputs_;
  Arbiter arbiter_;
  bool turn_ = false;               // a core's turn is open
  uint32_t cur_ = 0;                // the core whose turn it is
  bool done_[2] = {false, false};   // the port passed the core's part, or gave up the turn
  bool passed_[2] = {false, false}; // the port passed a plain read this turn
  std::vector<bool> paired_;        // [core] its plain reads come in two parts
  std::vector<bool> owed_;          // [core] its next turn passes a late part
  bool waited_ = false;             // the turn waits for a late part

  friend class SimObject<PairMemArbiter>;
};

// Observe the arbiter's output without adding a queue or changing its latency.
// The cache returns a credit on pop, in the same order as the tagged requests,
// or, when its ports stage requests, tells which store left the port.
class StoreTracker : public SimObject<StoreTracker> {
public:
  SimPortIn<MemReq> input{this};
  SimPortOut<MemReq> output{this};
  SimPortOutArray<bool> idle;

  StoreTracker(const SimContext &ctx, const char *name, uint32_t inputs, SimPortIn<MemReq> *sink, bool staged)
      : SimObject(ctx, name)
      , idle(this, inputs)
      , pending_(inputs)
      , mask_(inputs - 1)
      , staged_(staged) {
    output.bind(sink);
    input.bypass_to(output, [this, mask = inputs - 1](MemReq req) {
      // A plain store, as the RTL counts rw: an atomic carries rw clear there
      // and its warp waits for its response.
      const uint32_t owner = (req.op == MemOp::ST) ? req.tag & mask : UINT32_MAX;
      if (!staged_) {
        owners_.push_back(owner);
      }
      if (owner != UINT32_MAX && pending_[owner]++ == 0) {
        idle[owner].send(false);
      }
      return req;
    });
    if (!staged) {
      sink->pop_callback([this]() {
        const uint32_t owner = owners_.front();
        owners_.pop_front();
        if (owner != UINT32_MAX) {
          this->leave(owner, POP_RELEASE_DELAY);
        }
      });
    }
  }

  // A request of this port left for a bank or the uncached path.
  void left(uint32_t tag, bool store) {
    if (store) {
      this->leave(tag & mask_, LEFT_RELEASE_DELAY);
    }
  }

private:
  // A store stops counting a cycle after the cache pops it from the port, as
  // the RTL's count registers its empty, or two cycles after it leaves the
  // port's stage.
  static constexpr uint64_t POP_RELEASE_DELAY = 1;
  static constexpr uint64_t LEFT_RELEASE_DELAY = 2;

  void leave(uint32_t owner, uint64_t delay) {
    leaving_.push_back({owner, SimPlatform::instance().cycles() + delay});
    this->tick_wake();
  }

  void release(uint32_t owner) {
    if (owner != UINT32_MAX && --pending_[owner] == 0) {
      idle[owner].send(true);
    }
  }

  void on_reset() {
    owners_.clear();
    leaving_.clear();
    std::fill(pending_.begin(), pending_.end(), 0);
  }

  // The bypassed input has no packets to service.
  void on_tick() {
    assert(input.bypassed());
    const uint64_t now = SimPlatform::instance().cycles();
    while (!leaving_.empty() && leaving_.front().due <= now) {
      this->release(leaving_.front().owner);
      leaving_.pop_front();
    }
  }
  bool busy() const { return !leaving_.empty(); }

  std::deque<uint32_t> owners_;
  struct Leaving {
    uint32_t owner;
    uint64_t due;
  };
  std::deque<Leaving> leaving_;
  std::vector<uint32_t> pending_;
  uint32_t mask_;
  bool staged_;
  friend class SimObject<StoreTracker>;
};

} // namespace

CacheCluster::CacheCluster(const SimContext &ctx,
                           const char *name,
                           uint32_t num_inputs,
                           uint32_t num_units,
                           const Cache::Config &cache_config, bool track_stores)
    : SimObject(ctx, name)
    , core_req_in(num_inputs, std::vector<SimPortIn<MemReq> *>(cache_config.num_inputs))
    , core_rsp_out(num_inputs, std::vector<SimPortOut<MemRsp> *>(cache_config.num_inputs))
    , mem_req_out(cache_config.mem_ports)
    , mem_rsp_in(cache_config.mem_ports)
    , caches_(__MAX(num_units, 0x1)) {
  Cache::Config cache_config2(cache_config);
  if (0 == num_units) {
    num_units = 1;
    cache_config2.bypass = true;
  }

  char sname[100];

  // Arbitrate incoming core interfaces. Arbitrating cores onto fewer caches
  // registers the request, and the response once more when the cache
  // registers its core-response port.
  const bool shared = (num_inputs != num_units);
  const uint32_t arb_req_delay = shared ? 1 : 0;
  const uint32_t arb_rsp_delay = (shared && cache_config.core_out_buf) ? 1 : 0;
  // A read-merge pair of ports shared by several cores onto one cache takes
  // both parts of a request from the same core.
  const bool paired = shared && (num_units == 1) && !cache_config2.bypass && (cache_config.read_merge == 2) && !cache_config.merge_line && (cache_config.num_inputs >= 2);
  // Over several caches the input arbiter grants one row of cores per cycle,
  // core j going to cache j % num_units.
  using RowMemArbiter = TxRxArbiter<MemReq, MemRsp, true>;
  const bool rows = (num_units > 1);
  std::vector<MemArbiter::Ptr> input_arbs((paired || rows) ? 0 : cache_config.num_inputs);
  std::vector<RowMemArbiter::Ptr> row_arbs(rows ? cache_config.num_inputs : 0);
  std::vector<PairMemArbiter::Ptr> pair_arbs(paired ? (cache_config.num_inputs / 2) : 0);
  for (uint32_t g = 0; g < pair_arbs.size(); ++g) {
    snprintf(sname, 100, "%s-input-arb%d", name, 2 * g);
    pair_arbs.at(g) = PairMemArbiter::Create(sname, num_inputs, arb_req_delay, arb_rsp_delay);
    for (uint32_t p = 0; p < 2; ++p) {
      for (uint32_t j = 0; j < num_inputs; ++j) {
        this->core_req_in.at(j).at(2 * g + p) = &pair_arbs.at(g)->ReqIn.at(p * num_inputs + j);
        this->core_rsp_out.at(j).at(2 * g + p) = &pair_arbs.at(g)->RspOut.at(p * num_inputs + j);
      }
    }
  }
  for (uint32_t i = 0; i < input_arbs.size(); ++i) {
    snprintf(sname, 100, "%s-input-arb%d", name, i);
    input_arbs.at(i) = MemArbiter::Create(sname, ArbiterType::RoundRobin, num_inputs, num_units,
                                          arb_req_delay, arb_rsp_delay);
    for (uint32_t j = 0; j < num_inputs; ++j) {
      this->core_req_in.at(j).at(i) = &input_arbs.at(i)->ReqIn.at(j);
      this->core_rsp_out.at(j).at(i) = &input_arbs.at(i)->RspOut.at(j);
    }
  }
  for (uint32_t i = 0; i < row_arbs.size(); ++i) {
    snprintf(sname, 100, "%s-input-arb%d", name, i);
    row_arbs.at(i) = RowMemArbiter::Create(sname, ArbiterType::RoundRobin, num_inputs, num_units,
                                           arb_req_delay, arb_rsp_delay);
    // Over 12 rows (1.5x the RTL's MAX_FANOUT of 8) SimX keeps the flat row grant while the
    // RTL builds a tree of slices; neither has the bound there.
    if ((num_inputs + num_units - 1) / num_units <= 12) {
      row_arbs.at(i)->set_fair_epoch(CLUSTER_ARB_EPOCH);
    }
    for (uint32_t j = 0; j < num_inputs; ++j) {
      this->core_req_in.at(j).at(i) = &row_arbs.at(i)->ReqIn.at(j);
      this->core_rsp_out.at(j).at(i) = &row_arbs.at(i)->RspOut.at(j);
    }
  }

  // Arbitrate outgoing memory interfaces; the RTL registers the request from
  // two caches on (REQ_OUT_BUF = MEM_OUT_BUF).
  std::vector<MemArbiter::Ptr> mem_arbs(cache_config.mem_ports);
  for (uint32_t i = 0; i < cache_config.mem_ports; ++i) {
    snprintf(sname, 100, "%s-mem-arb%d", name, i);
    mem_arbs.at(i) = MemArbiter::Create(sname, ArbiterType::RoundRobin, num_units, 1,
                                        unsigned(num_units > 1), unsigned(num_units > 1));
    if (num_units > 1) {
      mem_arbs.at(i)->RspIn.at(0).set_registered_ready(true);
    }
    this->mem_req_out.at(i) = &mem_arbs.at(i)->ReqOut.at(0);
    this->mem_rsp_in.at(i) = &mem_arbs.at(i)->RspIn.at(0);
  }

  if (track_stores) {
    store_idle_.resize(num_inputs * cache_config.num_inputs);
  }
  // Connect caches
  for (uint32_t i = 0; i < num_units; ++i) {
    snprintf(sname, 100, "%s%d", name, i);
    caches_.at(i) = Cache::Create(sname, cache_config2);

    const bool staged = track_stores && caches_.at(i)->staged();
    std::vector<StoreTracker::Ptr> trackers(cache_config.num_inputs);
    for (uint32_t j = 0; j < cache_config.num_inputs; ++j) {
      auto *sink = caches_.at(i)->core_req_in.at(j);
      // A port that is a wire (an uncached cluster whose bypass arbiter has one
      // memory port per input) never pops: the arbiter's send is already the
      // hand-off to the memory side, where the RTL count ends too.
      if (track_stores && !sink->bypassed()) {
        const uint32_t group = 1u << log2ceil((num_inputs + num_units - 1) / num_units);
        char tname[100];
        snprintf(tname, sizeof(tname), "%s-store%d_%d", name, i, j);
        auto tracker = StoreTracker::Create(tname, group, sink, staged);
        trackers.at(j) = tracker;
        sink = &tracker->input;
        // the arbiter's row k at cache i is core k * num_units + i
        for (uint32_t k = 0; k < group && k * num_units + i < num_inputs; ++k) {
          store_idle_.at((k * num_units + i) * cache_config.num_inputs + j) = &tracker->idle[k];
        }
      }
      if (paired) {
        auto &pair_arb = pair_arbs.at(j / 2);
        pair_arb->ReqOut.at(j % 2).bind(sink);
        caches_.at(i)->core_rsp_out.at(j)->bind(&pair_arb->RspIn.at(j % 2));
      } else if (rows) {
        row_arbs.at(j)->ReqOut.at(i).bind(sink);
        caches_.at(i)->core_rsp_out.at(j)->bind(&row_arbs.at(j)->RspIn.at(i));
      } else {
        input_arbs.at(j)->ReqOut.at(i).bind(sink);
        caches_.at(i)->core_rsp_out.at(j)->bind(&input_arbs.at(j)->RspIn.at(i));
      }
    }

    if (staged) {
      caches_.at(i)->set_leave_hook([trackers](uint32_t port, uint32_t tag, bool store) {
        if (auto &tracker = trackers.at(port)) {
          tracker->left(tag, store);
        }
      });
    }

    for (uint32_t j = 0; j < cache_config.mem_ports; ++j) {
      caches_.at(i)->mem_req_out.at(j)->bind(&mem_arbs.at(j)->ReqIn.at(i));
      mem_arbs.at(j)->RspOut.at(i).bind(caches_.at(i)->mem_rsp_in.at(j));
    }
  }
}

CacheCluster::~CacheCluster() {}

void CacheCluster::bind_store_idle(uint32_t core, uint32_t port, SimPortIn<bool> &idle) {
  // An untracked port leaves its level idle.
  if (auto *out = store_idle_.at(core * core_req_in.at(core).size() + port)) {
    out->bind(&idle, 1);
  }
}

class CacheReturnSplit : public SimObject<CacheReturnSplit> {
public:
  SimPortIn<MemRsp> input{this, 2, &CacheReturnSplit::route};
  SimPortOutArray<MemRsp> output{this, 2};

  CacheReturnSplit(const SimContext &ctx, const char *name)
      : SimObject(ctx, name) {
    input.set_registered_ready(true);
  }

private:
  bool route(MemRsp &rsp) {
    auto &dst = output.at(rsp.tag & 1);
    if (dst.full()) {
      return false;
    }
    rsp.tag >>= 1;
    dst.send(std::move(rsp), 0);
    return true;
  }
};

void CacheCluster::bind_response_peer(unsigned port, SimPortIn<MemRsp> &peer) {
  // The socket's registered return link carries both tags to this domain.
  SimPlatform::DomainScope local(this);
  auto split = CacheReturnSplit::Create("cache-return-split");
  split->output.at(0).bind(mem_rsp_in.at(port));
  split->output.at(1).bind(&peer);
  mem_rsp_in.at(port) = &split->input;
}

Cache::PerfStats CacheCluster::perf_stats() const {
	Cache::PerfStats perf;
	for (auto cache : caches_) {
		perf += cache->perf_stats();
	}
	return perf;
}

void CacheCluster::flush_begin(uint32_t fence_op) {
	for (auto cache : caches_) {
		cache->flush_begin(fence_op);
	}
}

bool CacheCluster::flush_done() const {
	for (auto cache : caches_) {
		if (!cache->flush_done()) return false;
	}
	return true;
}
