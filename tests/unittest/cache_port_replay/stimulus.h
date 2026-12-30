#pragma once

// Drives the same load traffic into the SimX data cache and the RTL one and
// prints every port event with its cycle, so the two logs diff line by line.
//
// The geometry is the fullgpu64 one-core L1 data cache: 32 ports in 4 groups
// of 8 (one group per LSU block, read merge within a group), 16 banks of
// 128-byte lines in 32-byte sectors and words, 4 ways, a 24-entry MSHR.
//
// Each group issues batches, the channel requests of one LSU request, which
// share its tag. A batch is unpacked into per-port queues of two entries, as
// the LSU's D-cache adapter does (VX_stream_unpack): each port takes its part
// when its queue has room, and the next batch waits until every part of the
// current one is queued. A batch can also be a fence's flush token on every
// port of a group. Memory answers each read, and each token the cache
// forwards, a fixed latency after the request, one response per port and
// cycle.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <string>
#include <vector>

namespace port_replay {

constexpr unsigned num_ports = 32;
constexpr unsigned group_size = 8;
constexpr unsigned num_groups = num_ports / group_size;
constexpr unsigned mem_ports = 16;
constexpr unsigned word_bytes = 32;
constexpr unsigned line_bytes = 128;
constexpr unsigned cache_bytes = 131072;
constexpr unsigned num_ways = 4;
constexpr unsigned mshr_size = 24;
constexpr unsigned mem_latency = 40;
constexpr unsigned port_queue = 2;
constexpr uint64_t base_addr = 0x10000000;

struct Req {
  unsigned port;
  uint64_t addr;      // byte address of the word
  unsigned fence = 0; // a flush token's fence operation (VX_FENCE_*), 0 for a load
};

constexpr unsigned fence_acq = 1;
constexpr unsigned fence_rel = 2;

// What one cycle of the cache model reports back to the driver.
struct Events {
  bool accepted[num_ports] = {};
  bool core_rsp[num_ports] = {};
  unsigned core_rsp_tag[num_ports] = {};
  bool mem_req[mem_ports] = {};
  bool mem_req_write[mem_ports] = {};
  uint64_t mem_req_addr[mem_ports] = {};  // byte address
  uint64_t mem_req_tag[mem_ports] = {};
  bool mem_rsp_taken[mem_ports] = {};
};

[[noreturn]] inline void fail(const char* message) {
  std::fprintf(stderr, "FAILED: %s\n", message);
  std::exit(1);
}

class Driver {
public:
  explicit Driver(const std::string& pattern) {
    if (pattern == "single") {
      // A miss, then a hit to the same word after the fill.
      add(0, 0, {{0, base_addr}});
      add(200, 0, {{0, base_addr}});
    } else if (pattern == "merge") {
      // Same-word reads across one group merge; across groups they do not.
      for (unsigned g = 0; g < num_groups; ++g) {
        std::vector<Req> reqs;
        for (unsigned i = 0; i < group_size; ++i) {
          reqs.push_back({g * group_size + i, base_addr + (i % 2) * word_bytes});
        }
        add(0, g, reqs);
        add(200, g, reqs);
      }
    } else if (pattern == "lines") {
      // Each group reads one word in each of four lines, groups share lines:
      // primary and secondary misses, then the same traffic on hits.
      for (unsigned rep = 0; rep < 2; ++rep) {
        for (unsigned g = 0; g < num_groups; ++g) {
          std::vector<Req> reqs;
          for (unsigned i = 0; i < 4; ++i) {
            reqs.push_back({g * group_size + i,
                            base_addr + i * line_bytes * 32 + (g % 2) * word_bytes});
          }
          add(rep * 300, g, reqs);
        }
      }
    } else if (pattern == "stream") {
      // A unit-stride 4-byte load of 32 lanes at XLEN 64: each channel holds
      // four 8-byte lane slots, 16 bytes of data, so ports 2k and 2k+1 read the
      // two halves of word k of one line. Each group streams its own lines,
      // two arrays per step, as vecadd does.
      for (unsigned s = 0; s < 64; ++s) {
        for (unsigned g = 0; g < num_groups; ++g) {
          for (unsigned a = 0; a < 2; ++a) {
            uint64_t line = base_addr + a * 0x100000 + (s * num_groups + g) * line_bytes;
            std::vector<Req> reqs;
            for (unsigned i = 0; i < group_size; ++i) {
              reqs.push_back({g * group_size + i, line + (i / 2) * word_bytes});
            }
            add(0, g, reqs);
          }
        }
      }
    } else if (pattern == "fence") {
      // The stream traffic with fences: every fourth step, groups 0 and 2 send
      // a flush token on all eight ports, as a producer warp's acquire-release
      // fence does, group 2 two steps after group 0. A token closes every
      // input until its round is answered.
      for (unsigned s = 0; s < 32; ++s) {
        for (unsigned g = 0; g < num_groups; ++g) {
          for (unsigned a = 0; a < 2; ++a) {
            uint64_t line = base_addr + a * 0x100000 + (s * num_groups + g) * line_bytes;
            std::vector<Req> reqs;
            for (unsigned i = 0; i < group_size; ++i) {
              reqs.push_back({g * group_size + i, line + (i / 2) * word_bytes});
            }
            add(0, g, reqs);
          }
          if ((g == 0 && s % 4 == 1) || (g == 2 && s % 4 == 3)) {
            std::vector<Req> token;
            for (unsigned i = 0; i < group_size; ++i) {
              token.push_back({g * group_size + i, 0, fence_acq | fence_rel});
            }
            add(0, g, token);
          }
        }
      }
    } else if (pattern == "sgemm") {
      // 32 warps, 8 per group, each a 4x4 tile of a 32x32 matrix product: per
      // step, a load of four 16-byte row pieces of A, then one of B; the warp
      // waits for both, computes, then takes the next step.
      closed_ = true;
      warps_.resize(32);
      for (unsigned w = 0; w < warps_.size(); ++w) {
        warps_[w].group = w % num_groups;
        warps_[w].ready = 4 * (w / num_groups);
      }
    } else {
      fail("unknown pattern");
    }
  }

  // The head of a port's queue.
  bool head(unsigned port, Req& req, unsigned& tag) {
    auto& q = port_q_[port];
    if (q.empty()) {
      return false;
    }
    req = q.front().first;
    tag = q.front().second;
    return true;
  }

  bool mem_head(unsigned mport, uint64_t cycle, uint64_t& tag) {
    auto& q = mem_q_[mport];
    if (q.empty() || q.front().first > cycle) {
      return false;
    }
    tag = q.front().second;
    return true;
  }

  // Unpacks the groups' batches into the port queues; called each cycle
  // before the heads are read, after the last cycle's acceptances.
  void unpack(uint64_t cycle) {
    for (unsigned g = 0; g < num_groups; ++g) {
      if (!active_[g]) {
        next_batch(g, cycle);
      }
      if (!active_[g]) {
        continue;
      }
      bool all = true;
      for (unsigned k = 0; k < cur_[g].size(); ++k) {
        auto& r = cur_[g][k];
        if (!queued_[g][k] && port_q_[r.port].size() < port_queue) {
          port_q_[r.port].emplace_back(r, cur_tag_[g]);
          queued_[g][k] = true;
        }
        all = all && queued_[g][k];
      }
      if (all) {
        active_[g] = false;
      }
    }
  }

  void update(uint64_t cycle, const Events& ev) {
    for (unsigned p = 0; p < num_ports; ++p) {
      if (ev.accepted[p]) {
        if (port_q_[p].empty()) {
          fail("acceptance without a request");
        }
        std::printf("%lu req %u port %u\n", cycle, port_q_[p].front().second, p);
        port_q_[p].pop_front();
      }
      if (ev.core_rsp[p]) {
        unsigned tag = ev.core_rsp_tag[p];
        std::printf("%lu rsp %u port %u\n", cycle, tag, p);
        unsigned id = tag * num_ports + p;
        if (tag >= owner_.size() || !expected_.at(id) || answered_.at(id)) {
          fail("unexpected core response");
        }
        answered_[id] = true;
        ++responses_;
        last_rsp_ = cycle;
        if (closed_) {
          auto& w = warps_.at(owner_[tag]);
          if (--w.outstanding == 0 && w.loaded == 2) {
            w.loaded = 0;
            w.ready = cycle + compute_cycles;
            if (++w.step == steps) {
              w.done = true;
              std::printf("%lu warp %u done\n", cycle, owner_[tag]);
            }
          }
        }
      }
    }
    for (unsigned m = 0; m < mem_ports; ++m) {
      if (ev.mem_rsp_taken[m]) {
        mem_q_[m].pop_front();
      }
      if (ev.mem_req[m]) {
        if (ev.mem_req_write[m]) {
          fail("unexpected memory write");
        }
        std::printf("%lu mem %u addr 0x%lx\n", cycle, m, ev.mem_req_addr[m]);
        mem_q_[m].emplace_back(cycle + mem_latency, ev.mem_req_tag[m]);
        ++fills_;
      }
    }
  }

  bool finished() const {
    if (closed_) {
      for (auto& w : warps_) {
        if (!w.done) {
          return false;
        }
      }
      return true;
    }
    for (unsigned g = 0; g < num_groups; ++g) {
      if (active_[g]) {
        return false;
      }
    }
    return pending_.empty() && responses_ == requests_;
  }

  void summary() const {
    std::printf("requests %u responses %u fills %u last %lu\n", requests_, responses_, fills_, last_rsp_);
  }

private:
  struct Warp {
    unsigned group = 0;
    unsigned step = 0;
    unsigned outstanding = 0;
    unsigned loaded = 0;  // batches of the step issued
    uint64_t ready = 0;
    bool done = false;
  };

  static constexpr unsigned steps = 8;
  static constexpr unsigned compute_cycles = 60;
  static constexpr unsigned matrix = 32;

  void add(uint64_t cycle, unsigned group, std::vector<Req> reqs) {
    pending_.push_back({cycle, group, std::move(reqs)});
  }

  void next_batch(unsigned g, uint64_t cycle) {
    if (closed_) {
      // The group's warps in turn; a warp issues its A and B loads, then
      // waits for their responses.
      unsigned n = warps_.size() / num_groups;
      for (unsigned i = 0; i < n; ++i) {
        unsigned w = g + num_groups * ((rr_[g] + i) % n);
        auto& wp = warps_[w];
        if (wp.done || wp.loaded == 2 || wp.ready > cycle) {
          continue;
        }
        start(g, w, sgemm_batch(w, wp.step, wp.loaded == 1));
        if (++wp.loaded == 2) {
          rr_[g] = (w / num_groups + 1) % n;
        }
        return;
      }
      return;
    }
    for (auto it = pending_.begin(); it != pending_.end(); ++it) {
      if (it->cycle <= cycle && it->group == g) {
        start(g, 0, it->reqs);
        pending_.erase(it);
        return;
      }
    }
  }

  // Warp w's tile: CTA (bx, by) of an 8x8 grid; its four rows of A at step t,
  // or its four rows of B.
  std::vector<Req> sgemm_batch(unsigned w, unsigned step, bool b_side) {
    unsigned bx = w % 8, by = w / 8;
    unsigned t = step * 4;
    std::vector<Req> reqs;
    uint64_t a_base = base_addr, b_base = base_addr + matrix * matrix * 4;
    for (unsigned ty = 0; ty < 4; ++ty) {
      uint64_t elem = b_side ? (t + ty) * matrix + bx * 4 : (by * 4 + ty) * matrix + t;
      uint64_t addr = (b_side ? b_base : a_base) + elem * 4;
      reqs.push_back({warps_[w].group * group_size + ty, addr & ~uint64_t(word_bytes - 1)});
    }
    return reqs;
  }

  void start(unsigned g, unsigned warp, const std::vector<Req>& reqs) {
    unsigned tag = owner_.size();
    owner_.push_back(warp);
    expected_.resize(expected_.size() + num_ports, false);
    answered_.resize(answered_.size() + num_ports, false);
    for (auto& r : reqs) {
      expected_[tag * num_ports + r.port] = true;
    }
    requests_ += reqs.size();
    cur_[g] = reqs;
    cur_tag_[g] = tag;
    queued_[g].assign(reqs.size(), false);
    active_[g] = true;
    if (closed_) {
      warps_[warp].outstanding += reqs.size();
    }
  }

  struct Pending {
    uint64_t cycle;
    unsigned group;
    std::vector<Req> reqs;
  };

  bool closed_ = false;
  std::deque<Pending> pending_;
  std::vector<Req> cur_[num_groups];
  unsigned cur_tag_[num_groups] = {};
  std::vector<bool> queued_[num_groups];
  bool active_[num_groups] = {};
  std::deque<std::pair<Req, unsigned>> port_q_[num_ports];
  std::vector<unsigned> owner_;
  std::vector<bool> expected_, answered_;
  std::deque<std::pair<uint64_t, uint64_t>> mem_q_[mem_ports];
  std::vector<Warp> warps_;
  unsigned rr_[num_groups] = {};
  unsigned requests_ = 0, responses_ = 0, fills_ = 0;
  uint64_t last_rsp_ = 0;
};

template <class Model>
int run(Model& model, const std::string& pattern) {
  Driver driver(pattern);
  for (uint64_t cycle = 0; cycle < 200000; ++cycle) {
    driver.unpack(cycle);
    for (unsigned p = 0; p < num_ports; ++p) {
      Req req;
      unsigned tag;
      if (driver.head(p, req, tag)) {
        model.request(p, req, tag);
      } else {
        model.idle(p);
      }
    }
    for (unsigned m = 0; m < mem_ports; ++m) {
      uint64_t tag;
      if (driver.mem_head(m, cycle, tag)) {
        model.respond(m, tag);
      } else {
        model.mem_idle(m);
      }
    }
    Events ev;
    model.step(ev);
    driver.update(cycle, ev);
    if (driver.finished()) {
      driver.summary();
      return 0;
    }
  }
  fail("did not drain");
}

} // namespace port_replay
