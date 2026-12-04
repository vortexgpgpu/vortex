// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

// Cycle-level AXI4 memory slave and register slice shared by the VX_cp_dma
// testbench and the C++ DMA engine models, so both see the same memory.

#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <unordered_map>

namespace cpdma {

constexpr int LINE = 64;

using Line = std::array<uint8_t, LINE>;

// One cycle of an AXI4 port: master outputs and slave outputs.
struct AxiPort {
  bool     awvalid = false;
  uint64_t awaddr  = 0;
  uint32_t awid    = 0;
  uint32_t awlen   = 0;
  bool     wvalid  = false;
  Line     wdata{};
  uint64_t wstrb   = 0;
  bool     wlast   = false;
  bool     bready  = false;
  bool     arvalid = false;
  uint64_t araddr  = 0;
  uint32_t arid    = 0;
  uint32_t arlen   = 0;
  bool     rready  = false;

  bool     awready = false;
  bool     wready  = false;
  bool     bvalid  = false;
  uint32_t bid     = 0;
  bool     arready = false;
  bool     rvalid  = false;
  Line     rdata{};
  uint32_t rid     = 0;
  bool     rlast   = false;

  bool ar_fire() const { return arvalid && arready; }
  bool r_fire()  const { return rvalid && rready; }
  bool aw_fire() const { return awvalid && awready; }
  bool w_fire()  const { return wvalid && wready; }
  bool b_fire()  const { return bvalid && bready; }
};

struct SparseMem {
  std::unordered_map<uint64_t, Line> lines;

  uint8_t& byte(uint64_t a) {
    auto it = lines.find(a / LINE);
    if (it == lines.end()) {
      it = lines.emplace(a / LINE, Line{}).first;
    }
    return it->second[a % LINE];
  }
  uint8_t peek(uint64_t a) const {
    auto it = lines.find(a / LINE);
    return (it == lines.end()) ? 0 : it->second[a % LINE];
  }
  Line line(uint64_t line_addr) const {
    auto it = lines.find(line_addr / LINE);
    return (it == lines.end()) ? Line{} : it->second;
  }
};

// Burst AXI4 slave: `lat_r` cycles from AR to the first R beat, one beat
// every `r_gap` cycles, `lat_b` cycles from the last W beat to B, and
// written bytes visible to reads `lat_vis` cycles after their W beat (a
// response ahead of visibility, as on a posted host path).
//
// Delays can depend on the cycle (`stall_pct`: random gaps, which differ
// between two engines that reach the same handshake on different cycles) or
// on the handshake (`pat_pct`: the n-th AR, R beat, AW, W beat or B waits a
// delay drawn from n, so two engines issuing the same transactions see the
// same delays).
//
// With `bridge_lat` set the slave is a bridge to a request/response memory
// that holds one read burst and one write burst, requests one read beat at a
// time and returns it `bridge_lat` cycles later, gives the shared request
// port to a write beat over a read beat, and answers B once the last write
// beat is requested.
class AxiMemSlave {
public:
  struct Config {
    uint32_t lat_r   = 1;
    uint32_t lat_b   = 1;
    uint32_t lat_vis = 0;
    uint32_t r_gap   = 1;
    uint32_t max_rd  = 8;
    uint32_t max_wr  = 8;
    uint32_t stall_pct = 0;   // random per-cycle ready/valid gaps, in percent
    uint32_t pat_pct = 0;     // per-handshake extra delay, in percent of handshakes
    uint32_t pat_max = 0;     // its largest value, in cycles
    uint32_t bridge_lat = 0;  // nonzero: a one-request bridge with this memory latency
    uint32_t seed    = 1;
  };

  struct Stats {
    uint64_t errors = 0;   // wlast mismatches, 4 KB crossings
  };

  AxiMemSlave(SparseMem& mem, const Config& cfg) : mem_(mem), cfg_(cfg), rng_(cfg.seed) {}

  const Stats& stats() const { return stats_; }
  void set_config(const Config& cfg) {
    cfg_ = cfg;
    rng_ = cfg.seed;
    ar_free_at_ = aw_free_at_ = w_free_at_ = 0;
    ar_n_ = r_n_ = aw_n_ = w_n_ = b_n_ = 0;
  }

  // Slave outputs for cycle `now`; they depend on the slave's state only.
  void drive(AxiPort& p, uint64_t now) {
    this->commit(now);
    if (cfg_.bridge_lat != 0) {
      this->bridge_drive(p);
      return;
    }
    stall_ar_ = this->stall();
    stall_r_  = this->stall();
    stall_aw_ = this->stall();
    stall_w_  = this->stall();
    p.arready = rq_.size() < cfg_.max_rd && !stall_ar_ && now >= ar_free_at_;
    p.rvalid  = !rq_.empty() && now >= rq_.front().ready_at && !stall_r_;
    p.rlast   = false;
    p.rid     = 0;
    if (!rq_.empty()) {
      auto& r = rq_.front();
      p.rdata = mem_.line(r.addr + uint64_t(LINE) * r.beat);
      p.rlast = (r.beat == r.len);
      p.rid   = r.id;
    }
    p.awready = (awq_.size() + bq_.size()) < cfg_.max_wr && !stall_aw_ && now >= aw_free_at_;
    p.wready  = !awq_.empty() && !stall_w_ && now >= w_free_at_;
    p.bvalid  = !bq_.empty() && now >= bq_.front().ready_at;
    p.bid     = bq_.empty() ? 0 : bq_.front().id;
  }

  // Posedge: consume the handshakes of the cycle the port describes.
  void update(const AxiPort& p, uint64_t now) {
    if (cfg_.bridge_lat != 0) {
      this->bridge_update(p, now);
      this->commit(now + 1);
      return;
    }
    if (p.ar_fire()) {
      ar_free_at_ = now + 1 + this->delay(0, ar_n_++);
      uint64_t a = p.araddr & ~uint64_t(LINE - 1);
      if ((a >> 12) != ((a + uint64_t(LINE) * p.arlen) >> 12)) {
        ++stats_.errors;
      }
      rq_.push_back({a, p.arlen, 0, p.arid, now + cfg_.lat_r});
    }
    if (p.r_fire()) {
      auto& r = rq_.front();
      uint64_t next = now + cfg_.r_gap + this->delay(1, r_n_++);
      if (r.beat == r.len) {
        rq_.pop_front();
        if (!rq_.empty() && rq_.front().ready_at < next) {
          rq_.front().ready_at = next;
        }
      } else {
        ++r.beat;
        r.ready_at = next;
      }
    }
    if (p.aw_fire()) {
      aw_free_at_ = now + 1 + this->delay(2, aw_n_++);
      uint64_t a = p.awaddr & ~uint64_t(LINE - 1);
      if ((a >> 12) != ((a + uint64_t(LINE) * p.awlen) >> 12)) {
        ++stats_.errors;
      }
      awq_.push_back({a, p.awlen, 0, p.awid, 0});
    }
    if (p.w_fire()) {
      w_free_at_ = now + 1 + this->delay(3, w_n_++);
      auto& w = awq_.front();
      uint64_t a = w.addr + uint64_t(LINE) * w.beat;
      vis_.push_back({a, p.wdata, p.wstrb, now + cfg_.lat_vis});
      bool last = (w.beat == w.len);
      if (p.wlast != last) {
        ++stats_.errors;
      }
      if (last) {
        bq_.push_back({0, 0, 0, w.id, now + cfg_.lat_b + this->delay(4, b_n_++)});
        awq_.pop_front();
      } else {
        ++w.beat;
      }
    }
    if (p.b_fire()) {
      bq_.pop_front();
    }
    this->commit(now + 1);
  }

private:
  struct Burst {
    uint64_t addr;
    uint32_t len;
    uint32_t beat;
    uint32_t id;
    uint64_t ready_at;
  };
  struct PendingWrite {
    uint64_t addr;
    Line     data;
    uint64_t strb;
    uint64_t visible_at;
  };

  void commit(uint64_t now) {
    while (!vis_.empty() && vis_.front().visible_at <= now) {
      auto& v = vis_.front();
      for (int i = 0; i < LINE; ++i) {
        if ((v.strb >> i) & 1) {
          mem_.byte(v.addr + i) = v.data[i];
        }
      }
      vis_.pop_front();
    }
  }

  uint32_t delay(uint64_t chan, uint64_t n) const {
    if (cfg_.pat_pct == 0 || cfg_.pat_max == 0) {
      return 0;
    }
    uint64_t z = (uint64_t(cfg_.seed) << 32) ^ (chan << 56) ^ n;
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    return (uint32_t(z % 100) < cfg_.pat_pct) ? 1 + uint32_t((z >> 8) % cfg_.pat_max) : 0;
  }

  enum BrState { BR_IDLE, BR_ISSUE, BR_WAIT, BR_RESP };

  void bridge_drive(AxiPort& p) {
    p.awready = (bw_ == BR_IDLE);
    p.wready  = (bw_ == BR_ISSUE);
    p.bvalid  = (bw_ == BR_RESP);
    p.bid     = bw_id_;
    p.arready = (br_ == BR_IDLE);
    p.rvalid  = (br_ == BR_RESP);
    p.rdata   = br_data_;
    p.rlast   = (br_left_ == 0);
    p.rid     = br_id_;
  }

  void bridge_update(const AxiPort& p, uint64_t now) {
    BrState bw = bw_;
    bool issue_wr = (bw == BR_ISSUE) && p.wvalid;
    switch (bw) {
    case BR_IDLE:
      if (p.awvalid) {
        bw_addr_ = p.awaddr & ~uint64_t(LINE - 1);
        bw_left_ = p.awlen;
        bw_id_   = p.awid;
        bw_      = BR_ISSUE;
          if ((bw_addr_ >> 12) != ((bw_addr_ + uint64_t(LINE) * p.awlen) >> 12)) {
          ++stats_.errors;
        }
      }
      break;
    case BR_ISSUE:
      if (p.wvalid) {
        vis_.push_back({bw_addr_, p.wdata, p.wstrb, now + cfg_.lat_vis});
          if (p.wlast != (bw_left_ == 0)) {
          ++stats_.errors;
        }
        if (bw_left_ == 0) {
          bw_ = BR_RESP;
        } else {
          bw_addr_ += LINE;
          --bw_left_;
        }
      }
      break;
    default:
      if (p.bready) {
        bw_ = BR_IDLE;
      }
      break;
    }
    switch (br_) {
    case BR_IDLE:
      if (p.arvalid) {
        br_addr_ = p.araddr & ~uint64_t(LINE - 1);
        br_left_ = p.arlen;
        br_id_   = p.arid;
        br_      = BR_ISSUE;
          if ((br_addr_ >> 12) != ((br_addr_ + uint64_t(LINE) * p.arlen) >> 12)) {
          ++stats_.errors;
        }
      }
      break;
    case BR_ISSUE:
      if (!issue_wr) {
        br_rsp_at_ = now + cfg_.bridge_lat;
        br_ = BR_WAIT;
      }
      break;
    case BR_WAIT:
      if (now >= br_rsp_at_) {
        this->commit(now);
        br_data_ = mem_.line(br_addr_);
        br_ = BR_RESP;
      }
      break;
    case BR_RESP:
      if (p.rready) {
          if (br_left_ == 0) {
          br_ = BR_IDLE;
        } else {
          br_addr_ += LINE;
          --br_left_;
          br_ = BR_ISSUE;
        }
      }
      break;
    }
  }

  bool stall() {
    if (cfg_.stall_pct == 0) {
      return false;
    }
    rng_ = rng_ * 6364136223846793005ull + 1442695040888963407ull;
    return uint32_t(rng_ >> 33) % 100 < cfg_.stall_pct;
  }

  SparseMem& mem_;
  Config cfg_;
  uint64_t rng_;
  Stats stats_;
  std::deque<Burst> rq_;
  std::deque<Burst> awq_;
  std::deque<Burst> bq_;
  std::deque<PendingWrite> vis_;
  uint64_t ar_free_at_ = 0, aw_free_at_ = 0, w_free_at_ = 0;
  uint64_t ar_n_ = 0, r_n_ = 0, aw_n_ = 0, w_n_ = 0, b_n_ = 0;
  BrState  bw_ = BR_IDLE, br_ = BR_IDLE;
  uint64_t bw_addr_ = 0, br_addr_ = 0, br_rsp_at_ = 0;
  uint32_t bw_left_ = 0, br_left_ = 0, bw_id_ = 0, br_id_ = 0;
  Line     br_data_{};
  bool stall_ar_ = false;
  bool stall_r_  = false;
  bool stall_aw_ = false;
  bool stall_w_  = false;
};

} // namespace cpdma
