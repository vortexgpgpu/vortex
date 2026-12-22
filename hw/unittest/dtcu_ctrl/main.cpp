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

// Unit test of the DTCU control side: descriptor queue (VX_dtcu_req),
// descriptor decode (VX_dtcu_desc) and control unit (VX_dtcu_ctrl).
//
// The testbench plays every other block of the engine as a behavioral
// stand-in that honors the handshakes of the real block, with delays chosen
// short, long or at random:
//   - cores:  start requests, ticket responses;
//   - memory: descriptor reads (one line each) and done flag stores;
//   - loader: takes a load kick, needs cycles without ld_gate to issue lines,
//             cycles without opw_block to write operands and cycles without
//             accw_block to write C, then pulses ld_done;
//   - array:  fixed K-tile timing (ready when idle or in the last control
//             cycle, ktile_done 8 cycles after the last control cycle);
//   - store:  takes a store kick, holds st_rd_lock of its half, pulses st_done.
//
// Two independent references check the device:
//   1. Sequences and relations. The expected load, array and store kicks,
//      descriptor reads and done flags come from the output-tile walk of each
//      descriptor (decoded by a C++ reference). Every channel must carry
//      exactly that sequence; the relations between channels (a K tile is
//      loaded before it is computed, a tile is computed before it is stored,
//      blocks, locks, flag order, lookahead) are checked as invariants.
//   2. A cycle-exact model of the queue and of the control rules, stepped with
//      the same inputs: every output must match in every cycle.
// The argument +relations_only runs the first reference alone.

#include "VVX_dtcu_ctrl_top.h"
#include "VVX_dtcu_ctrl_top___024root.h"
#include <verilated.h>
#ifdef VCD_OUTPUT
#include <verilated_vcd_c.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <string>
#include <vector>

#ifndef ENGINE
#define ENGINE 0
#endif
#ifndef LOOKAHEAD
#define LOOKAHEAD 1
#endif
#ifndef DONE_LOAD_GATE
#define DONE_LOAD_GATE 0
#endif

#if ENGINE == 1
static const uint32_t TILE_M      = 64;  // cluster engine
static const uint32_t TILE_N_MAX  = 128;
static const uint32_t QUEUE_DEPTH = 8;
#else
static const uint32_t TILE_M      = 32;  // socket engine
static const uint32_t TILE_N_MAX  = 16;
static const uint32_t QUEUE_DEPTH = 2;
#endif
static const uint32_t SHAPE_N_MAX = TILE_N_MAX / 16;

static const uint32_t FMT_FP16 = 2; // VX_tcu_pkg::TCU_FP16_ID
static const uint32_t FMT_FP32 = 0; // VX_tcu_pkg::TCU_FP32_ID

static const uint32_t FLAG_ZERO_ACC = 1;
static const uint32_t FLAG_NO_TMA   = 2;

static const uint64_t NEVER    = ~0ull;
static const uint64_t WATCHDOG = 200000;

static uint64_t    timestamp   = 0;
static uint64_t    g_cycle     = 0;
static const char* g_case      = "";
static uint64_t    g_addr_mask = 0; // low DTCU_ADDR_W bits
static bool        g_use_model = true;

double sc_time_stamp() {
  return timestamp;
}

#define CHECK(x, ...)                                                             \
  do {                                                                            \
    if (!(x)) {                                                                   \
      std::printf("FAILED: %s (line %d, cycle %llu, case \"%s\"): ", #x, __LINE__, \
                  (unsigned long long)g_cycle, g_case);                           \
      std::printf(__VA_ARGS__);                                                   \
      std::printf("\n");                                                          \
      std::exit(1);                                                               \
    }                                                                             \
  } while (false)

// device output against the cycle model
#define SAME(field)                                                             \
  CHECK(o.field == m.field, "output %s: device %llu, model %llu", #field,       \
        (unsigned long long)o.field, (unsigned long long)m.field)

///////////////////////////////////////////////////////////////////////////////
// Descriptor: software view, line image, reference decode

struct SwDesc { // dtensor_desc_t (sw/common/dtcu_cfg.h)
  uint64_t ptrA = 0, ptrB = 0, ptrC = 0, ptrD = 0;
  uint32_t ldmA = 0, ldmB = 0, ldmC = 0, ldmD = 0;
  uint16_t M = 0, N = 0, K = 0;
  uint8_t  fmt_s = FMT_FP16, fmt_d = FMT_FP32, flags = 0, shape_n_size = 1;
  uint16_t shape_policy = 0;
  uint32_t done = 0;
};

typedef std::array<uint32_t, 16> Line; // word p = bytes 4p..4p+3, little endian

static Line to_line(const SwDesc& d) {
  Line w;
  w[0]  = uint32_t(d.ptrA); w[1] = uint32_t(d.ptrA >> 32);
  w[2]  = uint32_t(d.ptrB); w[3] = uint32_t(d.ptrB >> 32);
  w[4]  = uint32_t(d.ptrC); w[5] = uint32_t(d.ptrC >> 32);
  w[6]  = uint32_t(d.ptrD); w[7] = uint32_t(d.ptrD >> 32);
  w[8]  = d.ldmA; w[9] = d.ldmB; w[10] = d.ldmC; w[11] = d.ldmD;
  w[12] = uint32_t(d.M) | (uint32_t(d.N) << 16);
  w[13] = uint32_t(d.K) | (uint32_t(d.fmt_s) << 16) | (uint32_t(d.fmt_d) << 24);
  w[14] = uint32_t(d.flags) | (uint32_t(d.shape_n_size) << 8) | (uint32_t(d.shape_policy) << 16);
  w[15] = d.done;
  return w;
}

// what the engine keeps of a descriptor, and the error code
struct Dec {
  uint64_t ptrA = 0, ptrB = 0, ptrC = 0, ptrD = 0;
  uint32_t ldmA = 0, ldmB = 0, ldmC = 0, ldmD = 0;
  uint32_t M = 0, N = 0, K = 0;
  bool     zero_acc = false, no_tma = false;
  uint32_t tile_n = 0, k_last = 0, kw_last = 0;
  bool     k_odd = false;
  uint32_t err = 0;
};

// Descriptor checks in the order of their codes; the first failing one wins.
static Dec ref_decode(const Line& w, uint64_t addr) {
  const uint64_t pA = w[0] | (uint64_t(w[1]) << 32);
  const uint64_t pB = w[2] | (uint64_t(w[3]) << 32);
  const uint64_t pC = w[4] | (uint64_t(w[5]) << 32);
  const uint64_t pD = w[6] | (uint64_t(w[7]) << 32);
  const uint32_t fmt_s = (w[13] >> 16) & 0xff, fmt_d = w[13] >> 24;
  const uint32_t flags = w[14] & 0xff, sns = (w[14] >> 8) & 0xff, policy = w[14] >> 16;

  Dec d;
  d.ptrA = pA & g_addr_mask; d.ptrB = pB & g_addr_mask;
  d.ptrC = pC & g_addr_mask; d.ptrD = pD & g_addr_mask;
  d.ldmA = w[8]; d.ldmB = w[9]; d.ldmC = w[10]; d.ldmD = w[11];
  d.M = w[12] & 0xffff; d.N = w[12] >> 16; d.K = w[13] & 0xffff;
  d.zero_acc = (flags & FLAG_ZERO_ACC) != 0;
  d.no_tma   = (flags & FLAG_NO_TMA) != 0;
  d.tile_n   = (sns & 15) * 16;
  d.k_last   = ((d.K - 1) & 0xffff) >> 4;
  d.kw_last  = (((d.K - 1) & 15) >> 1) + 1;
  d.k_odd    = (d.K & 1) != 0;

  if (addr & 63) {
    d.err = 1; // descriptor not line aligned
  } else if (d.M == 0 || d.N == 0 || d.K == 0) {
    d.err = 2;
  } else if (flags & ~(FLAG_ZERO_ACC | FLAG_NO_TMA)) {
    d.err = 3;
  } else if (sns == 0 || sns > SHAPE_N_MAX) {
    d.err = 4;
  } else if (policy != 0) {
    d.err = 5;
  } else if (fmt_s != FMT_FP16 || fmt_d != FMT_FP32) {
    d.err = 6;
  } else if ((pA & 3) || (pB & 3) || (pD & 3) || (d.ldmA & 1) || (d.ldmB & 1) || (!d.zero_acc && (pC & 3))) {
    d.err = 7;
  } else if (d.M > 1 && d.ldmD < d.N) {
    d.err = 8;
  }
  return d;
}

// Output-tile walk: columns inner, rows outer; ragged edges are clamped.
struct TileRef {
  uint32_t m0, n0, mv, nv;
};

static std::vector<TileRef> ref_tiles(const Dec& d) {
  std::vector<TileRef> t;
  for (uint32_t m0 = 0; m0 < d.M; m0 += TILE_M) {
    for (uint32_t n0 = 0; n0 < d.N; n0 += d.tile_n) {
      t.push_back({m0, n0, std::min(TILE_M, d.M - m0), std::min(d.tile_n, d.N - n0)});
    }
  }
  return t;
}

// K tiles hold 16 fp16 elements in 8 words; the last one may be shorter.
static uint32_t ref_num_k(const Dec& d) { return (d.K + 15) / 16; }
static uint32_t ref_k_valid(const Dec& d, uint32_t k) {
  const uint32_t left = d.K - 16 * k;
  return (left >= 16) ? 8 : (left + 1) / 2;
}
static bool ref_k_partial(const Dec& d, uint32_t k) {
  const uint32_t left = d.K - 16 * k;
  return left < 16 && (left & 1);
}

static uint32_t ktile_span(uint32_t tile_n) { // control cycles of one K tile
#if ENGINE == 1
  return 8 * tile_n;
#else
  (void)tile_n;
  return 256;
#endif
}

///////////////////////////////////////////////////////////////////////////////
// Kicks and the port bundle shared by the device sampler and the cycle model

struct LdKick {
  bool     buf = 0, half = 0, first_k = 0, zero_acc = 0;
  uint64_t ptrA = 0, ptrB = 0, ptrC = 0;
  uint32_t ldmA = 0, ldmB = 0, ldmC = 0;
  uint32_t m0 = 0, n0 = 0, k_idx = 0, m_valid = 0, n_valid = 0, k_valid = 0;
  bool     k_partial = 0;
};

struct ArrKick {
  bool     buf = 0, half = 0, first_k = 0, zero_acc = 0;
  uint32_t fmt_s = 0, tile_n = 0, m_valid = 0, n_valid = 0, k_valid = 0;
};

struct StKick {
  bool     half = 0;
  uint64_t ptrD = 0;
  uint32_t ldmD = 0, m0 = 0, n0 = 0, m_valid = 0, n_valid = 0;
};

struct In {
  bool        start_req_valid = 0;
  uint64_t    start_req_addr = 0;
  uint32_t    start_req_tag = 0;
  bool        start_rsp_ready = 0;
  bool        dr_ready = 0, dr_rsp_valid = 0;
  const Line* line = nullptr; // on the decode input when dr_rsp_valid
  bool        df_ready = 0;
  bool        ld_ready = 0, ld_done = 0;
  bool        arr_start_ready = 0, arr_ktile_done = 0;
  bool        st_ready = 0, st_done = 0;
  bool        lock[2] = {0, 0};
};

struct Out {
  bool     start_req_ready = 0, start_rsp_valid = 0;
  uint32_t start_rsp_ticket = 0, start_rsp_tag = 0;
  bool     q_valid = 0, q_pop = 0;
  uint64_t q_addr = 0;
  bool     dr_valid = 0;
  uint64_t dr_line = 0, dd_addr = 0;
  bool     df_valid = 0;
  uint64_t df_addr = 0;
  uint32_t df_value = 0;
  bool     ld_valid = 0;
  LdKick   ld;
  bool     ld_gate = 0, opw_block = 0, accw_block = 0;
  bool     arr_valid = 0;
  ArrKick  arr;
  bool     st_valid = 0;
  StKick   st;
  bool     ctrl_busy = 0, ev_desc_wait = 0, ev_k0_lock_wait = 0;
};

///////////////////////////////////////////////////////////////////////////////
// Cycle model of the queue and of the control rules. tick() gives the outputs
// of the current cycle and prepares the next state; commit() is the clock edge.

enum { S_IDLE, S_DESC_REQ, S_DESC_WAIT, S_TILE_LOAD, S_COMPUTE, S_TILE_STORE, S_STORE_BLOCK, S_FINAL, S_DONE_WAIT };
enum { N_NONE, N_REQ, N_WAIT, N_READY };

// how often the interesting situations occurred (model state mirrors the device)
struct Cov {
  uint64_t b2b = 0;             // K tile kicked while its predecessor is still in the array
  uint64_t fetch_on_empty = 0;  // NO_TMA: K tile fetched once the array is empty
  uint64_t ahead_tile = 0;      // first K tile of the next output tile fetched ahead
  uint64_t ahead_desc = 0;      // first K tile of the next descriptor fetched ahead
  uint64_t read_ahead = 0;      // next descriptor taken out of the queue during the last tile
  uint64_t lk_next_tile = 0;    // first K tile fetched only at the tile switch
  uint64_t store_block = 0;     // cycles waiting for a NO_TMA store
  uint64_t adopt_prefetched = 0, adopt_plain = 0, adopt_invalid = 0;
  uint64_t final_desc_wait = 0; // last store finished, descriptor read ahead not yet adoptable
  uint64_t adopt_wait_flag = 0; // adoption held by an older pending flag
  uint64_t store_held_flag = 0; // store handoff held only by a pending older flag
  uint64_t store_under_flag = 0; // store handed off while a flag is pending (load gate build)
  uint64_t fresh_from_done_wait = 0;
  uint64_t retire_unarmed = 0;  // descriptor retired while its last store still runs
  uint64_t rejects = 0, accepts = 0;
  uint64_t err[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}; // descriptors decoded per error code
  uint64_t no_tma = 0, zero_acc = 0;
};

class Model {
public:
  struct Regs {
    int      state = S_IDLE;
    uint64_t cur_addr = 0;
    Dec      cur;
    uint32_t m0 = 0, n0 = 0;
    bool     cb = 0, half = 0;
    uint32_t arr_k = 0;
    int      infl = 0;
    bool     rdy[2] = {0, 0}, act[2] = {0, 0};
    bool     lk_valid = 0;
    LdKick   lk;
    bool     ld_busy = 0, ld_buf = 0, ld_half = 0;
    bool     st_busy = 0;
    bool     k0_issued = 0, k0_buf = 0;
    int      nd_state = N_NONE;
    uint64_t nd_addr = 0;
    Dec      nd;
    bool     dp_valid = 0, dp_armed = 0;
    uint64_t dp_addr = 0;
    uint32_t dp_value = 0;
    // queue side
    uint32_t ticket = 1;
    bool     rsp_valid = 0;
    uint32_t rsp_ticket = 0, rsp_tag = 0;
  };

  Regs r;
  std::deque<uint64_t> q;
  Cov cov;

  void reset() {
    r = Regs();
    q.clear();
  }

  bool idle() const {
    return r.state == S_IDLE && r.nd_state == N_NONE && q.empty() && !r.dp_valid && !r.lk_valid && !r.ld_busy
        && !r.st_busy && !r.k0_issued && !r.rdy[0] && !r.rdy[1] && !r.act[0] && !r.act[1] && r.infl == 0 && !r.rsp_valid;
  }

  void tick(const In& in, Out& o) {
    n_ = r;
    q_pop_ = false;
    q_push_ = false;
    lk_written_ = false;

    // ---- queue and tickets
    o.start_req_ready  = !r.rsp_valid || in.start_rsp_ready;
    o.start_rsp_valid  = r.rsp_valid;
    o.start_rsp_ticket = r.rsp_ticket;
    o.start_rsp_tag    = r.rsp_tag;
    o.q_valid = !q.empty();
    o.q_addr  = q.empty() ? 0 : q.front();
    if (in.start_req_valid && o.start_req_ready) {
      n_.rsp_valid = true;
      n_.rsp_tag   = in.start_req_tag;
      if (q.size() >= QUEUE_DEPTH) { // full at the start of the cycle
        n_.rsp_ticket = 0;
        ++cov.rejects;
      } else {
        n_.rsp_ticket = r.ticket;
        n_.ticket     = (r.ticket == 0xffffffffu) ? 1 : r.ticket + 1;
        q_push_       = true;
        q_push_addr_  = in.start_req_addr;
        ++cov.accepts;
      }
    } else if (in.start_rsp_ready) {
      n_.rsp_valid = false;
    }

    // ---- geometry of the current output tile (meaningful in the tile states)
    const bool tile_state = (r.state == S_TILE_LOAD || r.state == S_COMPUTE || r.state == S_TILE_STORE || r.state == S_STORE_BLOCK);
    bool has_next = false;
    uint32_t mv = 0, nv = 0, nm0 = 0, nn0 = 0;
    if (tile_state) {
      const bool last_n = (r.n0 + r.cur.tile_n >= r.cur.N);
      const bool last_m = (r.m0 + TILE_M >= r.cur.M);
      has_next = !(last_m && last_n);
      nm0 = last_n ? r.m0 + TILE_M : r.m0;
      nn0 = last_n ? 0 : r.n0 + r.cur.tile_n;
      mv = std::min(TILE_M, r.cur.M - r.m0);
      nv = std::min(r.cur.tile_n, r.cur.N - r.n0);
    }
    const bool no_tma = tile_state && r.cur.no_tma;

    // ---- outputs
    o.ld_gate    = (DONE_LOAD_GATE != 0) && r.dp_valid;
    o.opw_block  = r.act[r.ld_buf];
    o.accw_block = in.lock[r.ld_half];
    o.df_valid   = r.dp_valid && r.dp_armed;
    o.df_addr    = r.dp_addr;
    o.df_value   = r.dp_value;
    const bool dr_main = (r.state == S_DESC_REQ), dr_nd = (r.nd_state == N_REQ);
    CHECK(!(dr_main && dr_nd), "model: two descriptor read requests");
    o.dr_valid = dr_main || dr_nd;
    o.dr_line  = (dr_nd ? r.nd_addr : r.cur_addr) >> 6;
    o.dd_addr  = (r.nd_state == N_WAIT) ? r.nd_addr : r.cur_addr;

    o.arr_valid = false;
    o.ev_k0_lock_wait = false;
    uint32_t kick_k = 0;
    if (r.state == S_TILE_LOAD) {
      o.arr_valid       = r.rdy[r.cb] && !in.lock[r.half];
      o.ev_k0_lock_wait = r.rdy[r.cb] && in.lock[r.half];
      o.arr.buf = r.cb; o.arr.first_k = true; kick_k = 0;
    } else if (r.state == S_COMPUTE) {
      o.arr_valid = (r.arr_k != r.cur.k_last) && r.rdy[!r.cb];
      o.arr.buf = !r.cb; o.arr.first_k = false; kick_k = r.arr_k + 1;
    }
    o.arr.half = r.half;
    o.arr.zero_acc = r.cur.zero_acc;
    o.arr.fmt_s = FMT_FP16;
    o.arr.tile_n = r.cur.tile_n;
    o.arr.m_valid = mv; o.arr.n_valid = nv;
    o.arr.k_valid = (kick_k == r.cur.k_last) ? r.cur.kw_last : 8;
    const bool arr_fire = o.arr_valid && in.arr_start_ready;

    o.st_valid = (r.state == S_TILE_STORE) && !r.st_busy && !((DONE_LOAD_GATE == 0) && r.dp_valid);
    o.st.half = r.half; o.st.ptrD = r.cur.ptrD; o.st.ldmD = r.cur.ldmD;
    o.st.m0 = r.m0; o.st.n0 = r.n0; o.st.m_valid = mv; o.st.n_valid = nv;
    const bool st_fire = o.st_valid && in.st_ready;

    o.ld_valid = r.lk_valid;
    o.ld = r.lk;
    const bool ld_fire = r.lk_valid && in.ld_ready;
    const bool df_fire = o.df_valid && in.df_ready;

    o.ctrl_busy = (r.state != S_IDLE) || o.q_valid || r.dp_valid;
    o.ev_desc_wait = (r.state == S_DESC_REQ) || (r.state == S_DESC_WAIT && !in.dr_rsp_valid);
    o.q_pop = false;

    // ---- next state
    bool rdy_set[2] = {0, 0}, act_set[2] = {0, 0}, act_clr[2] = {0, 0};
    rdy_clr_[0] = rdy_clr_[1] = false;

    if (ld_fire) {
      n_.lk_valid = false;
      n_.ld_buf   = r.lk.buf;
      n_.ld_half  = r.lk.half;
    }
    if (in.ld_done) {
      CHECK(r.ld_busy && !r.lk_valid, "model: ld_done without a load in progress");
      rdy_set[r.ld_buf] = true;
      n_.ld_busy = false;
    }
    if (st_fire) {
      n_.st_busy = true;
      if (r.dp_valid) {
        ++cov.store_under_flag;
      }
    }
    if (in.st_done) {
      CHECK(r.st_busy, "model: st_done without a store in progress");
      n_.st_busy = false;
    }
    if (r.state == S_TILE_STORE && !r.st_busy && r.dp_valid && DONE_LOAD_GATE == 0) {
      ++cov.store_held_flag;
    }

    if (r.dp_valid) {
      n_.dp_armed = r.dp_armed || !r.st_busy;
      if (df_fire) {
        n_.dp_valid = false;
      }
    }

    Dec dd;
    if (in.dr_rsp_valid) {
      CHECK(in.line != nullptr, "model: descriptor response without a line");
      dd = ref_decode(*in.line, o.dd_addr);
      CHECK((r.state == S_DESC_WAIT) != (r.nd_state == N_WAIT), "model: descriptor response without exactly one read outstanding");
      ++cov.err[dd.err];
      if (dd.err == 0 && dd.no_tma) {
        ++cov.no_tma;
      }
      if (dd.err == 0 && dd.zero_acc) {
        ++cov.zero_acc;
      }
    }

    switch (r.state) {
    case S_IDLE:
      if (o.q_valid) {
        start_from_queue(o);
      }
      break;
    case S_DESC_REQ:
      if (in.dr_ready) {
        n_.state = S_DESC_WAIT;
      }
      break;
    case S_DESC_WAIT:
      if (in.dr_rsp_valid) {
        n_.cur = dd;
        if (dd.err == 0) {
          n_.m0 = 0; n_.n0 = 0;
          write_lk(dd, 0, 0, 0, r.cb, r.half);
          n_.state = S_TILE_LOAD;
        } else {
          n_.state = S_FINAL;
        }
      }
      break;
    case S_TILE_LOAD:
      if (arr_fire) {
        rdy_clr_[r.cb] = true; act_set[r.cb] = true;
        CHECK(r.infl == 0, "model: first K tile kicked with K tiles in the array");
        n_.arr_k = 0;
        n_.infl  = 1;
        if (!no_tma && r.cur.k_last != 0) {
          write_lk(r.cur, r.m0, r.n0, 1, !r.cb, r.half);
        }
        n_.state = S_COMPUTE;
      }
      break;
    case S_COMPUTE: {
      int infl = r.infl;
      if (arr_fire) { // next K tile; its successor goes to the buffer this kick leaves
        CHECK(r.infl < 2, "model: third K tile kicked into the array");
        if (r.infl == 1) {
          ++cov.b2b;
        }
        rdy_clr_[!r.cb] = true; act_set[!r.cb] = true;
        n_.cb = !r.cb;
        n_.arr_k = r.arr_k + 1;
        ++infl;
        if (!no_tma && r.arr_k + 1 != r.cur.k_last) {
          write_lk(r.cur, r.m0, r.n0, r.arr_k + 2, r.cb, r.half);
        }
      }
      if (in.arr_ktile_done) { // the oldest K tile leaves
        CHECK(r.infl == 1 || r.infl == 2, "model: ktile_done without a K tile in the array");
        act_clr[(r.infl == 2) ? !r.cb : r.cb] = true;
        --infl;
      }
      n_.infl = infl;
      // NO_TMA: fetch the next K tile only when the array is empty
      if (no_tma && r.arr_k != r.cur.k_last && r.infl == 0 && !r.rdy[!r.cb] && !r.ld_busy) {
        write_lk(r.cur, r.m0, r.n0, r.arr_k + 1, !r.cb, r.half);
        ++cov.fetch_on_empty;
      }
      const bool nd_usable = (r.nd_state == N_READY) && (r.nd.err == 0);
      // last K tile in the array: fetch the first K tile of the next tile or descriptor
      if (!no_tma && r.arr_k == r.cur.k_last && !r.k0_issued && !r.ld_busy && (has_next || nd_usable)) {
        if (has_next) {
          write_lk(r.cur, nm0, nn0, 0, !r.cb, !r.half);
          ++cov.ahead_tile;
        } else {
          write_lk(r.nd, 0, 0, 0, !r.cb, !r.half);
          ++cov.ahead_desc;
        }
        n_.k0_issued = true;
        n_.k0_buf    = !r.cb;
      }
      // last output tile: take the next descriptor out of the queue and read it
      if (LOOKAHEAD != 0 && !no_tma && !has_next && r.nd_state == N_NONE && o.q_valid) {
        o.q_pop = true; q_pop_ = true;
        n_.nd_addr  = q.front();
        n_.nd_state = N_REQ;
        ++cov.read_ahead;
      }
      if (in.arr_ktile_done && r.arr_k == r.cur.k_last && r.infl == 1) {
        n_.state = S_TILE_STORE;
      }
      break;
    }
    case S_TILE_STORE:
      if (st_fire) {
        if (no_tma) {
          n_.state = S_STORE_BLOCK;
        } else {
          next_tile(has_next, nm0, nn0);
        }
      }
      break;
    case S_STORE_BLOCK:
      if (!r.st_busy) {
        next_tile(has_next, nm0, nn0);
      } else {
        ++cov.store_block;
      }
      break;
    case S_FINAL:
      if (r.nd_state == N_READY && !r.dp_valid) { // retire, continue with the descriptor read ahead
        retire();
        n_.cur_addr = r.nd_addr;
        n_.cur      = r.nd;
        n_.nd_state = N_NONE;
        n_.half     = !r.half;
        n_.m0 = 0; n_.n0 = 0;
        if (r.nd.err != 0) {
          n_.state = S_FINAL;
          ++cov.adopt_invalid;
        } else if (r.k0_issued) {
          n_.cb = r.k0_buf;
          n_.k0_issued = false;
          n_.state = S_TILE_LOAD;
          ++cov.adopt_prefetched;
        } else {
          write_lk(r.nd, 0, 0, 0, r.cb, !r.half);
          n_.state = S_TILE_LOAD;
          ++cov.adopt_plain;
        }
      } else if (r.st_busy) { // the last store still runs
        if (r.nd_state == N_READY) {
          ++cov.adopt_wait_flag;
        }
      } else if (r.nd_state != N_NONE) { // descriptor read outstanding, or an older flag pending
        o.ev_desc_wait = true;
        ++cov.final_desc_wait;
        if (r.nd_state == N_READY) {
          ++cov.adopt_wait_flag;
        }
      } else if (!r.dp_valid) { // retire; the next descriptor starts from the queue
        retire();
        n_.state = S_DONE_WAIT;
      }
      break;
    case S_DONE_WAIT:
      if (!r.dp_valid) {
        if (o.q_valid) {
          start_from_queue(o);
          ++cov.fresh_from_done_wait;
        } else {
          n_.state = S_IDLE;
        }
      }
      break;
    }

    // next-descriptor machine, every cycle
    if (r.nd_state == N_REQ) {
      if (in.dr_ready) {
        n_.nd_state = N_WAIT;
      }
    } else if (r.nd_state == N_WAIT) {
      if (in.dr_rsp_valid) {
        n_.nd = dd;
        n_.nd_state = N_READY;
      }
    }

    for (int b = 0; b < 2; ++b) {
      CHECK(!(rdy_set[b] && rdy_clr_[b]), "model: rdy[%d] set and cleared in one cycle", b);
      CHECK(!(act_set[b] && act_clr[b]), "model: act[%d] set and cleared in one cycle", b);
      n_.rdy[b] = (r.rdy[b] || rdy_set[b]) && !rdy_clr_[b];
      n_.act[b] = (r.act[b] || act_set[b]) && !act_clr[b];
      CHECK(!(n_.rdy[b] && n_.act[b]), "model: buffer %d both loaded and in the array", b);
    }
  }

  void commit() {
    r = n_;
    if (q_pop_) {
      q.pop_front();
    }
    if (q_push_) {
      q.push_back(q_push_addr_);
    }
  }

private:
  Regs     n_;
  bool     q_pop_ = false, q_push_ = false, lk_written_ = false;
  uint64_t q_push_addr_ = 0;
  bool     rdy_clr_[2] = {0, 0};

  void start_from_queue(Out& o) {
    o.q_pop = true; q_pop_ = true;
    n_.cur_addr = q.front();
    n_.cb = 0; n_.half = 0;
    n_.state = S_DESC_REQ;
  }

  void write_lk(const Dec& d, uint32_t m0, uint32_t n0, uint32_t k, bool buf, bool half) {
    CHECK(!r.ld_busy && !r.lk_valid && !lk_written_, "model: load kick written while the load channel is in use");
    CHECK(!r.rdy[buf], "model: load kick targets a loaded buffer");
    lk_written_ = true;
    LdKick& lk = n_.lk;
    lk.buf = buf; lk.half = half;
    lk.first_k = (k == 0);
    lk.zero_acc = d.zero_acc;
    lk.ptrA = d.ptrA; lk.ptrB = d.ptrB; lk.ptrC = d.ptrC;
    lk.ldmA = d.ldmA; lk.ldmB = d.ldmB; lk.ldmC = d.ldmC;
    lk.m0 = m0; lk.n0 = n0; lk.k_idx = k;
    lk.m_valid = std::min(TILE_M, d.M - m0);
    lk.n_valid = std::min(d.tile_n, d.N - n0);
    lk.k_valid = (k == d.k_last) ? d.kw_last : 8;
    lk.k_partial = (k == d.k_last) && d.k_odd;
    n_.lk_valid = true;
    n_.ld_busy  = true;
    rdy_clr_[buf] = true;
  }

  void retire() {
    CHECK(!r.dp_valid, "model: retire while a done flag is pending");
    n_.dp_valid = true;
    n_.dp_armed = !r.st_busy;
    n_.dp_addr  = ((r.cur_addr + 60) & ~3ull) & g_addr_mask;
    n_.dp_value = (r.cur.err != 0) ? (0x80000000u | r.cur.err) : 1;
    if (r.st_busy) {
      ++cov.retire_unarmed;
    }
  }

  void next_tile(bool has_next, uint32_t nm0, uint32_t nn0) {
    if (has_next) {
      n_.m0 = nm0; n_.n0 = nn0;
      n_.half = !r.half;
      if (r.k0_issued) {
        n_.cb = r.k0_buf;
        n_.k0_issued = false;
      } else {
        write_lk(r.cur, nm0, nn0, 0, r.cb, !r.half);
        ++cov.lk_next_tile;
      }
      n_.state = S_TILE_LOAD;
    } else {
      n_.state = S_FINAL;
    }
  }
};

///////////////////////////////////////////////////////////////////////////////
// Test cases

// Delays of the stand-ins. "pct" values are percent of the K-tile time of the
// descriptor a kick belongs to, so one profile fits both engines.
struct Profile {
  int port_ready_pct = 100;             // chance per cycle that the memory port accepts
  int dr_lat_min = 1, dr_lat_max = 1;   // descriptor read latency, cycles
  int dr_lat_pct = 0;                   // plus this much of a K tile
  int rsp_ready_pct = 100;              // chance per cycle that the core takes a ticket
  // loader: issue cycles (not under ld_gate), then operand write cycles (not
  // under opw_block) and C write cycles (not under accw_block)
  int ld_issue_min = 1, ld_issue_max = 1;
  int ld_op_min = 1, ld_op_max = 1, ld_op_pct_min = 0, ld_op_pct_max = 0;
  int ld_c_min = 1, ld_c_max = 1, ld_c_pct_min = 0, ld_c_pct_max = 0;
  int ld_tail_min = 0, ld_tail_max = 0;
  // store: cycles the half stays locked, then cycles until st_done
  int st_lock_min = 1, st_lock_max = 1, st_lock_pct_min = 0, st_lock_pct_max = 0;
  int st_post_min = 1, st_post_max = 1, st_post_pct_min = 0, st_post_pct_max = 0;
  int st_late_pct = 0;                  // chance that the lock outlives st_done (no real store does)
  int st_late_min = 1, st_late_max = 1, st_late_pct_min = 0, st_late_pct_max = 0;
  // let independent events fall into the same cycle when they can
  bool align_ld_kdone = false; // ld_done with a ktile_done
  bool align_st_kdone = false; // st_done with the ktile_done of a tile's last K tile
  bool align_dr_st    = false; // descriptor response with st_done
};

enum Ev {
  EV_BEGIN,          // start of the case
  EV_PREV_START,     // transfer of the previous start request
  EV_START,          // transfer of the start request of descriptor `ref`
  EV_DR_XFER,        // its descriptor read transferred
  EV_ARR_FIRST,      // its first array kick
  EV_ARR_LAST_TILE,  // first array kick of its last output tile
  EV_LAST_KDONE,     // last ktile_done of its last output tile (known when that K tile is kicked)
  EV_LAST_ST_KICK,   // store kick of its last output tile
  EV_LAST_ST_DONE,   // st_done of that store
  EV_DF_VALID,       // its done flag requested
  EV_DF_XFER,        // its done flag transferred
  EV_COUNT
};

struct StartPlan {
  int     desc = 0;            // index into Case::descs
  Ev      ev = EV_PREV_START;  // the request is raised `delay` cycles after this event ...
  int     ref = -1;            // ... of this descriptor
  int64_t delay = 0;
  int     expect = -1;         // 1 must be accepted, 0 must be rejected, -1 either
};

struct DescIn {
  uint64_t addr = 0;
  Line     line;
};

struct Case {
  std::string            name;
  std::vector<DescIn>    descs;
  std::vector<StartPlan> starts;
  Profile                prof;
  uint32_t               seed = 1;
};

// per-descriptor record of a running case
struct DescRec {
  uint64_t addr = 0;
  Line     line;
  Dec      dec;
  bool     valid = false;       // dec.err == 0
  std::vector<TileRef> tiles;
  uint32_t nk = 0;
  uint32_t span = 0;            // K-tile time
  bool     accepted = false, rejected = false;
  uint32_t ticket = 0;
  int      pos = -1;            // position among the accepted descriptors
  bool     adopted = false;     // read ahead of its predecessor's flag
  int      k_first = -1, t_first = -1; // first K-tile / tile record
  uint64_t ev[EV_COUNT];
  uint64_t c_dr_req = NEVER, c_dr_rsp = NEVER;
  uint32_t flags_written = 0;
  DescRec() { for (auto& e : ev) e = NEVER; }
};

struct KRec { // one K tile of one output tile
  int      desc = 0;
  uint32_t tile = 0, k = 0;
  bool     last_k = false, last_tile = false;
  int      trec = 0;
  bool     buf = 0, half = 0;
  uint64_t c_ld = NEVER, c_ld_done = NEVER, c_arr = NEVER, c_kdone = NEVER;
};

struct TRec { // one output tile
  int      desc = 0;
  uint32_t tile = 0;
  bool     last_tile = false;
  int      k0 = 0; // record of its K tile 0
  uint64_t c_st = NEVER, c_st_done = NEVER;
};

///////////////////////////////////////////////////////////////////////////////

class Bench {
public:
  Bench() : rng_(1) {
    dut_ = new VVX_dtcu_ctrl_top();
  #ifdef VCD_OUTPUT
    Verilated::traceEverOn(true);
    tfp_ = new VerilatedVcdC();
    dut_->trace(tfp_, 99);
    tfp_->open("trace.vcd");
  #endif
    dut_->clk = 0;
    this->idle_inputs();
    dut_->eval();
    g_addr_mask = (dut_->cfg_addr_width >= 64) ? ~0ull : ((1ull << dut_->cfg_addr_width) - 1);
    this->reset();
  }

  ~Bench() {
  #ifdef VCD_OUTPUT
    tfp_->close();
    delete tfp_;
  #endif
    dut_->final();
    delete dut_;
  }

  uint64_t cycle() const { return cycle_; }
  Cov& cov() { return model_.cov; }
  const std::vector<DescRec>& recs() const { return recs_; }

  // counters of the checker itself
  uint64_t n_opw_eff = 0;       // cycles an operand write waited for opw_block
  uint64_t n_accw_eff = 0;      // cycles a C write waited for accw_block
  uint64_t n_gate_eff = 0;      // cycles a line issue waited for ld_gate
  uint64_t n_k0_lock_wait = 0;  // cycles with ev_k0_lock_wait
  uint64_t n_ld_kdone = 0;      // ld_done and ktile_done in the same cycle
  uint64_t n_st_kdone = 0;      // st_done and the ktile_done of the next tile's last K tile
  uint64_t n_dr_st = 0;         // descriptor response and st_done
  uint64_t n_desc_wait = 0;     // cycles with ev_desc_wait
  uint64_t n_lookahead = 0;     // descriptors read ahead
  uint64_t n_cases = 0;

  void reset() {
    this->idle_inputs();
    dut_->reset = 1;
    for (int i = 0; i < 4; ++i) {
      this->clock();
    }
    dut_->reset = 0;
    model_.reset();
    exp_ticket_ = 1;
    agu_ = Agu();
    st_ = Store();
    kts_.clear();
    rd_ = Read();
    rsp_pending_ = false;
    start_active_ = false;
    have_prev_ = false;
    rdy_true_[0] = rdy_true_[1] = act_true_[0] = act_true_[1] = false;
  }

  // Set the ticket counter of the device (and of the references) while idle:
  // the only way to reach the wrap of a 32-bit counter in a test.
  void poke_ticket(uint32_t value) {
    CHECK(this->regs_idle(), "ticket poke while busy");
    dut_->rootp->VX_dtcu_ctrl_top__DOT__req__DOT__ticket_r = value;
    model_.r.ticket = value;
    exp_ticket_ = value;
  }

  void run_case(const Case& cs) {
    this->begin_case(cs);
    uint64_t idle_cycles = 0;
    while (true) {
      this->step();
      const bool all_started = (start_pos_ == cs_->starts.size()) && !start_active_ && !rsp_pending_;
      const bool quiet = all_started && (next_flag_ == accepted_.size()) && !prev_.ctrl_busy && !agu_.busy
                      && !st_.busy && kts_.empty() && !rd_.pending
                      && !st_.lock(0, cycle_) && !st_.lock(1, cycle_);
      idle_cycles = quiet ? idle_cycles + 1 : 0;
      if (idle_cycles >= 4) {
        break;
      }
      CHECK(cycle_ - last_event_ < WATCHDOG, "no event for %llu cycles (hang)", (unsigned long long)WATCHDOG);
    }
    this->end_case();
  }

  // Start a case and abandon it after `cycles` cycles with a reset.
  void run_case_then_reset(const Case& cs, uint64_t cycles) {
    this->begin_case(cs);
    for (uint64_t i = 0; i < cycles; ++i) {
      this->step();
    }
    this->reset();
    // after reset the device is idle and silent
    for (int i = 0; i < 4; ++i) {
      this->idle_inputs();
      dut_->eval();
      CHECK(!dut_->ctrl_busy && !dut_->dr_valid && !dut_->df_valid && !dut_->ld_valid && !dut_->arr_start_valid
            && !dut_->st_valid && !dut_->start_rsp_valid && !dut_->q_valid && dut_->start_req_ready,
            "device not idle after reset");
      this->clock();
    }
    cs_ = nullptr;
    g_case = "";
    ++n_cases;
  }

  // Combinational sweep of the decoder with `count` random lines while the
  // control unit is idle (nothing is sampled without dr_rsp_valid). Returns
  // how often each error code came out.
  void decode_sweep(uint32_t count, uint32_t seed, uint64_t hits[9]) {
    g_case = "decode sweep";
    CHECK(this->regs_idle(), "decode sweep while busy");
    std::mt19937 rng(seed);
    this->idle_inputs();
    for (uint32_t i = 0; i < count; ++i) {
      const Line w = this->random_line(rng);
      for (int p = 0; p < 16; ++p) {
        dut_->dr_rsp_data[p] = w[p];
      }
      dut_->eval();
      const Dec e = ref_decode(w, dut_->dd_addr);
      CHECK(dut_->dd_err == e.err, "line %u: error code %u, expected %u", i, (unsigned)dut_->dd_err, e.err);
      if (e.err == 0) {
        this->check_decode(e);
      }
      ++hits[e.err];
    }
    g_case = "";
  }

  uint64_t last_dd_addr() {
    dut_->eval();
    return dut_->dd_addr;
  }

private:
  ///////////////////////////////////////////////////////////////////////////
  // stand-ins

  struct Agu { // loader
    bool     busy = false;
    int      krec = -1;
    uint64_t t_kick = 0;
    int      issue_left = 0, op_left = 0, c_left = 0, tail_left = 0;
    bool work_done() const { return issue_left == 0 && op_left == 0 && c_left == 0 && tail_left == 0; }
  };

  struct KT { // K tile in the array
    uint64_t T = 0;      // cycle of the kick transfer
    uint32_t span = 0;   // control cycles T+1 .. T+span, ktile_done in T+span+8
    int      krec = -1;
    bool     last = false;
  };

  struct Store {
    bool     busy = false;
    int      trec = -1;
    bool     half = 0;
    uint64_t done_at = 0;       // earliest cycle of st_done
    bool     late = false;      // the lock outlives st_done
    uint64_t late_extra = 0;
    uint64_t lock_from[2] = {NEVER, NEVER}, lock_to[2] = {0, 0};
    bool lock(int h, uint64_t c) const { return lock_from[h] != NEVER && c >= lock_from[h] && c <= lock_to[h]; }
  };

  struct Read { // outstanding descriptor read
    bool     pending = false;
    int      desc = -1;
    uint64_t due = 0;
  };

  int rnd(int lo, int hi) { // inclusive
    if (hi <= lo) {
      return lo;
    }
    return lo + int(rng_() % uint32_t(hi - lo + 1));
  }
  bool chance(int pct) { return (pct >= 100) || (pct > 0 && int(rng_() % 100) < pct); }

  bool arr_ready(uint64_t c) const {
    for (const KT& k : kts_) {
      if (c >= k.T + 1 && c <= k.T + k.span) {
        return c == k.T + k.span;
      }
    }
    return true;
  }
  int arr_done(uint64_t c) const {
    for (size_t i = 0; i < kts_.size(); ++i) {
      if (kts_[i].T + kts_[i].span + 8 == c) {
        return int(i);
      }
    }
    return -1;
  }
  bool arr_has_last() const {
    for (const KT& k : kts_) {
      if (k.last) {
        return true;
      }
    }
    return false;
  }

  ///////////////////////////////////////////////////////////////////////////

  // The control registers themselves, read below the ports: both state
  // machines idle, no buffer loaded or in the array, no worker busy, no kick
  // and no flag pending.
  bool regs_idle() const {
    const auto* r = dut_->rootp;
    return r->VX_dtcu_ctrl_top__DOT__ctrl__DOT__state == 0 && r->VX_dtcu_ctrl_top__DOT__ctrl__DOT__nd_state == 0
        && r->VX_dtcu_ctrl_top__DOT__ctrl__DOT__rdy == 0 && r->VX_dtcu_ctrl_top__DOT__ctrl__DOT__act == 0
        && r->VX_dtcu_ctrl_top__DOT__ctrl__DOT__infl == 0 && r->VX_dtcu_ctrl_top__DOT__ctrl__DOT__lk_valid == 0
        && r->VX_dtcu_ctrl_top__DOT__ctrl__DOT__ld_busy == 0 && r->VX_dtcu_ctrl_top__DOT__ctrl__DOT__st_busy == 0
        && r->VX_dtcu_ctrl_top__DOT__ctrl__DOT__k0_issued == 0 && r->VX_dtcu_ctrl_top__DOT__ctrl__DOT__dp_valid == 0
        && r->VX_dtcu_ctrl_top__DOT__req__DOT__rsp_valid_r == 0;
  }

  void idle_inputs() {
    dut_->start_req_valid = 0;
    dut_->start_req_addr = 0;
    dut_->start_req_tag = 0;
    dut_->start_rsp_ready = 0;
    dut_->dr_ready = 0;
    dut_->dr_rsp_valid = 0;
    for (int p = 0; p < 16; ++p) {
      dut_->dr_rsp_data[p] = 0;
    }
    dut_->df_ready = 0;
    dut_->ld_ready = 1;
    dut_->ld_done = 0;
    dut_->arr_start_ready = 1;
    dut_->arr_ktile_done = 0;
    dut_->st_ready = 1;
    dut_->st_done = 0;
    dut_->st_rd_lock = 0;
  }

  void clock() {
    dut_->clk = 0;
    dut_->eval();
  #ifdef VCD_OUTPUT
    tfp_->dump(timestamp);
  #endif
    ++timestamp;
    dut_->clk = 1;
    dut_->eval();
  #ifdef VCD_OUTPUT
    tfp_->dump(timestamp);
  #endif
    ++timestamp;
    ++cycle_;
    g_cycle = cycle_;
  }

  Out sample() const {
    Out o;
    o.start_req_ready  = dut_->start_req_ready;
    o.start_rsp_valid  = dut_->start_rsp_valid;
    o.start_rsp_ticket = dut_->start_rsp_ticket;
    o.start_rsp_tag    = dut_->start_rsp_tag;
    o.q_valid = dut_->q_valid; o.q_pop = dut_->q_pop; o.q_addr = dut_->q_addr;
    o.dr_valid = dut_->dr_valid; o.dr_line = dut_->dr_line; o.dd_addr = dut_->dd_addr;
    o.df_valid = dut_->df_valid; o.df_addr = dut_->df_addr; o.df_value = dut_->df_value;
    o.ld_valid = dut_->ld_valid;
    o.ld.buf = dut_->ld_kick_buf_sel; o.ld.half = dut_->ld_kick_half;
    o.ld.first_k = dut_->ld_kick_first_k; o.ld.zero_acc = dut_->ld_kick_zero_acc;
    o.ld.ptrA = dut_->ld_kick_ptrA; o.ld.ptrB = dut_->ld_kick_ptrB; o.ld.ptrC = dut_->ld_kick_ptrC;
    o.ld.ldmA = dut_->ld_kick_ldmA; o.ld.ldmB = dut_->ld_kick_ldmB; o.ld.ldmC = dut_->ld_kick_ldmC;
    o.ld.m0 = dut_->ld_kick_m0; o.ld.n0 = dut_->ld_kick_n0; o.ld.k_idx = dut_->ld_kick_k_idx;
    o.ld.m_valid = dut_->ld_kick_m_valid; o.ld.n_valid = dut_->ld_kick_n_valid;
    o.ld.k_valid = dut_->ld_kick_k_valid; o.ld.k_partial = dut_->ld_kick_k_partial;
    o.ld_gate = dut_->ld_gate; o.opw_block = dut_->opw_block; o.accw_block = dut_->accw_block;
    o.arr_valid = dut_->arr_start_valid;
    o.arr.buf = dut_->arr_start_buf; o.arr.half = dut_->arr_start_half;
    o.arr.first_k = dut_->arr_start_first_k; o.arr.zero_acc = dut_->arr_start_zero_acc;
    o.arr.fmt_s = dut_->arr_start_fmt_s; o.arr.tile_n = dut_->arr_start_tile_n;
    o.arr.m_valid = dut_->arr_start_m_valid; o.arr.n_valid = dut_->arr_start_n_valid;
    o.arr.k_valid = dut_->arr_start_k_valid;
    o.st_valid = dut_->st_valid;
    o.st.half = dut_->st_kick_half; o.st.ptrD = dut_->st_kick_ptrD; o.st.ldmD = dut_->st_kick_ldmD;
    o.st.m0 = dut_->st_kick_m0; o.st.n0 = dut_->st_kick_n0;
    o.st.m_valid = dut_->st_kick_m_valid; o.st.n_valid = dut_->st_kick_n_valid;
    o.ctrl_busy = dut_->ctrl_busy; o.ev_desc_wait = dut_->ev_desc_wait; o.ev_k0_lock_wait = dut_->ev_k0_lock_wait;
    return o;
  }

  // decoder outputs against the reference, for a valid descriptor on its input
  void check_decode(const Dec& e) {
    CHECK(dut_->dd_ptrA == e.ptrA && dut_->dd_ptrB == e.ptrB && dut_->dd_ptrC == e.ptrC && dut_->dd_ptrD == e.ptrD,
          "decoded pointers differ");
    CHECK(dut_->dd_ldmA == e.ldmA && dut_->dd_ldmB == e.ldmB && dut_->dd_ldmC == e.ldmC && dut_->dd_ldmD == e.ldmD,
          "decoded leading dimensions differ");
    CHECK(dut_->dd_M == e.M && dut_->dd_N == e.N && dut_->dd_K == e.K, "decoded M, N, K differ");
    CHECK(dut_->dd_zero_acc == e.zero_acc && dut_->dd_no_tma == e.no_tma, "decoded flags differ");
    CHECK(dut_->dd_tile_n == e.tile_n, "decoded tile_n %u, expected %u", (unsigned)dut_->dd_tile_n, e.tile_n);
    CHECK(dut_->dd_k_last == e.k_last && dut_->dd_kw_last == e.kw_last && dut_->dd_k_odd == e.k_odd,
          "decoded K geometry differs: k_last %u kw_last %u k_odd %u, expected %u %u %u",
          (unsigned)dut_->dd_k_last, (unsigned)dut_->dd_kw_last, (unsigned)dut_->dd_k_odd, e.k_last, e.kw_last, (unsigned)e.k_odd);
  }

  // A descriptor line with every field near the boundaries of the checks.
  Line random_line(std::mt19937& rng) {
    auto pick = [&](std::initializer_list<uint32_t> v) { return *(v.begin() + rng() % v.size()); };
    auto ptr = [&]() {
      uint64_t p = (uint64_t(rng()) << 32) | rng();
      if (rng() % 8 != 0) { // mostly word aligned
        p &= ~3ull;
      }
      if (rng() % 4 != 0) { // sometimes with bits above the address width
        p &= g_addr_mask;
      }
      return p;
    };
    SwDesc d;
    d.M = uint16_t((rng() % 12 == 0) ? 0 : pick({1, 1, 2, 3, TILE_M, TILE_M + 1, 300, 65535}));
    d.N = uint16_t((rng() % 12 == 0) ? 0 : pick({1, 1, 2, 16, 17, TILE_N_MAX, TILE_N_MAX + 1, 65535}));
    d.K = uint16_t((rng() % 12 == 0) ? 0 : pick({1, 2, 15, 16, 17, 31, 32, 33, 100, 4097, 65535, uint32_t(rng() & 0xffff)}));
    d.flags = uint8_t((rng() % 10 == 0) ? (rng() & 0xff) : (rng() & 3));
    d.shape_n_size = uint8_t((rng() % 6 == 0) ? pick({0, SHAPE_N_MAX + 1, 9, 16, 17, 255, uint32_t(rng() & 0xff)}) : uint32_t(1 + rng() % SHAPE_N_MAX));
    d.shape_policy = uint16_t((rng() % 12 == 0) ? (1u << (rng() % 16)) : 0);
    d.fmt_s = uint8_t((rng() % 12 == 0) ? pick({0, 1, 3, 4, 255}) : FMT_FP16);
    d.fmt_d = uint8_t((rng() % 12 == 0) ? pick({1, 2, 3, 128}) : FMT_FP32);
    d.ptrA = ptr(); d.ptrB = ptr(); d.ptrC = ptr(); d.ptrD = ptr();
    auto ldm = [&](uint32_t dim, bool even) {
      uint32_t v = pick({dim, dim, dim + 1, dim + 2, dim - 1, dim - 2, 0u, 2u, uint32_t(rng()), 0x80000000u, 0xfffffffeu});
      if (even && rng() % 8 != 0) {
        v &= ~1u;
      }
      return v;
    };
    d.ldmA = ldm(d.K, true); d.ldmB = ldm(d.K, true);
    d.ldmC = ldm(d.N, false); d.ldmD = ldm(d.N, false);
    d.done = rng();
    return to_line(d);
  }

  ///////////////////////////////////////////////////////////////////////////
  // case bookkeeping

  void begin_case(const Case& cs) {
    cs_ = &cs;
    g_case = cs.name.c_str();
    rng_.seed(cs.seed);
    recs_.clear();
    accepted_.clear();
    krecs_.clear();
    trecs_.clear();
    next_ld_ = next_arr_ = next_st_ = next_flag_ = next_dr_ = 0;
    start_pos_ = 0;
    start_active_ = false;
    c_begin_ = cycle_;
    c_prev_start_ = cycle_;
    last_event_ = cycle_;
    ev_k0_prev_ = false;
    for (const DescIn& di : cs.descs) {
      DescRec d;
      d.addr = di.addr & g_addr_mask;
      d.line = di.line;
      d.dec = ref_decode(di.line, d.addr);
      d.valid = (d.dec.err == 0);
      if (d.valid) {
        d.tiles = ref_tiles(d.dec);
        d.nk = ref_num_k(d.dec);
        d.span = ktile_span(d.dec.tile_n);
      }
      recs_.push_back(d);
      // a misaligned descriptor reads the line its address falls into
      mem_[d.addr >> 6] = di.line;
    }
  }

  void end_case() {
    CHECK(next_dr_ == accepted_.size(), "%zu of %zu descriptor reads seen", next_dr_, accepted_.size());
    CHECK(next_flag_ == accepted_.size(), "%zu of %zu done flags seen", next_flag_, accepted_.size());
    CHECK(next_ld_ == krecs_.size(), "%zu of %zu load kicks seen", next_ld_, krecs_.size());
    CHECK(next_arr_ == krecs_.size(), "%zu of %zu array kicks seen", next_arr_, krecs_.size());
    CHECK(next_st_ == trecs_.size(), "%zu of %zu store kicks seen", next_st_, trecs_.size());
    for (const DescRec& d : recs_) {
      CHECK(d.accepted || d.rejected, "a start request got no response");
      CHECK(d.flags_written == (d.accepted ? 1u : 0u), "done flag written %u times", d.flags_written);
      if (d.accepted) {
        // the flag word in memory
        const uint64_t fa = ((d.addr + 60) & ~3ull) & g_addr_mask;
        const uint32_t v = mem_[fa >> 6][(fa >> 2) & 15];
        CHECK(v == (d.valid ? 1u : (0x80000000u | d.dec.err)), "done flag in memory 0x%08x", v);
      }
    }
    // idle and silent, at the ports and in the registers
    dut_->eval();
    CHECK(!dut_->ctrl_busy && !dut_->dr_valid && !dut_->df_valid && !dut_->ld_valid && !dut_->arr_start_valid
          && !dut_->st_valid && !dut_->start_rsp_valid && !dut_->q_valid && !dut_->ld_gate
          && !dut_->ev_desc_wait && !dut_->ev_k0_lock_wait, "device not idle at the end of the case");
    CHECK(this->regs_idle(), "state machines did not return to idle");
    if (g_use_model) {
      CHECK(model_.idle(), "model not idle at the end of the case");
    }
    cs_ = nullptr;
    g_case = "";
    ++n_cases;
  }

  // a start request got a ticket: the expected kicks of this descriptor follow
  // those of the descriptors accepted before it
  void accept(int di, uint32_t ticket) {
    DescRec& d = recs_[di];
    d.accepted = true;
    d.ticket = ticket;
    d.pos = int(accepted_.size());
    accepted_.push_back(di);
    if (!d.valid) {
      return;
    }
    d.k_first = int(krecs_.size());
    d.t_first = int(trecs_.size());
    for (uint32_t t = 0; t < d.tiles.size(); ++t) {
      TRec tr;
      tr.desc = di; tr.tile = t;
      tr.last_tile = (t + 1 == d.tiles.size());
      tr.k0 = int(krecs_.size());
      for (uint32_t k = 0; k < d.nk; ++k) {
        KRec kr;
        kr.desc = di; kr.tile = t; kr.k = k;
        kr.last_k = (k + 1 == d.nk);
        kr.last_tile = tr.last_tile;
        kr.trec = int(trecs_.size());
        krecs_.push_back(kr);
      }
      trecs_.push_back(tr);
    }
  }

  bool start_due(const StartPlan& p) const {
    uint64_t base = NEVER;
    if (p.ev == EV_BEGIN) {
      base = c_begin_;
    } else if (p.ev == EV_PREV_START) {
      base = c_prev_start_;
    } else {
      const DescRec& r = recs_[p.ref];
      if (!r.accepted && !r.rejected) { // its ticket is not known yet
        return false;
      }
      // an event that will never come does not hold the request back
      const bool tile_event = (p.ev == EV_ARR_FIRST || p.ev == EV_ARR_LAST_TILE || p.ev == EV_LAST_KDONE
                            || p.ev == EV_LAST_ST_KICK || p.ev == EV_LAST_ST_DONE);
      if (r.rejected || (tile_event && !r.valid)) {
        return true;
      }
      base = r.ev[p.ev];
    }
    if (base == NEVER) {
      return false;
    }
    return int64_t(cycle_) >= int64_t(base) + p.delay;
  }

  ///////////////////////////////////////////////////////////////////////////
  // one cycle

  void step() {
    const uint64_t c = cycle_;
    const Profile& pf = cs_->prof;
    In in;

    // ---- stand-in outputs of this cycle, from their state
    const int  kd = this->arr_done(c);
    const bool kdone = (kd >= 0);
    const bool kdone_last = kdone && kts_[kd].last;
    in.arr_ktile_done  = kdone;
    in.arr_start_ready = this->arr_ready(c);

    in.st_ready = !st_.busy;
    in.st_done  = st_.busy && c >= st_.done_at && (!pf.align_st_kdone || !this->arr_has_last() || kdone_last);
    in.lock[0]  = st_.lock(0, c);
    in.lock[1]  = st_.lock(1, c);

    in.ld_ready = !agu_.busy;
    in.ld_done  = agu_.busy && agu_.work_done() && c >= agu_.t_kick + 4
               && (!pf.align_ld_kdone || kts_.empty() || kdone);

    in.dr_rsp_valid = rd_.pending && c >= rd_.due && (!pf.align_dr_st || !st_.busy || in.st_done);
    if (in.dr_rsp_valid) {
      auto it = mem_.find(recs_[rd_.desc].addr >> 6);
      CHECK(it != mem_.end(), "bench: descriptor line missing");
      rsp_line_ = it->second;
    } else {
      for (int p = 0; p < 16; ++p) {
        rsp_line_[p] = 0xdead0000u ^ uint32_t(c * 2654435761u) ^ (p * 0x01010101u);
      }
    }
    in.line = &rsp_line_;

    // ---- cores
    if (!start_active_ && start_pos_ < cs_->starts.size() && this->start_due(cs_->starts[start_pos_])) {
      start_active_ = true;
      start_tag_ = rng_() & 15;
    }
    in.start_req_valid = start_active_;
    if (start_active_) {
      in.start_req_addr = recs_[cs_->starts[start_pos_].desc].addr;
      in.start_req_tag  = start_tag_;
    } else {
      in.start_req_addr = (uint64_t(rng_()) << 16) & g_addr_mask;
      in.start_req_tag  = rng_() & 15;
    }
    in.start_rsp_ready = this->chance(pf.rsp_ready_pct);

    // ---- memory port: the flag has priority over the descriptor read
    const bool port_ok = this->chance(pf.port_ready_pct);
    in.df_ready = port_ok;

    dut_->start_req_valid = in.start_req_valid;
    dut_->start_req_addr  = in.start_req_addr;
    dut_->start_req_tag   = in.start_req_tag;
    dut_->start_rsp_ready = in.start_rsp_ready;
    dut_->dr_rsp_valid    = in.dr_rsp_valid;
    for (int p = 0; p < 16; ++p) {
      dut_->dr_rsp_data[p] = rsp_line_[p];
    }
    dut_->df_ready        = in.df_ready;
    dut_->dr_ready        = 0;
    dut_->ld_ready        = in.ld_ready;
    dut_->ld_done         = in.ld_done;
    dut_->arr_start_ready = in.arr_start_ready;
    dut_->arr_ktile_done  = in.arr_ktile_done;
    dut_->st_ready        = in.st_ready;
    dut_->st_done         = in.st_done;
    dut_->st_rd_lock      = (in.lock[0] ? 1 : 0) | (in.lock[1] ? 2 : 0);
    dut_->clk = 0;
    dut_->eval();
    in.dr_ready = port_ok && !dut_->df_valid;
    dut_->dr_ready = in.dr_ready;
    dut_->eval();

    const Out o = this->sample();

    // ---- sequences and relations
    this->check_start(in, o);
    this->check_desc_read(o);
    this->check_desc_wait(in, o);
    this->check_done_flag(o);
    this->check_load(o);
    this->check_array(in, o);
    this->check_store(o);
    this->check_blocks(in, o);
    if (in.dr_rsp_valid) {
      this->check_response(o);
    }

    // ---- cycle model
    if (g_use_model) {
      Out m;
      model_.tick(in, m);
      this->compare(o, m);
    }

    // ---- transfers of this cycle
    const bool start_xfer = in.start_req_valid && o.start_req_ready;
    const bool rsp_taken  = o.start_rsp_valid && in.start_rsp_ready;
    const bool dr_xfer    = o.dr_valid && in.dr_ready;
    const bool df_xfer    = o.df_valid && in.df_ready;
    const bool ld_xfer    = o.ld_valid && in.ld_ready;
    const bool arr_xfer   = o.arr_valid && in.arr_start_ready;
    const bool st_xfer    = o.st_valid && in.st_ready;

    if (in.ld_done && kdone) {
      ++n_ld_kdone;
    }
    if (in.st_done && kdone_last) {
      ++n_st_kdone;
    }
    if (in.dr_rsp_valid && in.st_done) {
      ++n_dr_st;
    }
    if (o.ev_desc_wait) {
      ++n_desc_wait;
    }

    // Loader progress needs the blocks of this cycle. A write that is not
    // blocked must be legal for the compute core: no operand write into a
    // buffer whose K tile has not left the array, no C write into a half the
    // store reads or the array computes on.
    if (agu_.busy && !in.ld_done) {
      const KRec& k = krecs_[agu_.krec];
      if (agu_.issue_left > 0) {
        if (o.ld_gate) {
          ++n_gate_eff;
        } else {
          --agu_.issue_left;
        }
      } else {
        if (agu_.op_left > 0) {
          if (o.opw_block) {
            ++n_opw_eff;
          } else {
            CHECK(!act_true_[k.buf], "operand write into buffer %d before the ktile_done of its K tile", k.buf);
            --agu_.op_left;
          }
        }
        if (agu_.c_left > 0) {
          if (o.accw_block) {
            ++n_accw_eff;
          } else {
            CHECK(!in.lock[k.half], "C write into half %d while the store reads it", k.half);
            for (const KT& kt : kts_) {
              CHECK(krecs_[kt.krec].half != k.half, "C write into half %d while the array computes on it", k.half);
            }
            --agu_.c_left;
          }
        }
        if (agu_.op_left == 0 && agu_.c_left == 0 && agu_.tail_left > 0) {
          --agu_.tail_left;
        }
      }
    }

    prev_ = o;
    prev_in_ = in;
    have_prev_ = true;

    // ---- clock edge
    dut_->clk = 1;
    dut_->eval();
  #ifdef VCD_OUTPUT
    tfp_->dump(timestamp);
  #endif
    timestamp += 2;
    if (g_use_model) {
      model_.commit();
    }

    // ---- stand-in and record updates
    if (start_xfer || rsp_taken || dr_xfer || df_xfer || ld_xfer || arr_xfer || st_xfer
        || in.ld_done || kdone || in.st_done || in.dr_rsp_valid) {
      last_event_ = c;
    }

    if (rsp_taken) {
      rsp_pending_ = false;
    }
    if (start_xfer) {
      const int di = cs_->starts[start_pos_].desc;
      recs_[di].ev[EV_START] = c;
      c_prev_start_ = c;
      rsp_pending_ = true;
      rsp_first_ = true;
      rsp_desc_ = di;
      rsp_tag_ = in.start_req_tag;
      rsp_plan_ = int(start_pos_);
      start_active_ = false;
      ++start_pos_;
    }

    if (dr_xfer) {
      const int di = accepted_[next_dr_];
      recs_[di].ev[EV_DR_XFER] = c;
      rd_.pending = true;
      rd_.desc = di;
      rd_.due = c + uint64_t(this->rnd(pf.dr_lat_min, pf.dr_lat_max))
              + uint64_t(pf.dr_lat_pct) * ktile_span(TILE_N_MAX) / 100;
      ++next_dr_;
    }
    if (in.dr_rsp_valid) {
      recs_[rd_.desc].c_dr_rsp = c;
      rd_.pending = false;
    }

    if (df_xfer) {
      DescRec& d = recs_[accepted_[next_flag_]];
      d.ev[EV_DF_XFER] = c;
      ++d.flags_written;
      mem_[o.df_addr >> 6][(o.df_addr >> 2) & 15] = o.df_value; // a 4-byte store
      ++next_flag_;
    }

    if (in.ld_done) {
      KRec& k = krecs_[agu_.krec];
      k.c_ld_done = c;
      rdy_true_[k.buf] = true;
      rdy_k_[k.buf] = agu_.krec;
      agu_.busy = false;
    }
    if (ld_xfer) {
      KRec& k = krecs_[next_ld_];
      const DescRec& d = recs_[k.desc];
      k.c_ld = c;
      k.buf = o.ld.buf;
      k.half = o.ld.half;
      agu_.busy = true;
      agu_.krec = int(next_ld_);
      agu_.t_kick = c;
      agu_.issue_left = this->rnd(pf.ld_issue_min, pf.ld_issue_max);
      agu_.op_left = this->rnd(pf.ld_op_min, pf.ld_op_max) + int(d.span) * this->rnd(pf.ld_op_pct_min, pf.ld_op_pct_max) / 100;
      agu_.c_left = (k.k == 0 && !d.dec.zero_acc)
                  ? this->rnd(pf.ld_c_min, pf.ld_c_max) + int(d.span) * this->rnd(pf.ld_c_pct_min, pf.ld_c_pct_max) / 100
                  : 0;
      agu_.tail_left = this->rnd(pf.ld_tail_min, pf.ld_tail_max);
      ++next_ld_;
    }

    if (kdone) {
      KRec& k = krecs_[kts_[kd].krec];
      k.c_kdone = c;
      act_true_[k.buf] = false;
      kts_.erase(kts_.begin() + kd);
    }
    if (arr_xfer) {
      KRec& k = krecs_[next_arr_];
      DescRec& d = recs_[k.desc];
      k.c_arr = c;
      rdy_true_[k.buf] = false;
      act_true_[k.buf] = true;
      KT kt;
      kt.T = c; kt.span = d.span; kt.krec = int(next_arr_); kt.last = k.last_k;
      kts_.push_back(kt);
      if (k.tile == 0 && k.k == 0) {
        d.ev[EV_ARR_FIRST] = c;
      }
      if (k.last_tile && k.k == 0) {
        d.ev[EV_ARR_LAST_TILE] = c;
      }
      if (k.last_tile && k.last_k) {
        d.ev[EV_LAST_KDONE] = c + d.span + 8;
      }
      ++next_arr_;
    }

    if (in.st_done) {
      TRec& t = trecs_[st_.trec];
      t.c_st_done = c;
      if (t.last_tile) {
        recs_[t.desc].ev[EV_LAST_ST_DONE] = c;
      }
      if (st_.late) {
        st_.lock_to[st_.half] = c + st_.late_extra;
      }
      st_.busy = false;
    }
    if (st_xfer) {
      TRec& t = trecs_[next_st_];
      DescRec& d = recs_[t.desc];
      t.c_st = c;
      if (t.last_tile) {
        d.ev[EV_LAST_ST_KICK] = c;
      }
      st_.busy = true;
      st_.trec = int(next_st_);
      st_.half = o.st.half;
      st_.late = this->chance(pf.st_late_pct);
      const uint64_t lock_dur = uint64_t(this->rnd(pf.st_lock_min, pf.st_lock_max))
                              + uint64_t(d.span) * uint64_t(this->rnd(pf.st_lock_pct_min, pf.st_lock_pct_max)) / 100;
      const uint64_t post = uint64_t(this->rnd(pf.st_post_min, pf.st_post_max))
                          + uint64_t(d.span) * uint64_t(this->rnd(pf.st_post_pct_min, pf.st_post_pct_max)) / 100;
      st_.lock_from[st_.half] = c + 1;
      if (st_.late) {
        st_.late_extra = uint64_t(this->rnd(pf.st_late_min, pf.st_late_max))
                       + uint64_t(d.span) * uint64_t(this->rnd(pf.st_late_pct_min, pf.st_late_pct_max)) / 100;
        st_.lock_to[st_.half] = NEVER - 1; // until st_done plus the extra time
        st_.done_at = c + 1 + lock_dur;
      } else {
        st_.lock_to[st_.half] = c + lock_dur;
        st_.done_at = c + lock_dur + post;
      }
      ++next_st_;
    }

    ++cycle_;
    g_cycle = cycle_;
  }

  ///////////////////////////////////////////////////////////////////////////
  // device against the cycle model

  void compare(const Out& o, const Out& m) {
    SAME(start_req_ready);
    SAME(start_rsp_valid);
    if (m.start_rsp_valid) {
      SAME(start_rsp_ticket);
      SAME(start_rsp_tag);
    }
    SAME(q_valid);
    if (m.q_valid) {
      SAME(q_addr);
    }
    SAME(q_pop);
    SAME(dr_valid);
    if (m.dr_valid) {
      SAME(dr_line);
    }
    if (rd_.pending) {
      SAME(dd_addr);
    }
    SAME(df_valid);
    if (m.df_valid) {
      SAME(df_addr);
      SAME(df_value);
    }
    SAME(ld_valid);
    if (m.ld_valid) {
      SAME(ld.buf); SAME(ld.half); SAME(ld.first_k); SAME(ld.zero_acc);
      SAME(ld.ptrA); SAME(ld.ptrB); SAME(ld.ptrC);
      SAME(ld.ldmA); SAME(ld.ldmB); SAME(ld.ldmC);
      SAME(ld.m0); SAME(ld.n0); SAME(ld.k_idx);
      SAME(ld.m_valid); SAME(ld.n_valid); SAME(ld.k_valid); SAME(ld.k_partial);
    }
    SAME(ld_gate);
    SAME(opw_block);
    SAME(accw_block);
    SAME(arr_valid);
    if (m.arr_valid) {
      SAME(arr.buf); SAME(arr.half); SAME(arr.first_k); SAME(arr.zero_acc);
      SAME(arr.fmt_s); SAME(arr.tile_n); SAME(arr.m_valid); SAME(arr.n_valid); SAME(arr.k_valid);
    }
    SAME(st_valid);
    if (m.st_valid) {
      SAME(st.half); SAME(st.ptrD); SAME(st.ldmD); SAME(st.m0); SAME(st.n0); SAME(st.m_valid); SAME(st.n_valid);
    }
    SAME(ctrl_busy);
    SAME(ev_desc_wait);
    SAME(ev_k0_lock_wait);
  }

  ///////////////////////////////////////////////////////////////////////////
  // sequences and relations

  // tickets: 0 or the next number; one response per request, one cycle later,
  // held until taken; a request waits only for an untaken response
  void check_start(const In& in, const Out& o) {
    CHECK(o.start_rsp_valid == rsp_pending_, "ticket response valid %d, expected %d", o.start_rsp_valid, rsp_pending_);
    CHECK(o.start_req_ready == (!rsp_pending_ || in.start_rsp_ready), "start_req_ready %d", o.start_req_ready);
    if (!rsp_pending_) {
      return;
    }
    CHECK(o.start_rsp_tag == rsp_tag_, "ticket response tag %u, expected %u", o.start_rsp_tag, rsp_tag_);
    if (!rsp_first_) {
      CHECK(o.start_rsp_ticket == rsp_ticket_, "ticket changed while the response waited");
      return;
    }
    rsp_first_ = false;
    rsp_ticket_ = o.start_rsp_ticket;
    const StartPlan& p = cs_->starts[rsp_plan_];
    if (rsp_ticket_ != 0) {
      CHECK(rsp_ticket_ == exp_ticket_, "ticket %u, expected %u", rsp_ticket_, exp_ticket_);
      exp_ticket_ = (exp_ticket_ == 0xffffffffu) ? 1 : exp_ticket_ + 1;
      CHECK(p.expect != 0, "start %d accepted, expected a rejection", rsp_plan_);
      CHECK(!recs_[rsp_desc_].accepted && !recs_[rsp_desc_].rejected, "bench: descriptor submitted twice");
      this->accept(rsp_desc_, rsp_ticket_);
    } else {
      CHECK(p.expect != 1, "start %d rejected, expected a ticket", rsp_plan_);
      recs_[rsp_desc_].rejected = true;
    }
  }

  // descriptor reads: in ticket order, one at a time, and read ahead exactly
  // when the lookahead rule says so
  void check_desc_read(const Out& o) {
    const uint64_t c = cycle_;
    if (have_prev_ && prev_.dr_valid && !prev_in_.dr_ready) {
      CHECK(o.dr_valid && o.dr_line == prev_.dr_line, "descriptor read request not held");
    }
    if (!o.dr_valid) {
      return;
    }
    CHECK(next_dr_ < accepted_.size(), "descriptor read without an accepted descriptor");
    CHECK(!rd_.pending, "second descriptor read while one is outstanding");
    DescRec& d = recs_[accepted_[next_dr_]];
    CHECK(o.dr_line == (d.addr >> 6), "descriptor read of line 0x%llx, expected 0x%llx",
          (unsigned long long)o.dr_line, (unsigned long long)(d.addr >> 6));
    if (d.c_dr_req != NEVER) {
      return;
    }
    d.c_dr_req = c;
    if (next_dr_ == 0) {
      d.adopted = false;
      return;
    }
    const DescRec& p = recs_[accepted_[next_dr_ - 1]];
    const bool ahead = (p.ev[EV_DF_XFER] == NEVER); // requested before the predecessor's flag left
    d.adopted = ahead;
    // The next descriptor is taken out of the queue while the predecessor's
    // last output tile is in the array and the queue holds it: it must have
    // been submitted before the cycle of that tile's last ktile_done.
    const bool in_time = (p.ev[EV_LAST_KDONE] == NEVER) || (d.ev[EV_START] + 1 <= p.ev[EV_LAST_KDONE]);
    const bool engage = (LOOKAHEAD != 0) && p.valid && !p.dec.no_tma && in_time;
    CHECK(ahead == engage, "descriptor %d read %s its predecessor's flag, lookahead rule says %s",
          accepted_[next_dr_], ahead ? "before" : "after", engage ? "ahead" : "not ahead");
    if (ahead) {
      CHECK(p.ev[EV_ARR_LAST_TILE] != NEVER && c > p.ev[EV_ARR_LAST_TILE],
            "descriptor read ahead before the predecessor's last output tile started");
      ++n_lookahead;
    } else {
      CHECK(c > p.ev[EV_DF_XFER], "descriptor read before the predecessor's flag");
    }
  }

  // Descriptor wait: the cycles in which the engine can do nothing but wait
  // for a descriptor. For a descriptor that was not read ahead: from its read
  // request until the cycle before the response. For one that was read ahead:
  // while its read is requested or outstanding and the last store of its
  // predecessor has finished.
  void check_desc_wait(const In& in, const Out& o) {
    const uint64_t c = cycle_;
    int di = -1;
    if (o.dr_valid) {
      di = accepted_[next_dr_];
    } else if (rd_.pending) {
      di = rd_.desc;
    }
    if (di >= 0) {
      const DescRec& d = recs_[di];
      bool expect;
      if (!d.adopted) {
        expect = !in.dr_rsp_valid;
      } else {
        const DescRec& p = recs_[accepted_[d.pos - 1]];
        expect = (p.ev[EV_LAST_ST_DONE] != NEVER && p.ev[EV_LAST_ST_DONE] < c);
      }
      CHECK(o.ev_desc_wait == expect, "ev_desc_wait %d, expected %d (descriptor %d, read ahead %d)", o.ev_desc_wait, expect, di, d.adopted);
    } else if (DONE_LOAD_GATE == 0 || LOOKAHEAD == 0) {
      CHECK(!o.ev_desc_wait, "ev_desc_wait without a descriptor read");
    } else if (o.ev_desc_wait) {
      // with the load gate a decoded descriptor can also wait for an older flag
      CHECK(next_flag_ < accepted_.size(), "ev_desc_wait without a descriptor read or a pending flag");
    }
  }

  // decoder outputs in the cycle of the response
  void check_response(const Out& o) {
    const DescRec& d = recs_[rd_.desc];
    CHECK(o.dd_addr == d.addr, "decode address 0x%llx, expected 0x%llx",
          (unsigned long long)o.dd_addr, (unsigned long long)d.addr);
    CHECK(dut_->dd_err == d.dec.err, "error code %u, expected %u", (unsigned)dut_->dd_err, d.dec.err);
    if (d.valid) {
      this->check_decode(d.dec);
    }
  }

  // done flags: one per accepted descriptor, in ticket order, right address
  // and value, requested only after the last store of the descriptor finished
  void check_done_flag(const Out& o) {
    const uint64_t c = cycle_;
    if (have_prev_ && prev_.df_valid && !prev_in_.df_ready) {
      CHECK(o.df_valid && o.df_addr == prev_.df_addr && o.df_value == prev_.df_value, "done flag request not held");
    }
    if (!o.df_valid) {
      return;
    }
    CHECK(next_flag_ < accepted_.size(), "done flag without a descriptor");
    DescRec& d = recs_[accepted_[next_flag_]];
    const uint64_t fa = ((d.addr + 60) & ~3ull) & g_addr_mask;
    CHECK(o.df_addr == fa, "done flag address 0x%llx, expected 0x%llx", (unsigned long long)o.df_addr, (unsigned long long)fa);
    const uint32_t fv = d.valid ? 1u : (0x80000000u | d.dec.err);
    CHECK(o.df_value == fv, "done flag value 0x%08x, expected 0x%08x", o.df_value, fv);
    if (d.ev[EV_DF_VALID] != NEVER) {
      return;
    }
    d.ev[EV_DF_VALID] = c;
    if (d.valid) {
      CHECK(d.ev[EV_LAST_ST_DONE] != NEVER && d.ev[EV_LAST_ST_DONE] < c, "done flag requested before the last store finished");
    } else {
      CHECK(d.c_dr_rsp != NEVER && d.c_dr_rsp < c, "done flag of an invalid descriptor before it was read");
    }
  }

  // load kicks: exactly the K tiles of the walk, in order, all fields right
  void check_load(const Out& o) {
    const uint64_t c = cycle_;
    if (!o.ld_valid) {
      return;
    }
    CHECK(!agu_.busy, "load kick while the loader is busy (ld_ready = 0)");
    CHECK(next_ld_ < krecs_.size(), "load kick without a K tile to load");
    const KRec& k = krecs_[next_ld_];
    const DescRec& d = recs_[k.desc];
    const TileRef& t = d.tiles[k.tile];
    const LdKick& l = o.ld;
    CHECK(l.first_k == (k.k == 0) && l.k_idx == k.k, "load kick K tile %u (first_k %d), expected %u", l.k_idx, l.first_k, k.k);
    CHECK(l.zero_acc == d.dec.zero_acc, "load kick zero_acc");
    CHECK(l.ptrA == d.dec.ptrA && l.ptrB == d.dec.ptrB && l.ptrC == d.dec.ptrC, "load kick pointers");
    CHECK(l.ldmA == d.dec.ldmA && l.ldmB == d.dec.ldmB && l.ldmC == d.dec.ldmC, "load kick leading dimensions");
    CHECK(l.m0 == t.m0 && l.n0 == t.n0, "load kick tile origin (%u, %u), expected (%u, %u)", l.m0, l.n0, t.m0, t.n0);
    CHECK(l.m_valid == t.mv && l.n_valid == t.nv, "load kick valid rows/columns %u/%u, expected %u/%u", l.m_valid, l.n_valid, t.mv, t.nv);
    CHECK(l.k_valid == ref_k_valid(d.dec, k.k) && l.k_partial == ref_k_partial(d.dec, k.k),
          "load kick K words %u partial %d, expected %u %d", l.k_valid, l.k_partial, ref_k_valid(d.dec, k.k), ref_k_partial(d.dec, k.k));
    CHECK(!rdy_true_[l.buf], "load kick targets buffer %d, which holds a loaded K tile not yet computed", l.buf);

    if (k.k > 0) {
      // K tiles of an output tile alternate between the buffers, same half
      const KRec& pk = krecs_[next_ld_ - 1];
      CHECK(l.buf == !pk.buf && l.half == pk.half, "load kick buffer/half inside an output tile");
      if (d.dec.no_tma) {
        CHECK(pk.c_kdone != NEVER && pk.c_kdone < c, "NO_TMA: K tile %u fetched before K tile %u left the array", k.k, k.k - 1);
        CHECK(c == pk.c_kdone + 2, "NO_TMA: K tile %u not fetched as soon as the array was empty", k.k);
      } else {
        CHECK(pk.c_arr != NEVER && c == pk.c_arr + 1, "K tile %u not fetched at the kick of K tile %u", k.k, k.k - 1);
      }
    } else if (k.tile > 0) {
      // next output tile: other half; read ahead into the buffer the last K
      // tile does not use, unless NO_TMA
      const KRec& pk = krecs_[next_ld_ - 1];
      const TRec& pt = trecs_[pk.trec];
      CHECK(l.half == !pk.half, "consecutive output tiles on the same accumulator half");
      if (d.dec.no_tma) {
        CHECK(l.buf == pk.buf, "NO_TMA: buffer of the next tile's first K tile");
        CHECK(pt.c_st_done != NEVER && pt.c_st_done < c, "NO_TMA: next tile fetched before the store finished");
        CHECK(c == pt.c_st_done + 2, "NO_TMA: next tile not fetched as soon as the store finished");
      } else {
        CHECK(l.buf == !pk.buf, "first K tile of the next tile not read ahead into the free buffer");
        CHECK(pk.c_arr != NEVER && c == pk.c_arr + 2, "first K tile of the next tile not fetched under the last K tile");
      }
    } else if (!d.adopted) {
      CHECK(l.buf == 0 && l.half == 0, "a descriptor that was not read ahead must start on buffer 0, half 0");
      CHECK(d.c_dr_rsp != NEVER && c == d.c_dr_rsp + 1, "first K tile not fetched when the descriptor arrived");
    } else {
      // adopted descriptor: other half than its predecessor's last tile
      const DescRec& p = recs_[accepted_[d.pos - 1]];
      const KRec& pk = krecs_[next_ld_ - 1];
      CHECK(pk.desc == accepted_[d.pos - 1] && p.valid, "bench: predecessor of an adopted descriptor");
      CHECK(l.half == !pk.half, "adopted descriptor on the same accumulator half as its predecessor's last tile");
      // Its first K tile is fetched as early as the engine can know it: under
      // the predecessor's last K tile if the descriptor is decoded by then,
      // into the buffer that K tile does not use. Otherwise once the
      // predecessor has handed its last tile to the store and no older flag
      // is pending, into the buffer the last K tile has left.
      const uint64_t known = std::max(pk.c_arr, d.c_dr_rsp);
      if (known + 1 <= p.ev[EV_LAST_KDONE]) {
        CHECK(l.buf == !pk.buf, "first K tile of an adopted descriptor not fetched into the free buffer");
        CHECK(c == known + 2, "first K tile of an adopted descriptor not fetched under its predecessor's last K tile");
      } else {
        uint64_t due = std::max(p.ev[EV_LAST_ST_KICK], d.c_dr_rsp);
        if (p.pos > 0) {
          due = std::max(due, recs_[accepted_[p.pos - 1]].ev[EV_DF_XFER]);
        }
        CHECK(l.buf == pk.buf, "buffer of an adopted descriptor's first K tile");
        CHECK(c == due + 2, "first K tile of an adopted descriptor not fetched at the adoption");
      }
    }
  }

  // array kicks: the same K tiles in the same order, from the buffer and half
  // of their load kick, after its ld_done
  void check_array(const In& in, const Out& o) {
    const uint64_t c = cycle_;
    if (have_prev_ && prev_.arr_valid && !prev_in_.arr_start_ready) {
      const ArrKick& a = o.arr;
      const ArrKick& b = prev_.arr;
      CHECK(o.arr_valid && a.buf == b.buf && a.half == b.half && a.first_k == b.first_k && a.zero_acc == b.zero_acc
            && a.tile_n == b.tile_n && a.m_valid == b.m_valid && a.n_valid == b.n_valid && a.k_valid == b.k_valid,
            "array kick not held");
    }
    if (ev_k0_prev_ && !in.lock[ev_k0_half_]) {
      CHECK(o.arr_valid && o.arr.first_k, "first K tile not kicked when the lock fell");
    }
    ev_k0_prev_ = o.ev_k0_lock_wait;
    if (o.ev_k0_lock_wait) {
      // a loaded first K tile held only by the lock of its half
      CHECK(next_arr_ < krecs_.size(), "ev_k0_lock_wait without a K tile");
      const KRec& k = krecs_[next_arr_];
      CHECK(k.k == 0 && k.c_ld_done != NEVER && k.c_ld_done < c, "ev_k0_lock_wait without a loaded first K tile");
      CHECK(in.lock[k.half] && !o.arr_valid, "ev_k0_lock_wait without the lock");
      CHECK(cs_->prof.st_late_pct > 0, "first K tile held by the lock of a store that behaves like the real one");
      ev_k0_half_ = k.half;
      ++n_k0_lock_wait;
    }
    if (!o.arr_valid) {
      return;
    }
    CHECK(next_arr_ < krecs_.size(), "array kick without a K tile");
    const KRec& k = krecs_[next_arr_];
    const DescRec& d = recs_[k.desc];
    const TileRef& t = d.tiles[k.tile];
    const ArrKick& a = o.arr;
    CHECK(k.c_ld != NEVER && k.c_ld_done != NEVER && k.c_ld_done < c, "array kick before the K tile was loaded");
    CHECK(a.buf == k.buf && a.half == k.half, "array kick buffer %d half %d, loaded into buffer %d half %d", a.buf, a.half, k.buf, k.half);
    CHECK(a.first_k == (k.k == 0), "array kick first_k");
    CHECK(a.zero_acc == d.dec.zero_acc && a.fmt_s == FMT_FP16 && a.tile_n == d.dec.tile_n, "array kick zero_acc/format/tile_n");
    CHECK(a.m_valid == t.mv && a.n_valid == t.nv, "array kick valid rows/columns %u/%u, expected %u/%u", a.m_valid, a.n_valid, t.mv, t.nv);
    CHECK(a.k_valid == ref_k_valid(d.dec, k.k), "array kick K words %u, expected %u", a.k_valid, ref_k_valid(d.dec, k.k));
    CHECK(rdy_true_[a.buf] && rdy_k_[a.buf] == int(next_arr_) && !act_true_[a.buf], "array kick from a buffer that is not ready");
    // the array never computes on a half the store still reads; for a first
    // K tile this is the first-K gate
    CHECK(!in.lock[a.half], "K tile offered on a locked accumulator half (first_k %d)", a.first_k);
    if (!in.arr_start_ready) {
      return;
    }
    // A K tile enters the array as soon as it is loaded and the array takes
    // it: K tiles of one output tile follow each other without a gap when the
    // loads keep up.
    if (k.k > 0) {
      const KRec& pk = krecs_[next_arr_ - 1];
      CHECK(c == std::max(k.c_ld_done + 1, pk.c_arr + d.span), "K tile %u kicked in cycle %llu, possible in cycle %llu", k.k,
            (unsigned long long)c, (unsigned long long)std::max(k.c_ld_done + 1, pk.c_arr + d.span));
      return;
    }
    // A first K tile also needs its output tile to be the current one, and
    // waits for nothing else but the lock of its half.
    uint64_t current = 0; // first cycle in which the tile is the current one
    if (k.tile > 0) {
      const TRec& pt = trecs_[k.trec - 1];
      current = d.dec.no_tma ? pt.c_st_done + 2 : pt.c_st + 1;
    } else if (!d.adopted) {
      current = d.c_dr_rsp + 1;
    } else {
      const DescRec& p = recs_[accepted_[d.pos - 1]];
      uint64_t adopt = std::max(p.ev[EV_LAST_ST_KICK], d.c_dr_rsp);
      if (p.pos > 0) {
        adopt = std::max(adopt, recs_[accepted_[p.pos - 1]].ev[EV_DF_XFER]);
      }
      current = adopt + 2;
    }
    const uint64_t due = std::max(k.c_ld_done + 1, current);
    CHECK(c >= due && (c == due || prev_in_.lock[a.half]), "first K tile kicked in cycle %llu, possible in cycle %llu",
          (unsigned long long)c, (unsigned long long)due);
  }

  // store kicks: one per output tile in walk order, after its last K tile
  void check_store(const Out& o) {
    const uint64_t c = cycle_;
    if (!o.st_valid) {
      return;
    }
    CHECK(!st_.busy, "store kick while the store is busy (st_ready = 0)");
    CHECK(next_st_ < trecs_.size(), "store kick without an output tile");
    const TRec& tr = trecs_[next_st_];
    const DescRec& d = recs_[tr.desc];
    const TileRef& t = d.tiles[tr.tile];
    const KRec& lastk = krecs_[tr.k0 + d.nk - 1];
    const StKick& s = o.st;
    CHECK(lastk.c_kdone != NEVER && lastk.c_kdone < c, "store kick before the tile's last K tile finished");
    CHECK(s.half == krecs_[tr.k0].half, "store kick half %d, tile computed on half %d", s.half, krecs_[tr.k0].half);
    for (const KT& kt : kts_) {
      CHECK(krecs_[kt.krec].half != s.half, "store kick on half %d while the array computes on it", s.half);
    }
    CHECK(s.ptrD == d.dec.ptrD && s.ldmD == d.dec.ldmD, "store kick ptrD/ldmD");
    CHECK(s.m0 == t.m0 && s.n0 == t.n0 && s.m_valid == t.mv && s.n_valid == t.nv, "store kick tile (%u, %u) %ux%u, expected (%u, %u) %ux%u",
          s.m0, s.n0, s.m_valid, s.n_valid, t.m0, t.n0, t.mv, t.nv);
    // The tile is handed off as soon as it is complete and the store is free;
    // without the load gate also not while an older descriptor's flag is pending.
    uint64_t due = lastk.c_kdone + 1;
    if (next_st_ > 0) {
      due = std::max(due, trecs_[next_st_ - 1].c_st_done + 1);
    }
    if (DONE_LOAD_GATE == 0) {
      CHECK(next_flag_ < accepted_.size() && accepted_[next_flag_] == tr.desc, "tile handed to the store before the flag of an older descriptor left");
      if (d.pos > 0) {
        due = std::max(due, recs_[accepted_[d.pos - 1]].ev[EV_DF_XFER] + 1);
      }
    }
    CHECK(c == due, "store kick in cycle %llu, the tile could be handed off in cycle %llu", (unsigned long long)c, (unsigned long long)due);
  }

  void check_blocks(const In& in, const Out& o) {
    const uint64_t c = cycle_;
    if (agu_.busy) {
      // operand writes wait while the target buffer's K tile is in the array;
      // C writes wait while the store reads the target half
      const KRec& k = krecs_[agu_.krec];
      CHECK(o.opw_block == act_true_[k.buf], "opw_block %d, buffer %d %s the array", o.opw_block, k.buf, act_true_[k.buf] ? "in" : "not in");
      CHECK(o.accw_block == in.lock[k.half], "accw_block %d, st_rd_lock[%d] = %d", o.accw_block, k.half, in.lock[k.half]);
    }
    if (DONE_LOAD_GATE == 0) {
      CHECK(!o.ld_gate, "ld_gate without DONE_LOAD_GATE");
    } else {
      if (o.df_valid) {
        CHECK(o.ld_gate, "done flag requested without ld_gate");
      }
      if (o.ld_gate) {
        // a flag is pending: its descriptor has handed its last tile to the store
        CHECK(next_flag_ < accepted_.size(), "ld_gate without a pending flag");
        const DescRec& d = recs_[accepted_[next_flag_]];
        if (d.valid) {
          CHECK(d.ev[EV_LAST_ST_KICK] != NEVER && d.ev[EV_LAST_ST_KICK] < c, "ld_gate before the descriptor's last store kick");
          // a descriptor is retired behind its running last store only to
          // make way for a successor that was read ahead
          const bool next_ahead = (size_t(d.pos) + 1 < accepted_.size()) && recs_[accepted_[d.pos + 1]].adopted;
          if (!next_ahead) {
            CHECK(d.ev[EV_LAST_ST_DONE] != NEVER && d.ev[EV_LAST_ST_DONE] < c, "ld_gate before the descriptor's last store finished");
          }
        } else {
          CHECK(d.c_dr_rsp != NEVER && d.c_dr_rsp < c, "ld_gate before the invalid descriptor was read");
        }
      }
    }
    // busy from the cycle after an accepted start until its flag is transferred
    if (next_flag_ < accepted_.size()) {
      const DescRec& d = recs_[accepted_[next_flag_]];
      if (d.ev[EV_START] < c) {
        CHECK(o.ctrl_busy, "ctrl_busy low with a descriptor in the engine");
      }
    }
  }

  ///////////////////////////////////////////////////////////////////////////

  VVX_dtcu_ctrl_top* dut_;
#ifdef VCD_OUTPUT
  VerilatedVcdC* tfp_;
#endif
  std::mt19937 rng_;
  uint64_t cycle_ = 0;

  Model model_;
  uint32_t exp_ticket_ = 1;

  // stand-ins
  Agu agu_;
  Store st_;
  std::vector<KT> kts_;
  Read rd_;
  Line rsp_line_;
  std::map<uint64_t, Line> mem_; // descriptor lines by line address

  // running case
  const Case* cs_ = nullptr;
  std::vector<DescRec> recs_;
  std::vector<int> accepted_;    // descriptors in ticket order
  std::vector<KRec> krecs_;      // their K tiles in walk order
  std::vector<TRec> trecs_;      // their output tiles in walk order
  size_t next_ld_ = 0, next_arr_ = 0, next_st_ = 0, next_flag_ = 0, next_dr_ = 0;
  size_t start_pos_ = 0;
  bool start_active_ = false;
  uint32_t start_tag_ = 0;
  uint64_t c_begin_ = 0, c_prev_start_ = 0, last_event_ = 0;

  // ticket response being checked
  bool rsp_pending_ = false, rsp_first_ = false;
  int rsp_desc_ = 0, rsp_plan_ = 0;
  uint32_t rsp_tag_ = 0, rsp_ticket_ = 0;

  // which buffer holds a loaded K tile / belongs to a K tile in the array
  bool rdy_true_[2] = {false, false}, act_true_[2] = {false, false};
  int rdy_k_[2] = {-1, -1};

  bool ev_k0_prev_ = false;
  bool ev_k0_half_ = false;

  Out prev_;
  In prev_in_;
  bool have_prev_ = false;
};

///////////////////////////////////////////////////////////////////////////////
// Descriptor and profile builders

static std::mt19937 g_rng(20261210);
static uint64_t g_next_desc = 0x100;

static uint64_t new_desc_addr() {
  g_next_desc += 1 + g_rng() % 7;
  const uint64_t high = (uint64_t(g_rng() & 0xffff) << 28);
  return ((high | (g_next_desc << 6)) & g_addr_mask) & ~63ull;
}

static uint64_t rand_ptr() {
  uint64_t p = ((uint64_t(g_rng()) << 32) | g_rng()) & ~3ull;
  if (g_rng() % 3 != 0) { // sometimes with bits above the address width
    p &= g_addr_mask;
  }
  return p;
}

static uint32_t even_up(uint32_t v) { return v + (v & 1); }

// a valid GEMM descriptor
static SwDesc gemm(uint32_t M, uint32_t N, uint32_t K, uint32_t flags = 0, uint32_t shape_n = 1) {
  SwDesc d;
  d.M = uint16_t(M); d.N = uint16_t(N); d.K = uint16_t(K);
  d.flags = uint8_t(flags);
  d.shape_n_size = uint8_t(shape_n);
  d.ptrA = rand_ptr(); d.ptrB = rand_ptr(); d.ptrC = rand_ptr(); d.ptrD = rand_ptr();
  d.ldmA = even_up(K) + 2 * (g_rng() % 3);
  d.ldmB = even_up(K) + 2 * (g_rng() % 3);
  d.ldmC = N + g_rng() % 4;
  d.ldmD = N + g_rng() % 4;
  d.done = g_rng(); // the engine does not read it
  return d;
}

static DescIn at(const SwDesc& d, uint64_t addr) {
  DescIn di;
  di.addr = addr;
  di.line = to_line(d);
  return di;
}

static DescIn fresh(const SwDesc& d) { return at(d, new_desc_addr()); }

static uint32_t TN() { return TILE_N_MAX; } // widest output tile of this engine
static uint32_t SN() { return SHAPE_N_MAX; }

// everything as fast as the handshakes allow
static Profile prof_fast() {
  Profile p;
  return p;
}

// roughly the real blocks: a load takes most of a K tile, a store half of one
static Profile prof_real() {
  Profile p;
  p.dr_lat_min = 2; p.dr_lat_max = 6;
  p.ld_issue_min = 4; p.ld_issue_max = 8;
  p.ld_op_pct_min = 55; p.ld_op_pct_max = 75;
  p.ld_c_pct_min = 40; p.ld_c_pct_max = 50;
  p.ld_tail_min = 0; p.ld_tail_max = 4;
  p.st_lock_min = 3; p.st_lock_max = 6; p.st_lock_pct_min = 45; p.st_lock_pct_max = 55;
  p.st_post_min = 2; p.st_post_max = 12;
  return p;
}

// slow memory: loads longer than a K tile, long stores, a busy port
static Profile prof_slow() {
  Profile p;
  p.port_ready_pct = 10;
  p.rsp_ready_pct = 30;
  p.dr_lat_min = 20; p.dr_lat_max = 60;
  p.ld_issue_min = 10; p.ld_issue_max = 60;
  p.ld_op_pct_min = 110; p.ld_op_pct_max = 250;
  p.ld_c_pct_min = 80; p.ld_c_pct_max = 200;
  p.ld_tail_min = 0; p.ld_tail_max = 30;
  p.st_lock_pct_min = 100; p.st_lock_pct_max = 300;
  p.st_post_min = 5; p.st_post_max = 80; p.st_post_pct_min = 0; p.st_post_pct_max = 100;
  return p;
}

static int rr(int lo, int hi) { return (hi <= lo) ? lo : lo + int(g_rng() % uint32_t(hi - lo + 1)); }

static Profile prof_random() {
  Profile p;
  static const int ready[] = {100, 100, 70, 30, 10};
  p.port_ready_pct = ready[g_rng() % 5];
  p.rsp_ready_pct  = ready[g_rng() % 5];
  p.dr_lat_min = 1; p.dr_lat_max = rr(1, 60);
  p.dr_lat_pct = (g_rng() % 6 == 0) ? rr(50, 300) : 0;
  p.ld_issue_min = 1; p.ld_issue_max = rr(1, 40);
  switch (g_rng() % 4) {
  case 0: break;                                                        // minimal
  case 1: p.ld_op_pct_min = 40; p.ld_op_pct_max = 80; break;            // in time for back-to-back K tiles
  case 2: p.ld_op_pct_min = 90; p.ld_op_pct_max = 110; break;           // around one K tile
  default: p.ld_op_pct_min = 0; p.ld_op_pct_max = 300; break;
  }
  p.ld_op_max = rr(1, 30);
  p.ld_c_max = rr(1, 30);
  p.ld_c_pct_max = (g_rng() % 2) ? rr(0, 150) : 0;
  p.ld_tail_max = rr(0, 10);
  p.st_lock_max = rr(1, 40);
  p.st_lock_pct_max = (g_rng() % 2) ? rr(0, 400) : 0;
  p.st_post_max = rr(1, 60);
  p.st_post_pct_max = (g_rng() % 3 == 0) ? rr(0, 300) : 0;
  if (g_rng() % 5 == 0) {
    p.st_late_pct = rr(20, 100);
    p.st_late_min = 1; p.st_late_max = rr(1, 50);
    p.st_late_pct_max = (g_rng() % 2) ? rr(0, 300) : 0;
  }
  p.align_ld_kdone = (g_rng() % 5 == 0);
  p.align_st_kdone = (g_rng() % 5 == 0);
  p.align_dr_st    = (g_rng() % 5 == 0);
  return p;
}

// a random valid GEMM: up to 3 x 3 output tiles and a few K tiles
static SwDesc rand_gemm() {
  const uint32_t sn = (SN() == 1) ? 1 : ((g_rng() % 3 == 0) ? 1 + g_rng() % SN() : 1 + g_rng() % 2);
  const uint32_t tn = 16 * sn;
  auto dim = [&](uint32_t tile) -> uint32_t {
    switch (g_rng() % 6) {
    case 0: return 1;
    case 1: return uint32_t(1 + g_rng() % tile);
    case 2: return tile;
    case 3: return uint32_t(tile + 1 + g_rng() % tile);
    case 4: return 2 * tile;
    default: return uint32_t(1 + g_rng() % (3 * tile));
    }
  };
  uint32_t K;
  switch (g_rng() % 6) {
  case 0: K = 1 + g_rng() % 16; break;
  case 1: K = 16; break;
  case 2: K = 17 + g_rng() % 16; break;
  case 3: K = 32; break;
  case 4: K = 33 + g_rng() % 31; break;
  default: K = 1 + g_rng() % 80; break;
  }
  uint32_t flags = 0;
  if (g_rng() % 5 < 2) {
    flags |= FLAG_ZERO_ACC;
  }
  if (g_rng() % 5 == 0) {
    flags |= FLAG_NO_TMA;
  }
  SwDesc d = gemm(dim(TILE_M), dim(tn), K, flags, sn);
  // leading dimensions that reach no address may be anything word aligned
  if (d.M == 1 && g_rng() % 2) { d.ldmA = 2 * (g_rng() % 4); d.ldmC = g_rng() % 4; d.ldmD = g_rng() % 4; }
  if (d.N == 1 && g_rng() % 2) {
    d.ldmB = 2 * (g_rng() % 4);
  }
  // C is not read under ZERO_ACC
  if ((flags & FLAG_ZERO_ACC) && g_rng() % 2) { d.ptrC |= g_rng() % 4; d.ldmC = g_rng() % 8; }
  return d;
}

// a descriptor that fails (at least) the check of a random error code
static DescIn rand_invalid() {
  SwDesc d = rand_gemm();
  uint64_t addr = new_desc_addr();
  switch (1 + g_rng() % 8) {
  case 1: addr += 1 + g_rng() % 63; break;
  case 2:
    switch (g_rng() % 3) {
    case 0: d.M = 0; break;
    case 1: d.N = 0; break;
    default: d.K = 0; break;
    }
    break;
  case 3: d.flags |= uint8_t(4u << (g_rng() % 6)); break;
  case 4: d.shape_n_size = (g_rng() % 2) ? 0 : uint8_t(SN() + 1 + g_rng() % 3); break;
  case 5: d.shape_policy = uint16_t(1 + g_rng() % 0xffff); break;
  case 6:
    if (g_rng() % 2) {
      d.fmt_s = uint8_t((g_rng() % 2) ? 0 : 3);
    } else {
      d.fmt_d = uint8_t(1 + g_rng() % 3);
    }
    break;
  case 7:
    switch (g_rng() % 5) {
    case 0: d.ptrA |= 1 + g_rng() % 3; break;
    case 1: d.ptrB |= 1 + g_rng() % 3; break;
    case 2: d.ptrD |= 1 + g_rng() % 3; break;
    case 3: d.ldmA |= 1; break;
    default: d.ldmB |= 1; break;
    }
    break;
  default:
    if (d.M < 2) {
      d.M = 2;
    }
    d.ldmD = uint32_t(d.N) - 1;
    break;
  }
  return at(d, addr);
}

///////////////////////////////////////////////////////////////////////////////
// Tests

static int g_test_id = 0;

static Case make_case(const std::string& name, const Profile& p, const std::vector<DescIn>& descs) {
  Case cs;
  cs.name = name;
  cs.prof = p;
  cs.descs = descs;
  cs.seed = g_rng();
  for (size_t i = 0; i < descs.size(); ++i) {
    StartPlan s;
    s.desc = int(i);
    s.ev = (i == 0) ? EV_BEGIN : EV_PREV_START;
    s.delay = 1;
    cs.starts.push_back(s);
  }
  return cs;
}

// a quiet case is part of a group that prints one line for all its cases
static void run(Bench& b, const Case& cs, bool quiet = false) {
  const uint64_t c0 = b.cycle();
  b.run_case(cs);
  if (!quiet) {
    std::printf("test %d: %s: PASSED (%zu descriptors, %llu cycles)\n", g_test_id++, cs.name.c_str(), cs.descs.size(),
                (unsigned long long)(b.cycle() - c0));
  }
}

// the reference decode itself must give the code a directed descriptor is built for
static DescIn expect_err(const SwDesc& d, uint64_t addr, uint32_t code) {
  const Dec e = ref_decode(to_line(d), addr & g_addr_mask);
  g_case = "descriptor construction";
  CHECK(e.err == code, "reference decode gives code %u for a descriptor built for code %u", e.err, code);
  g_case = "";
  return at(d, addr);
}

// descriptor shapes: tiles, K tiles, ragged edges, single row/column, flags
static void test_shapes(Bench& b, const Profile& p, const char* pname) {
  struct Shape {
    const char* name;
    SwDesc d;
  };
  std::vector<Shape> shapes;
  shapes.push_back({"one tile, one K tile, ZERO_ACC", gemm(TILE_M, TN(), 16, FLAG_ZERO_ACC, SN())});
  shapes.push_back({"one tile, three K tiles", gemm(TILE_M, TN(), 48, 0, SN())});
  shapes.push_back({"four tiles, one K tile", gemm(2 * TILE_M, 2 * TN(), 16, 0, SN())});
  shapes.push_back({"four tiles, three K tiles, short last K tile", gemm(2 * TILE_M, 2 * TN(), 40, 0, SN())});
#if ENGINE == 1
  shapes.push_back({"ragged 70 x 150 x 13, tile_n 48", gemm(70, 150, 13, 0, 3)});
  shapes.push_back({"tile_n 16, six tiles, two K tiles", gemm(2 * TILE_M, 48, 32, 0, 1)});
  shapes.push_back({"tile_n 48, ragged, ZERO_ACC", gemm(TILE_M + 3, 100, 21, FLAG_ZERO_ACC, 3)});
#else
  shapes.push_back({"ragged 37 x 21 x 27", gemm(37, 21, 27)});
  shapes.push_back({"six tiles, two K tiles", gemm(2 * TILE_M, 48, 32)});
  shapes.push_back({"ragged 35 x 40 x 21, ZERO_ACC", gemm(TILE_M + 3, 40, 21, FLAG_ZERO_ACC)});
#endif
  shapes.push_back({"1 x 1 x 1", gemm(1, 1, 1)});
  {
    SwDesc d = gemm(1, 2 * TN() + 5, 33, 0, SN()); // one row: ldmA, ldmC, ldmD reach no address
    d.ldmA = 0; d.ldmC = 0; d.ldmD = 0;
    shapes.push_back({"one row, leading dimensions 0", d});
    d = gemm(2 * TILE_M + 1, 1, 17, 0, SN());      // one column: ldmB reaches no address
    d.ldmB = 0;
    shapes.push_back({"one column, ldmB 0", d});
  }
  shapes.push_back({"NO_TMA, nine ragged tiles, three K tiles", gemm(2 * TILE_M + 5, 2 * TN() + 3, 40, FLAG_NO_TMA, SN())});
  shapes.push_back({"NO_TMA, ZERO_ACC, one tile", gemm(TILE_M, TN(), 16, FLAG_NO_TMA | FLAG_ZERO_ACC, SN())});
  shapes.push_back({"NO_TMA, one tile, two K tiles", gemm(TILE_M - 1, TN() - 1, 31, FLAG_NO_TMA, SN())});
  for (const Shape& s : shapes) {
    run(b, make_case(std::string(s.name) + " [" + pname + "]", p, {expect_err(s.d, new_desc_addr(), 0)}));
  }
}

// every error code, each term of the compound checks, their priority, and
// descriptors that look suspicious but are valid
static void test_errors(Bench& b) {
  std::vector<DescIn> bad, good;
  const SwDesc v = gemm(TILE_M + 1, TN() + 1, 20, 0, SN()); // two rows of tiles, two columns: every ldm is used
  SwDesc d;
  // 1: descriptor not line aligned
  for (uint64_t off : {1ull, 4ull, 32ull, 60ull, 63ull}) {
    bad.push_back(expect_err(v, new_desc_addr() + off, 1));
  }
  // 2: empty GEMM
  d = v; d.M = 0; bad.push_back(expect_err(d, new_desc_addr(), 2));
  d = v; d.N = 0; bad.push_back(expect_err(d, new_desc_addr(), 2));
  d = v; d.K = 0; bad.push_back(expect_err(d, new_desc_addr(), 2));
  // 3: unknown flag bits
  for (uint8_t f : {0x04, 0x80, 0xff, 0x43}) { d = v; d.flags = f; bad.push_back(expect_err(d, new_desc_addr(), 3)); }
  // 4: tile width not allowed for this engine
  for (uint32_t s : {0u, SN() + 1, 16u, 255u}) { d = v; d.shape_n_size = uint8_t(s); bad.push_back(expect_err(d, new_desc_addr(), 4)); }
  // 5: shape policy
  for (uint16_t s : {uint16_t(1), uint16_t(0x8000)}) { d = v; d.shape_policy = s; bad.push_back(expect_err(d, new_desc_addr(), 5)); }
  // 6: only fp16 operands with an fp32 result
  for (uint8_t f : {0, 1, 3, 9}) { d = v; d.fmt_s = f; bad.push_back(expect_err(d, new_desc_addr(), 6)); }
  for (uint8_t f : {1, 2, 4}) { d = v; d.fmt_d = f; bad.push_back(expect_err(d, new_desc_addr(), 6)); }
  // 7: pointers and row strides are multiples of 4 bytes
  d = v; d.ptrA |= 1; bad.push_back(expect_err(d, new_desc_addr(), 7));
  d = v; d.ptrA |= 2; bad.push_back(expect_err(d, new_desc_addr(), 7));
  d = v; d.ptrB |= 2; bad.push_back(expect_err(d, new_desc_addr(), 7));
  d = v; d.ptrD |= 3; bad.push_back(expect_err(d, new_desc_addr(), 7));
  d = v; d.ptrC |= 1; bad.push_back(expect_err(d, new_desc_addr(), 7));
  d = v; d.ldmA |= 1; bad.push_back(expect_err(d, new_desc_addr(), 7));
  d = v; d.ldmB |= 1; bad.push_back(expect_err(d, new_desc_addr(), 7));
  d = gemm(1, TN(), 7, 0, SN()); d.ldmA = 7; bad.push_back(expect_err(d, new_desc_addr(), 7)); // one row, odd K, ldmA = K
  // 8: the rows of D must not overlap in memory
  d = v; d.ldmD = uint32_t(d.N) - 1; bad.push_back(expect_err(d, new_desc_addr(), 8));
  d = v; d.ldmD = 0; bad.push_back(expect_err(d, new_desc_addr(), 8));
  // priority: the lowest code wins
  d = v; d.M = 0; d.flags = 0xff; d.shape_n_size = 0; d.shape_policy = 1; d.fmt_s = 0; d.ptrA |= 1; d.ldmD = 0;
  bad.push_back(expect_err(d, new_desc_addr() + 8, 1));
  bad.push_back(expect_err(d, new_desc_addr(), 2));
  d.M = 5; bad.push_back(expect_err(d, new_desc_addr(), 3));
  d.flags = 0; bad.push_back(expect_err(d, new_desc_addr(), 4));
  d.shape_n_size = uint8_t(SN()); bad.push_back(expect_err(d, new_desc_addr(), 5));
  d.shape_policy = 0; bad.push_back(expect_err(d, new_desc_addr(), 6));
  d.fmt_s = FMT_FP16; bad.push_back(expect_err(d, new_desc_addr(), 7));
  d.ptrA &= ~3ull; bad.push_back(expect_err(d, new_desc_addr(), 8));

  // valid although they look suspicious: rows of A and C and columns of B may
  // overlap in memory (they are only read), down to a stride of 0
  d = v; d.ldmA = 18; good.push_back(expect_err(d, new_desc_addr(), 0));
  d = v; d.ldmC = uint32_t(d.N) - 1; good.push_back(expect_err(d, new_desc_addr(), 0));
  d = v; d.ldmB = 18; good.push_back(expect_err(d, new_desc_addr(), 0));
  d = v; d.ldmC = 0; good.push_back(expect_err(d, new_desc_addr(), 0));
  d = gemm(TILE_M + 1, 1, 20, 0, SN()); d.ldmA = 0; good.push_back(expect_err(d, new_desc_addr(), 0));
  d = gemm(1, TN() + 1, 20, 0, SN()); d.ldmB = 0; good.push_back(expect_err(d, new_desc_addr(), 0));
  d = gemm(TILE_M + 1, TN() + 1, 20, FLAG_ZERO_ACC, SN()); d.ptrC |= 3; d.ldmC = 0; good.push_back(expect_err(d, new_desc_addr(), 0));
  d = gemm(1, TN() + 1, 20, 0, SN()); d.ldmA = 0; d.ldmC = 0; d.ldmD = 0; good.push_back(expect_err(d, new_desc_addr(), 0));
  d = gemm(TILE_M + 1, 1, 20, 0, SN()); d.ldmB = 0; good.push_back(expect_err(d, new_desc_addr(), 0));
  d = v; d.ldmA = 20; d.ldmB = 20; d.ldmC = d.N; d.ldmD = d.N; good.push_back(expect_err(d, new_desc_addr(), 0));
  d = v; d.ptrA |= 0xffffull << 48; d.ptrD |= 0x8000ull << 48; d.done = 0xffffffff; good.push_back(expect_err(d, new_desc_addr(), 0));
  d = gemm(3, 1, 1, 0, 1); d.ldmA = 2; d.ldmB = 0; d.ldmC = 1; d.ldmD = 1; good.push_back(expect_err(d, new_desc_addr(), 0));

  // each one alone, then all of them through the queue in groups
  for (const DescIn& di : bad) {
    run(b, make_case("invalid descriptor", prof_fast(), {di}), true);
  }
  std::printf("test %d: %zu invalid descriptors, one at a time: PASSED\n", g_test_id++, bad.size());
  std::vector<DescIn> all = bad;
  all.insert(all.end(), good.begin(), good.end());
  std::shuffle(all.begin(), all.end(), g_rng);
  for (size_t i = 0; i < all.size(); i += QUEUE_DEPTH) {
    std::vector<DescIn> grp(all.begin() + i, all.begin() + std::min(all.size(), i + QUEUE_DEPTH));
    Case cs = make_case("invalid and valid descriptors queued", (i % 2) ? prof_real() : prof_slow(), grp);
    for (StartPlan& s : cs.starts) {
      s.expect = 1;
    }
    run(b, cs, true);
  }
  std::printf("test %d: %zu invalid and valid descriptors through the queue: PASSED\n", g_test_id++, all.size());
}

// the largest M, N and K: the tile walk and the K-tile counter at their limits
static void test_limits(Bench& b) {
  SwDesc d = gemm(65535, 1, 1, 0, 1);
  run(b, make_case("M = 65535", prof_fast(), {expect_err(d, new_desc_addr(), 0)}));
  d = gemm(1, 65535, 1, FLAG_ZERO_ACC, SN());
  run(b, make_case("N = 65535", prof_fast(), {expect_err(d, new_desc_addr(), 0)}));
  d = gemm(1, 1, 65535, 0, 1);
  d.ldmA = 0; d.ldmB = 0;
  run(b, make_case("K = 65535", prof_fast(), {expect_err(d, new_desc_addr(), 0)}));
  d = gemm(TILE_M + 1, 2, 65534, FLAG_NO_TMA | FLAG_ZERO_ACC, 1);
  run(b, make_case("K = 65534, NO_TMA, two tiles", prof_fast(), {expect_err(d, new_desc_addr(), 0)}));
}

// queue capacity while a GEMM runs on a tile that is not its last one:
// QUEUE_DEPTH further starts get tickets, the next one is rejected
static void test_capacity(Bench& b) {
  std::vector<DescIn> descs;
  descs.push_back(fresh(gemm(TILE_M, 3 * TN(), 16, 0, SN()))); // three output tiles
  for (uint32_t i = 0; i < QUEUE_DEPTH + 2; ++i) {
    descs.push_back(fresh(gemm(1 + i, 2, 3, FLAG_ZERO_ACC)));
  }
  Case cs = make_case("queue full on a tile that is not the last", prof_real(), descs);
  cs.starts[0].expect = 1;
  cs.starts[1].ev = EV_ARR_FIRST; cs.starts[1].ref = 0; cs.starts[1].delay = 3;
  for (uint32_t i = 1; i <= QUEUE_DEPTH + 2; ++i) {
    cs.starts[i].expect = (i <= QUEUE_DEPTH) ? 1 : 0;
  }
  run(b, cs);
  const std::vector<DescRec>& r = b.recs();
  CHECK(r[QUEUE_DEPTH + 2].ev[EV_START] < r[0].ev[EV_ARR_LAST_TILE], "bench: the starts came after the last tile began");
}

// "Full" is the queue at the start of the cycle: a start request that arrives
// in the very cycle the control unit takes a descriptor out of the full queue
// is still rejected; one cycle later there is room.
static void test_reject_at_pop(Bench& b) {
  // (1) the queue is emptied by the next descriptor's start, after the flag
  {
    std::vector<DescIn> descs;
    descs.push_back(fresh(gemm(TILE_M, 2 * TN(), 16, FLAG_NO_TMA, SN())));
    for (uint32_t i = 0; i < QUEUE_DEPTH + 2; ++i) {
      descs.push_back(fresh(gemm(1 + i, 2, 3, FLAG_ZERO_ACC | FLAG_NO_TMA)));
    }
    Profile p = prof_fast();
    Case cs = make_case("start request in the cycle the queue is popped (next descriptor)", p, descs);
    cs.starts[1].ev = EV_ARR_FIRST; cs.starts[1].ref = 0; cs.starts[1].delay = 3;
    for (uint32_t i = 0; i <= QUEUE_DEPTH; ++i) {
      cs.starts[i].expect = 1;
    }
    // the flag is transferred in cycle f, the queue is popped in f+1
    cs.starts[QUEUE_DEPTH + 1].ev = EV_DF_XFER; cs.starts[QUEUE_DEPTH + 1].ref = 0; cs.starts[QUEUE_DEPTH + 1].delay = 1;
    cs.starts[QUEUE_DEPTH + 1].expect = 0;
    cs.starts[QUEUE_DEPTH + 2].ev = EV_PREV_START; cs.starts[QUEUE_DEPTH + 2].delay = 1;
    cs.starts[QUEUE_DEPTH + 2].expect = 1;
    run(b, cs);
    const std::vector<DescRec>& r = b.recs();
    CHECK(r[QUEUE_DEPTH + 1].ev[EV_START] == r[0].ev[EV_DF_XFER] + 1 && r[1].c_dr_req == r[0].ev[EV_DF_XFER] + 2,
          "bench: the request did not meet the pop");
  }
  // (2) the queue is popped by the lookahead, in the first cycle the last
  // output tile computes
  {
    std::vector<DescIn> descs;
    descs.push_back(fresh(gemm(TILE_M, 2 * TN(), 16, 0, SN())));
    for (uint32_t i = 0; i < QUEUE_DEPTH + 2; ++i) {
      descs.push_back(fresh(gemm(1 + i, 2, 3, FLAG_ZERO_ACC)));
    }
    Case cs = make_case("start request in the cycle the queue is popped (lookahead)", prof_fast(), descs);
    cs.starts[1].ev = EV_ARR_FIRST; cs.starts[1].ref = 0; cs.starts[1].delay = 3;
    for (uint32_t i = 0; i <= QUEUE_DEPTH; ++i) {
      cs.starts[i].expect = 1;
    }
    // first array kick of the last tile in cycle F: the lookahead pops in F+1
    cs.starts[QUEUE_DEPTH + 1].ev = EV_ARR_LAST_TILE; cs.starts[QUEUE_DEPTH + 1].ref = 0; cs.starts[QUEUE_DEPTH + 1].delay = 1;
    cs.starts[QUEUE_DEPTH + 1].expect = 0;
    cs.starts[QUEUE_DEPTH + 2].ev = EV_PREV_START; cs.starts[QUEUE_DEPTH + 2].delay = 1;
    cs.starts[QUEUE_DEPTH + 2].expect = (LOOKAHEAD != 0) ? 1 : 0;
    run(b, cs);
    const std::vector<DescRec>& r = b.recs();
    CHECK(r[QUEUE_DEPTH + 1].ev[EV_START] == r[0].ev[EV_ARR_LAST_TILE] + 1, "bench: the request did not meet the pop");
    if (LOOKAHEAD != 0) {
      CHECK(r[1].adopted && r[1].c_dr_req == r[0].ev[EV_ARR_LAST_TILE] + 2, "bench: the lookahead did not pop in the expected cycle");
    }
  }
}

// Lookahead: while the only output tile of a GEMM computes, the next
// descriptor is taken out of the queue, so one more start gets a ticket and
// its descriptor is read before the running one's done flag. Without the
// lookahead the same stimulus fills the queue one start earlier.
static void test_lookahead_capacity(Bench& b) {
  std::vector<DescIn> descs;
  descs.push_back(fresh(gemm(TILE_M, TN(), 64, 0, SN()))); // one output tile, four K tiles
  for (uint32_t i = 0; i < QUEUE_DEPTH + 2; ++i) {
    descs.push_back(fresh(gemm(2 + i, 3, 5, FLAG_ZERO_ACC)));
  }
  Case cs = make_case("queue capacity with the lookahead", prof_real(), descs);
  cs.starts[0].expect = 1;
  cs.starts[1].ev = EV_ARR_FIRST; cs.starts[1].ref = 0; cs.starts[1].delay = 5;
  const uint32_t room = QUEUE_DEPTH + ((LOOKAHEAD != 0) ? 1 : 0);
  for (uint32_t i = 1; i <= QUEUE_DEPTH + 2; ++i) {
    cs.starts[i].expect = (i <= room) ? 1 : 0;
  }
  run(b, cs);
  const std::vector<DescRec>& r = b.recs();
  CHECK(r[QUEUE_DEPTH + 2].ev[EV_START] < r[0].ev[EV_LAST_KDONE], "bench: starts sent after the GEMM left COMPUTE");
  if (LOOKAHEAD != 0) {
    CHECK(r[1].adopted && r[1].ev[EV_DR_XFER] < r[0].ev[EV_DF_XFER], "next descriptor not read before the running one's flag");
  } else {
    CHECK(!r[1].adopted && r[1].c_dr_req > r[0].ev[EV_DF_XFER], "descriptor read before the flag without lookahead");
  }
}

// a second descriptor submitted at chosen moments of the first one's end
static void test_submit_points(Bench& b) {
  struct Point {
    Ev ev;
    int64_t delay;
    bool ahead; // read ahead (when the lookahead is built and the first descriptor allows it)
  };
  const Point points[] = {
    {EV_ARR_LAST_TILE, 0, true},  {EV_ARR_LAST_TILE, 40, true},
    {EV_LAST_KDONE, -3, true},    {EV_LAST_KDONE, -2, true},    {EV_LAST_KDONE, -1, true},
    {EV_LAST_KDONE, 0, false},    {EV_LAST_KDONE, 1, false},    {EV_LAST_KDONE, 2, false},
    {EV_LAST_ST_KICK, 0, false},  {EV_LAST_ST_KICK, 1, false},  {EV_LAST_ST_KICK, 10, false},
    {EV_LAST_ST_DONE, 0, false},  {EV_LAST_ST_DONE, 1, false},  {EV_LAST_ST_DONE, 2, false},
    {EV_LAST_ST_DONE, 3, false},  {EV_LAST_ST_DONE, 4, false},
    {EV_DF_VALID, 0, false},      {EV_DF_VALID, 1, false},
    {EV_DF_XFER, 0, false},       {EV_DF_XFER, 1, false},       {EV_DF_XFER, 2, false},       {EV_DF_XFER, 9, false},
  };
  int n = 0;
  for (uint32_t flags : {0u, FLAG_NO_TMA}) {
    for (int port : {100, 40}) {
      for (const Point& pt : points) {
        Profile p = prof_real();
        p.port_ready_pct = port;
        Case cs = make_case("second descriptor at a chosen moment", p,
                            {fresh(gemm(TILE_M, 2 * TN(), 32, flags, SN())), fresh(gemm(TILE_M, TN(), 16, FLAG_ZERO_ACC, SN()))});
        cs.starts[1].ev = pt.ev; cs.starts[1].ref = 0; cs.starts[1].delay = pt.delay;
        cs.starts[0].expect = cs.starts[1].expect = 1;
        run(b, cs, true);
        const bool ahead = pt.ahead && (LOOKAHEAD != 0) && (flags == 0);
        CHECK(b.recs()[1].adopted == ahead, "second descriptor %s, expected %s (event %d %+lld)",
              b.recs()[1].adopted ? "read ahead" : "not read ahead", ahead ? "read ahead" : "not read ahead",
              int(pt.ev), (long long)pt.delay);
        ++n;
      }
    }
  }
  std::printf("test %d: second descriptor at %d chosen moments: PASSED\n", g_test_id++, n);
}

// The descriptor read of the next descriptor is still outstanding when the
// current one has stored its last tile: it waits, then continues with the
// next descriptor, whose first K tile could not be fetched ahead.
static void test_slow_desc_read(Bench& b) {
  Profile p = prof_fast();
  p.dr_lat_pct = 300;
  Case cs = make_case("descriptor read slower than the last tile", p,
                      {fresh(gemm(TILE_M, TN(), 16, FLAG_ZERO_ACC, SN())), fresh(gemm(TILE_M, TN(), 20, 0, SN())),
                       fresh(gemm(3, 3, 3, 0, 1))});
  cs.starts[1].ev = EV_ARR_FIRST; cs.starts[1].ref = 0; cs.starts[1].delay = 2;
  const Cov c0 = b.cov();
  run(b, cs);
  if (LOOKAHEAD != 0 && g_use_model) {
    CHECK(b.cov().final_desc_wait > c0.final_desc_wait, "the wait for an outstanding descriptor read was not reached");
    CHECK(b.cov().adopt_plain > c0.adopt_plain, "adoption without a prefetched first K tile was not reached");
  }
}

// A stand-in store that keeps st_rd_lock beyond st_done: the only way to see
// the first K tile of an output tile held by the lock of its half.
static void test_k0_lock(Bench& b) {
  Profile p = prof_fast();
  p.st_late_pct = 100;
  p.st_late_pct_min = 150; p.st_late_pct_max = 260;
  const uint64_t n0 = b.n_k0_lock_wait;
  run(b, make_case("lock outlives the store, ZERO_ACC", p,
                   {fresh(gemm(TILE_M, 4 * TN(), 16, FLAG_ZERO_ACC, SN())), fresh(gemm(TILE_M, 2 * TN(), 9, FLAG_ZERO_ACC, SN()))}));
  CHECK(b.n_k0_lock_wait > n0, "the first-K gate was not reached");
  const uint64_t a0 = b.n_accw_eff;
  run(b, make_case("lock outlives the store, C preload", p, {fresh(gemm(TILE_M, 4 * TN(), 16, 0, SN()))}));
  CHECK(b.n_accw_eff > a0, "C writes were not held by the lock");
  p.st_late_pct = 50;
  p.port_ready_pct = 30;
  run(b, make_case("lock outlives some stores, several descriptors", p,
                   {fresh(gemm(2 * TILE_M, 2 * TN(), 20, FLAG_ZERO_ACC, SN())), fresh(gemm(TILE_M, 3 * TN(), 16, 0, SN())),
                    fresh(gemm(TILE_M, TN(), 16, FLAG_ZERO_ACC | FLAG_NO_TMA, SN()))}));
}

// C preload of tile t+2 while the store of tile t still reads the same half
static void test_accw_block(Bench& b) {
  Profile p = prof_fast();
  p.st_lock_pct_min = 180; p.st_lock_pct_max = 300;
  p.ld_c_pct_min = 20; p.ld_c_pct_max = 40;
  const uint64_t a0 = b.n_accw_eff;
  run(b, make_case("C preload against a slow store", p, {fresh(gemm(TILE_M, 5 * TN(), 16, 0, SN()))}));
  CHECK(b.n_accw_eff > a0, "C writes were not held by the lock");
  p.port_ready_pct = 10;
  run(b, make_case("C preload against a slow store, two descriptors", p,
                   {fresh(gemm(2 * TILE_M, 2 * TN(), 12, 0, SN())), fresh(gemm(TILE_M, 3 * TN(), 16, 0, SN()))}));
}

// A descriptor adopted by lookahead reaches its tile store while the flag of
// its predecessor is still pending.
static void test_store_and_flag(Bench& b) {
  Profile p = prof_fast();
  p.st_lock_pct_min = 100; p.st_lock_pct_max = 150;
  p.st_post_pct_min = 150; p.st_post_pct_max = 200;
  p.port_ready_pct = 4;
  p.dr_lat_min = 1; p.dr_lat_max = 3;
  Case cs = make_case("tile store against a pending older flag", p,
                      {fresh(gemm(TILE_M, TN(), 16, FLAG_ZERO_ACC, SN())), fresh(gemm(TILE_M, TN(), 16, FLAG_ZERO_ACC, SN())),
                       fresh(gemm(TILE_M, 2 * TN(), 16, 0, SN()))});
  cs.starts[1].ev = EV_BEGIN; cs.starts[1].delay = 2;
  cs.starts[2].ev = EV_BEGIN; cs.starts[2].delay = 3;
  const Cov c0 = b.cov();
  run(b, cs);
  if (LOOKAHEAD != 0 && g_use_model) {
    CHECK(b.cov().retire_unarmed > c0.retire_unarmed, "no descriptor was retired while its last store ran");
    if (DONE_LOAD_GATE == 0) {
      CHECK(b.cov().store_held_flag > c0.store_held_flag, "no tile store was held back by a pending flag");
    } else {
      // with the load gate the store is handed off under the pending flag, and
      // the adoption of the third descriptor waits for that flag
      CHECK(b.cov().store_under_flag > c0.store_under_flag, "no tile was handed to the store while a flag was pending");
      CHECK(b.cov().adopt_wait_flag > c0.adopt_wait_flag, "no adoption was held by an older pending flag");
    }
  }
}

// events of independent blocks in the same cycle
static void test_coincidences(Bench& b) {
  Profile p = prof_real();
  p.align_ld_kdone = true;
  p.align_st_kdone = true;
  p.align_dr_st = true;
  p.dr_lat_min = 1; p.dr_lat_max = 2;
  const uint64_t a0 = b.n_ld_kdone, s0 = b.n_st_kdone, d0 = b.n_dr_st;
  for (uint32_t flags : {0u, FLAG_NO_TMA, FLAG_ZERO_ACC}) {
    Case cs = make_case("events aligned to the same cycle", p,
                        {fresh(gemm(TILE_M, 3 * TN(), 32, flags, SN())), fresh(gemm(TILE_M, 3 * TN(), 16, flags, SN())),
                         fresh(gemm(TILE_M + 1, TN(), 40, 0, SN()))});
    cs.starts[1].ev = EV_BEGIN; cs.starts[1].delay = 2;
    cs.starts[2].ev = EV_BEGIN; cs.starts[2].delay = 3;
    run(b, cs);
  }
  CHECK(b.n_ld_kdone > a0, "ld_done never met a ktile_done");
  CHECK(b.n_st_kdone > s0, "st_done never met the ktile_done of the next tile's last K tile");
  if (LOOKAHEAD != 0) {
    CHECK(b.n_dr_st > d0, "a descriptor response never met st_done");
  }
}

// the ticket counter skips 0 when it wraps
static void test_ticket_wrap(Bench& b) {
  b.reset();
  b.poke_ticket(0xfffffffeu);
  std::vector<DescIn> descs;
  for (int i = 0; i < 4; ++i) {
    descs.push_back(fresh(gemm(1 + i, 1, 1, FLAG_ZERO_ACC)));
  }
  Case cs = make_case("ticket counter wrap", prof_fast(), descs);
  for (size_t i = 1; i < 4; ++i) { cs.starts[i].ev = EV_DF_XFER; cs.starts[i].ref = int(i - 1); cs.starts[i].delay = 1; }
  for (StartPlan& s : cs.starts) {
    s.expect = 1;
  }
  run(b, cs);
  const std::vector<DescRec>& r = b.recs();
  CHECK(r[0].ticket == 0xfffffffeu && r[1].ticket == 0xffffffffu && r[2].ticket == 1 && r[3].ticket == 2,
        "tickets 0x%x 0x%x 0x%x 0x%x", r[0].ticket, r[1].ticket, r[2].ticket, r[3].ticket);
  b.reset();
}

// reset in the middle of the work returns everything to idle
static void test_reset(Bench& b) {
  int n = 0;
  for (uint64_t cycles : {1ull, 3ull, 9ull, 40ull, 150ull, 400ull, 900ull, 2500ull, 6000ull}) {
    Profile p = (n % 2) ? prof_real() : prof_slow();
    Case cs = make_case("reset in the middle", p,
                        {fresh(gemm(TILE_M, 2 * TN(), 40, 0, SN())), fresh(gemm(TILE_M, TN(), 16, 0, SN())), fresh(rand_gemm())});
    b.run_case_then_reset(cs, cycles);
    run(b, make_case("after a reset", prof_real(), {fresh(gemm(TILE_M, 2 * TN(), 20, 0, SN())), fresh(gemm(2, 2, 2))}), true);
    ++n;
  }
  std::printf("test %d: reset at %d points of a running queue: PASSED\n", g_test_id++, n);
}

// decoder against the reference for random lines, with an aligned and with a
// misaligned descriptor address on its address input
static void test_decode_sweep(Bench& b) {
  uint64_t hits[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  run(b, make_case("aligned descriptor before the decode sweep", prof_fast(), {fresh(gemm(2, 2, 2))}), true);
  CHECK((b.last_dd_addr() & 63) == 0, "bench: decode address not aligned");
  b.decode_sweep(200000, 7, hits);
  for (int e = 0; e <= 8; ++e) {
    if (e == 1) {
      continue;
    }
    CHECK(hits[e] > 100, "decode sweep: code %d seen only %llu times", e, (unsigned long long)hits[e]);
  }
  uint64_t hits1[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  run(b, make_case("misaligned descriptor before the decode sweep", prof_fast(), {at(gemm(2, 2, 2), new_desc_addr() + 20)}), true);
  CHECK((b.last_dd_addr() & 63) == 20, "bench: decode address not misaligned");
  b.decode_sweep(20000, 8, hits1);
  CHECK(hits1[1] == 20000, "decode sweep with a misaligned address: code 1 seen %llu times", (unsigned long long)hits1[1]);
  hits[1] += hits1[1];
  std::printf("test %d: decode sweep, 220000 lines: PASSED (codes 0..8 seen %llu %llu %llu %llu %llu %llu %llu %llu %llu times)\n",
              g_test_id++, (unsigned long long)hits[0], (unsigned long long)hits[1], (unsigned long long)hits[2],
              (unsigned long long)hits[3], (unsigned long long)hits[4], (unsigned long long)hits[5],
              (unsigned long long)hits[6], (unsigned long long)hits[7], (unsigned long long)hits[8]);
}

// random descriptors, submission times and delays
static void test_random(Bench& b, int count) {
  const uint64_t c0 = b.cycle();
  for (int i = 0; i < count; ++i) {
    const int nd = 1 + int(g_rng() % 6);
    std::vector<DescIn> descs;
    for (int j = 0; j < nd; ++j) {
      descs.push_back((g_rng() % 8 == 0) ? rand_invalid() : fresh(rand_gemm()));
    }
    Case cs = make_case("random " + std::to_string(i), prof_random(), descs);
    for (int j = 1; j < nd; ++j) {
      StartPlan& s = cs.starts[j];
      switch (g_rng() % 10) {
      case 0: case 1: case 2: s.ev = EV_PREV_START; s.delay = 1; break;
      case 3: s.ev = EV_PREV_START; s.delay = rr(2, 60); break;
      case 4: s.ev = EV_PREV_START; s.delay = rr(100, 3000); break;
      case 5: s.ev = EV_ARR_LAST_TILE; s.ref = j - 1; s.delay = rr(0, 300); break;
      case 6: s.ev = EV_LAST_KDONE; s.ref = j - 1; s.delay = rr(-4, 4); break;
      case 7: s.ev = EV_LAST_ST_KICK; s.ref = j - 1; s.delay = rr(0, 4); break;
      case 8: s.ev = EV_LAST_ST_DONE; s.ref = j - 1; s.delay = rr(0, 6); break;
      default: s.ev = EV_DF_XFER; s.ref = j - 1; s.delay = rr(0, 4); break;
      }
    }
    run(b, cs, true);
  }
  std::printf("test %d: %d random cases: PASSED (%llu cycles)\n", g_test_id++, count, (unsigned long long)(b.cycle() - c0));
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "+relations_only") == 0) {
      g_use_model = false;
    }
  }
  // registers without a reset start with random values
  Verilated::randReset(2);
  Verilated::randSeed(20261210);
  // DTCU_RAND_RESET selects the initial values of registers without reset:
  // 0 = all zeros, 1 = all ones, 2 = random (seed DTCU_RAND_SEED)
  if (const char* e = std::getenv("DTCU_RAND_RESET")) Verilated::randReset(std::atoi(e));
  if (const char* e = std::getenv("DTCU_RAND_SEED")) Verilated::randSeed(std::atoi(e));

  Bench bench;
  std::printf("DTCU control unit test: ENGINE=%d LOOKAHEAD=%d DONE_LOAD_GATE=%d (tile %u x %u, queue %u)%s\n",
              ENGINE, LOOKAHEAD, DONE_LOAD_GATE, TILE_M, TILE_N_MAX, QUEUE_DEPTH,
              g_use_model ? "" : ", sequences and relations only");

  test_shapes(bench, prof_fast(), "fast");
  test_shapes(bench, prof_real(), "realistic delays");
  test_shapes(bench, prof_slow(), "slow");
  test_errors(bench);
  test_limits(bench);
  test_capacity(bench);
  test_reject_at_pop(bench);
  test_lookahead_capacity(bench);
  test_submit_points(bench);
  test_slow_desc_read(bench);
  test_k0_lock(bench);
  test_accw_block(bench);
  test_store_and_flag(bench);
  test_coincidences(bench);
  test_ticket_wrap(bench);
  test_reset(bench);
  test_decode_sweep(bench);
  test_random(bench, 400);

  // every situation the rules distinguish must have occurred
  const Cov& cv = bench.cov();
  g_case = "coverage";
  CHECK(bench.n_opw_eff > 0, "opw_block never held an operand write");
  CHECK(bench.n_accw_eff > 0, "accw_block never held a C write");
  CHECK(bench.n_k0_lock_wait > 0, "first-K gate never reached");
  CHECK(bench.n_desc_wait > 0, "no descriptor wait cycle");
  CHECK(bench.n_ld_kdone > 0 && bench.n_st_kdone > 0, "same-cycle events not reached");
  if (LOOKAHEAD != 0) {
    CHECK(bench.n_lookahead > 0 && bench.n_dr_st > 0, "lookahead never engaged");
  } else {
    CHECK(bench.n_lookahead == 0, "lookahead engaged in a build without it");
  }
  if (DONE_LOAD_GATE != 0) {
    CHECK(bench.n_gate_eff > 0, "ld_gate never held a line issue");
  } else {
    CHECK(bench.n_gate_eff == 0, "ld_gate held a line issue in a build without the load gate");
  }
  if (g_use_model) {
    CHECK(cv.b2b > 0, "no back-to-back K tiles");
    CHECK(cv.fetch_on_empty > 0 && cv.store_block > 0 && cv.lk_next_tile > 0 && cv.no_tma > 0, "NO_TMA paths not reached");
    CHECK(cv.ahead_tile > 0, "next tile's first K tile never fetched ahead");
    CHECK(cv.rejects > 0 && cv.accepts > 0, "queue full never reached");
    CHECK(cv.fresh_from_done_wait > 0, "no descriptor started straight after its predecessor's flag");
    for (int e = 0; e <= 8; ++e) {
      CHECK(cv.err[e] > 0, "no descriptor with error code %d", e);
    }
    if (LOOKAHEAD != 0) {
      CHECK(cv.read_ahead > 0, "lookahead never engaged");
      CHECK(cv.ahead_desc > 0 && cv.adopt_prefetched > 0, "next descriptor's first K tile never fetched ahead");
      CHECK(cv.adopt_plain > 0 && cv.adopt_invalid > 0 && cv.final_desc_wait > 0, "adoption paths not reached");
      CHECK(cv.retire_unarmed > 0, "no descriptor retired while its last store ran");
      if (DONE_LOAD_GATE == 0) {
        CHECK(cv.store_held_flag > 0, "no tile store held back by a pending flag");
        // without the load gate a descriptor cannot reach its end while an
        // older flag is pending: its own tile stores wait for that flag
        CHECK(cv.adopt_wait_flag == 0, "adoption held by an older flag without the load gate");
      } else {
        CHECK(cv.store_under_flag > 0 && cv.adopt_wait_flag > 0, "paths under a pending flag not reached");
      }
    } else {
      CHECK(cv.read_ahead == 0 && cv.adopt_prefetched + cv.adopt_plain + cv.adopt_invalid == 0, "lookahead engaged in a build without it");
    }
  }
  g_case = "";

  std::printf("occurrences: opw_block waits %llu, accw_block waits %llu, first-K lock waits %llu, ld_gate waits %llu, "
              "descriptor-wait cycles %llu\n",
              (unsigned long long)bench.n_opw_eff, (unsigned long long)bench.n_accw_eff, (unsigned long long)bench.n_k0_lock_wait,
              (unsigned long long)bench.n_gate_eff, (unsigned long long)bench.n_desc_wait);
  std::printf("occurrences: lookahead reads %llu, same-cycle ld_done/ktile_done %llu, st_done/ktile_done %llu, "
              "descriptor response/st_done %llu\n",
              (unsigned long long)bench.n_lookahead, (unsigned long long)bench.n_ld_kdone, (unsigned long long)bench.n_st_kdone,
              (unsigned long long)bench.n_dr_st);
  if (g_use_model) {
    std::printf("occurrences: back-to-back K tiles %llu, adoptions with the first K tile fetched ahead %llu, fetched after %llu, "
                "of an invalid descriptor %llu\n",
                (unsigned long long)cv.b2b, (unsigned long long)cv.adopt_prefetched, (unsigned long long)cv.adopt_plain,
                (unsigned long long)cv.adopt_invalid);
    std::printf("occurrences: starts accepted %llu, rejected %llu, store held by a flag %llu cycles, stores under a flag %llu, "
                "adoption held by a flag %llu cycles\n",
                (unsigned long long)cv.accepts, (unsigned long long)cv.rejects, (unsigned long long)cv.store_held_flag,
                (unsigned long long)cv.store_under_flag, (unsigned long long)cv.adopt_wait_flag);
  }
  std::printf("PASSED! (%llu cases, %llu cycles)\n", (unsigned long long)bench.n_cases, (unsigned long long)bench.cycle());
  return 0;
}
