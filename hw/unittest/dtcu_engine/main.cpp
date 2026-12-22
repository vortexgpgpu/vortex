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

// Unit test of one DTCU engine, end to end.
//
// The testbench is the cores and the memory. It builds GEMM descriptors and
// their operands in a sparse functional memory, submits the descriptors, and
// serves the engine's memory ports with random latency, reordered responses
// and random back-pressure.
//
// Expected results follow SimX: per output element the accumulator starts
// from C (or 0), and every K tile adds two chained FEDPs (K words 0-3, then
// 4-7), with K words beyond K zeroed and the odd last element masked. The FEDP
// arithmetic comes from stand-alone instances of the cell the engine is built
// from, so the comparison is bit-exact for any FEDP type.
//
// Checked: the final memory byte for byte (D inside the matrix, nothing
// else changed, done flags); every request against the lines the descriptors
// allow, with its port, tag, byte enables and count; the done flag of each
// descriptor exactly once, in ticket order and only after its last D line was
// acknowledged; tickets and queue capacity; busy; the counters; no hang.

#include "VVX_dtcu_engine_top.h"
#include <verilated.h>
#if VM_COVERAGE
#include <verilated_cov.h>
#endif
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
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// FEDP_SOFT: the engine is built with the DPI FEDP (softfloat). The SimX
// reference then computes with the softfloat calls of sim/simx/tcu/tcu_fedp.h
// instead of the wrapper's FEDP cells.
// FEDP_CMP: the engine keeps its synthesizable FEDP; every result of the
// wrapper's FEDP cells is also computed with the softfloat calls of SimX and
// the differences are counted (how far the synthesizable cell is from SimX).
#if defined(FEDP_SOFT) || defined(FEDP_CMP)
#include <rvfloats.h>
#endif
#include "cov_gen.h"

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
static const bool     CLUSTER     = true;  // one memory port, A stationary
static const uint32_t TILE_M      = 64;
static const uint32_t TILE_N_MAX  = 128;
static const uint32_t NUM_PE      = 16;
static const uint32_t QUEUE_DEPTH = 8;
#else
static const bool     CLUSTER     = false; // read port and D port, B stationary
static const uint32_t TILE_M      = 32;
static const uint32_t TILE_N_MAX  = 16;
static const uint32_t NUM_PE      = 4;
static const uint32_t QUEUE_DEPTH = 2;
#endif

static const uint32_t SHAPE_N_MAX = TILE_N_MAX / 16;
static const uint32_t FEDP_K      = 4;  // words per FEDP
static const uint32_t FMT_FP32    = 0;  // VX_tcu_pkg::TCU_FP32_ID
static const uint32_t FMT_FP16    = 2;  // VX_tcu_pkg::TCU_FP16_ID
static const uint32_t ADDR_W      = 48;
static const uint64_t ADDR_MASK   = (1ull << ADDR_W) - 1;

static const uint32_t FLAG_ZERO_ACC = 1;
static const uint32_t FLAG_NO_TMA   = 2;

// request tag = {kind[1:0], slot[3:0]}
static const uint32_t KIND_A = 0, KIND_B = 1, KIND_C = 2, KIND_X = 3;
static const uint32_t XTAG_DESC = 0, XTAG_STORE = 1, XTAG_DONE = 2;

static const uint64_t WATCHDOG_CYCLES = 200000;

// stricter checks, enabled with --exact
//   tickets:   a start is rejected exactly when the queue is full at the start of its cycle
//   busy:      busy is 1 while a ticket response waits
//   desc wait: perf_desc_wait_cycles equals the cycles with ev_desc_wait
static bool g_exact = false;
// a rougher random mix (--more): up to 12 descriptors, more invalid ones, longer ticket
// stalls and a slower memory
static bool g_more = false;

static uint64_t timestamp = 0;
static uint64_t g_cycle = 0;
static std::string g_test = "startup";

double sc_time_stamp() {
  return timestamp;
}

bool sim_trace_enabled() {
  return true;
}

#define CHECK(x, ...)                                                   \
  do {                                                                  \
    if (x)                                                              \
      break;                                                            \
    std::printf("FAILED: %s (line %d, cycle %llu, %s): ", #x, __LINE__, \
                (unsigned long long)g_cycle, g_test.c_str());           \
    std::printf(__VA_ARGS__);                                           \
    std::printf("\n");                                                  \
    std::fflush(stdout);                                                \
    std::exit(1);                                                       \
  } while (false)

///////////////////////////////////////////////////////////////////////////////
// Sparse functional memory. A byte that was never written reads as a fixed
// pattern of its address, so a load from the wrong place is not silently zero.

typedef std::array<uint8_t, 64> Line;

static uint8_t fresh_byte(uint64_t addr) {
  uint64_t x = addr * 0x9E3779B97F4A7C15ull;
  x ^= x >> 29;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 32;
  return uint8_t(x);
}

class Memory {
public:
  void clear() { map_.clear(); }

  Line& line(uint64_t la) {
    auto it = map_.find(la);
    if (it == map_.end()) {
      Line l;
      for (uint32_t i = 0; i < 64; ++i) l[i] = fresh_byte(la * 64 + i);
      it = map_.emplace(la, l).first;
    }
    return it->second;
  }

  uint8_t rd8(uint64_t a) { a &= ADDR_MASK; return this->line(a >> 6)[a & 63]; }
  void wr8(uint64_t a, uint8_t v) { a &= ADDR_MASK; this->line(a >> 6)[a & 63] = v; }

  uint32_t rd32(uint64_t a) {
    uint32_t v = 0;
    for (uint32_t i = 0; i < 4; ++i) v |= uint32_t(this->rd8(a + i)) << (8 * i);
    return v;
  }
  void wr32(uint64_t a, uint32_t v) {
    for (uint32_t i = 0; i < 4; ++i) this->wr8(a + i, uint8_t(v >> (8 * i)));
  }
  void wr16(uint64_t a, uint16_t v) {
    this->wr8(a, uint8_t(v));
    this->wr8(a + 1, uint8_t(v >> 8));
  }
  void wr64(uint64_t a, uint64_t v) {
    this->wr32(a, uint32_t(v));
    this->wr32(a + 4, uint32_t(v >> 32));
  }

  std::unordered_map<uint64_t, Line>& map() { return map_; }

private:
  std::unordered_map<uint64_t, Line> map_;
};

///////////////////////////////////////////////////////////////////////////////
// SimX reference: the functional part of sim/simx/dtcu/dtcu.cpp and
// dtcu_tma.cpp, written out again with the names and the loop order of the
// sources (paper configuration: fp16 operands, fp32 accumulator, tcK = 4,
// VX_CFG_DTCU_D_PRETOUCH = 0). Per output tile it produces the line list of
// every load kick (build_op_req_lines_ with coalesce_to_lines_d), the
// scratchpad contents (load_operands_into, load_acc_into_), the result of
// execute_mma and the D stores (build_out_req_lines_, build_store_payload_).
//
// Two things differ from the sources, neither of them functional. The FEDPs
// of a K tile are evaluated in two batches (K words 0-3 of every element,
// then K words 4-7), which gives the element-wise chain of execute_mma; and
// elements outside the matrix are not evaluated (SimX computes them from
// zero-filled operands and never stores them). Addresses are kept in 64 bits
// as in SimX and reduced to the memory address width where memory is touched.

namespace simx {

static const uint32_t TILE_K_WORDS = 8;              // DTCU_TILE_K_WORDS
static const uint64_t LINE_MASK    = 64 - 1;         // kL2LineMask, kL1LineMask: VX_CFG_MEM_BLOCK_SIZE - 1
static const uint32_t TC_K         = 4;              // cfg::tcK at NUM_THREADS = 32

enum { DEST_READ = 0, DEST_OUT = 1 };

struct DescT { // dtensor_desc_t
  uint64_t ptrA = 0, ptrB = 0, ptrC = 0, ptrD = 0;
  uint32_t ldmA = 0, ldmB = 0, ldmC = 0, ldmD = 0;
  uint32_t M = 0, N = 0, K = 0;
  uint32_t flags = 0;
  uint32_t shape_n_size = 0;
};

struct StoreLine {
  uint64_t line = 0;   // byte address of the line, 64 bits
  uint64_t byteen = 0;
  Line     data{};
};

struct TileRes {
  uint32_t m_idx = 0, n_idx = 0;
  std::vector<std::vector<std::pair<uint64_t, int>>> kicks; // per K tile: (line byte address, destination), first-touch order
  std::vector<StoreLine> stores;                            // out_req_lines_ order
};

// d[i] = FEDP(a[4i..4i+3], b[4i..4i+3], c[i])
typedef std::function<void(const std::vector<uint32_t>&, const std::vector<uint32_t>&,
                           const std::vector<uint32_t>&, std::vector<uint32_t>&)> FedpBatch;

static inline uint64_t line_base(uint64_t addr) { return addr & ~LINE_MASK; }

class Model {
public:
  Model(bool cluster, Memory& mem, FedpBatch fedp) : cluster_(cluster), mem_(mem), fedp_(fedp) {}

  void run(const DescT& desc, std::vector<TileRes>& out) {
    desc_ = desc;
    // geom_of_ (dtcu.cpp:185-239) and init_tile_state_ (:241-261)
    in_sz_ = 2;                                              // elem_size_bytes(fp16)
    tile_m_ = cluster_ ? 64 : 32;                            // dtcu_tile_m_of
    tile_n_ = desc.shape_n_size * 16;                        // dtcu_tile_n
    tile_k_ = TILE_K_WORDS * (4 / in_sz_);                   // dtcu_tile_k
    smem_n_stride_ = cluster_ ? 128 : 16;                    // dtcu_tile_n_max_of
    tiles_m_ = (desc.M + tile_m_ - 1) / tile_m_;
    tiles_n_ = (desc.N + tile_n_ - 1) / tile_n_;
    tiles_k_ = (desc.K + tile_k_ - 1) / tile_k_;
    shm_a_.assign(tile_m_ * TILE_K_WORDS, 0);
    shm_b_.assign(TILE_K_WORDS * smem_n_stride_, 0);
    accum_.assign(tile_m_ * smem_n_stride_, 0);

    uint32_t m_idx = 0, n_idx = 0;
    for (;;) {
      TileRes tr;
      tr.m_idx = m_idx;
      tr.n_idx = n_idx;
      tma_m_ = m_idx;
      tma_n_ = n_idx;
      for (uint32_t k_idx = 0; k_idx < tiles_k_; ++k_idx) {
        // start_prefetch (dtcu_tma.cpp:741-777) ... FILL (:897-899)
        std::vector<std::pair<uint64_t, int>> lines;
        this->build_op_req_lines_(k_idx, lines);
        fetched_.clear();
        for (auto& l : lines) fetched_.insert(l.first);
        this->load_operands_into(k_idx);
        this->execute_mma();
        tr.kicks.push_back(lines);
      }
      // start_store (dtcu_tma.cpp:953-975)
      tma_store_m_ = m_idx;
      tma_store_n_ = n_idx;
      this->start_store(tr.stores);
      for (auto& st : tr.stores) {
        for (uint32_t i = 0; i < 64; ++i)
          if ((st.byteen >> i) & 1) mem_.wr8(st.line + i, st.data[i]);
      }
      out.push_back(tr);
      // next_tile_coord_ (dtcu.h:286-290)
      if (++n_idx < tiles_n_) continue;
      n_idx = 0;
      if (++m_idx < tiles_m_) continue;
      break;
    }
  }

private:
  // dtcu_tma.cpp:380-416
  uint64_t calculate_base_A_(uint32_t k_idx) const {
    uint64_t row = uint64_t(tma_m_) * tile_m_;
    uint64_t col = uint64_t(k_idx) * tile_k_;
    return desc_.ptrA + (row * desc_.ldmA + col) * in_sz_;
  }
  uint64_t calculate_base_B_(uint32_t k_idx) const {
    uint64_t row = uint64_t(k_idx) * tile_k_;
    uint64_t col = uint64_t(tma_n_) * tile_n_;
    return desc_.ptrB + (row + col * desc_.ldmB) * in_sz_;
  }
  uint64_t calculate_base_C_() const {
    uint64_t row = uint64_t(tma_m_) * tile_m_;
    uint64_t col = uint64_t(tma_n_) * tile_n_;
    return desc_.ptrC + (row * desc_.ldmC + col) * 4;
  }
  uint64_t calculate_base_D_() const {
    uint64_t row = uint64_t(tma_store_m_) * tile_m_;
    uint64_t col = uint64_t(tma_store_n_) * tile_n_;
    return desc_.ptrD + (row * desc_.ldmD + col) * 4;
  }

  // dtcu_tma.cpp:428-450
  bool row_in_bounds_(uint32_t m_idx, uint32_t m) const { return uint64_t(m_idx) * tile_m_ + m < desc_.M; }
  bool col_in_bounds_(uint32_t n_idx, uint32_t n) const { return uint64_t(n_idx) * tile_n_ + n < desc_.N; }
  uint32_t k_word_valid_elems_(uint32_t k_idx, uint32_t kw) const {
    const uint32_t epw = 4 / in_sz_;
    const uint64_t k0 = uint64_t(k_idx) * tile_k_ + uint64_t(kw) * epw;
    if (k0 >= desc_.K) return 0;
    return uint32_t(std::min<uint64_t>(epw, desc_.K - k0));
  }
  static uint32_t mask_k_word(uint32_t word, uint32_t valid_elems, uint32_t in_sz) {
    const uint32_t bits = valid_elems * in_sz * 8;
    if (bits == 0) return 0;
    if (bits >= 32) return word;
    return word & ((uint32_t(1) << bits) - 1);
  }

  // read_from_lines_ (dtcu_tma.cpp:333-347): a word is read from the lines of this kick
  uint32_t read_word_(uint64_t addr) const {
    uint32_t v = 0;
    for (uint32_t i = 0; i < 4; ++i) {
      CHECK(fetched_.count(line_base(addr + i)) != 0, "SimX reference: line of address 0x%llx not fetched (DTCU TLM: line not fetched)",
            (unsigned long long)(addr + i));
      v |= uint32_t(mem_.rd8(addr + i)) << (8 * i);
    }
    return v;
  }

  // coalesce_to_lines_d (dtcu_tma.cpp:102-129)
  static void coalesce_to_lines_d(const std::vector<std::pair<uint64_t, int>>& addrs, uint32_t bytes,
                                  std::vector<std::pair<uint64_t, int>>& out) {
    std::unordered_map<uint64_t, uint32_t> slot;
    auto touch = [&](uint64_t line, int d) {
      auto it = slot.find(line);
      if (it == slot.end()) {
        slot.emplace(line, uint32_t(out.size()));
        out.push_back({line, d});
      } else if (d == DEST_OUT) {
        out[it->second].second = DEST_OUT;
      }
    };
    for (const auto& ad : addrs) {
      uint64_t l0 = line_base(ad.first);
      uint64_t l1 = line_base(ad.first + bytes - 1);
      touch(l0, ad.second);
      if (l1 != l0) touch(l1, ad.second);
    }
  }

  // build_op_req_lines_ (dtcu_tma.cpp:534-625), without the D pre-touch
  void build_op_req_lines_(uint32_t k_idx, std::vector<std::pair<uint64_t, int>>& out) const {
    const uint32_t elems_per_word = 4 / in_sz_;
    std::vector<std::pair<uint64_t, int>> op_addrs;
    uint64_t baseA = this->calculate_base_A_(k_idx);
    for (uint32_t m = 0; m < tile_m_; ++m) {
      if (!this->row_in_bounds_(tma_m_, m)) continue;
      for (uint32_t kw = 0; kw < TILE_K_WORDS; ++kw) {
        if (this->k_word_valid_elems_(k_idx, kw) == 0) continue;
        uint64_t addr = baseA + (uint64_t(m) * desc_.ldmA + uint64_t(kw) * elems_per_word) * in_sz_;
        op_addrs.emplace_back(addr, DEST_READ);
      }
    }
    uint64_t baseB = this->calculate_base_B_(k_idx);
    for (uint32_t kw = 0; kw < TILE_K_WORDS; ++kw) {
      if (this->k_word_valid_elems_(k_idx, kw) == 0) continue;
      for (uint32_t n = 0; n < tile_n_; ++n) {
        if (!this->col_in_bounds_(tma_n_, n)) continue;
        uint64_t addr = baseB + (uint64_t(kw) * elems_per_word + uint64_t(n) * desc_.ldmB) * in_sz_;
        op_addrs.emplace_back(addr, DEST_READ);
      }
    }
    if (k_idx == 0 && (desc_.flags & 0x1) == 0) {
      uint64_t baseC = this->calculate_base_C_();
      for (uint32_t m = 0; m < tile_m_; ++m) {
        if (!this->row_in_bounds_(tma_m_, m)) continue;
        for (uint32_t n = 0; n < tile_n_; ++n) {
          if (!this->col_in_bounds_(tma_n_, n)) continue;
          uint64_t addr = baseC + (uint64_t(m) * desc_.ldmC + n) * 4;
          op_addrs.emplace_back(addr, DEST_OUT);
        }
      }
    }
    coalesce_to_lines_d(op_addrs, 4, out);
  }

  // load_acc_into_ (dtcu_tma.cpp:455-481)
  void load_acc_into_() {
    if (desc_.flags & 0x1) {
      std::fill(accum_.begin(), accum_.end(), 0u);
    } else {
      uint64_t baseC = this->calculate_base_C_();
      for (uint32_t m = 0; m < tile_m_; ++m) {
        for (uint32_t n = 0; n < tile_n_; ++n) {
          if (!this->row_in_bounds_(tma_m_, m) || !this->col_in_bounds_(tma_n_, n)) {
            accum_[m * tile_n_ + n] = 0;
            continue;
          }
          uint64_t addr = baseC + (uint64_t(m) * desc_.ldmC + n) * 4;
          accum_[m * tile_n_ + n] = this->read_word_(addr);
        }
      }
    }
  }

  // load_operands_into (dtcu_tma.cpp:483-528)
  void load_operands_into(uint32_t k_idx) {
    const uint32_t elems_per_word = 4 / in_sz_;
    if (k_idx == 0) this->load_acc_into_();
    uint64_t baseA = this->calculate_base_A_(k_idx);
    for (uint32_t m = 0; m < tile_m_; ++m) {
      const bool row_ok = this->row_in_bounds_(tma_m_, m);
      for (uint32_t kw = 0; kw < TILE_K_WORDS; ++kw) {
        const uint32_t valid = this->k_word_valid_elems_(k_idx, kw);
        uint32_t word = 0;
        if (row_ok && valid != 0) {
          uint64_t addr = baseA + (uint64_t(m) * desc_.ldmA + uint64_t(kw) * elems_per_word) * in_sz_;
          word = mask_k_word(this->read_word_(addr), valid, in_sz_);
        }
        shm_a_[m * TILE_K_WORDS + kw] = word;
      }
    }
    uint64_t baseB = this->calculate_base_B_(k_idx);
    for (uint32_t kw = 0; kw < TILE_K_WORDS; ++kw) {
      const uint32_t valid = this->k_word_valid_elems_(k_idx, kw);
      for (uint32_t n = 0; n < tile_n_; ++n) {
        uint32_t word = 0;
        if (valid != 0 && this->col_in_bounds_(tma_n_, n)) {
          uint64_t addr = baseB + (uint64_t(kw) * elems_per_word + uint64_t(n) * desc_.ldmB) * in_sz_;
          word = mask_k_word(this->read_word_(addr), valid, in_sz_);
        }
        shm_b_[kw * smem_n_stride_ + n] = word;
      }
    }
  }

  // execute_mma (dtcu.cpp:491-521), the elements inside the matrix
  void execute_mma() {
    std::vector<uint32_t> idx;
    for (uint32_t m = 0; m < tile_m_; ++m) {
      if (!this->row_in_bounds_(tma_m_, m)) continue;
      for (uint32_t n = 0; n < tile_n_; ++n)
        if (this->col_in_bounds_(tma_n_, n)) idx.push_back(m * tile_n_ + n);
    }
    std::vector<uint32_t> a(idx.size() * TC_K), b(idx.size() * TC_K), c(idx.size()), d;
    for (size_t i = 0; i < idx.size(); ++i) c[i] = accum_[idx[i]];
    for (uint32_t kw = 0; kw < TILE_K_WORDS; kw += TC_K) {
      for (size_t i = 0; i < idx.size(); ++i) {
        const uint32_t m = idx[i] / tile_n_, n = idx[i] % tile_n_;
        for (uint32_t z = 0; z < TC_K; ++z) {
          a[i * TC_K + z] = shm_a_[m * TILE_K_WORDS + kw + z];
          b[i * TC_K + z] = shm_b_[(kw + z) * smem_n_stride_ + n];
        }
      }
      fedp_(a, b, c, d);
      c = d;
    }
    for (size_t i = 0; i < idx.size(); ++i) accum_[idx[i]] = c[i];
  }

  // start_store with build_out_req_lines_ (dtcu_tma.cpp:668-696) and build_store_payload_ (:700-739)
  void start_store(std::vector<StoreLine>& out) const {
    const uint64_t baseD = this->calculate_base_D_();
    std::vector<uint64_t> lines;
    std::unordered_set<uint64_t> seen;
    for (uint32_t m = 0; m < tile_m_; ++m) {
      if (!this->row_in_bounds_(tma_store_m_, m)) continue;
      for (uint32_t n = 0; n < tile_n_; ++n) {
        if (!this->col_in_bounds_(tma_store_n_, n)) continue;
        uint64_t addr = baseD + (uint64_t(m) * desc_.ldmD + n) * 4;
        uint64_t l0 = line_base(addr), l1 = line_base(addr + 4 - 1);
        if (seen.insert(l0).second) lines.push_back(l0);
        if (l1 != l0 && seen.insert(l1).second) lines.push_back(l1);
      }
    }
    std::unordered_map<uint64_t, uint32_t> line_idx;
    out.assign(lines.size(), StoreLine());
    for (uint32_t i = 0; i < lines.size(); ++i) {
      line_idx[lines[i]] = i;
      out[i].line = lines[i];
      out[i].data.fill(0);
    }
    for (uint32_t m = 0; m < tile_m_; ++m) {
      if (!this->row_in_bounds_(tma_store_m_, m)) continue;
      for (uint32_t n = 0; n < tile_n_; ++n) {
        if (!this->col_in_bounds_(tma_store_n_, n)) continue;
        uint64_t addr = baseD + (uint64_t(m) * desc_.ldmD + n) * 4;
        uint32_t bits = accum_[m * tile_n_ + n];
        for (uint32_t bb = 0; bb < 4; ++bb) {
          uint64_t a = addr + bb;
          uint64_t line = line_base(a);
          uint32_t off = uint32_t(a - line);
          uint32_t i = line_idx[line];
          out[i].data[off] = uint8_t((bits >> (8 * bb)) & 0xff);
          out[i].byteen |= (uint64_t(1) << off);
        }
      }
    }
  }

  bool      cluster_;
  Memory&   mem_;
  FedpBatch fedp_;
  DescT     desc_;
  uint32_t  in_sz_ = 2;
  uint32_t  tile_m_ = 0, tile_n_ = 0, tile_k_ = 0, smem_n_stride_ = 0;
  uint32_t  tiles_m_ = 1, tiles_n_ = 1, tiles_k_ = 1;
  uint32_t  tma_m_ = 0, tma_n_ = 0, tma_store_m_ = 0, tma_store_n_ = 0;
  std::vector<uint32_t> shm_a_, shm_b_, accum_;
  std::unordered_set<uint64_t> fetched_;
};

#if defined(FEDP_SOFT) || defined(FEDP_CMP)
// FEDP<fp16, fp32>::eval (sim/simx/tcu/tcu_fedp.h:156-177) with FMA<fp16, fp32> (:68-74)
static uint32_t soft_fedp(const uint32_t* a_row, const uint32_t* b_col, uint32_t c_val) {
  uint32_t acc = 0;
  for (uint32_t z = 0; z < TC_K; ++z) {
    uint32_t prod = 0;
    for (uint32_t i = 0; i < 2; ++i) {
      uint16_t a = uint16_t(a_row[z] >> (16 * i));
      uint16_t b = uint16_t(b_col[z] >> (16 * i));
      uint32_t fa = rv_htof_s(a, 0, nullptr);
      uint32_t fb = rv_htof_s(b, 0, nullptr);
      prod = rv_fadd_s(rv_fmul_s(fa, fb, 0, nullptr), prod, 0, nullptr);
    }
    acc = rv_fadd_s(prod, acc, 0, nullptr);
  }
  return rv_fadd_s(c_val, acc, 0, nullptr);
}
#endif

} // namespace simx

///////////////////////////////////////////////////////////////////////////////
// Descriptors

// events a submission can be timed against (counted from the start of a test)
enum {
  EV_NONE = 0,
  EV_ARR_FIRE,    // K tile kicked into the array
  EV_KTILE_DONE,  // K tile finished
  EV_ST_FIRE,     // output tile handed to the store
  EV_ST_DONE,     // output tile stored and acknowledged
  EV_FLAG,        // done flag transferred at the memory port
  EV_NUM
};

struct Trigger {
  int      ev    = EV_NONE;
  uint32_t count = 0; // submit once this many events were seen ...
  uint32_t delay = 0; // ... plus this many cycles
};

static const int64_t AUTO = -1;

// What a test asks for; the bench turns it into a descriptor and operands.
struct Shape {
  uint32_t M = 1, N = 1, K = 1;
  uint32_t flags = 0;
  uint32_t shape_n = 1;
  uint32_t fmt_s = FMT_FP16, fmt_d = FMT_FP32, shape_policy = 0;
  // byte offset of each pointer inside a 64-byte line
  uint32_t offA = 0, offB = 0, offC = 0, offD = 0, off_desc = 0;
  // leading dimensions in elements; AUTO = the smallest legal one
  int64_t  ldmA = AUTO, ldmB = AUTO, ldmC = AUTO, ldmD = AUTO;
  bool     inplace  = false; // C and D are the same matrix
  bool     pack     = false; // A, B and C lie back to back in memory
  bool     hi_bits  = false; // pointer bits above the address width are set
  bool     specials = false; // some operands are zero, infinite or NaN
  bool     alias_ab = false; // B is the same memory as A: column n of B is row n of A (needs N <= M)
  int      wrap     = 0;     // 1..4: A, B, C or D lies across the end of the address space
  Trigger  trig;

  Shape() {}
  Shape(uint32_t m, uint32_t n, uint32_t k, uint32_t f = 0, uint32_t sn = 1)
    : M(m), N(n), K(k), flags(f), shape_n(sn) {}
};

struct Desc {
  Shape    s;
  uint64_t addr = 0;
  uint64_t ptrA = 0, ptrB = 0, ptrC = 0, ptrD = 0;
  uint32_t ldmA = 0, ldmB = 0, ldmC = 0, ldmD = 0;
  uint32_t M = 0, N = 0, K = 0;
  uint32_t tile_n = 16;
  bool     zero_acc = false;
  uint32_t err = 0;                // expected error code, 0 = the engine runs it
  std::vector<uint32_t> exp_d;     // expected D, M x N
  std::vector<simx::TileRes> sx;   // SimX reference: load lines and D stores per output tile
  std::unordered_map<uint64_t, uint64_t> d_lines; // D bytes inside the matrix, per line

  // run state
  uint64_t trig_at   = UINT64_MAX;
  uint64_t retry_at  = 0;
  uint32_t ticket    = 0;
  uint64_t t_submit  = 0;          // cycle of the accepted start request
  uint64_t t_desc_rd = UINT64_MAX; // cycle its descriptor read was transferred
  uint64_t t_done    = UINT64_MAX; // cycle its done flag was transferred
};

static uint32_t expected_err(const Desc& d) {
  const Shape& s = d.s;
  const bool za = (s.flags & FLAG_ZERO_ACC) != 0;
  if (d.addr & 63) return 1;
  if (d.M == 0 || d.N == 0 || d.K == 0) return 2;
  if (s.flags & ~3u) return 3;
  if (s.shape_n == 0 || s.shape_n > SHAPE_N_MAX) return 4;
  if (s.shape_policy != 0) return 5;
  if (s.fmt_s != FMT_FP16 || s.fmt_d != FMT_FP32) return 6;
  if ((d.ptrA & 3) || (d.ptrB & 3) || (d.ptrD & 3) || (d.ldmA & 1) || (d.ldmB & 1) || (!za && (d.ptrC & 3))) return 7;
  // only the rows of D must not overlap in memory
  if (d.M > 1 && d.ldmD < d.N) return 8;
  return 0;
}

struct Tile {
  uint32_t m0, n0, m_valid, n_valid;
};

static std::vector<Tile> tiles_of(const Desc& d) {
  std::vector<Tile> v;
  for (uint32_t m0 = 0; m0 < d.M; m0 += TILE_M)
    for (uint32_t n0 = 0; n0 < d.N; n0 += d.tile_n)
      v.push_back({m0, n0, std::min(TILE_M, d.M - m0), std::min(d.tile_n, d.N - n0)});
  return v;
}

static uint32_t ktiles_of(const Desc& d) {
  return (d.K + 15) / 16;
}

// K words of K tile kt that lie inside the matrix
static uint32_t kwords_of(const Desc& d, uint32_t kt) {
  return (kt + 1 == ktiles_of(d)) ? ((((d.K - 1) & 15) >> 1) + 1) : 8;
}

// Lines of one stream of slices, in walk order: `nvec` slices of `len` words,
// `stride` bytes apart. A line is reported when the walk leaves it, with the
// bytes of the words it holds; only consecutive words share a report.
template <typename F>
static void walk_lines(uint64_t base, uint64_t stride, uint32_t nvec, uint32_t len, F emit) {
  bool open = false;
  uint64_t cur = 0, be = 0;
  const bool overlap = stride < 4ull * len; // slices that overlap in memory do not share a line request
  for (uint32_t v = 0; v < nvec; ++v) {
    if (overlap && open) {
      emit(cur, be);
      open = false;
    }
    for (uint32_t i = 0; i < len; ++i) {
      uint64_t a = (base + uint64_t(v) * stride + 4ull * i) & ADDR_MASK;
      uint64_t l = a >> 6;
      if (!open || l != cur) {
        if (open) emit(cur, be);
        open = true;
        cur = l;
        be = 0;
      }
      be |= 0xFull << (a & 63);
    }
  }
  if (open) emit(cur, be);
}

// The same walk, reporting per line how many slices have words in it.
template <typename F>
static void walk_lines_vecs(uint64_t base, uint64_t stride, uint32_t nvec, uint32_t len, F emit) {
  bool open = false;
  uint64_t cur = 0;
  uint32_t first_vec = 0, last_vec = 0;
  for (uint32_t v = 0; v < nvec; ++v) {
    for (uint32_t i = 0; i < len; ++i) {
      uint64_t a = (base + uint64_t(v) * stride + 4ull * i) & ADDR_MASK;
      uint64_t l = a >> 6;
      if (!open || l != cur) {
        if (open) emit(cur, last_vec - first_vec + 1);
        open = true;
        cur = l;
        first_vec = v;
      }
      last_vec = v;
    }
  }
  if (open) emit(cur, last_vec - first_vec + 1);
}

struct BenchCov {
  uint64_t rsp[2] = {0, 0};          // responses sent, per port
  uint64_t rsp_ooo[2] = {0, 0};      // ... while an older request of the port is still unanswered
  uint64_t rsp_both = 0;             // both ports answer in one cycle
  uint64_t rsp_lat1[2] = {0, 0};     // answered in the cycle after the transfer
  uint64_t req_wait[2] = {0, 0};     // cycles with req_valid && !req_ready
  uint64_t req_xfer[2] = {0, 0};
  uint64_t max_outstanding[2] = {0, 0};
  uint64_t rejects = 0, rejects_random = 0;
  uint64_t descs = 0, invalid = 0, no_tma = 0, zero_acc = 0, inplace = 0, pack = 0, hi_bits = 0;
  uint64_t read_ahead = 0, read_ahead_invalid = 0, read_ahead_of_no_tma_pred = 0;
  uint64_t tiles_hist[4] = {0, 0, 0, 0};   // output tiles per valid descriptor: 1, 2, 3..4, more
  uint64_t ktiles_hist[4] = {0, 0, 0, 0};  // K tiles per output tile: 1, 2, 3, more
  uint64_t tile_w_hist[9] = {};            // valid descriptors by tile width / 16
  uint64_t lines_multi[4] = {0, 0, 0, 0};  // expected lines that hold several slices: A, B, C, D
  uint64_t lines_all[4] = {0, 0, 0, 0};
  uint64_t max_vecs[4] = {0, 0, 0, 0};
  uint64_t d_straddle_rows = 0;            // D rows of a tile that span two or more lines
  uint64_t flag_acked = 0, flag_not_acked = 0;
  uint64_t scen_rsp_bp = 0, scen_pipelined = 0, scen = 0;
  uint64_t scen_mem[2][3] = {};            // per port: always ready / 30 % / 90 % back-pressure
  uint64_t scen_ooo[2] = {0, 0};
  uint64_t misaligned_desc = 0, misaligned_read_ahead = 0;
  uint64_t reject_at_pop = 0, accept_at_pop = 0;
};

struct Stat {
  uint64_t n = 0, sum = 0, lo = UINT64_MAX, hi = 0;
  void add(uint64_t v) { ++n; sum += v; lo = std::min(lo, v); hi = std::max(hi, v); }
  void print(const char* what) const {
    if (n == 0) {
      std::printf("    %-34s none\n", what);
    } else {
      std::printf("    %-34s n=%-4llu min %llu, mean %.1f, max %llu cycles\n", what, (unsigned long long)n,
                  (unsigned long long)lo, double(sum) / double(n), (unsigned long long)hi);
    }
  }
};

///////////////////////////////////////////////////////////////////////////////
// Memory port model

struct MemCfg {
  int  bp_pct = 0;   // cycles with req_ready = 0, percent
  int  lmax   = 1;   // response latency 1..lmax
  bool ooo    = false; // send ready responses in random order
};

static const MemCfg MEM_FAST = {0, 1, false};
static const MemCfg MEM_MED  = {30, 8, true};
static const MemCfg MEM_SLOW = {90, 60, true};

struct Req {
  bool     rw = false;
  uint64_t line = 0;
  Line     data{};
  uint64_t be = 0;
  uint32_t tag = 0;
  bool     wack = false;
  bool operator==(const Req& o) const {
    return rw == o.rw && line == o.line && data == o.data && be == o.be && tag == o.tag && wack == o.wack;
  }
};

struct Pend {
  Req      r;
  bool     respond;
  uint64_t due;
  uint64_t xfer; // cycle of the transfer
};

struct Port {
  MemCfg            cfg;
  std::vector<Pend> q;      // transferred, not yet answered; in transfer order
  bool              hold = false; // a request waited in the previous cycle
  Req               held;
};

struct PortSig {
  CData*    req_valid;
  CData*    req_ready;
  CData*    req_rw;
  QData*    req_addr;
  uint32_t* req_data;
  QData*    req_byteen;
  CData*    req_tag;
  CData*    req_wack;
  CData*    rsp_valid;
  CData*    rsp_ready;
  uint32_t* rsp_data;
  CData*    rsp_tag;
};

///////////////////////////////////////////////////////////////////////////////

struct Attempt {
  int      desc;
  uint64_t cycle;
  uint32_t ticket;
};

class Bench;

struct Scenario {
  std::string        name;
  std::vector<Shape> shapes;
  MemCfg             mc[2] = {MEM_FAST, MEM_FAST}; // read port, D port
  int                rsp_bp = 0;         // cycles with start_rsp_ready = 0, percent
  bool               pipelined = false;  // send a start without waiting for the previous ticket
  bool               measure = false;    // print the phase times, check the K tile spacing
  bool               need_accw_wait = false; // the store's lock must have held a C write
  bool               quiet = false;      // one line of output
  bool               simx_on_rejected = false; // show what SimX computes for a descriptor the engine rejects
  std::function<void(Bench&)> post;      // further checks on the finished run
};

class Bench {
public:
  Bench(uint32_t seed) : rng_(seed) {
    dut_ = new VVX_dtcu_engine_top();
  #ifdef VCD_OUTPUT
    Verilated::traceEverOn(true);
    tfp_ = new VerilatedVcdC();
    dut_->trace(tfp_, 99);
    tfp_->open("trace.vcd");
  #endif
    sig_[0] = {&dut_->mem_req_valid, &dut_->mem_req_ready, &dut_->mem_req_rw, &dut_->mem_req_addr,
               &dut_->mem_req_data[0], &dut_->mem_req_byteen, &dut_->mem_req_tag, &dut_->mem_req_wack,
               &dut_->mem_rsp_valid, &dut_->mem_rsp_ready, &dut_->mem_rsp_data[0], &dut_->mem_rsp_tag};
    sig_[1] = {&dut_->d_req_valid, &dut_->d_req_ready, &dut_->d_req_rw, &dut_->d_req_addr,
               &dut_->d_req_data[0], &dut_->d_req_byteen, &dut_->d_req_tag, &dut_->d_req_wack,
               &dut_->d_rsp_valid, &dut_->d_rsp_ready, &dut_->d_rsp_data[0], &dut_->d_rsp_tag};
    // every input gets a defined value before the first clock edge
    dut_->clk = 0;
    this->idle_inputs();
    std::memset(&dut_->mem_rsp_data[0], 0, sizeof(dut_->mem_rsp_data));
    std::memset(&dut_->d_rsp_data[0], 0, sizeof(dut_->d_rsp_data));
    std::memset(&dut_->ref_a[0], 0, sizeof(dut_->ref_a));
    std::memset(&dut_->ref_b[0], 0, sizeof(dut_->ref_b));
    std::memset(&dut_->ref_c[0], 0, sizeof(dut_->ref_c));
    dut_->reset = 1;
    for (int i = 0; i < 4; ++i) this->tick();
    dut_->reset = 0;
    for (int i = 0; i < 2; ++i) this->idle_cycle();
    CHECK(dut_->cfg_addr_width == ADDR_W, "the bench assumes %u-bit addresses, the build has %u", ADDR_W, (unsigned)dut_->cfg_addr_width);
    CHECK(dut_->cfg_queue_depth == QUEUE_DEPTH, "queue depth %u, expected %u", (unsigned)dut_->cfg_queue_depth, QUEUE_DEPTH);
    lanes_ = dut_->cfg_ref_lanes;
    CHECK(lanes_ >= 3 && lanes_ <= 64, "reference lanes %u", lanes_);
  }

  ~Bench() {
  #ifdef VCD_OUTPUT
    tfp_->close();
    delete tfp_;
  #endif
    dut_->final();
    delete dut_;
  }

  uint64_t cycle() const { return now_; }
  std::mt19937& rng() { return rng_; }
  std::vector<Desc>& descs() { return descs_; }
  const std::vector<Attempt>& attempts() const { return attempts_; }
  uint32_t accw_wait_delta() const { return dut_->n_accw_wait - accw_wait0_; }

  // ticket of the first submission of descriptor i
  uint32_t first_ticket(int i) const {
    for (auto& a : attempts_)
      if (a.desc == i) return a.ticket;
    CHECK(false, "descriptor %d was never submitted", i);
    return 0;
  }

  // measure the reference FEDP latency once
  void calibrate() {
    const uint32_t one_one = 0x3c003c00; // two fp16 1.0
    uint32_t a[FEDP_K] = {one_one, 0, 0, 0};
    uint32_t b[FEDP_K] = {one_one, 0, 0, 0};
    for (int i = 0; i < 8; ++i) { this->clear_ref(); this->idle_cycle(); }
    for (uint32_t l = 0; l < lanes_; ++l) this->set_ref(l, a, b, 0);
    uint32_t lat = 0;
    for (; lat < 16;) {
      this->idle_cycle();
      ++lat;
      this->clear_ref();
      if (dut_->ref_d[0] != 0) break;
    }
    for (uint32_t l = 0; l < lanes_; ++l)
      CHECK(dut_->ref_d[l] == 0x40000000, "reference FEDP %u: 1*1 + 1*1 gave 0x%08x", l, (unsigned)dut_->ref_d[l]);
    ref_latency_ = lat;
    std::printf("reference FEDP: %u cells, latency %u cycles\n", lanes_, lat);
  }

  void run(Scenario& sc, int id);

  void summary(bool full) {
  #ifdef FEDP_CMP
    std::printf("FEDP cell against the softfloat order of SimX: %llu operations, %llu results differ (%llu by one unit in the last place), "
                "largest difference %llu units, %llu differences in NaN or infinity\n",
                (unsigned long long)cmp_n_, (unsigned long long)cmp_diff_, (unsigned long long)cmp_ulp1_,
                (unsigned long long)cmp_max_ulp_, (unsigned long long)cmp_class_);
  #endif
    std::printf("SimX reference: %llu load lines, %llu D stores compared; %llu descriptors taken ahead by the lookahead, "
                "%llu starts rejected, %llu first K tiles fetched ahead\n",
                (unsigned long long)sx_lines_total_, (unsigned long long)sx_stores_total_, (unsigned long long)n_la_pop_,
                (unsigned long long)n_reject_, (unsigned long long)n_fetch_ahead_);
    std::printf("first K tile issue order: %llu operand lines and %llu C lines issued while both cursors had lines\n",
                (unsigned long long)n_cap_op_, (unsigned long long)n_cap_c_);
    std::printf("events since reset: C line held by the store's lock %u cycles, operand line held by the array %u, "
                "first K tile held by the store's lock %u, operand line held by the done-flag gate %u, "
                "descriptor read held by a done flag %u\n",
                (unsigned)dut_->n_accw_wait, (unsigned)dut_->n_opw_wait, (unsigned)dut_->n_k0_lock_wait,
                (unsigned)dut_->n_gate_hold, (unsigned)dut_->n_flag_desc);
    std::printf("counters: op_reqs %llu, out_reqs %llu, instr_tcu %llu, busy_cycles %llu, desc_wait_cycles %llu\n",
                (unsigned long long)dut_->perf_op_reqs, (unsigned long long)dut_->perf_out_reqs,
                (unsigned long long)dut_->perf_instr_tcu, (unsigned long long)dut_->perf_busy_cycles,
                (unsigned long long)dut_->perf_desc_wait_cycles);
    CHECK(dut_->perf_desc_wait_cycles > 0, "no descriptor wait cycle was counted");
    // Only a descriptor that is read ahead can meet the done flag of an older
    // descriptor at the read port: the directed cases must have produced it.
    if (LOOKAHEAD) {
      if (full) CHECK(dut_->n_flag_desc > 0, "a descriptor read never met a done flag: the top priority of the read port was not exercised");
    } else {
      CHECK(dut_->n_flag_desc == 0, "a descriptor read met a done flag in a build without the lookahead");
      CHECK(n_la_pop_ == 0, "the lookahead engaged in a build without it");
    }
    if (DONE_LOAD_GATE) {
      // without the lookahead a flag is pending only while nothing else runs: the gate has nothing to hold
      if (full && LOOKAHEAD) CHECK(dut_->n_gate_hold > 0, "the done-flag gate never held an operand line: the gate was not exercised");
      if (!LOOKAHEAD) CHECK(dut_->n_gate_hold == 0, "the done-flag gate held an operand line in a build without the lookahead");
    } else {
      CHECK(dut_->n_gate_hold == 0, "ld_gate was set in a build without the done-flag gate");
    }
  }

  // reach counters of the wrapper and of the bench
  void cov_report() {
    std::printf("=== reach counters (wrapper, since reset) ===\n");
    for (int i = 0; i < COV_NUM; ++i) {
      if ((COV_ENG[i] == 's' && CLUSTER) || (COV_ENG[i] == 'c' && !CLUSTER)) continue;
      std::printf("COV %-78s %10u%s\n", COV_NAME[i], (unsigned)dut_->cov[i], (COV_KIND[i] == 'm') ? " (max)" : "");
    }
    std::printf("=== reach counters (bench) ===\n");
    auto pr = [](const char* n, uint64_t v) { std::printf("BCOV %-77s %10llu\n", n, (unsigned long long)v); };
    pr("scenarios run", bc_.scen);
    pr("scenarios with start_rsp back-pressure", bc_.scen_rsp_bp);
    pr("scenarios with starts sent without waiting for the ticket", bc_.scen_pipelined);
    pr("scenarios, read port always ready", bc_.scen_mem[0][0]);
    pr("scenarios, read port 30 % not ready", bc_.scen_mem[0][1]);
    pr("scenarios, read port 90 % not ready", bc_.scen_mem[0][2]);
    pr("scenarios, read port answers in random order", bc_.scen_ooo[0]);
    if (!CLUSTER) {
      pr("scenarios, D port always ready", bc_.scen_mem[1][0]);
      pr("scenarios, D port 30 % not ready", bc_.scen_mem[1][1]);
      pr("scenarios, D port 90 % not ready", bc_.scen_mem[1][2]);
      pr("scenarios, D port answers in random order", bc_.scen_ooo[1]);
    }
    pr("descriptors accepted", bc_.descs);
    pr("descriptors accepted, invalid", bc_.invalid);
    pr("descriptors accepted, address not line aligned", bc_.misaligned_desc);
    pr("valid descriptors with NO_TMA", bc_.no_tma);
    pr("valid descriptors with ZERO_ACC", bc_.zero_acc);
    pr("valid descriptors with C = D in place", bc_.inplace);
    pr("valid descriptors with A, B, C back to back", bc_.pack);
    pr("valid descriptors with pointer bits above the address width", bc_.hi_bits);
    pr("descriptors read before the done flag of their predecessor", bc_.read_ahead);
    pr("... of them invalid", bc_.read_ahead_invalid);
    pr("... of them with an address that is not line aligned", bc_.misaligned_read_ahead);
    pr("... of them behind a NO_TMA predecessor (must be 0)", bc_.read_ahead_of_no_tma_pred);
    pr("starts rejected with ticket 0", bc_.rejects);
    pr("starts rejected with ticket 0 in random scenarios", bc_.rejects_random);
    pr("starts that met a full queue in the cycle of a pop (must be rejected)", bc_.reject_at_pop);
    pr("starts accepted in the cycle of a pop (queue not full)", bc_.accept_at_pop);
    pr("valid descriptors with 1 output tile", bc_.tiles_hist[0]);
    pr("valid descriptors with 2 output tiles", bc_.tiles_hist[1]);
    pr("valid descriptors with 3 or 4 output tiles", bc_.tiles_hist[2]);
    pr("valid descriptors with more than 4 output tiles", bc_.tiles_hist[3]);
    pr("valid descriptors with 1 K tile", bc_.ktiles_hist[0]);
    pr("valid descriptors with 2 K tiles", bc_.ktiles_hist[1]);
    pr("valid descriptors with 3 K tiles", bc_.ktiles_hist[2]);
    pr("valid descriptors with more than 3 K tiles", bc_.ktiles_hist[3]);
    for (uint32_t w = 1; w <= SHAPE_N_MAX; ++w) {
      char b[64];
      std::snprintf(b, sizeof(b), "valid descriptors with tile width %u", 16 * w);
      pr(b, bc_.tile_w_hist[w]);
    }
    static const char* const KN[4] = {"A", "B", "C", "D"};
    for (int k = 0; k < 4; ++k) {
      char b[96];
      std::snprintf(b, sizeof(b), "expected %s lines (first K tile only for A, B)", KN[k]);
      pr(b, bc_.lines_all[k]);
      std::snprintf(b, sizeof(b), "... of them with words of several %s", (k == 1) ? "columns" : "rows");
      pr(b, bc_.lines_multi[k]);
      std::snprintf(b, sizeof(b), "... largest number of %s in one %s line", (k == 1) ? "columns" : "rows", KN[k]);
      pr(b, bc_.max_vecs[k]);
    }
    pr("D rows of a tile that span two or more lines", bc_.d_straddle_rows);
    for (int p = 0; p < (CLUSTER ? 1 : 2); ++p) {
      char b[96];
      std::snprintf(b, sizeof(b), "port %d: requests transferred", p);
      pr(b, bc_.req_xfer[p]);
      std::snprintf(b, sizeof(b), "port %d: cycles a request waited for req_ready", p);
      pr(b, bc_.req_wait[p]);
      std::snprintf(b, sizeof(b), "port %d: responses sent", p);
      pr(b, bc_.rsp[p]);
      std::snprintf(b, sizeof(b), "port %d: responses sent ahead of an older unanswered request", p);
      pr(b, bc_.rsp_ooo[p]);
      std::snprintf(b, sizeof(b), "port %d: responses in the cycle after the transfer", p);
      pr(b, bc_.rsp_lat1[p]);
      std::snprintf(b, sizeof(b), "port %d: most requests waiting for a response", p);
      pr(b, bc_.max_outstanding[p]);
    }
    if (!CLUSTER) pr("cycles in which both ports answer", bc_.rsp_both);
    pr("done flags acknowledged by the bench", bc_.flag_acked);
    pr("done flags not acknowledged by the bench", bc_.flag_not_acked);
    std::fflush(stdout);
  }

private:
  ///////////////////////////////////////////////////////////////////////////
  // clock

  void tick() {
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
  }

  void idle_inputs() {
    dut_->start_req_valid = 0;
    dut_->start_req_addr = 0;
    dut_->start_req_tag = 0;
    dut_->start_rsp_ready = 1;
    for (int p = 0; p < 2; ++p) {
      *sig_[p].req_ready = 0;
      *sig_[p].rsp_valid = 0;
      *sig_[p].rsp_tag = 0;
    }
    dut_->ref_fmt_s = FMT_FP16;
  }

  // A cycle in which the engine must be idle: only the reference FEDPs
  // work. The memory and start inputs stay as idle_inputs() left them.
  void idle_cycle() {
    dut_->eval();
    CHECK(!dut_->busy, "the engine is busy while nothing was submitted");
    CHECK(!dut_->mem_req_valid && !dut_->d_req_valid && !dut_->start_rsp_valid, "request from an idle engine");
    this->tick();
    ++now_;
    g_cycle = now_;
  }

  ///////////////////////////////////////////////////////////////////////////
  // reference FEDPs

  void set_ref(uint32_t lane, const uint32_t* a, const uint32_t* b, uint32_t c) {
    for (uint32_t z = 0; z < FEDP_K; ++z) {
      dut_->ref_a[lane * FEDP_K + z] = a ? a[z] : 0;
      dut_->ref_b[lane * FEDP_K + z] = b ? b[z] : 0;
    }
    dut_->ref_c[lane] = c;
  }

  void clear_ref() {
    for (uint32_t l = 0; l < lanes_; ++l) this->set_ref(l, nullptr, nullptr, 0);
  }

  // d[i] = FEDP(a[4i..4i+3], b[4i..4i+3], c[i]); lanes_ operations per cycle
  void ref_batch(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                 const std::vector<uint32_t>& c, std::vector<uint32_t>& d) {
    const size_t n = c.size();
    const size_t groups = (n + lanes_ - 1) / lanes_;
    std::vector<uint32_t> out(n);
    for (size_t t = 0; t < groups + ref_latency_ - 1; ++t) {
      for (uint32_t l = 0; l < lanes_; ++l) {
        size_t i = t * lanes_ + l;
        if (t < groups && i < n) {
          this->set_ref(l, &a[i * FEDP_K], &b[i * FEDP_K], c[i]);
        } else {
          this->set_ref(l, nullptr, nullptr, 0);
        }
      }
      this->idle_cycle();
      if (t + 1 >= ref_latency_) {
        size_t g = t + 1 - ref_latency_;
        for (uint32_t l = 0; l < lanes_; ++l) {
          size_t i = g * lanes_ + l;
          if (i < n) out[i] = dut_->ref_d[l];
        }
      }
    }
    this->clear_ref();
  #ifdef FEDP_CMP
    for (size_t i = 0; i < n; ++i) {
      const uint32_t sw = simx::soft_fedp(&a[i * FEDP_K], &b[i * FEDP_K], c[i]);
      ++cmp_n_;
      if (sw == out[i]) continue;
      ++cmp_diff_;
      auto is_nan = [](uint32_t v) { return (v & 0x7f800000u) == 0x7f800000u && (v & 0x007fffffu) != 0; };
      auto is_inf = [](uint32_t v) { return (v & 0x7fffffffu) == 0x7f800000u; };
      if (is_nan(sw) != is_nan(out[i]) || is_inf(sw) != is_inf(out[i]) || (is_nan(sw) && is_nan(out[i]))) {
        if (cmp_class_ < 12) {
          std::printf("    FEDP class difference: cell 0x%08x, softfloat 0x%08x; c 0x%08x, a %08x %08x %08x %08x, b %08x %08x %08x %08x\n",
                      out[i], sw, c[i], a[i * 4], a[i * 4 + 1], a[i * 4 + 2], a[i * 4 + 3], b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]);
        }
        ++cmp_class_;
        continue;
      }
      // distance in units in the last place (sign-magnitude to a number line)
      auto key = [](uint32_t v) -> int64_t { return (v & 0x80000000u) ? -int64_t(v & 0x7fffffffu) : int64_t(v); };
      const uint64_t ulp = uint64_t(std::llabs(key(sw) - key(out[i])));
      if (ulp > cmp_max_ulp_) {
        cmp_max_ulp_ = ulp;
        std::printf("    FEDP difference of %llu ulp: cell 0x%08x, softfloat 0x%08x; c 0x%08x, a %08x %08x %08x %08x, b %08x %08x %08x %08x\n",
                    (unsigned long long)ulp, out[i], sw, c[i], a[i * 4], a[i * 4 + 1], a[i * 4 + 2], a[i * 4 + 3], b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]);
      }
      if (ulp == 1) ++cmp_ulp1_;
    }
  #endif
    d.swap(out);
  }

  ///////////////////////////////////////////////////////////////////////////
  // operand data

  uint32_t rand_fp16(bool specials) {
    if (specials && (rng_() % 64) == 0) {
      static const uint16_t sp[] = {0x0000, 0x8000, 0x7c00, 0xfc00, 0x7e00, 0x0001, 0x7bff, 0x83ff};
      return sp[rng_() % 8];
    }
    // moderate magnitudes (2^-3 .. 2^2), occasional zero
    if ((rng_() % 16) == 0) return 0;
    uint32_t sign = rng_() & 1;
    uint32_t exp  = 12 + (rng_() % 6);
    uint32_t man  = rng_() & 0x3ff;
    return (sign << 15) | (exp << 10) | man;
  }

  uint32_t rand_fp32(bool specials) {
    if (specials && (rng_() % 64) == 0) {
      static const uint32_t sp[] = {0x00000000, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00000, 0x00000001};
      return sp[rng_() % 6];
    }
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    float f = dist(rng_);
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
  }

  // a region of `bytes` bytes starting `off` bytes into a line
  uint64_t alloc(uint64_t bytes, uint32_t off) {
    alloc_next_ = ((alloc_next_ + 63) & ~63ull) + 64ull * (1 + rng_() % 3);
    uint64_t a = alloc_next_ + off;
    alloc_next_ = a + bytes + 64;
    return a & ADDR_MASK;
  }

  static uint64_t span(uint64_t nvec, uint64_t stride, uint64_t len) {
    return (nvec ? (nvec - 1) * stride : 0) + len;
  }

  // values a correct engine never uses: NaNs between and behind the rows
  static const uint16_t GAP_FP16 = 0x7e00;
  static const uint32_t GAP_FP32 = 0x7fc00000;

  Desc build(const Shape& s) {
    Desc d;
    d.s = s;
    d.M = s.M; d.N = s.N; d.K = s.K;
    d.zero_acc = (s.flags & FLAG_ZERO_ACC) != 0;
    d.tile_n = 16 * std::max<uint32_t>(1, std::min(s.shape_n, SHAPE_N_MAX));
    d.ldmA = uint32_t((s.ldmA == AUTO) ? ((s.K + 1) & ~1u) : s.ldmA);
    d.ldmB = uint32_t((s.ldmB == AUTO) ? ((s.K + 1) & ~1u) : s.ldmB);
    d.ldmC = uint32_t((s.ldmC == AUTO) ? s.N : s.ldmC);
    d.ldmD = uint32_t((s.ldmD == AUTO) ? s.N : s.ldmD);

    const uint64_t szA = span(d.M, 2ull * d.ldmA, 2ull * d.K);
    const uint64_t szB = span(d.N, 2ull * d.ldmB, 2ull * d.K);
    const uint64_t szC = span(d.M, 4ull * d.ldmC, 4ull * d.N);
    const uint64_t szD = span(d.M, 4ull * d.ldmD, 4ull * d.N);

    // a region across the end of the address space starts in its middle
    auto alloc_wrap = [&](uint64_t bytes, uint32_t off, bool wrap) -> uint64_t {
      if (wrap) alloc_next_ = (1ull << ADDR_W) - ((bytes / 2 + 63) & ~63ull) - 64;
      return this->alloc(bytes, off);
    };
    d.ptrA = alloc_wrap(szA, s.offA, s.wrap == 1);
    if (s.alias_ab) {
      CHECK(s.N <= s.M && !s.pack, "alias_ab needs N <= M");
      d.ptrB = d.ptrA;
      d.ldmB = d.ldmA;
      d.ptrC = alloc_wrap(szC, s.offC, s.wrap == 3);
    } else if (s.pack) {
      // B right behind A, C right behind B: the streams of a kick share lines
      d.ptrB = (d.ptrA + szA + 3) & ~3ull;
      d.ptrC = (d.ptrB + szB + 3) & ~3ull;
      alloc_next_ = d.ptrC + szC + 64;
    } else {
      d.ptrB = alloc_wrap(szB, s.offB, s.wrap == 2);
      d.ptrC = alloc_wrap(szC, s.offC, s.wrap == 3);
    }
    d.ptrD = alloc_wrap(szD, s.offD, s.wrap == 4);
    if (s.inplace) {
      d.ptrC = d.ptrD;
      d.ldmC = d.ldmD;
    }
    d.addr = this->alloc(64, s.off_desc);
    d.err = expected_err(d);

    if (d.err == 0 || (sc_ && sc_->simx_on_rejected && d.err >= 7)) {
      // A row m: K elements, then a few NaNs if the row is shorter than its stride
      for (uint32_t m = 0; m < d.M; ++m) {
        uint64_t row = d.ptrA + 2ull * m * d.ldmA;
        for (uint32_t k = 0; k < d.K; ++k) mem_.wr16(row + 2 * k, uint16_t(this->rand_fp16(s.specials)));
        uint32_t gap = (m + 1 < d.M) ? std::min<uint32_t>(d.ldmA - d.K, 8) : (s.pack ? 0 : 8);
        for (uint32_t k = d.K; k < d.K + gap; ++k) mem_.wr16(row + 2 * k, GAP_FP16);
      }
      for (uint32_t n = 0; n < d.N && !s.alias_ab; ++n) {
        uint64_t col = d.ptrB + 2ull * n * d.ldmB;
        for (uint32_t k = 0; k < d.K; ++k) mem_.wr16(col + 2 * k, uint16_t(this->rand_fp16(s.specials)));
        uint32_t gap = (n + 1 < d.N) ? std::min<uint32_t>(d.ldmB - d.K, 8) : (s.pack ? 0 : 8);
        for (uint32_t k = d.K; k < d.K + gap; ++k) mem_.wr16(col + 2 * k, GAP_FP16);
      }
      if (!d.zero_acc) {
        for (uint32_t m = 0; m < d.M; ++m) {
          uint64_t row = d.ptrC + 4ull * m * d.ldmC;
          for (uint32_t n = 0; n < d.N; ++n) mem_.wr32(row + 4 * n, this->rand_fp32(s.specials));
          uint32_t gap = (m + 1 < d.M) ? std::min<uint32_t>(d.ldmC - d.N, 4) : 4;
          for (uint32_t n = d.N; n < d.N + gap; ++n) mem_.wr32(row + 4 * n, GAP_FP32);
        }
      }
    }

    // the descriptor
    const uint64_t hi = s.hi_bits ? (uint64_t(0xA5C3 + (rng_() & 0xff)) << ADDR_W) : 0;
    mem_.wr64(d.addr + 0, d.ptrA | hi);
    mem_.wr64(d.addr + 8, d.ptrB | hi);
    mem_.wr64(d.addr + 16, d.ptrC | hi);
    mem_.wr64(d.addr + 24, d.ptrD | hi);
    mem_.wr32(d.addr + 32, d.ldmA);
    mem_.wr32(d.addr + 36, d.ldmB);
    mem_.wr32(d.addr + 40, d.ldmC);
    mem_.wr32(d.addr + 44, d.ldmD);
    mem_.wr16(d.addr + 48, uint16_t(d.M));
    mem_.wr16(d.addr + 50, uint16_t(d.N));
    mem_.wr16(d.addr + 52, uint16_t(d.K));
    mem_.wr8(d.addr + 54, uint8_t(s.fmt_s));
    mem_.wr8(d.addr + 55, uint8_t(s.fmt_d));
    mem_.wr8(d.addr + 56, uint8_t(s.flags));
    mem_.wr8(d.addr + 57, uint8_t(s.shape_n));
    mem_.wr16(d.addr + 58, uint16_t(s.shape_policy));
    mem_.wr32(d.addr + 60, 0);
    return d;
  }

  static uint64_t d_addr(const Desc& d, uint32_t m, uint32_t n) {
    return (d.ptrD + 4ull * (uint64_t(m) * d.ldmD + n)) & ADDR_MASK;
  }

  static uint64_t flag_addr(const Desc& d) {
    return ((d.addr & ADDR_MASK) + 60) & ~3ull & ADDR_MASK;
  }

  static uint32_t flag_value(const Desc& d) {
    return d.err ? (0x80000000u | d.err) : 1u;
  }

  // Expected D in SimX order, from the memory image before the run.
  void compute_expected(Desc& d) {
    const uint32_t M = d.M, N = d.N, K = d.K;
    std::vector<uint32_t> acc(size_t(M) * N);
    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t n = 0; n < N; ++n)
        acc[size_t(m) * N + n] = d.zero_acc ? 0 : mem_.rd32(d.ptrC + 4ull * (uint64_t(m) * d.ldmC + n));

    // K word kw of the whole GEMM: zero beyond K, one element in the last word of an odd K
    auto kword = [&](uint64_t vec_base, uint32_t kw) -> uint32_t {
      if (2 * kw >= K) return 0;
      uint32_t w = mem_.rd32(vec_base + 4ull * kw);
      if (K - 2 * kw == 1) w &= 0xffff;
      return w;
    };

    std::vector<uint32_t> ar(size_t(M) * FEDP_K), bc(size_t(N) * FEDP_K);
    std::vector<uint32_t> av(acc.size() * FEDP_K), bv(acc.size() * FEDP_K);
    for (uint32_t kt = 0; kt < ktiles_of(d); ++kt) {
      for (uint32_t h = 0; h < 2; ++h) {
        for (uint32_t z = 0; z < FEDP_K; ++z) {
          uint32_t kw = kt * 8 + h * FEDP_K + z;
          for (uint32_t m = 0; m < M; ++m) ar[m * FEDP_K + z] = kword(d.ptrA + 2ull * m * d.ldmA, kw);
          for (uint32_t n = 0; n < N; ++n) bc[n * FEDP_K + z] = kword(d.ptrB + 2ull * n * d.ldmB, kw);
        }
        for (uint32_t m = 0; m < M; ++m)
          for (uint32_t n = 0; n < N; ++n) {
            size_t i = (size_t(m) * N + n) * FEDP_K;
            std::memcpy(&av[i], &ar[m * FEDP_K], 4 * FEDP_K);
            std::memcpy(&bv[i], &bc[n * FEDP_K], 4 * FEDP_K);
          }
        this->ref_batch(av, bv, acc, acc);
      }
    }
    d.exp_d = acc;
  }

  // FEDPs of the SimX reference: softfloat in the order of tcu_fedp.h when the
  // engine has the DPI FEDP, the wrapper's FEDP cells otherwise.
  void fedp_batch(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                  const std::vector<uint32_t>& c, std::vector<uint32_t>& d) {
  #ifdef FEDP_SOFT
    std::vector<uint32_t> out(c.size());
    for (size_t i = 0; i < c.size(); ++i) out[i] = simx::soft_fedp(&a[i * FEDP_K], &b[i * FEDP_K], c[i]);
    d.swap(out);
  #else
    this->ref_batch(a, b, c, d);
  #endif
  }

  // The descriptor through the SimX reference, on the reference's own memory
  // image. Pointers are the low address bits, as the engine takes them.
  void simx_run(Desc& d) {
    simx::DescT sd;
    sd.ptrA = d.ptrA; sd.ptrB = d.ptrB; sd.ptrC = d.ptrC; sd.ptrD = d.ptrD;
    sd.ldmA = d.ldmA; sd.ldmB = d.ldmB; sd.ldmC = d.ldmC; sd.ldmD = d.ldmD;
    sd.M = d.M; sd.N = d.N; sd.K = d.K;
    sd.flags = d.s.flags;
    sd.shape_n_size = d.s.shape_n;
    simx::Model model(CLUSTER, sx_mem_,
                      [this](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                             const std::vector<uint32_t>& c, std::vector<uint32_t>& o) { this->fedp_batch(a, b, c, o); });
    d.sx.clear();
    model.run(sd, d.sx);
  }

  ///////////////////////////////////////////////////////////////////////////
  // what an accepted descriptor allows the engine to request

  void accept(Desc& d) {
    ++exp_desc_rd_[(d.addr & ADDR_MASK) >> 6];
    ++bc_.descs;
    if (d.err) ++bc_.invalid;
    if (d.addr & 63) ++bc_.misaligned_desc;
    if (!d.err) {
      if (d.s.flags & FLAG_NO_TMA) ++bc_.no_tma;
      if (d.zero_acc) ++bc_.zero_acc;
      if (d.s.inplace) ++bc_.inplace;
      if (d.s.pack) ++bc_.pack;
      if (d.s.hi_bits) ++bc_.hi_bits;
    }
    if (d.err) return;
    const uint32_t kts = ktiles_of(d);
    for (const Tile& t : tiles_of(d)) {
      for (uint32_t kt = 0; kt < kts; ++kt) {
        const uint32_t kv = kwords_of(d, kt);
        walk_lines(d.ptrA + 2ull * t.m0 * d.ldmA + 32ull * kt, 2ull * d.ldmA, t.m_valid, kv,
                   [&](uint64_t l, uint64_t) { ++exp_rd_[KIND_A][l]; ++exp_op_total_; });
        walk_lines(d.ptrB + 2ull * t.n0 * d.ldmB + 32ull * kt, 2ull * d.ldmB, t.n_valid, kv,
                   [&](uint64_t l, uint64_t) { ++exp_rd_[KIND_B][l]; ++exp_op_total_; });
        if (kt == 0 && !d.zero_acc) {
          walk_lines(d.ptrC + 4ull * (uint64_t(t.m0) * d.ldmC + t.n0), 4ull * d.ldmC, t.m_valid, t.n_valid,
                     [&](uint64_t l, uint64_t) { ++exp_rd_[KIND_C][l]; ++exp_op_total_; });
        }
        exp_fedp_total_ += uint64_t(TILE_M) * d.tile_n * 2;
      }
      walk_lines(d.ptrD + 4ull * (uint64_t(t.m0) * d.ldmD + t.n0), 4ull * d.ldmD, t.m_valid, t.n_valid,
                 [&](uint64_t l, uint64_t be) { exp_st_[l].push_back(be); ++exp_out_total_; });
      // how many expected lines hold words of several rows / columns
      auto stat = [&](int k) {
        return [this, k](uint64_t, uint32_t nv) {
          ++bc_.lines_all[k];
          if (nv > 1) ++bc_.lines_multi[k];
          bc_.max_vecs[k] = std::max<uint64_t>(bc_.max_vecs[k], nv);
        };
      };
      walk_lines_vecs(d.ptrA + 2ull * t.m0 * d.ldmA, 2ull * d.ldmA, t.m_valid, kwords_of(d, 0), stat(0));
      walk_lines_vecs(d.ptrB + 2ull * t.n0 * d.ldmB, 2ull * d.ldmB, t.n_valid, kwords_of(d, 0), stat(1));
      if (!d.zero_acc)
        walk_lines_vecs(d.ptrC + 4ull * (uint64_t(t.m0) * d.ldmC + t.n0), 4ull * d.ldmC, t.m_valid, t.n_valid, stat(2));
      walk_lines_vecs(d.ptrD + 4ull * (uint64_t(t.m0) * d.ldmD + t.n0), 4ull * d.ldmD, t.m_valid, t.n_valid, stat(3));
      for (uint32_t m = 0; m < t.m_valid; ++m) {
        uint64_t a0 = (d.ptrD + 4ull * (uint64_t(t.m0 + m) * d.ldmD + t.n0)) & ADDR_MASK;
        uint64_t a1 = (a0 + 4ull * (t.n_valid - 1)) & ADDR_MASK;
        if ((a0 >> 6) != (a1 >> 6)) ++bc_.d_straddle_rows;
      }
    }
    // shape statistics of the accepted valid descriptors
    {
      const size_t nt = tiles_of(d).size();
      ++bc_.tiles_hist[nt == 1 ? 0 : nt == 2 ? 1 : nt <= 4 ? 2 : 3];
      ++bc_.ktiles_hist[kts == 1 ? 0 : kts == 2 ? 1 : kts == 3 ? 2 : 3];
      ++bc_.tile_w_hist[d.tile_n / 16];
    }

    // The same descriptor in the SimX reference: per kick the set of lines
    // (SimX asks for a line once per kick, and on the D side when C touches
    // it; the engine once per stream), and the D stores with their data.
    const std::vector<Tile> tl = tiles_of(d);
    CHECK(d.sx.size() == tl.size(), "SimX reference: %zu output tiles, the bench walks %zu", d.sx.size(), tl.size());
    for (size_t i = 0; i < tl.size(); ++i) {
      const Tile& t = tl[i];
      const simx::TileRes& tr = d.sx[i];
      CHECK(tr.m_idx * TILE_M == t.m0 && tr.n_idx * d.tile_n == t.n0, "SimX reference: tile %zu is (%u,%u), the bench walks (%u,%u)",
            i, tr.m_idx * TILE_M, tr.n_idx * d.tile_n, t.m0, t.n0);
      CHECK(tr.kicks.size() == kts, "SimX reference: %zu K tiles, the bench has %u", tr.kicks.size(), kts);
      for (uint32_t kt = 0; kt < kts; ++kt) {
        const uint32_t kv = kwords_of(d, kt);
        std::set<uint64_t> ab, c, sx_all, sx_out;
        walk_lines(d.ptrA + 2ull * t.m0 * d.ldmA + 32ull * kt, 2ull * d.ldmA, t.m_valid, kv, [&](uint64_t l, uint64_t) { ab.insert(l); });
        walk_lines(d.ptrB + 2ull * t.n0 * d.ldmB + 32ull * kt, 2ull * d.ldmB, t.n_valid, kv, [&](uint64_t l, uint64_t) { ab.insert(l); });
        if (kt == 0 && !d.zero_acc) {
          walk_lines(d.ptrC + 4ull * (uint64_t(t.m0) * d.ldmC + t.n0), 4ull * d.ldmC, t.m_valid, t.n_valid, [&](uint64_t l, uint64_t) { c.insert(l); });
        }
        for (auto& l : tr.kicks[kt]) {
          const uint64_t la = (l.first & ADDR_MASK) >> 6;
          sx_all.insert(la);
          if (l.second == simx::DEST_OUT) sx_out.insert(la);
        }
        std::set<uint64_t> all = ab;
        all.insert(c.begin(), c.end());
        CHECK(all == sx_all, "tile %zu, K tile %u: the lines of the engine's walk (%zu) are not the lines SimX fetches (%zu)", i, kt, all.size(), sx_all.size());
        CHECK(c == sx_out, "tile %zu, K tile %u: the C lines of the engine's walk (%zu) are not the lines SimX fetches on the D side (%zu)", i, kt, c.size(), sx_out.size());
        sx_lines_total_ += tr.kicks[kt].size();
      }
      for (auto& st : tr.stores) {
        exp_sx_st_[(st.line & ADDR_MASK) >> 6].push_back({st.byteen, st.data});
        ++sx_stores_total_;
      }
    }

    // order of the kicks: every K tile of every output tile, in ticket order
    const int acc_idx = int(accepted_.size()); // this descriptor is appended right after
    for (size_t i = 0; i < tl.size(); ++i) {
      tseq_.push_back({acc_idx, uint32_t(i), work_.size(), kts, (d.s.flags & FLAG_NO_TMA) != 0, i + 1 == tl.size()});
      for (uint32_t kt = 0; kt < kts; ++kt) work_.push_back({acc_idx, uint32_t(i), kt, (d.s.flags & FLAG_NO_TMA) != 0, tseq_.size() - 1});
    }
    last_tseq_[acc_idx] = tseq_.size() - 1;
  }

  ///////////////////////////////////////////////////////////////////////////
  // start requests and tickets

  void event(int ev) {
    ++ev_cnt_[ev];
    last_event_ = now_;
  }

  bool trig_ok(Desc& d) {
    if (d.s.trig.ev == EV_NONE) return true;
    if (d.trig_at == UINT64_MAX) {
      // no further event can come once the engine has nothing left to do
      const bool idle = (inflight_ == 0) && sent_.empty();
      if (ev_cnt_[d.s.trig.ev] < d.s.trig.count && !idle) return false;
      d.trig_at = now_ + d.s.trig.delay;
    }
    return now_ >= d.trig_at;
  }

  void drive_start() {
    dut_->start_rsp_ready = (int(rng_() % 100) >= sc_->rsp_bp);
    if (start_hold_) return; // a request waits: keep it
    dut_->start_req_valid = 0;
    if (pending_.empty() || (!sc_->pipelined && !sent_.empty())) return;
    Desc& d = descs_[pending_.front()];
    if (now_ < d.retry_at || !this->trig_ok(d)) return;
    dut_->start_req_valid = 1;
    dut_->start_req_addr = d.addr;
    dut_->start_req_tag = (tag_seq_++) & 15;
    start_id_ = pending_.front();
    pending_.pop_front();
    start_hold_ = true;
  }

  struct Sent {
    int      desc;
    uint32_t tag;
    uint64_t cycle;
    uint32_t occ;  // descriptors in the queue in the cycle of the transfer
    int      infl; // accepted descriptors without a done flag at the port, in that cycle
  };

  void observe_start() {
    // the ticket of a request is there in the cycle after its transfer
    if (!sent_.empty() && sent_.front().cycle < now_) {
      CHECK(dut_->start_rsp_valid, "no ticket in the cycle after a start request");
    } else {
      CHECK(!dut_->start_rsp_valid, "ticket without a start request");
    }
    if (dut_->start_rsp_valid) {
      const Sent s = sent_.front();
      const uint32_t ticket = dut_->start_rsp_ticket;
      if (!ticket_seen_) {
        CHECK(!exp_reject_.empty(), "bench: ticket without a recorded transfer");
        const bool exp_rej = exp_reject_.front();
        exp_reject_.pop_front();
        if (g_exact) CHECK((ticket == 0) == exp_rej, "ticket %u, but the queue was %s at the start of the request's cycle",
                           ticket, exp_rej ? "full" : "not full");
        ticket_seen_ = true;
        ticket_val_ = ticket;
        last_event_ = now_;
        Desc& d = descs_[s.desc];
        CHECK(dut_->start_rsp_tag == s.tag, "ticket with tag %u, the request had %u", (unsigned)dut_->start_rsp_tag, s.tag);
        attempts_.push_back({s.desc, s.cycle, ticket});
        if (ticket == 0) {
          ++bc_.rejects;
          if (sc_->name.rfind("random", 0) == 0) ++bc_.rejects_random;
          // queue full: nothing was taken, try again later
          CHECK(s.occ == QUEUE_DEPTH, "start rejected although the queue held only %u descriptors (depth %u)", s.occ, QUEUE_DEPTH);
          // SimX rejects only with QUEUE_DEPTH descriptors queued behind one that runs
          CHECK(s.infl >= int(QUEUE_DEPTH) + 1, "start rejected with only %d descriptors in the engine", s.infl);
          ++n_reject_;
          d.retry_at = now_ + 1 + rng_() % 300;
          pending_.push_front(s.desc);
        } else {
          CHECK(ticket == next_ticket_, "ticket %u, expected %u", ticket, next_ticket_);
          CHECK(s.occ < QUEUE_DEPTH, "start accepted although the queue held %u descriptors (depth %u)", s.occ, QUEUE_DEPTH);
          ++q_occ_;
          next_ticket_ = (next_ticket_ == 0xffffffffu) ? 1 : next_ticket_ + 1;
          d.ticket = ticket;
          d.t_submit = s.cycle;
          this->accept(d);
          accepted_.push_back(s.desc);
          ++inflight_;
        }
      } else {
        CHECK(ticket == ticket_val_, "ticket changed while it waited");
      }
      if (dut_->start_rsp_ready) {
        sent_.pop_front();
        ticket_seen_ = false;
      }
    }
    if (dut_->start_req_valid && dut_->start_req_ready) {
      sent_.push_back({start_id_, uint32_t(dut_->start_req_tag), now_, q_occ_, inflight_});
      start_hold_ = false;
      last_event_ = now_;
    }
  }

  ///////////////////////////////////////////////////////////////////////////
  // memory ports

  static bool has_port(int p) { return (p == 0) || !CLUSTER; }

  void apply_write(const Req& r) {
    Line& l = mem_.line(r.line);
    for (uint32_t i = 0; i < 64; ++i)
      if ((r.be >> i) & 1) l[i] = r.data[i];
  }

  void drive_port(int p) {
    Port& pm = port_[p];
    PortSig& s = sig_[p];
    // writes that are not answered take effect when their latency is over
    for (size_t i = 0; i < pm.q.size();) {
      if (pm.q[i].r.rw && !pm.q[i].respond && pm.q[i].due <= now_) {
        this->apply_write(pm.q[i].r);
        pm.q.erase(pm.q.begin() + i);
      } else {
        ++i;
      }
    }
    // one response per cycle: the oldest ready one, or any ready one
    size_t pick = SIZE_MAX, nready = 0;
    for (size_t i = 0; i < pm.q.size(); ++i) {
      if (pm.q[i].due > now_) continue;
      ++nready;
      if (pick == SIZE_MAX || (pm.cfg.ooo && (rng_() % nready) == 0)) pick = i;
    }
    if (pick != SIZE_MAX) {
      ++bc_.rsp[p];
      for (size_t j = 0; j < pick; ++j)
        if (pm.q[j].respond) { ++bc_.rsp_ooo[p]; break; }
      if (pm.q[pick].due == pm.q[pick].xfer + 1 && now_ == pm.q[pick].due) ++bc_.rsp_lat1[p];
      rsp_now_[p] = true;
      const Req& r = pm.q[pick].r;
      *s.rsp_valid = 1;
      *s.rsp_tag = r.tag;
      if (r.rw) {
        // a write takes effect when it is acknowledged; the data of an acknowledgement means nothing
        this->apply_write(r);
        for (uint32_t i = 0; i < 16; ++i) s.rsp_data[i] = rng_();
      } else {
        const Line& l = mem_.line(r.line);
        std::memcpy(s.rsp_data, l.data(), 64);
      }
      pm.q.erase(pm.q.begin() + pick);
      last_event_ = now_;
    } else {
      rsp_now_[p] = false;
      *s.rsp_valid = 0;
      *s.rsp_tag = rng_() & 63;
    }
    *s.req_ready = (int(rng_() % 100) >= pm.cfg.bp_pct);
  }

  void observe_port(int p) {
    Port& pm = port_[p];
    PortSig& s = sig_[p];
    CHECK(*s.rsp_ready == 1, "port %d: rsp_ready is 0", p);
    const bool valid = *s.req_valid;
    if (!has_port(p)) {
      CHECK(!valid, "request on the D port of the cluster engine");
      return;
    }
    Req r;
    if (valid) {
      r.rw = *s.req_rw;
      r.line = *s.req_addr;
      std::memcpy(r.data.data(), s.req_data, 64);
      r.be = *s.req_byteen;
      r.tag = *s.req_tag;
      r.wack = *s.req_wack;
    }
    if (pm.hold) {
      CHECK(valid && r == pm.held, "port %d: a request changed or went away while it waited", p);
    }
    pm.hold = valid && !*s.req_ready;
    if (pm.hold) ++bc_.req_wait[p];
    if (pm.hold) pm.held = r;
    if (valid && *s.req_ready) this->on_request(p, r);
  }

  bool outstanding(std::function<bool(const Req&)> f) {
    for (int p = 0; p < 2; ++p)
      for (auto& e : port_[p].q)
        if (f(e.r)) return true;
    return false;
  }

  void on_request(int p, const Req& r) {
    Port& pm = port_[p];
    last_event_ = now_;
    const uint32_t kind = r.tag >> 4, slot = r.tag & 15;
    bool respond = true;
    bool zero_data = true;
    for (uint32_t i = 0; i < 64; ++i)
      if (!((r.be >> i) & 1) || !r.rw) zero_data = zero_data && (r.data[i] == 0);

    if (kind != KIND_X) {
      // operand line
      CHECK(!r.rw && !r.wack, "operand line request with rw=%d wack=%d", r.rw, r.wack);
      CHECK(r.be == ~0ull, "read without all byte enables");
      CHECK(zero_data, "read with non-zero data");
      if (!CLUSTER) CHECK(p == ((kind == KIND_C) ? 1 : 0), "line of kind %u on port %d", kind, p);
      CHECK(!this->outstanding([&](const Req& o) { return (o.tag >> 4) != KIND_X && (o.tag & 15) == slot; }),
            "window slot %u requested again while its line is outstanding", slot);
      auto it = exp_rd_[kind].find(r.line);
      CHECK(it != exp_rd_[kind].end(), "read of line 0x%llx as kind %u: no accepted descriptor has it, or it was read too often",
            (unsigned long long)r.line, kind);
      if (--it->second == 0) exp_rd_[kind].erase(it);
      ++n_line_rd_;
    } else if (slot == XTAG_DESC) {
      CHECK(p == 0, "descriptor read on the D port");
      CHECK(!r.rw && !r.wack && r.be == ~0ull && zero_data, "malformed descriptor read");
      CHECK(!this->outstanding([&](const Req& o) { return o.tag == r.tag; }), "two descriptor reads outstanding");
      CHECK(rd_idx_ < accepted_.size(), "descriptor read without an accepted descriptor");
      Desc& d = descs_[accepted_[rd_idx_++]];
      CHECK(r.line == ((d.addr & ADDR_MASK) >> 6), "descriptor read of line 0x%llx, expected 0x%llx",
            (unsigned long long)r.line, (unsigned long long)((d.addr & ADDR_MASK) >> 6));
      auto it = exp_desc_rd_.find(r.line);
      CHECK(it != exp_desc_rd_.end(), "descriptor line read twice");
      if (--it->second == 0) exp_desc_rd_.erase(it);
      d.t_desc_rd = now_;
      // A descriptor is read ahead of its predecessor's done flag only by the
      // lookahead, which a NO_TMA or an invalid predecessor never engages.
      if (rd_idx_ >= 2) {
        const Desc& prev = descs_[accepted_[rd_idx_ - 2]];
        if (!LOOKAHEAD || prev.err || (prev.s.flags & FLAG_NO_TMA)) {
          CHECK(flag_idx_ >= rd_idx_ - 1, "descriptor read before the done flag of its predecessor, which allows no lookahead (%s)",
                !LOOKAHEAD ? "LOOKAHEAD=0" : (prev.err ? "invalid" : "NO_TMA"));
        }
      }
    } else if (slot == XTAG_STORE) {
      CHECK(p == (CLUSTER ? 0 : 1), "D store on port %d", p);
      CHECK(r.rw && r.wack, "D store with rw=%d wack=%d", r.rw, r.wack);
      CHECK(r.be != 0, "D store without a byte enable");
      CHECK(zero_data, "D store with data in a byte that is not enabled");
      auto it = exp_st_.find(r.line);
      bool found = false;
      if (it != exp_st_.end()) {
        auto& v = it->second;
        auto jt = std::find(v.begin(), v.end(), r.be);
        if (jt != v.end()) {
          found = true;
          v.erase(jt);
          if (v.empty()) exp_st_.erase(it);
        }
      }
      CHECK(found, "D store of line 0x%llx with byte enables 0x%016llx: not a line of an output tile, or stored twice",
            (unsigned long long)r.line, (unsigned long long)r.be);
      ++n_store_;
      // the same store in the SimX reference: line, byte enables and data
      {
        auto st = exp_sx_st_.find(r.line);
        bool sx_found = false, sx_be = false;
        uint32_t bad_byte = 0, bad_exp = 0;
        if (st != exp_sx_st_.end()) {
          auto& v = st->second;
          for (size_t i = 0; i < v.size() && !sx_found; ++i) {
            if (v[i].first != r.be) continue;
            sx_be = true;
            bool same = true;
            for (uint32_t b = 0; b < 64; ++b) {
              if (((r.be >> b) & 1) && v[i].second[b] != r.data[b]) {
                if (same) { bad_byte = b; bad_exp = v[i].second[b]; }
                same = false;
              }
            }
            if (!same) continue;
            v.erase(v.begin() + i);
            sx_found = true;
          }
          if (v.empty()) exp_sx_st_.erase(st);
        }
        CHECK(sx_found, "D store of line 0x%llx, byte enables 0x%016llx: %s (byte %u is 0x%02x, SimX 0x%02x)",
              (unsigned long long)r.line, (unsigned long long)r.be,
              sx_be ? "SimX stores other data to this line" : "SimX makes no store with these byte enables to this line",
              bad_byte, r.data[bad_byte], bad_exp);
      }
    } else if (slot == XTAG_DONE) {
      CHECK(p == 0, "done flag on the D port");
      CHECK(r.rw && !r.wack, "done flag with rw=%d wack=%d", r.rw, r.wack);
      CHECK(flag_idx_ < accepted_.size(), "done flag without a descriptor that waits for one");
      Desc& d = descs_[accepted_[flag_idx_++]];
      const uint64_t fa = flag_addr(d);
      const uint32_t w = (fa >> 2) & 15;
      CHECK(r.line == (fa >> 6), "done flag in line 0x%llx, expected 0x%llx (flags must leave in ticket order)",
            (unsigned long long)r.line, (unsigned long long)(fa >> 6));
      CHECK(r.be == (0xFull << (4 * w)), "done flag byte enables 0x%016llx", (unsigned long long)r.be);
      uint32_t v = 0;
      for (uint32_t i = 0; i < 4; ++i) v |= uint32_t(r.data[4 * w + i]) << (8 * i);
      CHECK(v == flag_value(d), "done flag value 0x%08x, expected 0x%08x", v, flag_value(d));
      CHECK(zero_data, "done flag with data outside the flag");
      if (!d.err) {
        // every D line of this descriptor is acknowledged, and D is complete in memory
        CHECK(!this->outstanding([&](const Req& o) {
                if (o.tag != ((KIND_X << 4) | XTAG_STORE)) return false;
                auto lt = d.d_lines.find(o.line);
                return lt != d.d_lines.end() && (lt->second & o.be) != 0;
              }), "done flag while a D line of its descriptor is not acknowledged");
        for (uint32_t m = 0; m < d.M; ++m)
          for (uint32_t n = 0; n < d.N; ++n) {
            uint32_t got = mem_.rd32(d_addr(d, m, n)), exp = d.exp_d[size_t(m) * d.N + n];
            CHECK(got == exp, "done flag before D is complete: D(%u,%u) = 0x%08x, expected 0x%08x", m, n, got, exp);
          }
      }
      d.t_done = now_;
      --inflight_;
      this->event(EV_FLAG);
      respond = (rng_() & 1) != 0; // the engine does not need this acknowledgement
    } else {
      CHECK(false, "request with unknown tag 0x%02x on port %d", r.tag, p);
    }
    {
      // same random draw as the original bench; the transfer cycle is kept for the statistics
      const uint64_t due = now_ + 1 + rng_() % uint32_t(pm.cfg.lmax);
      pm.q.push_back({r, respond, due, now_});
    }
    ++bc_.req_xfer[p];
    if (kind == KIND_X && slot == XTAG_DONE) ++(respond ? bc_.flag_acked : bc_.flag_not_acked);
    {
      uint64_t n = 0;
      for (auto& e : pm.q) n += e.respond;
      bc_.max_outstanding[p] = std::max(bc_.max_outstanding[p], n);
    }
  }

  ///////////////////////////////////////////////////////////////////////////
  // kick and done pulses

  struct Kick {
    uint64_t t;
    bool     first_k;
  };

  struct Work {
    int      acc;    // position of its descriptor in ticket order
    uint32_t tile;   // output tile of the descriptor
    uint32_t k;      // K tile
    bool     no_tma;
    size_t   tseq;   // its output tile in tseq_
  };

  struct TileSeq {
    int      acc;
    uint32_t tile;
    size_t   work_base; // its first K tile in work_
    uint32_t kts;
    bool     no_tma;
    bool     last;      // last output tile of its descriptor
  };

  // Order of the kicks, by the rules of the SimX state machine. Every count
  // is the number of events seen in earlier cycles.
  void check_order() {
    const size_t ld0 = n_ld_, ldone0 = n_ldone_, arr0 = n_arr_, kd0 = n_kd_, st0 = n_st_, sd0 = n_sd_, df0 = n_df_;

    if (dut_->pr_q_pop) {
      const size_t j = n_pop_++;
      CHECK(j < accepted_.size(), "descriptor queue popped %zu times, %zu descriptors were accepted", j + 1, accepted_.size());
      CHECK(q_occ_ > 0, "descriptor queue popped while the bench counts it empty");
      --q_occ_;
      if (j > 0 && df0 < j) {
        // out of the queue before the done flag of its predecessor: the lookahead
        // (dtcu.cpp:683-697, 530-545: last output tile, COMPUTE, not NO_TMA)
        const Desc& prev = descs_[accepted_[j - 1]];
        CHECK(LOOKAHEAD, "queue popped ahead of the predecessor's done flag in a build without the lookahead");
        CHECK(!prev.err && !(prev.s.flags & FLAG_NO_TMA), "lookahead engaged by %s descriptor", prev.err ? "an invalid" : "a NO_TMA");
        auto lt = last_tseq_.find(int(j - 1));
        CHECK(lt != last_tseq_.end(), "lookahead: the predecessor has no output tile");
        const TileSeq& ts = tseq_[lt->second];
        CHECK(arr0 > ts.work_base, "lookahead engaged before the last output tile of the predecessor computes");
        CHECK(kd0 < ts.work_base + ts.kts, "lookahead engaged after the last K tile of the predecessor had finished");
        ++n_la_pop_;
      }
    }
    if (dut_->pr_ld_fire) {
      CHECK(ld0 < work_.size(), "load kick without a K tile left to load");
      const Work& w = work_[ld0];
      CHECK(bool(dut_->pr_ld_first_k) == (w.k == 0), "load kick %zu: first_k = %d for K tile %u", ld0, int(dut_->pr_ld_first_k), w.k);
      {
        // tile order of next_tile_coord_ (dtcu.h:286-290), K tiles in order
        const Desc& wd = descs_[accepted_[w.acc]];
        const Tile wt = tiles_of(wd)[w.tile];
        CHECK(dut_->pr_ld_m0 == wt.m0 && dut_->pr_ld_n0 == wt.n0 && dut_->pr_ld_k == w.k,
              "load kick %zu is for output tile (%u,%u) K tile %u, SimX order has (%u,%u) K tile %u", ld0,
              (unsigned)dut_->pr_ld_m0, (unsigned)dut_->pr_ld_n0, (unsigned)dut_->pr_ld_k, wt.m0, wt.n0, w.k);
      }
      // a K tile is fetched once the K tile ahead of it computes (dtcu.cpp:659-661, 698-711, 746-748)
      CHECK(arr0 >= ld0, "load kick of K tile %u of output tile %u before the K tile ahead of it was kicked into the array", w.k, w.tile);
      if (w.no_tma) {
        // NO_TMA: fetch at consume time, next tile after the store has drained (dtcu.cpp:750-753, 776-796)
        if (w.k > 0) {
          CHECK(kd0 >= ld0, "NO_TMA: K tile %u fetched before K tile %u had finished", w.k, w.k - 1);
        } else if (w.tile > 0) {
          CHECK(sd0 >= w.tseq, "NO_TMA: output tile %u fetched before the store of the tile before it had finished", w.tile);
        }
      }
      ++n_ld_;
    }
    if (dut_->pr_ld_done) {
      CHECK(ldone0 < ld0, "ld_done without a load kick");
      ++n_ldone_;
    }
    if (dut_->pr_arr_fire) {
      CHECK(arr0 < work_.size(), "array kick without a K tile left to compute");
      const Work& w = work_[arr0];
      CHECK(bool(dut_->pr_arr_first_k) == (w.k == 0), "array kick %zu: first_k = %d for K tile %u", arr0, int(dut_->pr_arr_first_k), w.k);
      CHECK(ldone0 > arr0, "K tile %u of output tile %u kicked into the array before its load had finished", w.k, w.tile);
      {
        const Desc& wd = descs_[accepted_[w.acc]];
        const Tile wt = tiles_of(wd)[w.tile];
        CHECK(dut_->pr_arr_m_valid == wt.m_valid && dut_->pr_arr_n_valid == wt.n_valid && dut_->pr_arr_k_valid == kwords_of(wd, w.k),
              "array kick %zu with %u rows, %u columns, %u K words; output tile %u K tile %u has %u, %u, %u", arr0,
              (unsigned)dut_->pr_arr_m_valid, (unsigned)dut_->pr_arr_n_valid, (unsigned)dut_->pr_arr_k_valid, w.tile, w.k,
              wt.m_valid, wt.n_valid, kwords_of(wd, w.k));
      }
      if (w.k == 0) CHECK(kd0 >= arr0, "first K tile kicked while the output tile before it is still in the array");
      ++n_arr_;
    }
    if (dut_->pr_ktile_done) {
      CHECK(kd0 < arr0, "ktile_done without a K tile in the array");
      ++n_kd_;
    }
    if (dut_->pr_st_fire) {
      CHECK(st0 < tseq_.size(), "store kick without an output tile left to store");
      const TileSeq& ts = tseq_[st0];
      CHECK(kd0 >= ts.work_base + ts.kts, "output tile handed to the store before its last K tile had finished");
      CHECK(sd0 == st0, "output tile handed to the store while the store of the tile before it runs");
      {
        const Desc& wd = descs_[accepted_[ts.acc]];
        const Tile wt = tiles_of(wd)[ts.tile];
        CHECK(dut_->pr_st_m0 == wt.m0 && dut_->pr_st_n0 == wt.n0, "store kick %zu is for output tile (%u,%u), SimX order has (%u,%u)", st0,
              (unsigned)dut_->pr_st_m0, (unsigned)dut_->pr_st_n0, wt.m0, wt.n0);
      }
      // dtcu.cpp:768-773: with DTCU_DONE_LOAD_GATE=0 no tile store is handed off while an older done flag is pending
      if (!DONE_LOAD_GATE) {
        CHECK(df0 >= size_t(ts.acc), "DONE_LOAD_GATE=0: output tile handed to the store while the done flag of an older descriptor is pending");
      }
      ++n_st_;
    }
    if (dut_->pr_st_done) {
      CHECK(sd0 < st0, "st_done without a store kick");
      ++n_sd_;
    }
    if (dut_->pr_df_fire) {
      CHECK(df0 < accepted_.size(), "done flag without an accepted descriptor");
      // the flagged descriptor's stores are all done
      auto lt = last_tseq_.find(int(df0));
      if (lt != last_tseq_.end()) {
        CHECK(sd0 > lt->second, "done flag requested before the last store of its descriptor had finished");
      }
      ++n_df_;
    }
    if (dut_->pr_lr_fire) {
      // next_issue_index_ (dtcu_tma.cpp:983-993): an operand line while fewer than DTCU_FILL_STREAM_OP_CAP
      // of them are issued and unwritten, or when no C line is left; a C line otherwise
      const bool op_left = (dut_->pr_crs_left & 1) != 0, c_left = (dut_->pr_crs_left & 2) != 0;
      const uint32_t op_unw = dut_->pr_op_cnt;
      if (dut_->pr_lr_kind == KIND_C) {
        CHECK(!op_left || op_unw >= 6, "C line issued although an operand line was due (%u operand lines unwritten)", op_unw);
        if (op_left) ++n_cap_c_;
      } else {
        CHECK(!c_left || op_unw < 6, "operand line issued with %u operand lines unwritten while C lines are left", op_unw);
        if (c_left) ++n_cap_op_;
      }
      CHECK(op_unw <= 16, "window count");
    }
    if (dut_->pr_fetch_ahead) ++n_fetch_ahead_;
    if (dut_->pr_opw_block && dut_->pr_ld_done) ++n_opw_late_;
  }

  void observe_probes() {
    this->check_order();
    if (dut_->pr_ld_fire) {
      ld_t0_ = now_;
      ld_first_ = dut_->pr_ld_first_k;
      last_event_ = now_;
    }
    if (dut_->pr_ld_done) {
      (ld_first_ ? st_fill_k0_ : st_fill_k_).add(now_ - ld_t0_);
      last_event_ = now_;
    }
    if (dut_->pr_arr_fire) {
      const bool first = dut_->pr_arr_first_k;
      if (first) ++tile_seq_;
      arr_q_.push_back({now_, first});
      this->event(EV_ARR_FIRE);
    }
    if (dut_->pr_ktile_done) {
      CHECK(!arr_q_.empty(), "ktile_done without a K tile in the array");
      st_ktile_.add(now_ - arr_q_.front().t);
      // spacing of the K tiles of one output tile
      if (!arr_q_.front().first_k) st_kgap_.add(now_ - last_kdone_);
      if (tile_seq_ == 1) first_tile_kdone_.push_back(now_);
      last_kdone_ = now_;
      arr_q_.pop_front();
      this->event(EV_KTILE_DONE);
    }
    if (dut_->pr_st_fire) {
      st_t0_ = now_;
      this->event(EV_ST_FIRE);
    }
    if (dut_->pr_st_done) {
      st_store_.add(now_ - st_t0_);
      this->event(EV_ST_DONE);
    }
  }

  ///////////////////////////////////////////////////////////////////////////
  // one cycle of a running test

  void run_cycle() {
    this->drive_start();
    for (int p = 0; p < 2; ++p) this->drive_port(p);
    if (rsp_now_[0] && rsp_now_[1]) ++bc_.rsp_both;
    dut_->eval();

    // occupancy of the descriptor queue at the start of this cycle
    {
      const bool xfer = dut_->start_req_valid && dut_->start_req_ready;
      const bool pop = dut_->pr_q_pop;
      const bool full = (qx_occ_ == int(QUEUE_DEPTH));
      if (xfer) {
        exp_reject_.push_back(full);
        if (full && pop) ++bc_.reject_at_pop;
        if (!full && pop) ++bc_.accept_at_pop;
      }
      qx_occ_ += int(xfer && !full) - int(pop);
      CHECK(qx_occ_ >= 0 && qx_occ_ <= int(QUEUE_DEPTH), "bench: queue occupancy model at %d", qx_occ_);
    }
    if (g_exact) CHECK(dut_->busy || !dut_->start_rsp_valid, "busy is 0 while a ticket response waits");

    const bool busy = dut_->busy;
    this->observe_start();
    CHECK(inflight_ == 0 || busy, "busy is 0 while %d accepted descriptors have no done flag yet", inflight_);
    if (!busy) {
      CHECK(!this->outstanding([&](const Req& o) { return o.tag != ((KIND_X << 4) | XTAG_DONE); }),
            "busy is 0 while a request of the engine is outstanding");
    }
    busy_cycles_ += busy;
    this->observe_probes();
    for (int p = 0; p < 2; ++p) this->observe_port(p);

    CHECK(now_ - last_event_ < WATCHDOG_CYCLES, "no request, response or kick for %llu cycles: the engine hangs "
          "(%d descriptors in flight, %zu to submit)", (unsigned long long)WATCHDOG_CYCLES, inflight_, pending_.size());
    this->tick();
    ++now_;
    g_cycle = now_;
  }

  ///////////////////////////////////////////////////////////////////////////

  VVX_dtcu_engine_top* dut_;
#ifdef VCD_OUTPUT
  VerilatedVcdC* tfp_;
#endif
  std::mt19937 rng_;
  uint64_t now_ = 0;
  uint32_t lanes_ = 0;
  uint32_t ref_latency_ = 4;

  Memory mem_;  // what the engine reads and writes
  Memory exp_;  // the same image with the expected D and done flags
  uint64_t alloc_next_ = 0;

  PortSig sig_[2];
  Port    port_[2];

  // the running test
  Scenario*           sc_ = nullptr;
  std::vector<Desc>   descs_;
  std::deque<int>     pending_;   // to submit, in order
  std::deque<Sent>    sent_;      // submitted, ticket not yet taken
  std::vector<int>    accepted_;  // in ticket order
  std::vector<Attempt> attempts_;
  bool     start_hold_ = false;
  int      start_id_ = 0;
  uint32_t tag_seq_ = 0;
  bool     ticket_seen_ = false;
  uint32_t ticket_val_ = 0;
  uint32_t next_ticket_ = 1;
  int      inflight_ = 0;
  size_t   rd_idx_ = 0;   // next accepted descriptor to be read
  size_t   flag_idx_ = 0; // next accepted descriptor to be flagged
  uint64_t ev_cnt_[EV_NUM] = {};
  uint64_t last_event_ = 0;

  std::map<uint64_t, int> exp_rd_[3];                // operand lines still to be read, per kind
  std::map<uint64_t, int> exp_desc_rd_;              // descriptor lines still to be read
  std::map<uint64_t, std::vector<uint64_t>> exp_st_; // D lines still to be stored: byte enables

  // FEDP_CMP statistics, since reset
  uint64_t cmp_n_ = 0, cmp_diff_ = 0, cmp_ulp1_ = 0, cmp_class_ = 0, cmp_max_ulp_ = 0;

  // SimX reference
  Memory sx_mem_; // the reference's memory image: the start image, its D stores, the done flags
  std::map<uint64_t, std::vector<std::pair<uint64_t, Line>>> exp_sx_st_; // D stores still to come: byte enables, data
  uint64_t sx_lines_total_ = 0, sx_stores_total_ = 0; // since reset

  // order of the kicks
  std::vector<Work>    work_;
  std::vector<TileSeq> tseq_;
  std::map<int, size_t> last_tseq_; // ticket-order position -> last output tile in tseq_
  size_t   n_ld_ = 0, n_ldone_ = 0, n_arr_ = 0, n_kd_ = 0, n_st_ = 0, n_sd_ = 0, n_df_ = 0, n_pop_ = 0;
  uint32_t q_occ_ = 0;
  uint64_t n_la_pop_ = 0, n_reject_ = 0, n_fetch_ahead_ = 0, n_opw_late_ = 0; // since reset
  uint64_t n_cap_op_ = 0, n_cap_c_ = 0; // operand / C lines issued while the other cursor also had a line
  uint64_t exp_op_total_ = 0, exp_out_total_ = 0, exp_fedp_total_ = 0; // since reset
  uint64_t n_line_rd_ = 0, n_store_ = 0, busy_cycles_ = 0;             // since reset

  // phase times of the running test
  uint64_t ld_t0_ = 0, st_t0_ = 0, last_kdone_ = 0;
  bool     ld_first_ = false;
  uint32_t tile_seq_ = 0;
  std::deque<Kick> arr_q_;
  std::vector<uint64_t> first_tile_kdone_;
  Stat st_fill_k0_, st_fill_k_, st_ktile_, st_kgap_, st_store_;
  uint32_t accw_wait0_ = 0;
  uint32_t flag_desc0_ = 0;

  BenchCov bc_;
  bool     rsp_now_[2] = {false, false};
  int      qx_occ_ = 0;
  std::deque<bool> exp_reject_;

public:
  uint32_t cov_by_name(const char* name) const {
    for (int i = 0; i < COV_NUM; ++i)
      if (std::strcmp(COV_NAME[i], name) == 0) return dut_->cov[i];
    CHECK(false, "no reach counter named %s", name);
    return 0;
  }
};

static const char* mem_name(const MemCfg& c) {
  static char buf[4][48];
  static int i = 0;
  i = (i + 1) & 3;
  std::snprintf(buf[i], sizeof(buf[i]), "%d%%/%d/%s", c.bp_pct, c.lmax, c.ooo ? "any order" : "in order");
  return buf[i];
}

void Bench::run(Scenario& sc, int id) {
  g_test = sc.name;
  sc_ = &sc;
  const uint64_t t_begin = now_;

  CHECK(qx_occ_ == 0 && exp_reject_.empty(), "bench: queue model not empty between tests");
  // a fresh memory image for every test; the engine is idle
  this->idle_inputs();
  mem_.clear();
  exp_.clear();
  alloc_next_ = (uint64_t(rng_() & 0x3fff) << 32) + (uint64_t(rng_()) & 0xffffffc0ull);
  descs_.clear();
  for (const Shape& s : sc.shapes) descs_.push_back(this->build(s));
  exp_.map() = mem_.map();
  sx_mem_.clear();
  sx_mem_.map() = mem_.map();
  for (Desc& d : descs_) {
    if (!d.err) {
      this->compute_expected(d);
      for (uint32_t m = 0; m < d.M; ++m)
        for (uint32_t n = 0; n < d.N; ++n) {
          uint64_t a = d_addr(d, m, n);
          exp_.wr32(a, d.exp_d[size_t(m) * d.N + n]);
          d.d_lines[a >> 6] |= 0xFull << (a & 63);
        }
      this->simx_run(d);
    }
    exp_.wr32(flag_addr(d), flag_value(d));
    sx_mem_.wr32(flag_addr(d), flag_value(d));
    if (d.err >= 7 && sc.simx_on_rejected) {
      // SimX has no check for codes 7 and 8: what it computes, on a scratch image
      Memory scratch;
      scratch.map() = mem_.map();
      simx::DescT sd;
      sd.ptrA = d.ptrA; sd.ptrB = d.ptrB; sd.ptrC = d.ptrC; sd.ptrD = d.ptrD;
      sd.ldmA = d.ldmA; sd.ldmB = d.ldmB; sd.ldmC = d.ldmC; sd.ldmD = d.ldmD;
      sd.M = d.M; sd.N = d.N; sd.K = d.K;
      sd.flags = d.s.flags;
      sd.shape_n_size = d.s.shape_n;
      simx::Model model(CLUSTER, scratch,
                        [this](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                               const std::vector<uint32_t>& c, std::vector<uint32_t>& o) { this->fedp_batch(a, b, c, o); });
      std::vector<simx::TileRes> res;
      model.run(sd, res);
      size_t nst = 0, changed = 0;
      for (auto& tr : res) nst += tr.stores.size();
      for (uint32_t m = 0; m < d.M; ++m)
        for (uint32_t n = 0; n < d.N; ++n)
          changed += (scratch.rd32(d_addr(d, m, n)) != mem_.rd32(d_addr(d, m, n)));
      std::printf("  descriptor %zu (%ux%ux%u, ldm %u %u %u %u, flags %u): the engine rejects it with code %u; the SimX reference computes it: "
                  "%zu output tiles, %zu D stores, %zu of %u D words written with a new value, D(0,0) = 0x%08x, D(%u,%u) = 0x%08x\n",
                  size_t(&d - &descs_[0]), d.M, d.N, d.K, d.ldmA, d.ldmB, d.ldmC, d.ldmD, d.s.flags, d.err, res.size(), nst, changed, d.M * d.N,
                  scratch.rd32(d_addr(d, 0, 0)), d.M - 1, d.N - 1, scratch.rd32(d_addr(d, d.M - 1, d.N - 1)));
    }
  }
  // the bench's own expected image against the SimX reference
  {
    auto same = [&](const std::unordered_map<uint64_t, Line>& keys) {
      for (auto& kv : keys) {
        const Line& a = exp_.line(kv.first);
        const Line& b = sx_mem_.line(kv.first);
        for (uint32_t i = 0; i < 64; ++i)
          CHECK(a[i] == b[i], "expected memory byte 0x%llx: the bench computes 0x%02x, the SimX reference 0x%02x",
                (unsigned long long)(kv.first * 64 + i), a[i], b[i]);
      }
    };
    auto k1 = exp_.map();
    auto k2 = sx_mem_.map();
    same(k1);
    same(k2);
  }

  // run
  port_[0].cfg = sc.mc[0];
  port_[1].cfg = sc.mc[1];
  pending_.clear();
  for (size_t i = 0; i < descs_.size(); ++i) pending_.push_back(int(i));
  sent_.clear();
  accepted_.clear();
  attempts_.clear();
  rd_idx_ = flag_idx_ = 0;
  work_.clear();
  tseq_.clear();
  last_tseq_.clear();
  n_ld_ = n_ldone_ = n_arr_ = n_kd_ = n_st_ = n_sd_ = n_df_ = n_pop_ = 0;
  CHECK(q_occ_ == 0, "the bench counts %u descriptors in the queue of an idle engine", q_occ_);
  std::fill(ev_cnt_, ev_cnt_ + EV_NUM, 0);
  last_event_ = now_;
  tile_seq_ = 0;
  arr_q_.clear();
  first_tile_kdone_.clear();
  st_fill_k0_ = st_fill_k_ = st_ktile_ = st_kgap_ = st_store_ = Stat();
  accw_wait0_ = dut_->n_accw_wait;
  flag_desc0_ = dut_->n_flag_desc;
  const uint64_t t_run = now_;

  while (flag_idx_ < descs_.size()) this->run_cycle();

  // back to idle: busy falls, nothing is left in the memory model, no further request
  for (uint32_t guard = 0; dut_->busy || !port_[0].q.empty() || !port_[1].q.empty() || !sent_.empty(); ++guard) {
    CHECK(guard < 5000, "the engine did not go idle after its last done flag");
    this->run_cycle();
  }
  for (int i = 0; i < 16; ++i) {
    this->run_cycle();
    CHECK(!dut_->busy, "busy again after the last done flag");
  }
  CHECK(!start_hold_ && pending_.empty() && inflight_ == 0, "test ended with a submission still open");

  // requests: exactly the lines of the accepted descriptors
  for (uint32_t k = 0; k < 3; ++k)
    CHECK(exp_rd_[k].empty(), "%zu lines of kind %u were never read (first 0x%llx)", exp_rd_[k].size(), k,
          (unsigned long long)exp_rd_[k].begin()->first);
  CHECK(exp_desc_rd_.empty(), "a descriptor was never read");
  CHECK(exp_st_.empty(), "%zu D lines were never stored (first 0x%llx)", exp_st_.size(),
        (unsigned long long)exp_st_.begin()->first);
  CHECK(exp_sx_st_.empty(), "%zu D lines of the SimX reference were never stored (first 0x%llx)", exp_sx_st_.size(),
        (unsigned long long)exp_sx_st_.begin()->first);
  CHECK(n_ld_ == work_.size() && n_ldone_ == work_.size() && n_arr_ == work_.size() && n_kd_ == work_.size(),
        "K tiles: %zu expected, %zu load kicks, %zu loads done, %zu array kicks, %zu done", work_.size(), n_ld_, n_ldone_, n_arr_, n_kd_);
  CHECK(n_st_ == tseq_.size() && n_sd_ == tseq_.size(), "output tiles: %zu expected, %zu store kicks, %zu stores done",
        tseq_.size(), n_st_, n_sd_);
  CHECK(n_pop_ == accepted_.size() && n_df_ == accepted_.size() && q_occ_ == 0, "%zu descriptors accepted, %zu taken from the queue, %zu done flags",
        accepted_.size(), n_pop_, n_df_);

  // memory: byte for byte
  auto compare = [&](const std::unordered_map<uint64_t, Line>& keys) {
    for (auto& kv : keys) {
      const Line& got = mem_.line(kv.first);
      const Line& exp = exp_.line(kv.first);
      if (got == exp) continue;
      for (uint32_t i = 0; i < 64; ++i) {
        if (got[i] == exp[i]) continue;
        const uint64_t a = kv.first * 64 + i;
        std::string where = "outside every D and done flag";
        for (size_t j = 0; j < descs_.size(); ++j) {
          Desc& d = descs_[j];
          auto lt = d.d_lines.find(kv.first);
          if (lt != d.d_lines.end() && ((lt->second >> i) & 1)) {
            uint64_t off = ((a - d.ptrD) & ADDR_MASK) / 4;
            char buf[96];
            const uint64_t ld = d.ldmD ? d.ldmD : (1ull << 40); // a single row
            std::snprintf(buf, sizeof(buf), "D(%llu,%llu) of descriptor %zu", (unsigned long long)(off / ld),
                          (unsigned long long)(off % ld), j);
            where = buf;
          }
          if ((a & ~3ull) == flag_addr(d)) where = "done flag of descriptor " + std::to_string(j);
        }
        CHECK(false, "memory byte 0x%llx is 0x%02x, expected 0x%02x (%s)", (unsigned long long)a, got[i], exp[i], where.c_str());
      }
    }
  };
  compare(exp_.map());
  compare(mem_.map());
  // and against the image of the SimX reference
  {
    auto k1 = sx_mem_.map();
    auto k2 = mem_.map();
    for (auto* keys : {&k1, &k2}) {
      for (auto& kv : *keys) {
        const Line& got = mem_.line(kv.first);
        const Line& ref = sx_mem_.line(kv.first);
        for (uint32_t i = 0; i < 64; ++i)
          CHECK(got[i] == ref[i], "memory byte 0x%llx is 0x%02x, the SimX reference has 0x%02x",
                (unsigned long long)(kv.first * 64 + i), got[i], ref[i]);
      }
    }
  }

  // counters
  CHECK(dut_->perf_op_reqs == exp_op_total_ && n_line_rd_ == exp_op_total_, "op_reqs %llu, operand lines at the ports %llu, expected %llu",
        (unsigned long long)dut_->perf_op_reqs, (unsigned long long)n_line_rd_, (unsigned long long)exp_op_total_);
  CHECK(dut_->perf_out_reqs == exp_out_total_ && n_store_ == exp_out_total_, "out_reqs %llu, D stores at the ports %llu, expected %llu",
        (unsigned long long)dut_->perf_out_reqs, (unsigned long long)n_store_, (unsigned long long)exp_out_total_);
  CHECK(dut_->perf_instr_tcu == exp_fedp_total_, "instr_tcu %llu, expected %llu",
        (unsigned long long)dut_->perf_instr_tcu, (unsigned long long)exp_fedp_total_);
  CHECK(dut_->perf_busy_cycles == busy_cycles_, "busy_cycles %llu, busy was 1 in %llu cycles",
        (unsigned long long)dut_->perf_busy_cycles, (unsigned long long)busy_cycles_);
  CHECK(dut_->n_gate_viol == 0, "an operand line was issued while the done-flag gate was closed");
  CHECK(dut_->n_arb_viol == 0, "a memory request was granted against the port priority");
  if (sc.need_accw_wait) {
    CHECK(this->accw_wait_delta() > 0, "the store's lock never held a C write: this case did not test the lock");
  }

  // speed: the K tiles of the first output tile follow each other without a gap
  if (sc.measure && first_tile_kdone_.size() >= 3 && (!CLUSTER || descs_[0].tile_n == TILE_N_MAX)) {
    const uint64_t kt_cycles = CLUSTER ? 8ull * descs_[0].tile_n : 256;
    for (size_t i = 1; i < first_tile_kdone_.size(); ++i) {
      uint64_t gap = first_tile_kdone_[i] - first_tile_kdone_[i - 1];
      CHECK(gap == kt_cycles, "K tiles %zu and %zu of the first output tile are %llu cycles apart, expected %llu",
            i - 1, i, (unsigned long long)gap, (unsigned long long)kt_cycles);
    }
  }

  if (sc.post) sc.post(*this);

  if (g_exact) {
    const uint32_t ev = this->cov_by_name("ctrl: ev_desc_wait (cycles)");
    CHECK(dut_->perf_desc_wait_cycles == ev, "perf_desc_wait_cycles %llu, ev_desc_wait was 1 in %u cycles",
          (unsigned long long)dut_->perf_desc_wait_cycles, ev);
  }

  // scenario statistics
  ++bc_.scen;
  if (sc.rsp_bp) ++bc_.scen_rsp_bp;
  if (sc.pipelined) ++bc_.scen_pipelined;
  for (int p = 0; p < 2; ++p) {
    ++bc_.scen_mem[p][sc.mc[p].bp_pct == 0 ? 0 : sc.mc[p].bp_pct < 90 ? 1 : 2];
    if (sc.mc[p].ooo) ++bc_.scen_ooo[p];
  }
  for (size_t i = 1; i < accepted_.size(); ++i) {
    Desc& d = descs_[accepted_[i]];
    Desc& pd = descs_[accepted_[i - 1]];
    if (d.t_desc_rd < pd.t_done) {
      ++bc_.read_ahead;
      if (d.err) ++bc_.read_ahead_invalid;
      if (d.addr & 63) ++bc_.misaligned_read_ahead;
      if (pd.s.flags & FLAG_NO_TMA) ++bc_.read_ahead_of_no_tma_pred;
    }
  }

  // report
  if (sc.quiet) {
    std::printf("test %d: %s: submit to done flag", id, sc.name.c_str());
    for (auto& d : descs_) std::printf(" %llu", (unsigned long long)(d.t_done - d.t_submit));
    std::printf(" cycles: PASSED");
    if (dut_->n_flag_desc != flag_desc0_) std::printf(" (a descriptor read waited behind a done flag)");
    std::printf("\n");
  } else {
    std::printf("test %d: %s [memory %s", id, sc.name.c_str(), mem_name(sc.mc[0]));
    if (!CLUSTER) std::printf(", D port %s", mem_name(sc.mc[1]));
    std::printf("]\n");
    for (size_t i = 0; i < descs_.size(); ++i) {
      Desc& d = descs_[i];
      std::printf("  descriptor %zu: %ux%ux%u tile_n=%u flags=%u", i, d.M, d.N, d.K, 16 * d.s.shape_n, d.s.flags);
      if (d.err) std::printf(" (invalid, code %u)", d.err);
      std::printf(": ticket %u, submit to done flag %llu cycles\n", d.ticket, (unsigned long long)(d.t_done - d.t_submit));
      if (d.s.wrap || d.s.alias_ab) {
        std::printf("    A 0x%012llx, B 0x%012llx, C 0x%012llx, D 0x%012llx, ldm %u %u %u %u\n", (unsigned long long)d.ptrA,
                    (unsigned long long)d.ptrB, (unsigned long long)d.ptrC, (unsigned long long)d.ptrD, d.ldmA, d.ldmB, d.ldmC, d.ldmD);
      }
    }
    if (sc.measure) {
      st_ktile_.print("K tile, kick to ktile_done:");
      st_kgap_.print("K tile, ktile_done to ktile_done:");
      st_fill_k0_.print("first K tile fill, kick to ld_done:");
      st_fill_k_.print("other K tile fill, kick to ld_done:");
      st_store_.print("tile store, kick to st_done:");
    }
    std::printf("  PASSED: %zu descriptors, %llu cycles (%llu for the expected values), C writes held by the store's lock %u cycles\n",
                descs_.size(), (unsigned long long)(now_ - t_run), (unsigned long long)(t_run - t_begin), this->accw_wait_delta());
  }
  std::fflush(stdout);
  sc_ = nullptr;
  g_test = "between tests";
}

///////////////////////////////////////////////////////////////////////////////
// Tests

static Shape with_trig(Shape s, int ev, uint32_t count, uint32_t delay = 0) {
  s.trig.ev = ev;
  s.trig.count = count;
  s.trig.delay = delay;
  return s;
}

static Scenario make(const std::string& name, std::vector<Shape> shapes, MemCfg m0 = MEM_FAST, MemCfg m1 = MEM_FAST) {
  Scenario sc;
  sc.name = name;
  sc.shapes = shapes;
  sc.mc[0] = m0;
  sc.mc[1] = m1;
  return sc;
}

// widest tile of the engine
static const uint32_t SN = SHAPE_N_MAX;
static const uint32_t TN = TILE_N_MAX;

static void directed_tests(std::vector<Scenario>& t) {
  const uint32_t ZA = FLAG_ZERO_ACC, NT = FLAG_NO_TMA;

  // one full tile, one K tile
  t.push_back(make("one full tile, ZERO_ACC, K=16", {Shape(TILE_M, TN, 16, ZA, SN)}));
  t.push_back(make("one full tile, C preload, K=16", {Shape(TILE_M, TN, 16, 0, SN)}));

  // the large case: 2 x 2 output tiles, three K tiles, C preload, memory always ready
  {
    Scenario sc = make("2x2 full tiles, C preload, K=48", {Shape(2 * TILE_M, 2 * TN, 48, 0, SN)});
    sc.measure = true;
    t.push_back(sc);
  }
  t.push_back(make("2x2 full tiles, ZERO_ACC, K=48, slow memory", {Shape(2 * TILE_M, 2 * TN, 48, ZA, SN)}, MEM_MED, MEM_SLOW));

  // ragged shapes, odd K
  if (CLUSTER) {
    t.push_back(make("ragged 70x150x13, tile width 48", {Shape(70, 150, 13, 0, 3)}, MEM_MED));
    t.push_back(make("ragged 65x129x33, tile width 128, ZERO_ACC", {Shape(65, 129, 33, ZA, 8)}, MEM_MED));
  } else {
    t.push_back(make("ragged 37x21x27", {Shape(37, 21, 27, 0)}, MEM_MED, MEM_MED));
    t.push_back(make("ragged 33x17x33, ZERO_ACC", {Shape(33, 17, 33, ZA)}, MEM_MED, MEM_MED));
  }
  {
    Shape s(TILE_M + 5, TN + 3, 21, 0, SN);
    s.inplace = true;
    t.push_back(make("C = D in place, ragged, K=21", {s}, MEM_MED, MEM_MED));
  }

  // pointers that are word aligned but not line aligned; leading dimensions
  {
    Shape s(TILE_M + 8, TN / 2 + 4, 6, 0, SN);
    s.offA = 4; s.offB = 12; s.offC = 20; s.offD = 44;
    Shape u = s;
    u.offA = 60; u.offB = 36; u.offC = 8; u.offD = 28;
    u.K = 19; u.ldmA = 22; u.ldmB = 20; u.ldmC = u.N + 3; u.ldmD = u.N + 5;
    t.push_back(make("unaligned pointers, rows packed (ldm = K, ldm = N) and loosely spaced", {s, u}, MEM_MED, MEM_MED));
  }
  {
    Shape s(TILE_M + 3, TN + 2, 18, 0, SN);
    s.ldmA = (1 << 20) + 2; s.ldmB = 4098; s.ldmC = (1 << 20) + 5; s.ldmD = 70001;
    s.offA = 8; s.offD = 16;
    s.hi_bits = true;
    t.push_back(make("large leading dimensions, pointer bits above the address width set", {s}));
  }
  {
    // a row vector and a column vector: the leading dimensions of their
    // single row / column are never used and may be anything
    const uint32_t sn = CLUSTER ? 2 : 1;
    Shape r1(1, 16 * sn + 3, 20, 0, sn), r2 = r1, c1(TILE_M + 3, 1, 20, 0, sn), c2 = c1, e1(1, 1, 1, 0, sn), e2(1, 1, 2, ZA, sn);
    r2.ldmA = 0; r2.ldmC = 0; r2.ldmD = 0;
    c2.ldmB = 0;
    e2.ldmA = 0; e2.ldmB = 0; e2.ldmC = 7; e2.ldmD = 0; e2.offC = 2;
    t.push_back(make("M=1, N=1 and 1x1x1, with legal and with zero leading dimensions", {r1, r2, c1, c2, e1, e2}, MEM_MED, MEM_MED));
  }
  {
    Shape s(5, 7, 6, 0, 1), u(TILE_M, 11, 16, 0, SN);
    s.pack = true; s.offA = 4;
    u.pack = true; u.offA = 40;
    t.push_back(make("A, B and C back to back: two streams of a kick share a line", {s, u}, MEM_MED, MEM_MED));
  }

  // NO_TMA
  t.push_back(make("NO_TMA, 2x2 tiles, K=40, C preload", {Shape(TILE_M + 9, TN + 5, 40, NT, SN)}, MEM_MED, MEM_MED));
  t.push_back(make("NO_TMA and ZERO_ACC, K=16", {Shape(2 * TILE_M, TN, 16, NT | ZA, SN)}));

  // cluster engine: every tile width
  if (CLUSTER) {
    for (uint32_t sn = 1; sn <= 8; ++sn) {
      Shape s(20 + sn, 16 * sn + 5, 20, (sn & 1) ? 0 : ZA, sn);
      s.offC = 4 * sn; s.offD = 8 * sn;
      Scenario sc = make("tile width " + std::to_string(16 * sn) + ", two tiles, the second one ragged", {s}, (sn & 2) ? MEM_MED : MEM_FAST);
      t.push_back(sc);
    }
  }

  // The store's lock on an accumulator half holds the C lines of the tile
  // after next: one K tile per output tile, C preload, three or more tiles.
  // With an always-ready memory the lock engages when the first K tile of
  // tile t+1 is loaded before tile t has finished (fill faster than compute):
  // then the C lines of tile t+2 arrive while the store of tile t still reads.
  // That holds on the socket engine and, on the cluster engine, for wide tiles.
  {
    const uint32_t m = CLUSTER ? 3 * TILE_M : 2 * TILE_M;
    Shape s(m, CLUSTER ? TN : 2 * TN, 16, 0, SN);
    Scenario a = make("same-half lock: C preload, K=16, several tiles, memory always ready", {s});
    a.need_accw_wait = true;
    t.push_back(a);
    // narrower cluster tiles for the slow cases: the lock engages through the slow store
    const uint32_t sn = CLUSTER ? 4 : SN;
    Shape u(m, CLUSTER ? 16 * sn : 2 * TN, 16, 0, sn);
    Scenario b = make("same-half lock: slow store port", {u}, CLUSTER ? MEM_SLOW : MEM_FAST, MEM_SLOW);
    b.need_accw_wait = true;
    t.push_back(b);
    u.inplace = true;
    u.K = 9;
    Scenario c = make("same-half lock: C = D in place, slow store port", {u}, CLUSTER ? MEM_SLOW : MEM_MED, MEM_SLOW);
    c.need_accw_wait = true;
    t.push_back(c);
    Shape z(m, CLUSTER ? 16 * sn : 2 * TN, 16, ZA, sn);
    t.push_back(make("ZERO_ACC, K=16, several tiles, slow store port (no hang)", {z}, CLUSTER ? MEM_SLOW : MEM_FAST, MEM_SLOW));
  }

  // every error code; an invalid descriptor only gets its flag
  {
    std::vector<Shape> v;
    Shape ok(3, 5, 4, 0, 1);
    Shape e;
    e = ok; e.off_desc = 8;                 v.push_back(e); // 1: descriptor not line aligned
    e = ok; e.off_desc = 62;                v.push_back(e); // 1: the flag lands in the next line
    e = ok; e.M = 0;                        v.push_back(e); // 2
    e = ok; e.N = 0;                        v.push_back(e); // 2
    e = ok; e.K = 0;                        v.push_back(e); // 2
    e = ok; e.flags = 4;                    v.push_back(e); // 3
    e = ok; e.flags = 0x81;                 v.push_back(e); // 3
    e = ok; e.shape_n = 0;                  v.push_back(e); // 4
    e = ok; e.shape_n = SHAPE_N_MAX + 1;    v.push_back(e); // 4
    e = ok; e.shape_policy = 1;             v.push_back(e); // 5
    e = ok; e.fmt_s = 3;                    v.push_back(e); // 6
    e = ok; e.fmt_d = 2;                    v.push_back(e); // 6
    e = ok; e.offA = 2;                     v.push_back(e); // 7
    e = ok; e.offB = 1;                     v.push_back(e); // 7
    e = ok; e.offC = 3;                     v.push_back(e); // 7
    e = ok; e.offD = 2;                     v.push_back(e); // 7
    e = ok; e.ldmA = 5;                     v.push_back(e); // 7: odd A stride
    e = ok; e.ldmB = 7;                     v.push_back(e); // 7
    e = ok; e.M = 1; e.K = 5; e.ldmA = 5;   v.push_back(e); // 7: also for a single row
    e = ok; e.ldmA = 2;                     v.push_back(e); // 8: A rows overlap
    e = ok; e.ldmB = 2;                     v.push_back(e); // 8
    e = ok; e.ldmC = 4;                     v.push_back(e); // 8
    e = ok; e.ldmD = 0;                     v.push_back(e); // 8
    e = ok; e.M = 0; e.off_desc = 4; e.flags = 0xff; v.push_back(e); // the lowest code wins: 1
    // not errors: C is not used under ZERO_ACC
    e = ok; e.flags = FLAG_ZERO_ACC; e.offC = 3; e.ldmC = 0; v.push_back(e);
    v.push_back(ok);
    Scenario sc = make("every error code, then two valid descriptors", v, MEM_MED, MEM_MED);
    sc.post = [](Bench& b) {
      static const uint32_t codes[] = {1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 6, 6, 7, 7, 7, 7, 7, 7, 7, 0, 0, 0, 8, 1, 0, 0};
      auto& d = b.descs();
      CHECK(d.size() == sizeof(codes) / sizeof(codes[0]), "error list out of step");
      for (size_t i = 0; i < d.size(); ++i)
        CHECK(d[i].err == codes[i], "descriptor %zu: the bench expects code %u, the test intends %u", i, d[i].err, codes[i]);
    };
    t.push_back(sc);
  }

  // several queued descriptors of mixed shapes: the next one is read ahead
  {
    Shape a(TILE_M + 2, TN, 20, 0, SN), b(7, TN + 3, 16, ZA, SN), bad(4, 4, 4, 8, 1), c(TILE_M, 9, 35, NT, SN), d(2, 3, 5, ZA, 1);
    b.offA = 4; b.offD = 24;
    Scenario sc = make("five queued descriptors, an invalid one in the middle", {a, b, bad, c, d}, MEM_MED, MEM_MED);
    sc.pipelined = true;
    sc.rsp_bp = 50;
    t.push_back(sc);
    Scenario sl = make("five queued descriptors, slow memory", {a, b, bad, c, d}, MEM_MED, MEM_SLOW);
    sl.pipelined = true;
    t.push_back(sl);
  }
  {
    // the last store of each descriptor is slow and the next descriptor is
    // adopted meanwhile: its lines are wanted while a done flag is pending
    Shape a(TILE_M, TN, 40, 0, SN), b(TILE_M, TN, 40, ZA, SN), c(9, 9, 24, 0, 1);
    t.push_back(make("three descriptors, adopted while the last store runs", {a, b, c}, MEM_FAST, MEM_SLOW));
    if (CLUSTER) t.push_back(make("three descriptors, adopted while the last store runs, slow port", {a, b, c}, MEM_SLOW));
  }

  // The done flag of A meets the read-ahead of C at the read port. B is
  // adopted while A's store runs and computes its only tile; A's flag is
  // requested two cycles after that store ends, and the read of C two cycles
  // after C is submitted. Sweeping C's start across the end of A's store puts
  // both requests into the same cycle, whatever the store's exact length.
  for (uint32_t dl = 0; dl < 25; ++dl) {
    Shape a(2, 3, 4, ZA, 1), b(8, 16, 32, ZA, 1), c(2, 2, 2, ZA, 1);
    Scenario sc = make("done flag and read-ahead meet: submitted " + std::to_string(dl) + " cycles after the store kick",
                       {a, b, with_trig(c, EV_ST_FIRE, 1, dl)});
    sc.quiet = true;
    t.push_back(sc);
  }
  // the same meeting at a slow port, where the flag waits for the port
  for (uint32_t dl = 0; dl < 4; dl += 3) {
    Shape a(TILE_M, CLUSTER ? 16 : TN, 16, ZA, CLUSTER ? 1 : SN), b(TILE_M, CLUSTER ? 16 : TN, 96, ZA, CLUSTER ? 1 : SN), c(4, 5, 8, ZA, 1);
    Scenario sc = make("done flag and read-ahead at a slow read port, submitted " + std::to_string(dl) + " cycles after st_done",
                       {a, b, with_trig(c, EV_ST_DONE, 1, dl)}, MEM_SLOW, MEM_SLOW);
    sc.quiet = true;
    t.push_back(sc);
  }

  // Queue capacity. A GEMM runs on a tile that is not its last: QUEUE_DEPTH
  // further starts are taken and the next one is rejected.
  {
    std::vector<Shape> v;
    v.push_back(Shape(2 * TILE_M, CLUSTER ? 16 : TN, 64, ZA, CLUSTER ? 1 : SN));
    for (uint32_t i = 0; i < QUEUE_DEPTH + 1; ++i) v.push_back(with_trig(Shape(2, 3, 4, ZA, 1), EV_ARR_FIRE, 1));
    Scenario sc = make("queue full while a tile that is not the last one computes", v);
    sc.post = [](Bench& b) {
      for (uint32_t i = 1; i <= QUEUE_DEPTH; ++i) CHECK(b.first_ticket(int(i)) != 0, "start %u was rejected, the queue had room", i);
      CHECK(b.first_ticket(int(QUEUE_DEPTH + 1)) == 0, "start %u was accepted by a full queue", QUEUE_DEPTH + 1);
    };
    t.push_back(sc);
  }
  // The same on the last (only) tile: the lookahead takes one descriptor out
  // of the queue, so one more start is taken, and its descriptor is read
  // before the done flag of the running one. Without the lookahead neither.
  {
    std::vector<Shape> v;
    v.push_back(Shape(TILE_M, CLUSTER ? 16 : TN, 96, ZA, CLUSTER ? 1 : SN));
    for (uint32_t i = 0; i < QUEUE_DEPTH + 2; ++i) v.push_back(with_trig(Shape(2, 3, 4, ZA, 1), EV_ARR_FIRE, 1));
    Scenario sc = make("queue full while the last tile computes (lookahead)", v);
    sc.post = [](Bench& b) {
      const uint32_t room = QUEUE_DEPTH + (LOOKAHEAD ? 1 : 0);
      for (uint32_t i = 1; i <= room; ++i) CHECK(b.first_ticket(int(i)) != 0, "start %u was rejected, the queue had room", i);
      CHECK(b.first_ticket(int(room + 1)) == 0, "start %u was accepted by a full queue", room + 1);
      auto& d = b.descs();
      if (LOOKAHEAD) {
        CHECK(d[1].t_desc_rd < d[0].t_done, "the next descriptor was not read ahead of the running one's done flag");
      } else {
        CHECK(d[1].t_desc_rd > d[0].t_done, "a descriptor was read ahead in a build without the lookahead");
      }
    };
    t.push_back(sc);
  }

  // A descriptor submitted once the last tile of its predecessor has left the
  // array is not read ahead: it starts after the predecessor's done flag.
  {
    static const uint32_t delays[] = {0, 1, 2, 3, 5, 8, 13, 30, 60, 120, 250, 400};
    for (uint32_t dl : delays) {
      Shape a(TILE_M, CLUSTER ? 16 : TN, 16, 0, CLUSTER ? 1 : SN), b(5, 6, 8, 0, 1);
      Scenario sc = make("submitted " + std::to_string(dl) + " cycles after the last ktile_done", {a, with_trig(b, EV_KTILE_DONE, 1, dl)},
                         MEM_FAST, (dl & 1) ? MEM_MED : MEM_FAST);
      sc.quiet = true;
      sc.post = [](Bench& b) {
        auto& d = b.descs();
        CHECK(d[1].t_desc_rd > d[0].t_done, "a descriptor submitted after the last K tile was read before the done flag");
      };
      t.push_back(sc);
    }
  }
  // A descriptor submitted late in the last tile, with a slow read port: its
  // read is still outstanding when the predecessor has handed off its store.
  {
    const uint32_t kt = CLUSTER ? 128 : 256;
    for (int off = -70; off <= 10; off += 10) {
      Shape a(TILE_M, CLUSTER ? 16 : TN, 16, 0, CLUSTER ? 1 : SN), b(6, 5, 24, 0, 1);
      Scenario sc = make("submitted " + std::to_string(kt + off) + " cycles after the last K tile kick, slow read port",
                         {a, with_trig(b, EV_ARR_FIRE, 1, uint32_t(int(kt) + off))}, MEM_SLOW, MEM_FAST);
      sc.quiet = true;
      t.push_back(sc);
    }
  }
}

///////////////////////////////////////////////////////////////////////////////
// Additional directed cases checked against the SimX reference model

// directed cases, a few thousand cycles each
static void vfy_tests(std::vector<Scenario>& t) {
  const uint32_t ZA = FLAG_ZERO_ACC, NT = FLAG_NO_TMA;

  // K around every K tile boundary, with and without C, odd and even
  {
    static const uint32_t ks[] = {1, 2, 3, 15, 16, 17, 18, 31, 32, 33, 47, 48, 49, 63, 64, 65};
    std::vector<Shape> v;
    for (uint32_t k : ks) {
      Shape s(5, 7, k, (k & 2) ? ZA : 0, 1);
      s.offA = 4 * (k % 16);
      s.offB = 4 * ((k * 7) % 16);
      v.push_back(s);
    }
    Scenario sc = make("K at the K tile boundaries: 1..3, 15..18, 31..33, 47..49, 63..65", v, MEM_MED, MEM_MED);
    sc.pipelined = true;
    t.push_back(sc);
  }

  // B is A: one memory read as rows of A and as columns of B (A times its transpose)
  {
    Shape s(TILE_M + 3, TILE_M + 3, 26, ZA, 1), u(9, 9, 16, 0, 1), w(TILE_M, 7, 40, 0, 1);
    s.alias_ab = true; s.ldmA = 28;
    u.alias_ab = true; u.offA = 20;
    w.alias_ab = true; w.ldmA = 64; w.offA = 60; w.inplace = true;
    t.push_back(make("A and B are the same memory (A times its transpose)", {s, u, w}, MEM_MED, MEM_MED));
  }

  // many output tiles: tile origins beyond 8 bits
  {
    Shape s(CLUSTER ? 5 * TILE_M + 7 : 9 * TILE_M + 5, CLUSTER ? 600 : 300, 20, 0, CLUSTER ? 3 : 1);
    s.offC = 12; s.offD = 36; s.ldmC = s.N + 2; s.ldmD = s.N + 7;
    Scenario sc = make("many output tiles, origins beyond 255", {s});
    t.push_back(sc);
    Shape z(CLUSTER ? 3 * TILE_M : 6 * TILE_M + 1, CLUSTER ? 400 : 200, 9, ZA, CLUSTER ? 1 : 1);
    z.inplace = false;
    t.push_back(make("many output tiles, ZERO_ACC, one K tile each, slow store port", {z}, CLUSTER ? MEM_MED : MEM_FAST, MEM_SLOW));
  }

  // NO_TMA with several K tiles and several tiles: every order rule of the blocking mode
  {
    Shape s(TILE_M + 4, (CLUSTER ? 32 : 16) + 5, 100, NT, CLUSTER ? 2 : 1), u(3, 4, 50, NT | ZA, 1), w(6, 5, 20, 0, 1);
    Scenario a = make("NO_TMA, seven K tiles, 2x2 tiles, then NO_TMA and a normal descriptor", {s, u, w}, MEM_MED, MEM_MED);
    a.pipelined = true;
    t.push_back(a);
    Scenario b = make("normal, NO_TMA, normal, NO_TMA queued (lookahead into and out of NO_TMA)", {w, u, w, u, w}, MEM_FAST, MEM_MED);
    b.pipelined = true;
    t.push_back(b);
  }

  // regions across the end of the address space (the engine computes addresses modulo the address width)
  for (int wsel = 1; wsel <= 4; ++wsel) {
    Shape s(TILE_M + 9, (CLUSTER ? 32 : 16) + 6, 37, 0, CLUSTER ? 2 : 1);
    s.wrap = wsel;
    s.ldmA = 40; s.ldmB = 38; s.ldmC = s.N + 3; s.ldmD = s.N + 1;
    s.offA = 8; s.offB = 4; s.offC = 28; s.offD = 52;
    static const char* nm[] = {"", "A", "B", "C", "D"};
    t.push_back(make(std::string(nm[wsel]) + " across the end of the address space", {s}, MEM_MED, MEM_MED));
  }

  // leading dimensions at the top of their 32-bit range: row and column strides of 2^33 and 2^34 bytes
  {
    Shape s(TILE_M + 8, (CLUSTER ? 32 : 16) + 4, 19, 0, CLUSTER ? 2 : 1);
    s.ldmA = 0xfffffffeu; s.ldmB = 0xfffffff0u; s.ldmC = 0xffffffffu; s.ldmD = 0xfffffffdu;
    s.offA = 12; s.offB = 4; s.offC = 40; s.offD = 20;
    t.push_back(make("leading dimensions near 2^32", {s}, MEM_MED, MEM_MED));
    Shape u = s;
    u.ldmA = 0x80000000u; u.ldmB = 0x7ffffffeu; u.ldmC = 0x40000001u; u.ldmD = 0xc0000000u;
    u.flags = FLAG_NO_TMA;
    t.push_back(make("leading dimensions of 2^31 and 2^30, NO_TMA", {u}));
  }

  // a chain of dependent-looking but independent short descriptors, every flag combination
  {
    std::vector<Shape> v;
    for (uint32_t i = 0; i < 16; ++i) {
      Shape s(1 + (i * 5) % 7, 1 + (i * 3) % 6, 1 + (i * 11) % 40, i & 3, 1);
      if (!(s.flags & ZA) && (i & 4)) s.inplace = true;
      v.push_back(s);
    }
    Scenario sc = make("sixteen short descriptors back to back, all flag combinations", v, MEM_FAST, MEM_FAST);
    sc.pipelined = true;
    t.push_back(sc);
    Scenario sl = make("sixteen short descriptors back to back, slow ports", v, MEM_MED, MEM_SLOW);
    sl.pipelined = true;
    sl.rsp_bp = 40;
    t.push_back(sl);
  }
}

// Descriptors SimX computes and the engine rejects (codes 7 and 8): the
// engine must flag them; the report shows what SimX makes of them.
static void rejected_tests(std::vector<Scenario>& t) {
  std::vector<Shape> v;
  Shape s(TILE_M + 4, 9, 20, 0, 1);
  Shape e;
  e = s; e.ldmC = 0;                 v.push_back(e); // 8: one C row added to every D row
  e = s; e.ldmA = 0;                 v.push_back(e); // 8: every A row is the same vector
  e = s; e.ldmB = 0;                 v.push_back(e); // 8: every B column is the same vector
  e = s; e.ldmA = 2;                 v.push_back(e); // 8: A rows overlap (a sliding window)
  e = s; e.ldmB = 10;                v.push_back(e); // 8
  e = s; e.M = 1; e.K = 21; e.ldmA = 21; v.push_back(e); // 7: odd row stride of a single row (decided rule)
  v.push_back(s);                                    // valid
  Scenario sc = make("descriptors SimX computes and the engine rejects", v, MEM_MED, MEM_MED);
  sc.simx_on_rejected = true;
  sc.post = [](Bench& b) {
    static const uint32_t codes[] = {0, 0, 0, 0, 0, 7, 0};
    auto& d = b.descs();
    for (size_t i = 0; i < d.size(); ++i)
      CHECK(d[i].err == codes[i], "descriptor %zu: the bench expects code %u, the test intends %u", i, d[i].err, codes[i]);
  };
  t.push_back(sc);
}

// long cases: hundreds of thousands of cycles each
static void big_tests(std::vector<Scenario>& t, const std::string& which) {
  auto want = [&](const char* n) { return which.empty() || which == n; };
  if (want("k")) {
    // the largest K: 4096 K tiles, the last one with an odd element
    Shape s(2, 3, 65535, 0, 1);
    s.ldmA = 65536; s.ldmB = 65540; s.offA = 4; s.offB = 40;
    t.push_back(make("K = 65535 (4096 K tiles)", {s}));
  }
  if (want("kn")) {
    Shape s(3, 2, 20000, FLAG_NO_TMA | FLAG_ZERO_ACC, 1);
    t.push_back(make("K = 20000, NO_TMA", {s}, MEM_MED, MEM_MED));
  }
  if (want("m")) {
    // the largest M: tile origins up to 65504 (socket) / 65472 (cluster), large row strides
    Shape s(65535, 1, 4, 0, 1);
    s.ldmA = (1 << 16) + 2; s.ldmC = (1 << 18) + 1; s.ldmD = (1 << 18) + 3; s.offC = 4; s.offD = 24;
    t.push_back(make("M = 65535, N = 1", {s}));
  }
  if (want("m2")) {
    Shape s(65535, 3, 2, 0, 1);
    s.inplace = true; // rows packed: 12 bytes per row, D lines shared by rows and by tiles
    t.push_back(make("M = 65535, N = 3, C = D in place, rows packed", {s}, MEM_MED, MEM_MED));
  }
  if (want("n")) {
    // the largest N: tile origins up to 65520 (socket), large column strides
    Shape s(1, 65535, 4, 0, CLUSTER ? 3 : 1);
    s.ldmB = (1 << 14) + 2; s.offC = 8; s.offD = 44;
    t.push_back(make("M = 1, N = 65535", {s}));
  }
  if (want("n2")) {
    Shape s(3, 65535, 2, FLAG_ZERO_ACC, CLUSTER ? 8 : 1);
    s.ldmD = 65535 + 5;
    t.push_back(make("M = 3, N = 65535, ZERO_ACC", {s}, MEM_MED, MEM_MED));
  }
}

// Many short descriptors with random arrival: the control unit changes
// descriptor every few hundred cycles, with every mix of lookahead, adoption,
// NO_TMA, invalid descriptors, pending done flags and full queues.
static Scenario stress_test(std::mt19937& rng, int idx) {
  auto pick = [&](uint32_t lo, uint32_t hi) { return lo + rng() % (hi - lo + 1); };
  static const MemCfg cfgs[] = {MEM_FAST, MEM_FAST, MEM_MED, MEM_SLOW, {30, 1, false}, {0, 60, true}, {90, 1, false}, {0, 8, true}, {60, 3, true}, {0, 2, false}};
  Scenario sc;
  sc.name = "stress " + std::to_string(idx);
  const uint32_t n = pick(4, 16);
  for (uint32_t i = 0; i < n; ++i) {
    Shape s;
    s.shape_n = CLUSTER ? pick(1, 3) : 1;
    const uint32_t tn = 16 * s.shape_n;
    switch (rng() % 10) {
    case 0: case 1: case 2: case 3: case 4: s.M = pick(1, 6); break;
    case 5: case 6: case 7:                 s.M = pick(1, TILE_M); break;
    default:                                s.M = pick(TILE_M + 1, 2 * TILE_M + 3); break;
    }
    switch (rng() % 10) {
    case 0: case 1: case 2: case 3: case 4: s.N = pick(1, 6); break;
    case 5: case 6: case 7:                 s.N = pick(1, tn); break;
    default:                                s.N = pick(tn + 1, 2 * tn + 3); break;
    }
    switch (rng() % 10) {
    case 0: case 1: case 2: case 3: s.K = pick(1, 16); break;
    case 4: case 5: case 6: case 7: s.K = pick(17, 48); break;
    default:                        s.K = pick(49, 100); break;
    }
    if (rng() % 5 < 2) s.flags |= FLAG_ZERO_ACC;
    if (rng() % 4 == 0) s.flags |= FLAG_NO_TMA;
    if (rng() % 2) {
      s.offA = 4 * (rng() % 16); s.offB = 4 * (rng() % 16); s.offC = 4 * (rng() % 16); s.offD = 4 * (rng() % 16);
    }
    if (rng() % 4 == 0) { s.ldmA = ((s.K + 1) & ~1u) + 2 * pick(0, 20); s.ldmB = ((s.K + 1) & ~1u) + 2 * pick(0, 20); }
    if (rng() % 4 == 0) { s.ldmC = s.N + pick(0, 20); s.ldmD = s.N + pick(0, 20); }
    if (!(s.flags & FLAG_ZERO_ACC) && rng() % 5 == 0) s.inplace = true;
    if (rng() % 6 == 0) s.specials = true;
    // rows of A, columns of B and rows of C that overlap in memory, down to a stride of 0
    if (rng() % 5 == 0) s.ldmA = 2 * pick(0, s.K / 2);
    if (rng() % 5 == 0) s.ldmB = 2 * pick(0, s.K / 2);
    if (!s.inplace && rng() % 5 == 0) s.ldmC = pick(0, s.N);
    if (rng() % 12 == 0) {
      switch (rng() % 6) {
      case 0: s.K = 0; break;
      case 1: s.flags |= 0x10; break;
      case 2: s.shape_n = SHAPE_N_MAX + 1 + rng() % 3; break;
      case 3: s.fmt_s = 1; break;
      case 4: s.offB = 2; break;
      default: s.off_desc = 4 * (1 + rng() % 15); break;
      }
    }
    if (i > 0 && rng() % 2 == 0) {
      static const int evs[] = {EV_ARR_FIRE, EV_KTILE_DONE, EV_ST_FIRE, EV_ST_DONE, EV_FLAG};
      s.trig.ev = evs[rng() % 5];
      s.trig.count = 1 + rng() % (2 * i + 1);
      s.trig.delay = (rng() % 3 == 0) ? rng() % 400 : rng() % 12;
    }
    sc.shapes.push_back(s);
  }
  sc.mc[0] = cfgs[rng() % 10];
  sc.mc[1] = cfgs[rng() % 10];
  sc.pipelined = (rng() % 4) != 0;
  sc.rsp_bp = (rng() % 3 == 0) ? 60 : 0;
  sc.quiet = true;
  return sc;
}

// one random valid shape
static Shape random_shape(std::mt19937& rng) {
  auto pick = [&](uint32_t lo, uint32_t hi) { return lo + rng() % (hi - lo + 1); };
  Shape s;
  s.shape_n = CLUSTER ? pick(1, 8) : 1;
  const uint32_t tn = 16 * s.shape_n;
  // small dimensions often, up to a few tiles
  switch (rng() % 4) {
  case 0:  s.M = pick(1, 4); break;
  case 1:  s.M = pick(1, TILE_M); break;
  default: s.M = pick(1, CLUSTER ? (TILE_M + 40) : (2 * TILE_M + 12)); break;
  }
  switch (rng() % 4) {
  case 0:  s.N = pick(1, 4); break;
  case 1:  s.N = pick(1, tn); break;
  default: s.N = pick(1, CLUSTER ? (tn + tn / 2 + 8) : (2 * tn + 9)); break;
  }
  switch (rng() % 4) {
  case 0:  s.K = pick(1, 8); break;
  case 1:  s.K = pick(1, 33); break;
  default: s.K = pick(1, CLUSTER ? 40 : 70); break;
  }
  if (rng() % 5 < 2) s.flags |= FLAG_ZERO_ACC;
  if (rng() % 5 == 0) s.flags |= FLAG_NO_TMA;
  if (rng() % 2) {
    s.offA = 4 * (rng() % 16); s.offB = 4 * (rng() % 16); s.offC = 4 * (rng() % 16); s.offD = 4 * (rng() % 16);
  }
  auto ldm = [&](uint32_t len, bool even) -> int64_t {
    uint32_t base = even ? ((len + 1) & ~1u) : len;
    uint32_t step = even ? 2 : 1;
    switch (rng() % 6) {
    case 0:  return AUTO;
    case 1:  return base + step * pick(1, 3);
    case 2:  return base + step * pick(1, 40);
    case 3:  return base + step * pick(100, 5000);
    case 4:  return (1 << 20) + step * pick(0, 9);
    default: return base;
    }
  };
  s.ldmA = ldm(s.K, true);
  s.ldmB = ldm(s.K, true);
  s.ldmC = ldm(s.N, false);
  s.ldmD = ldm(s.N, false);
  if (s.ldmA != AUTO) s.ldmA = (s.ldmA + 1) & ~int64_t(1);
  if (s.ldmB != AUTO) s.ldmB = (s.ldmB + 1) & ~int64_t(1);
  // the leading dimension of a single row or column is never used
  if (s.M == 1 && rng() % 3 == 0) { s.ldmA = 0; s.ldmC = 0; s.ldmD = 0; }
  if (s.N == 1 && rng() % 3 == 0) s.ldmB = 0;
  if (!(s.flags & FLAG_ZERO_ACC) && rng() % 5 == 0) s.inplace = true;
  if (rng() % 8 == 0) s.pack = true;
  if (rng() % 8 == 0) s.hi_bits = true;
  if (rng() % 4 == 0) s.specials = true;
  return s;
}

static Scenario random_test(std::mt19937& rng, int idx) {
  static const MemCfg cfgs[] = {MEM_FAST, MEM_MED, MEM_SLOW, {30, 1, false}, {0, 60, true}, {90, 1, false}, {0, 8, true}};
  Scenario sc;
  sc.name = "random " + std::to_string(idx);
  const uint32_t n = 1 + rng() % (g_more ? 12 : 5);
  for (uint32_t i = 0; i < n; ++i) {
    Shape s = random_shape(rng);
    if (rng() % (g_more ? 4 : 10) == 0) {
      // one field made invalid
      switch (rng() % 6) {
      case 0: s.K = 0; break;
      case 1: s.flags |= 0x10; break;
      case 2: s.shape_n = SHAPE_N_MAX + 1 + rng() % 3; break;
      case 3: s.fmt_s = 1; break;
      case 4: s.offB = 2; break;
      default: s.off_desc = 4 * (1 + rng() % 15); break;
      }
    }
    // some descriptors arrive while their predecessors run
    if (i > 0 && rng() % 3 == 0) {
      static const int evs[] = {EV_ARR_FIRE, EV_KTILE_DONE, EV_ST_FIRE, EV_ST_DONE, EV_FLAG};
      s.trig.ev = evs[rng() % 5];
      s.trig.count = 1 + rng() % 3;
      s.trig.delay = rng() % 200;
    }
    sc.shapes.push_back(s);
  }
  sc.mc[0] = cfgs[rng() % 7];
  sc.mc[1] = cfgs[rng() % 7];
  sc.pipelined = (rng() % 2) != 0;
  sc.rsp_bp = (rng() % 3 == 0) ? 60 : 0;
  if (g_more) {
    static const MemCfg rough[] = {{97, 150, true}, {97, 1, false}, {50, 200, true}, {0, 300, true}};
    if (rng() % 3 == 0) sc.mc[0] = rough[rng() % 4];
    if (rng() % 3 == 0) sc.mc[1] = rough[rng() % 4];
    if (rng() % 4 == 0) sc.rsp_bp = 97;
  }
  sc.quiet = true;
  return sc;
}

// Additional scenarios, selected with --extra=a,b,...
static void extra_tests(std::vector<Scenario>& t, const std::string& sets) {
  const uint32_t ZA = FLAG_ZERO_ACC, NT = FLAG_NO_TMA;
  auto has = [&](const char* n) { return ("," + sets + ",").find(std::string(",") + n + ",") != std::string::npos; };
  const uint32_t kt = CLUSTER ? 128 : 256; // K tile of a 16-column tile

  // Rule F3: the descriptor read of the successor is still outstanding when the last store of
  // the running descriptor has finished. The running descriptor stores a single line, the read
  // port is slow.
  if (has("f3")) {
    for (int off = -60; off <= 8; off += 4) {
      Shape a(1, 1, 16, ZA, 1), b(6, 5, 24, 0, 1);
      Scenario sc = make("extra f3: 1x1 predecessor, successor submitted " + std::to_string(int(kt) + off) + " cycles after its K tile kick",
                         {a, with_trig(b, EV_ARR_FIRE, 1, uint32_t(int(kt) + off))}, MEM_SLOW, MEM_FAST);
      sc.quiet = true;
      t.push_back(sc);
    }
    // the same with an invalid successor and with three in a row
    for (int off = -40; off <= 0; off += 8) {
      Shape a(1, 2, 16, 0, 1), bad(3, 3, 3, 0x40, 1), c(2, 2, 2, ZA, 1);
      Scenario sc = make("extra f3: invalid successor, submitted " + std::to_string(int(kt) + off) + " cycles after the K tile kick",
                         {a, with_trig(bad, EV_ARR_FIRE, 1, uint32_t(int(kt) + off)), c}, MEM_SLOW, MEM_FAST);
      sc.quiet = true;
      t.push_back(sc);
    }
  }

  // A start that meets a full queue in the cycle the control unit pops an entry is rejected.
  if (has("popfull")) {
    // pop in DONE_WAIT (the running descriptor has NO_TMA: no lookahead)
    for (uint32_t dl = 0; dl < 8; ++dl) {
      std::vector<Shape> v;
      v.push_back(Shape(3, 4, 16, ZA | NT, 1));
      for (uint32_t i = 0; i < QUEUE_DEPTH; ++i) v.push_back(with_trig(Shape(2, 3, 4, ZA, 1), EV_ARR_FIRE, 1));
      v.push_back(with_trig(Shape(2, 2, 2, ZA, 1), EV_ST_DONE, 1, dl));
      Scenario sc = make("extra popfull: start " + std::to_string(dl) + " cycles after st_done, queue full, pop in DONE_WAIT", v);
      sc.quiet = true;
      t.push_back(sc);
    }
    // pop by the lookahead in the first COMPUTE cycle of the last tile
    for (uint32_t dl = 0; dl < 4; ++dl) {
      std::vector<Shape> v;
      v.push_back(Shape(2 * TILE_M, 5, 16, ZA, 1));
      for (uint32_t i = 0; i < QUEUE_DEPTH; ++i) v.push_back(with_trig(Shape(2, 3, 4, ZA, 1), EV_ARR_FIRE, 1));
      v.push_back(with_trig(Shape(2, 2, 2, ZA, 1), EV_ARR_FIRE, 2, dl));
      Scenario sc = make("extra popfull: start " + std::to_string(dl) + " cycles after the kick of the last tile, queue full, pop by the lookahead", v);
      sc.quiet = true;
      t.push_back(sc);
    }
  }

  // A ticket that is not taken for a long time: busy must stay 1 after the done flag has left.
  if (has("ticket")) {
    Shape bad(3, 3, 3, 0x20, 1), ok(2, 3, 4, ZA, 1);
    Scenario sc = make("extra ticket: tickets held for about 100 cycles", {bad, ok, bad, ok, ok}, MEM_FAST, MEM_FAST);
    sc.rsp_bp = 99;
    t.push_back(sc);
  }

  // The largest dimensions, end to end: tile origins above 8 bits, 4096 K tiles.
  if (has("big")) {
    const uint32_t sn = 1;
    {
      Shape s(65535, 1, 1, 0, sn);
      t.push_back(make("extra big: M = 65535 (x1 x1), C preload", {s}));
    }
    {
      Shape s(1, 65535, 1, ZA, sn);
      t.push_back(make("extra big: N = 65535 (1x x1), ZERO_ACC", {s}));
    }
    {
      Shape s(1, 1, 65535, 0, sn);
      t.push_back(make("extra big: K = 65535 (1x1x)", {s}));
    }
    {
      Shape s(700, 3, 3, 0, sn);
      s.ldmA = (1 << 20) + 2; s.ldmC = (1 << 20) + 5; s.ldmD = 70001; s.offA = 8; s.offD = 16;
      t.push_back(make("extra big: M = 700 with leading dimensions near 2^20", {s}, MEM_MED, MEM_MED));
    }
    {
      Shape s(3, 1100, 3, 0, sn);
      s.ldmB = (1 << 20) + 2; s.offB = 20;
      t.push_back(make("extra big: N = 1100 with ldmB near 2^20", {s}, MEM_MED, MEM_MED));
    }
    {
      Shape s(TILE_M + 3, 17, 4097, 0, sn);
      t.push_back(make("extra big: K = 4097, four output tiles", {s}));
    }
  }
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);

  uint32_t seed = 1;
  int num_random = 24;
  int num_stress = 0;
  bool quick = false;
  std::string only;
  std::string set = "orig"; // orig: the cases of the engine test; vfy: added directed cases; big[:name]: long cases; none
  std::string extra;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a.rfind("--seed=", 0) == 0) seed = uint32_t(std::strtoul(a.c_str() + 7, nullptr, 0));
    else if (a.rfind("--random=", 0) == 0) num_random = std::atoi(a.c_str() + 9);
    else if (a.rfind("--stress=", 0) == 0) num_stress = std::atoi(a.c_str() + 9);
    else if (a.rfind("--only=", 0) == 0) only = a.substr(7);
    else if (a.rfind("--set=", 0) == 0) set = a.substr(6);
    else if (a == "--quick") quick = true;
    else if (a == "--exact") g_exact = true;
    else if (a == "--more") g_more = true;
    else if (a.rfind("--extra=", 0) == 0) extra = a.substr(8);
  }
  if (quick) num_random = std::min(num_random, 8);

  // registers without reset start with random values
  Verilated::randSeed(int(seed));
  Verilated::randReset(2);
  // DTCU_RAND_RESET selects the initial values instead: 0 = all zeros, 1 = all ones, 2 = random
  if (const char* e = std::getenv("DTCU_RAND_RESET")) Verilated::randReset(std::atoi(e));
  if (const char* e = std::getenv("DTCU_RAND_SEED")) Verilated::randSeed(std::atoi(e));

  std::printf("DTCU engine test: %s engine, LOOKAHEAD=%d, DONE_LOAD_GATE=%d, seed %u\n",
              CLUSTER ? "cluster" : "socket", LOOKAHEAD, DONE_LOAD_GATE, seed);

  Bench bench(seed);
  bench.calibrate();

  std::vector<Scenario> tests;
  if (set == "orig") directed_tests(tests);
  if (set == "vfy") vfy_tests(tests);
  if (set == "rejected") rejected_tests(tests);
  if (set.rfind("big", 0) == 0) big_tests(tests, set.size() > 4 ? set.substr(4) : std::string());
  for (int i = 0; i < num_random; ++i) tests.push_back(random_test(bench.rng(), i));
  for (int i = 0; i < num_stress; ++i) tests.push_back(stress_test(bench.rng(), i));
  const bool full = (set == "orig") && only.empty() && num_random > 0;
  if (!extra.empty()) extra_tests(tests, extra);

  int id = 0, ran = 0;
  for (auto& sc : tests) {
    if (only.empty() || sc.name.find(only) != std::string::npos) {
      bench.run(sc, id);
      ++ran;
    }
    ++id;
  }

  bench.cov_report();
  bench.summary(full);
  std::printf("PASSED! (%d tests, %llu cycles)\n", ran, (unsigned long long)bench.cycle());
  return 0;
}
