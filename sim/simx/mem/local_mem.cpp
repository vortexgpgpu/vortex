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

#include "local_mem.h"
#include "mem_block_pool.h"
#include <algorithm>
#include <array>
#include <bitmanip.h>
#include <cstring>
#include <deque>
#include <iostream>
#include <mem.h>
#include <string>
#include <vector>
#if VX_CFG_EXT_A_ENABLED
#include "amo_ops.h"
#include "amo_unit.h"
#endif

using namespace vortex;

// A request's timing, in cycles from the one its engine takes it in:
//   0  the engine takes the request into its input queue of two; it takes one
//      only in a cycle that starts with at most one queued
//   1  the lanes' words are compared and the request moves on to be issued
//   2  its first pass is issued to the bank registers
//   3  the banks are accessed
//   4  each served lane takes its bank's word
//   5  the response reaches its block's response register
//   6  the response register goes to the LSU block
// The banks are single-ported. With several LSU blocks, the block the engine
// takes from is chosen the cycle before (see arbitrate()).
// With the fill port (LMEM_FILL_PORT_ENABLE) each bank is two single-port
// SRAMs of half depth, its even and odd rows (sub-banks), and the DXA's row
// writes go to a fill buffer: each DMA port's half row (a group of banks) has
// LMEM_FILL_BUF entries, each one row's words on the group, and the buffer
// takes one row write a cycle (a DMA block spanning several narrow rows is
// taken a row a cycle). A bank writes its oldest pending entry word in a
// cycle the read side (a pass, a DMA row read, an atomic's window) leaves
// that word's sub-bank free; a row write the buffer takes this cycle drains
// from the next, and an entry emptied this cycle takes a row write from the
// next. A read of a word an entry still holds takes the entry's
// bytes (forwarding), and a store or an atomic write-back drops the entry's
// bytes it overwrites. A full buffer with a row write waiting takes the
// banks from the read side for a cycle, at most every other cycle.
// The model does a pass's bank accesses when it is issued. Every access keeps
// its order relative to the others, so this is the order the banks see.
class LocalMem::Impl {
protected:
  // a pass issued at cycle t has its response at the response queue's head
  // at t + 3, from where the block's response register takes it
  static constexpr uint32_t RSP_LATENCY = 3;
  // the engine's response slots, held from the pass until the block takes the
  // response from its response register
  static constexpr uint32_t RSP_QUEUE_SIZE = 8;
#if VX_CFG_EXT_A_ENABLED
  // An atomic reads its word, registers it, then writes the new value back:
  // the two cycles after its pass the banks take nothing else.
  static constexpr uint32_t AMO_STALL_CYCLES = 2;
  // A 64-bit atomic of a 32-bit hart reads its two words from adjacent banks
  // in one pass, but registers its 64-bit result before writing both back,
  // one cycle later.
  static constexpr uint32_t AMO_WIDE_STALL_CYCLES = 3;
#endif

  struct Request {
    LsuReq   req;
    uint32_t block;
#ifdef LMEM_WAVEFRONT_ENABLE
    // a wavefront's later packets: packet p's lane i is the request's lane
    // p * N + i
    std::vector<LsuReq> more;
#endif
    Request() : req(0), block(0) {}
  };

  struct RspEntry {
    uint64_t ready;
    uint32_t block;
    LsuRsp   rsp;
#ifdef LMEM_WAVEFRONT_ENABLE
    // the pass's responses to a wavefront's later packets that it served
    std::vector<LsuRsp> more;
#endif
  };

  static constexpr uint32_t S0_SIZE = 2;

  struct Engine {
    std::deque<Request> s0;
    bool        s1_valid = false;
    Request     s1;
    BitVector<> pending;
    // the next pass's bank winners are known: a pass that leaves lanes
    // pending is followed by a cycle that finds the next ones
    bool        ready = false;
#ifdef LMEM_WAVEFRONT_ENABLE
    // a wavefront whose packets are each conflict-free but not together: its
    // first pass serves the first packet's bank winners, and the second
    // packet's lanes left follow in the next cycle
    bool split = false;
#endif
    std::deque<RspEntry> rsp_queue;
  };

  LocalMem* simobject_;
  Config    config_;
  RAM       ram_;
  uint32_t  addr_bits_;
  uint32_t  lg2_word_;
#if VX_CFG_EXT_A_ENABLED
  AmoUnit   amo_unit_;
#endif
  uint32_t  stall_cycles_;
  Engine engine_;
  struct RspReg {
    bool valid = false;
    LsuRsp   rsp;
    RspReg() : rsp(0) {}
  };
  std::vector<RspReg> rsp_regs_; // per block
#ifdef LMEM_WAVEFRONT_ENABLE
  // The gather stage of each block: a plain read or store packet of an
  // instruction that continues is held; the next cycle it is
  // presented with the request then at the input, if that one joins it (a
  // read with a read, a store with a store), as a wavefront of two packets,
  // or else alone, and that choice holds until it is taken. Any other request
  // passes through while nothing is held.
  enum class GatherState { Empty,
                           Hold,
                           Alone };
  struct Gather {
    GatherState state = GatherState::Empty;
    Request r;
  };
  std::vector<Gather> gathers_;
  // A wavefront response's later packets wait in one hold, shared by the
  // blocks, which gives them to their block's response register one a cycle.
  struct RspHold {
    bool valid = false;
    uint32_t block = 0;
    std::deque<LsuRsp> rsps;
  };
  RspHold rsp_hold_;
  // the block's response register holds a response's last packet
  std::vector<bool> rsp_last_;
#endif
  uint32_t arb_last_;            // the round-robin arbiter's last choice
  bool sel_valid_;               // the block the engine takes from next cycle
  uint32_t sel_block_;
  bool dma_slot_;     // a DMA request was seen the cycle before
  bool dma_rd_first_; // the shared port's round-robin choice
#ifdef VX_CFG_LMEM_FILL_PORT_ENABLE
  // a fill buffer entry: one row's words on a bank group (the group's banks
  // span kFillBytes, a DMA port's half row or a whole narrow row)
  static constexpr uint32_t kFillBytes = DMA_ROW_SIZE / DMA_PORTS;
  static_assert(kFillBytes <= 64, "a fill entry's byte enables are one 64-bit mask");
  struct FillEntry {
    uint64_t base = 0; // local byte address of the group's first word
    int64_t row = 0;
    uint64_t byteen = 0; // bit i: byte base + i
    uint32_t pend = 0;   // bit j: the group's bank j still to write
    std::array<uint8_t, kFillBytes> data{};
  };
  static constexpr uint32_t kFillBuf = VX_CFG_LMEM_FILL_BUF;
  static_assert(kFillBuf >= 1, "LMEM_FILL_BUF needs at least one entry");
  // per bank group, oldest first, kFillBuf reserved
  std::array<std::vector<FillEntry>, DMA_PORTS> fill_buf_;
  // per port, the bytes of its head row write still to take (bit i: byte i of
  // the request's block)
  std::array<uint64_t, DMA_PORTS> fill_rem_{};
  std::array<bool, DMA_PORTS> fill_rem_valid_{};
  // the read side's row in each bank this cycle (-1 free, -2 taken whole),
  // and the next cycle's, which a pass issued this cycle takes
  std::vector<int64_t> bank_row_, bank_row_next_;
  bool fill_ready_;      // every group had a free entry at the cycle start
  bool fill_force_;      // the read side yields this cycle
  bool fill_force_last_; // it yielded the cycle before
  bool fill_amo_tail_;   // an atomic's write-back has the banks
#endif
  mutable PerfStats perf_stats_;

  uint64_t to_local_addr(uint64_t addr) const {
    return bit_getw(addr, 0, addr_bits_ - 1);
  }

  // A bank serves one word per cycle; byte addresses within one word are the
  // same access as far as the bank is concerned.
  uint64_t bank_word(uint64_t addr) const {
    return to_local_addr(addr) >> lg2_word_;
  }

  uint32_t bank_of(uint64_t addr) const {
    return (uint32_t)(bank_word(addr) & ((1u << config_.B) - 1));
  }

  static bool is_plain_read(const LsuReq& req) {
    return !req.is_write() && !req.is_amo();
  }

  // Lane i's packet: a wavefront's lane p * N + i is lane i of its packet p.
  const LsuReq &lane_req(const Request &r, uint32_t i) const {
#ifdef LMEM_WAVEFRONT_ENABLE
    if (i >= config_.num_lanes) {
      return r.more.at(i / config_.num_lanes - 1);
    }
#else
    __unused(i);
#endif
    return r.req;
  }

  uint64_t lane_addr(const Request &r, uint32_t i) const {
    return this->lane_req(r, i).addrs.at(i % config_.num_lanes);
  }

  // the request's lanes: its packets' masks, side by side
  BitVector<> request_lanes(const Request &r) const {
#ifdef LMEM_WAVEFRONT_ENABLE
    uint32_t n = config_.num_lanes;
    BitVector<> lanes(n * (1 + r.more.size()));
    for (uint32_t p = 0; p <= r.more.size(); ++p) {
      auto &pkt = (p == 0) ? r.req : r.more.at(p - 1);
      for (uint32_t i = 0; i < n; ++i) {
        if (pkt.mask.test(i)) {
          lanes.set(p * n + i);
        }
      }
    }
    return lanes;
#else
    return r.req.mask;
#endif
  }

  // The lanes one pass serves: each bank goes to its lowest pending lane below
  // max_winner, and a plain read also serves every pending lane reading the
  // same word. A store or an atomic takes its bank alone, so lanes writing one
  // word land in lane order and the highest lane's bytes are the ones left.
  // With store merging, a plain store also serves every pending lane writing
  // the winner's word whose 4-byte units (the part's banks) no lower pending
  // lane of that word writes: lanes sharing a unit still land in lane order.
  BitVector<> select_pass(const Request &r, const BitVector<> &pending, uint32_t max_winner = ~0u) const {
    uint32_t num_banks = 1u << config_.B;
    std::vector<int32_t> winner(num_banks, -1);
    BitVector<> served(pending.size());
    bool join = is_plain_read(r.req);
#ifdef VX_CFG_LMEM_STORE_MERGE_ENABLE
    bool merge = r.req.is_write() && !r.req.is_amo();
    // the units of the winner's word that its bank's pending lanes so far write
    std::vector<uint32_t> word_units(merge ? num_banks : 0, 0);
#endif
    for (uint32_t i = 0; i < pending.size(); ++i) {
      if (!pending.test(i)) {
        continue;
      }
      uint64_t addr = this->lane_addr(r, i);
      uint32_t b = this->bank_of(addr);
      if (winner.at(b) == -1) {
        if (i >= max_winner) {
          continue;
        }
        winner.at(b) = i;
        served.set(i);
#ifdef VX_CFG_LMEM_STORE_MERGE_ENABLE
        if (merge) {
          word_units.at(b) = this->lane_units(r, i);
        }
#endif
      } else if (join && this->bank_word(addr) == this->bank_word(this->lane_addr(r, winner.at(b)))) {
        served.set(i);
      }
#ifdef VX_CFG_LMEM_STORE_MERGE_ENABLE
      else if (merge && this->bank_word(addr) == this->bank_word(this->lane_addr(r, winner.at(b)))) {
        uint32_t u = this->lane_units(r, i);
        if ((word_units.at(b) & u) == 0) {
          served.set(i);
        }
        word_units.at(b) |= u;
      }
#endif
    }
    return served;
  }

#ifdef VX_CFG_LMEM_STORE_MERGE_ENABLE
  // the 4-byte units lane i writes, within its memory block: lanes of one
  // word share the block, so their masks compare directly
  uint32_t lane_units(const Request &r, uint32_t i) const {
    static_assert(VX_CFG_MEM_BLOCK_SIZE <= 128, "a block's units fit 32 bits");
    uint64_t be = this->lane_req(r, i).byteen.at(i % config_.num_lanes);
    uint32_t units = 0;
    for (uint32_t u = 0; u < VX_CFG_MEM_BLOCK_SIZE / 4; ++u) {
      if ((be >> (4 * u)) & 0xf) {
        units |= (1u << u);
      }
    }
    return units;
  }
#endif

#if VX_CFG_EXT_A_ENABLED
  // A 64-bit atomic of a 32-bit hart covers the words of two adjacent banks.
  bool is_wide_amo(const LsuReq& req, uint32_t i) const {
    return req.is_amo() && ((uint32_t)__builtin_popcountll(req.byteen.at(i)) > (1u << lg2_word_));
  }
#endif

  // Do one lane's bank access and return the word the lane gets back, if any.
  std::shared_ptr<mem_block_t> access(const LsuReq& req, uint32_t i) {
    uint64_t la = to_local_addr(req.addrs.at(i));
    uint64_t line_addr = la & ~uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);
#if VX_CFG_EXT_A_ENABLED
    uint32_t hart_id = make_hart_id(req.cid, req.wid, req.tids.at(i));
    if (req.is_amo()) {
      // Shared-memory atomics read-modify-write in place and return the old
      // word; LR/SC reservations are kept per hart.
      const uint32_t bmask    = VX_CFG_MEM_BLOCK_SIZE - 1;
      const uint32_t byte_off = (uint32_t)(la & bmask);
      const uint64_t byteen   = req.byteen.at(i);
      const uint32_t wbytes   = byteen ? (uint32_t)__builtin_popcountll(byteen) : 4u;
      const uint8_t  width    = (wbytes >= 8) ? 3 : 2;
      const bool     is_wide  = this->is_wide_amo(req, i);
      const bool     is_lr    = (req.op == MemOp::AMO_LR);
      const bool     is_sc    = (req.op == MemOp::AMO_SC);
      const bool     sc_fail  = is_sc && !amo_unit_.check(hart_id, la);
      const bool     do_store = !is_lr && !sc_fail;

      uint8_t obuf[8] = {0};
      ram_.read(obuf, la, wbytes);
#ifdef VX_CFG_LMEM_FILL_PORT_ENABLE
      this->fill_overlay(obuf, la, wbytes);
#endif
      const uint64_t old_word = amo_load_word(obuf, 0, width);
      const uint64_t rhs = req.data.at(i)
        ? amo_load_word(req.data.at(i)->data(), byte_off, width) : 0;
      auto rmw = amo_compute(req.op, width, old_word, rhs,
                             req.flags.amo_unsigned, req.amo_cmp.at(i));

      auto rsp_data = make_mem_block();
      std::memset(rsp_data->data(), 0, rsp_data->size());
      const uint64_t ret_word = is_sc ? (sc_fail ? 1ull : 0ull) : rmw.ret_word;
      amo_store_word(rsp_data->data(), byte_off, width, ret_word);

      // An SC gives up its own reservation whether it succeeds or fails; an
      // LR claims one. A committed store breaks every other hart's
      // reservation on the word, or a second hart's stale reservation would
      // survive the first hart's successful SC and one update would be lost.
      if (is_lr) {
        amo_unit_.reserve(hart_id, la);
      } else if (is_sc) {
        amo_unit_.clear(hart_id, la);
      }
      if (do_store) {
        uint8_t sbuf[8];
        amo_store_word(sbuf, 0, width, rmw.new_word);
        ram_.write(sbuf, la, wbytes);
#ifdef VX_CFG_LMEM_FILL_PORT_ENABLE
        this->fill_kill(la, wbytes, (wbytes >= 64) ? ~0ull : ((1ull << wbytes) - 1));
#endif
        amo_unit_.invalidate(la, hart_id);
        // a 64-bit atomic on a 32-bit hart writes the words of two banks
        if (is_wide) {
          amo_unit_.invalidate(la + (1u << lg2_word_), hart_id);
        }
      }
      // an atomic responds, so it counts as a read, of each bank it reads
      perf_stats_.reads += is_wide ? 2 : 1;
      return rsp_data;
    }
#endif
    if (req.is_write()) {
      for (uint32_t b = 0; req.data.at(i) && b < VX_CFG_MEM_BLOCK_SIZE; ++b) {
        if (req.byteen.at(i) & (1ull << b)) {
          uint8_t value = (*req.data.at(i))[b];
          ram_.write(&value, line_addr + b, 1);
        }
      }
#ifdef VX_CFG_LMEM_FILL_PORT_ENABLE
      if (req.data.at(i)) {
        this->fill_kill(line_addr, VX_CFG_MEM_BLOCK_SIZE, req.byteen.at(i));
      }
#endif
#if VX_CFG_EXT_A_ENABLED
      // A plain store breaks a reservation on the word it writes, as an
      // atomic's commit does, or a store between a hart's load-reserved and
      // its store-conditional would go unnoticed.
      amo_unit_.invalidate(la, hart_id);
#endif
      ++perf_stats_.writes;
      return nullptr;
    }
    auto rsp_data = make_mem_block();
    ram_.read(rsp_data->data(), line_addr, VX_CFG_MEM_BLOCK_SIZE);
#ifdef VX_CFG_LMEM_FILL_PORT_ENABLE
    {
      // the lane's own word: the line's other words are other banks', unread
      uint64_t w = la & ~uint64_t((1u << lg2_word_) - 1);
      this->fill_overlay(rsp_data->data() + (w - line_addr), w, 1u << lg2_word_);
    }
#endif
    ++perf_stats_.reads;
    return rsp_data;
  }

#if defined(VX_CFG_LMEM_FILL_PORT_ENABLE) && !VX_CFG_EXT_DXA_ENABLED
#error "VX_CFG_LMEM_FILL_PORT_ENABLE needs VX_CFG_EXT_DXA_ENABLE"
#endif
  // With a fill port, the DXA, the first DMA client, writes its rows through
  // a write port of its own and takes no part in the shared side's turns.
  static constexpr uint32_t kFillClients =
#ifdef VX_CFG_LMEM_FILL_PORT_ENABLE
      1;
#else
      0;
#endif

  bool dma_pending() const {
    for (uint32_t ch = kFillClients * DMA_PORTS; ch < simobject_->DmaInputs.size(); ++ch) {
      if (!simobject_->DmaInputs.at(ch).empty()) {
        return true;
      }
    }
#if defined(VX_CFG_LMEM_FILL_PORT_ENABLE) && defined(VX_CFG_EXT_DXA_S2G_ENABLE)
    // the DXA's row reads (tensor store) still take the shared side's turns
    return this->dma_client_pending(0) && !this->fill_writes();
#else
    return false;
#endif
  }

#ifdef VX_CFG_LMEM_FILL_PORT_ENABLE
  // The DXA's pending rows are writes (a client only writes or only reads at
  // a time; with the tensor store it also reads rows, which the shared side
  // serves).
  bool fill_writes() const {
    bool w = true;
    this->dma_client_ready(0, &w);
    return w;
  }

  bool fill_pending() const {
    return this->dma_client_pending(0) && this->fill_writes();
  }

  int64_t row_of(uint64_t addr) const {
    return (int64_t)(this->bank_word(addr) >> config_.B);
  }

  // the bank group (DMA port) of a bank
  uint32_t group_of(uint32_t b) const {
    return b / ((1u << config_.B) / DMA_PORTS);
  }

  // a word's sub-bank: its row's parity
  static uint32_t sub_of(int64_t row) {
    return (uint32_t)(row & 1);
  }

  // the bytes [lo, hi) of entry e that [addr, addr + size) covers
  static bool fill_span(const FillEntry &e, uint64_t addr, uint32_t size, uint64_t *lo, uint64_t *hi) {
    *lo = std::max(addr, e.base);
    *hi = std::min(addr + size, e.base + kFillBytes);
    return *lo < *hi;
  }

  // forwarding: the fill buffer's pending bytes over [addr, addr + size),
  // the youngest entry's last
  void fill_overlay(uint8_t *buf, uint64_t addr, uint32_t size) const {
    for (auto &q : fill_buf_) {
      for (auto &e : q) {
        uint64_t lo, hi;
        if (!this->fill_span(e, addr, size, &lo, &hi)) {
          continue;
        }
        for (uint64_t a = lo; a < hi; ++a) {
          uint32_t i = uint32_t(a - e.base);
          if (((e.byteen >> i) & 1) && ((e.pend >> (i >> lg2_word_)) & 1)) {
            buf[a - addr] = e.data[i];
          }
        }
      }
    }
  }

  // a store's or an atomic's bytes at addr (byteen bit i = byte addr + i):
  // the fill buffer's pending bytes there are dropped, the newer write stays
  void fill_kill(uint64_t addr, uint32_t size, uint64_t byteen) {
    uint32_t wpb = 1u << lg2_word_;
    uint64_t wmask = (wpb >= 64) ? ~0ull : ((1ull << wpb) - 1);
    for (auto &q : fill_buf_) {
      for (auto &e : q) {
        uint64_t lo, hi;
        if (!this->fill_span(e, addr, size, &lo, &hi)) {
          continue;
        }
        for (uint64_t a = lo; a < hi; ++a) {
          uint32_t i = uint32_t(a - e.base);
          if (((byteen >> (a - addr)) & 1) && ((e.pend >> (i >> lg2_word_)) & 1)) {
            e.byteen &= ~(1ull << i);
          }
        }
        for (uint32_t j = uint32_t(lo - e.base) >> lg2_word_; j <= uint32_t(hi - 1 - e.base) >> lg2_word_; ++j) {
          if (((e.byteen >> (j * wpb)) & wmask) == 0) {
            e.pend &= ~(1u << j);
          }
        }
      }
    }
  }

  // the banks and rows client c's pending DMA row reads take
  template <typename F>
  void dma_read_banks(uint32_t c, F f) const {
    for (uint32_t p = 0; p < DMA_PORTS; ++p) {
      auto &in = simobject_->DmaInputs.at(c * DMA_PORTS + p);
      if (in.empty() || in.peek().is_write()) {
        continue;
      }
      auto &req = in.peek();
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
      if (req.flags.gather) {
        for (uint32_t i = 0; i < req.byteen; ++i) {
          uint64_t seg;
          std::memcpy(&seg, req.data->data() + 8 * i, sizeof(seg));
          uint64_t a = to_local_addr(seg) & ~uint64_t(GATHER_SEG_BYTES - 1);
          for (uint32_t k = 0; k < GATHER_SEG_BYTES; k += (1u << lg2_word_)) {
            f(this->bank_of(a + k), this->row_of(a + k));
          }
        }
        continue;
      }
#endif
      uint64_t a = to_local_addr(req.addr) & ~uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);
      for (uint32_t k = 0; k < VX_CFG_MEM_BLOCK_SIZE; k += (1u << lg2_word_)) {
        f(this->bank_of(a + k), this->row_of(a + k));
      }
    }
  }

  // The DXA's row write: the ports with a half row to write (each half has
  // its own row).
  uint32_t fill_ports() const {
    uint32_t ports = 0;
    for (uint32_t p = 0; p < DMA_PORTS; ++p) {
      auto &in = simobject_->DmaInputs.at(p);
      if (!in.empty() && in.peek().is_write()) {
        ports |= 1u << p;
      }
    }
    return ports;
  }

  // the port takes a row write when every group has a free entry, whichever
  // half rows the write holds
  bool fill_ready() const {
    for (uint32_t g = 0; g < DMA_PORTS; ++g) {
      if (fill_buf_.at(g).size() >= kFillBuf) {
        return false;
      }
    }
    return true;
  }

  // The cycle start: the port's ready is the entries held now, so an entry a
  // drain frees this cycle takes a row write from the next. A full buffer with
  // a row write waiting takes the banks from the read side, at most every
  // other cycle. An atomic's window holds every bank.
  void fill_begin() {
    std::swap(bank_row_, bank_row_next_);
    std::fill(bank_row_next_.begin(), bank_row_next_.end(), -1);
    uint32_t ports = this->fill_pending() ? this->fill_ports() : 0;
    fill_ready_ = this->fill_ready();
    fill_force_ = ports && !fill_ready_ && !fill_force_last_;
    fill_force_last_ = fill_force_;
    if (stall_cycles_ != 0 || fill_amo_tail_) {
      std::fill(bank_row_.begin(), bank_row_.end(), -2);
    }
    fill_amo_tail_ = (stall_cycles_ == 1);
  }

  // After the read side: each bank writes its oldest entry word whose
  // sub-bank the read side leaves free (an older entry of the same word has
  // the same sub-bank, so a word's writes keep their order), then the
  // buffer takes the DXA's next row write.
  void fill_tick() {
    uint32_t wpb = 1u << lg2_word_;
    uint32_t gbanks = kFillBytes >> lg2_word_;
    for (uint32_t g = 0; g < DMA_PORTS; ++g) {
      auto &q = fill_buf_[g];
      if (q.empty()) {
        continue;
      }
      uint32_t done = 0; // the group's banks written this cycle
      for (auto &e : q) {
        for (uint32_t cand = e.pend & ~done; cand != 0; cand &= cand - 1) {
          uint32_t j = __builtin_ctz(cand);
          int64_t r = bank_row_[g * gbanks + j];
          if (r == -2 || (r >= 0 && sub_of(r) == sub_of(e.row))) {
            continue;
          }
          for (uint32_t i = j * wpb; i < (j + 1) * wpb; ++i) {
            if ((e.byteen >> i) & 1) {
              ram_.write(&e.data[i], e.base + i, 1);
            }
          }
          e.pend &= ~(1u << j);
          done |= 1u << j;
        }
      }
      q.erase(std::remove_if(q.begin(), q.end(), [](const FillEntry &e) { return e.pend == 0; }), q.end());
    }
    if (!fill_ready_ || !this->fill_pending()) {
      return;
    }
    // every group had a free entry at the cycle start: take one row of each
    // port's row write; a block of several narrow rows stays at the port
    // until its last row is taken
    uint32_t ports = this->fill_ports();
    for (uint32_t p = 0; p < DMA_PORTS; ++p) {
      if (!((ports >> p) & 1)) {
        continue;
      }
      auto &in = simobject_->DmaInputs.at(p);
      auto &req = in.peek();
      uint64_t line_addr = to_local_addr(req.addr) & ~uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);
      if (!fill_rem_valid_[p]) {
        fill_rem_valid_[p] = true;
        fill_rem_[p] = req.data ? req.byteen : 0;
#if VX_CFG_EXT_A_ENABLED
        amo_unit_.invalidate(to_local_addr(req.addr), req.hart_id);
#endif
        DT(4, simobject_->name() << "-fill: " << req);
      }
      uint64_t &rem = fill_rem_[p];
      if (rem != 0) {
        uint32_t off = uint32_t(__builtin_ctzll(rem)) & ~(kFillBytes - 1);
        uint64_t m = (kFillBytes >= 64) ? ~0ull : (((1ull << kFillBytes) - 1) << off);
        auto &q = fill_buf_.at(this->group_of(this->bank_of(line_addr + off)));
        VX_ASSERT(q.size() < kFillBuf, "fill buffer taken full");
        q.emplace_back();
        auto &e = q.back();
        e.base = line_addr + off;
        e.row = this->row_of(e.base);
        e.byteen = (rem & m) >> off;
        std::memcpy(e.data.data(), req.data->data() + off, kFillBytes);
        uint64_t wmask = (wpb >= 64) ? ~0ull : ((1ull << wpb) - 1);
        for (uint32_t j = 0; j < gbanks; ++j) {
          if ((e.byteen >> (j * wpb)) & wmask) {
            e.pend |= 1u << j;
          }
        }
        rem &= ~m;
      }
      if (rem == 0) {
        fill_rem_valid_[p] = false;
        in.pop();
      }
    }
  }

  bool fill_empty() const {
    for (auto &q : fill_buf_) {
      if (!q.empty()) {
        return false;
      }
    }
    return true;
  }
#endif

  bool dma_client_pending(uint32_t c) const {
    for (uint32_t p = 0; p < DMA_PORTS; ++p) {
      if (!simobject_->DmaInputs.at(c * DMA_PORTS + p).empty()) {
        return true;
      }
    }
    return false;
  }

  // A client's row: a write, or a read with room for its response. A client
  // only writes or only reads, so its pending ports agree on the direction.
  bool dma_client_ready(uint32_t c, bool *is_write) const {
    bool ready = true;
    bool seen = false;
    for (uint32_t p = 0; p < DMA_PORTS; ++p) {
      auto &in = simobject_->DmaInputs.at(c * DMA_PORTS + p);
      if (in.empty()) {
        continue;
      }
      bool w = in.peek().is_write();
      VX_ASSERT(!seen || w == *is_write, "DMA client " << c << " mixes row writes and row reads");
      seen = true;
      *is_write = w;
      if (!*is_write && simobject_->DmaOutputs.at(c * DMA_PORTS + p).full()) {
        ready = false;
      }
    }
    return ready;
  }

  // Serve one DMA client's row access.
  void dma_serve(uint32_t c) {
    for (uint32_t p = 0; p < DMA_PORTS; ++p) {
      auto &in = simobject_->DmaInputs.at(c * DMA_PORTS + p);
      if (in.empty()) {
        continue;
      }
      auto &req = in.peek();
      uint64_t line_addr = to_local_addr(req.addr) & ~uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);
      if (req.is_write()) {
        for (uint32_t b = 0; req.data && b < VX_CFG_MEM_BLOCK_SIZE; ++b) {
          if (req.byteen & (1ull << b)) {
            uint8_t value = (*req.data)[b];
            ram_.write(&value, line_addr + b, 1);
          }
        }
#if VX_CFG_EXT_A_ENABLED
        amo_unit_.invalidate(to_local_addr(req.addr), req.hart_id);
#endif
      } else {
        MemRsp rsp{req.tag, req.hart_id, req.uuid};
        auto rsp_data = make_mem_block();
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
        if (req.flags.gather) {
          // each bank reads its own row: one segment per listed address
          VX_ASSERT(req.data && req.byteen >= 1 && req.byteen <= GATHER_SEGS_PER_PORT,
                    "malformed LMEM gather read");
          for (uint32_t i = 0; i < req.byteen; ++i) {
            uint64_t seg;
            std::memcpy(&seg, req.data->data() + 8 * i, sizeof(seg));
            ram_.read(rsp_data->data() + GATHER_SEG_BYTES * i,
                      to_local_addr(seg) & ~uint64_t(GATHER_SEG_BYTES - 1), GATHER_SEG_BYTES);
#ifdef VX_CFG_LMEM_FILL_PORT_ENABLE
            this->fill_overlay(rsp_data->data() + GATHER_SEG_BYTES * i,
                               to_local_addr(seg) & ~uint64_t(GATHER_SEG_BYTES - 1), GATHER_SEG_BYTES);
#endif
          }
        } else
#endif
          ram_.read(rsp_data->data(), line_addr, VX_CFG_MEM_BLOCK_SIZE);
#ifdef VX_CFG_LMEM_FILL_PORT_ENABLE
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
        if (!req.flags.gather)
#endif
          this->fill_overlay(rsp_data->data(), line_addr, VX_CFG_MEM_BLOCK_SIZE);
#endif
        rsp.data = rsp_data;
        // The request arrived over a registered channel; the read data
        // returns the cycle after it was issued.
        simobject_->DmaOutputs.at(c * DMA_PORTS + p).send(rsp, 0);
      }
      DT(4, simobject_->name() << "-dma" << c << " req : " << req);
      in.pop();
    }
  }

  // Serve the DMA clients, the cycle after a DMA request was seen. Each client only
  // writes (DXA) or only reads (TCU). The banks are single-ported, so row
  // writes and row reads alternate.
  void dma_fire() {
    uint32_t n = config_.dma_clients;
    uint32_t can = 0;      // bit c: client c is served this cycle
    uint32_t is_write = 0; // bit c: client c writes rows
    for (uint32_t c = 0; c < n; ++c) {
      bool w = false;
      if (this->dma_client_pending(c) && this->dma_client_ready(c, &w)) {
        if (c < kFillClients && w) {
          continue; // the fill port writes it
        }
        can |= (1u << c);
      }
      is_write |= (uint32_t(w) << c);
    }
    if (can != 0) {
#ifdef VX_CFG_EXT_DXA_S2G_ENABLE
      // the DXA port also reads rows: the port served last yields to the other
      if ((can & (can - 1)) != 0) {
        can &= dma_rd_first_ ? ~1u : 1u;
      }
#else
      // the side served last yields to the other
      if ((can & (can - 1)) != 0) {
        can &= dma_rd_first_ ? ~is_write : is_write;
      }
#endif
      for (uint32_t c = 0; c < n; ++c) {
        if (can & (1u << c)) {
#ifdef VX_CFG_EXT_DXA_S2G_ENABLE
          dma_rd_first_ = (c == 0);
#else
          dma_rd_first_ = (is_write >> c) & 1;
#endif
        }
      }
    }
    for (uint32_t c = 0; c < n; ++c) {
      if ((can & ~is_write) & (1u << c)) {
#ifdef VX_CFG_LMEM_FILL_PORT_ENABLE
        this->dma_read_banks(c, [&](uint32_t b, int64_t r) { bank_row_.at(b) = r; });
#endif
        this->dma_serve(c);
      }
    }
    for (uint32_t c = 0; c < n; ++c) {
      if ((can & is_write) & (1u << c)) {
        this->dma_serve(c);
      }
    }
  }

  // Issue the engine's next pass. Returns true when it was the request's last,
  // which frees S1 for a new request in the same cycle. The response queue
  // occupancy is the one from the start of the cycle.
  bool issue_pass(Engine& e, uint32_t rsp_count) {
    auto& req = e.s1.req;
    bool has_rsp = !req.is_write() || req.is_amo();
    if (has_rsp && rsp_count >= RSP_QUEUE_SIZE) {
      return false;
    }
    uint32_t n = config_.num_lanes;
#ifdef LMEM_WAVEFRONT_ENABLE
    auto served = this->select_pass(e.s1, e.pending, e.split ? n : ~0u);
#else
    auto served = this->select_pass(e.s1, e.pending);
#endif
#if VX_CFG_EXT_A_ENABLED
    bool wide = false;
#endif
    uint32_t num_pkts = served.size() / n;
    std::vector<LsuRsp> rsps;
    rsps.reserve(num_pkts);
    for (uint32_t p = 0; p < num_pkts; ++p) {
      auto &pkt = (p == 0) ? req : this->lane_req(e.s1, p * n);
      rsps.emplace_back(n);
      rsps.back().tag = pkt.tag;
      rsps.back().cid = pkt.cid;
      rsps.back().uuid = pkt.uuid;
    }
    for (uint32_t i = 0; i < served.size(); ++i) {
      if (!served.test(i)) {
        continue;
      }
      auto &lreq = this->lane_req(e.s1, i);
#ifdef VX_CFG_LMEM_FILL_PORT_ENABLE
      // the pass takes its banks the next cycle
      {
        uint64_t a = this->lane_addr(e.s1, i);
        uint32_t b = this->bank_of(a);
        bank_row_next_.at(b) = this->row_of(a);
#if VX_CFG_EXT_A_ENABLED
        if (this->is_wide_amo(lreq, i % n)) {
          bank_row_next_.at((b + 1) % bank_row_next_.size()) = this->row_of(a + (1u << lg2_word_));
        }
#endif
      }
#endif
      auto data = this->access(lreq, i % n);
#if VX_CFG_EXT_A_ENABLED
      wide = wide || this->is_wide_amo(lreq, i % n);
#endif
      if (has_rsp) {
        auto &rsp = rsps.at(i / n);
        rsp.mask.set(i % n);
        rsp.data.at(i % n) = data;
      }
      e.pending.reset(i);
    }
    DT(4, simobject_->name() << " pass: served=" << served << ", " << req);
    if (has_rsp) {
      RspEntry ent{SimPlatform::instance().cycles() + RSP_LATENCY, e.s1.block, std::move(rsps.at(0))
#ifdef LMEM_WAVEFRONT_ENABLE
                                                                                   ,
                   {}
#endif
      };
#ifdef LMEM_WAVEFRONT_ENABLE
      for (uint32_t p = 1; p < num_pkts; ++p) {
        if (rsps.at(p).mask.any()) {
          ent.more.push_back(std::move(rsps.at(p)));
        }
      }
#endif
      e.rsp_queue.push_back(std::move(ent));
    }
#if VX_CFG_EXT_A_ENABLED
    if (req.is_amo()) {
      stall_cycles_ = wide ? AMO_WIDE_STALL_CYCLES : AMO_STALL_CYCLES;
    }
#endif
    if (e.pending.none()) {
      e.s1_valid = false;
      return true;
    }
    ++perf_stats_.bank_stalls;
#ifdef LMEM_WAVEFRONT_ENABLE
    if (e.split) {
      e.split = false;
      return false;
    }
#endif
    e.ready = false;
    return false;
  }

#ifdef LMEM_WAVEFRONT_ENABLE
  // whether one pass serves the given lanes
  bool one_pass(const Request &r, const BitVector<> &lanes) const {
    return this->select_pass(r, lanes) == lanes;
  }

  // A wavefront of two packets that are each conflict-free but not together.
  bool is_split(const Request &r, const BitVector<> &lanes) const {
    uint32_t n = config_.num_lanes;
    if (r.more.size() != 1 || this->one_pass(r, lanes)) {
      return false;
    }
    BitVector<> lo(lanes.size()), hi(lanes.size());
    for (uint32_t i = 0; i < lanes.size(); ++i) {
      if (lanes.test(i)) {
        (i < n ? lo : hi).set(i);
      }
    }
    return this->one_pass(r, lo) && this->one_pass(r, hi);
  }
#endif

  void take(Engine& e, uint32_t b) {
    auto& in = simobject_->ReqIn.at(b);
    Request r;
    r.req = in.peek();
    r.block = b;
    DT(4, simobject_->name() << "-req" << b << ": " << r.req);
    e.s0.push_back(std::move(r));
    in.pop();
  }

  // The lowest eligible block after the last one chosen, round-robin.
  int32_t pick(const std::vector<bool>& eligible, uint32_t& last) {
    for (uint32_t i = 0; i < config_.num_blocks; ++i) {
      uint32_t b = (last + 1 + i) % config_.num_blocks;
      if (eligible.at(b)) {
        last = b;
        return b;
      }
    }
    return -1;
  }

  // The engine takes the block chosen for it the cycle before, if its request
  // is still there, then the next cycle's choice is made from the requests
  // waiting at the start of this one.
  void arbitrate(bool s0_ready) {
    uint32_t n = config_.num_blocks;
    std::vector<bool> in_valid(n);
    for (uint32_t b = 0; b < n; ++b) {
      in_valid.at(b) = !simobject_->ReqIn.at(b).empty();
    }
    if (sel_valid_ && s0_ready && in_valid.at(sel_block_)) {
      this->take(engine_, sel_block_);
    }
    int32_t next = this->pick(in_valid, arb_last_);
    sel_valid_ = (next != -1);
    sel_block_ = (next != -1) ? next : 0;
  }

#ifdef LMEM_WAVEFRONT_ENABLE
  // a plain read or store of an instruction that has packets after it
  static bool gather_starts(const LsuReq &req) {
    return !req.is_amo() && !req.eop;
  }

  // A request that joins the held one: a plain read with a read, a store with
  // a store. It is the held instruction's next packet, or, when that one had
  // no local lanes, a later request of the block, which may join it as well:
  // its lanes come after the held ones, so they reach a bank after them.
  static bool gather_continues(const Gather &g, const LsuReq &req) {
    return !req.is_amo() && (req.is_write() == g.r.req.is_write());
  }

  // The blocks' requests as their gather stages present them; the engine
  // takes the block chosen the cycle before, then the gather stages and the
  // arbiter move on from the state at the start of the cycle.
  void wf_arbitrate(bool s0_ready) {
    uint32_t nb = config_.num_blocks;
    std::vector<bool> pres(nb, false), cont(nb, false), absorb(nb, false);
    for (uint32_t b = 0; b < nb; ++b) {
      auto &in = simobject_->ReqIn.at(b);
      auto &g = gathers_.at(b);
      bool head = !in.empty();
      switch (g.state) {
      case GatherState::Empty:
        absorb.at(b) = head && gather_starts(in.peek());
        pres.at(b) = head && !absorb.at(b);
        break;
      case GatherState::Hold:
        cont.at(b) = head && gather_continues(g, in.peek());
        pres.at(b) = true;
        break;
      case GatherState::Alone:
        pres.at(b) = true;
        break;
      }
    }
    int32_t taken = -1;
    if (sel_valid_ && s0_ready && pres.at(sel_block_)) {
      uint32_t b = sel_block_;
      auto &g = gathers_.at(b);
      if (g.state == GatherState::Empty) {
        this->take(engine_, b);
      } else {
        Request r = std::move(g.r);
        if (cont.at(b)) {
          auto &in = simobject_->ReqIn.at(b);
          r.more.push_back(in.peek());
          in.pop();
        }
        DT(4, simobject_->name() << "-req" << b << ": packets=" << (1 + r.more.size()) << ", " << r.req);
        engine_.s0.push_back(std::move(r));
        g.r = Request();
        g.state = GatherState::Empty;
      }
      taken = b;
    }
    for (uint32_t b = 0; b < nb; ++b) {
      if ((int32_t)b == taken) {
        continue;
      }
      auto &in = simobject_->ReqIn.at(b);
      auto &g = gathers_.at(b);
      switch (g.state) {
      case GatherState::Empty:
        if (absorb.at(b)) {
          g.r.req = in.peek();
          g.r.block = b;
          g.r.more.clear();
          g.state = GatherState::Hold;
          in.pop();
        }
        break;
      case GatherState::Hold:
        if (!cont.at(b)) {
          g.state = GatherState::Alone;
        }
        break;
      case GatherState::Alone:
        break;
      }
    }
    int32_t next = this->pick(pres, arb_last_);
    sel_valid_ = (next != -1);
    sel_block_ = (next != -1) ? next : 0;
  }

  // A response's slots: the queue's entries, the hold, and the registers
  // holding a response's last packet.
  uint32_t wf_rsp_count() const {
    uint32_t count = engine_.rsp_queue.size() + rsp_hold_.valid;
    for (uint32_t b = 0; b < config_.num_blocks; ++b) {
      count += rsp_regs_.at(b).valid && rsp_last_.at(b);
    }
    return count;
  }

  // A block's response register takes the hold's next packet first if it is
  // the block's, then the queue head's first packet; the head's later packets
  // go to the hold, which must be free or emptied this cycle. A response with
  // later packets' lanes only goes to the hold alone.
  void wf_tick_rsp(uint64_t now) {
    auto &e = engine_;
    auto &h = rsp_hold_;
    if (h.valid && !rsp_regs_.at(h.block).valid) {
      auto &r = rsp_regs_.at(h.block);
      r.valid = true;
      r.rsp = std::move(h.rsps.front());
      h.rsps.pop_front();
      h.valid = !h.rsps.empty();
      rsp_last_.at(h.block) = !h.valid;
    }
    if (e.rsp_queue.empty() || e.rsp_queue.front().ready > now) {
      return;
    }
    auto &ent = e.rsp_queue.front();
    auto &r = rsp_regs_.at(ent.block);
    bool hold_mine = h.valid && (h.block == ent.block);
    bool two = !ent.more.empty();
    if (r.valid || hold_mine || (two && h.valid)) {
      return;
    }
    if (ent.rsp.mask.any()) {
      r.valid = true;
      r.rsp = std::move(ent.rsp);
      rsp_last_.at(ent.block) = !two;
    }
    if (two) {
      h.valid = true;
      h.block = ent.block;
      h.rsps.assign(std::make_move_iterator(ent.more.begin()), std::make_move_iterator(ent.more.end()));
    }
    e.rsp_queue.pop_front();
  }
#endif

public:
  Impl(LocalMem *simobject, const Config &config)
      : simobject_(simobject)
      , config_(config)
      , ram_(1ull << log2ceil(config.capacity))
      , addr_bits_(log2ceil(config.capacity))
      , lg2_word_(log2ceil(config.word_size))
#if VX_CFG_EXT_A_ENABLED
      , amo_unit_(VX_CFG_AMO_RS_SIZE < 2 ? 2u : (uint32_t)VX_CFG_AMO_RS_SIZE)
#endif
      , stall_cycles_(0)
      , rsp_regs_(config.num_blocks)
      , arb_last_(0)
      , sel_valid_(false)
      , sel_block_(0)
      , dma_slot_(false)
      , dma_rd_first_(false)
#ifdef VX_CFG_LMEM_FILL_PORT_ENABLE
      , bank_row_(1u << config.B, -1)
      , bank_row_next_(1u << config.B, -1)
      , fill_ready_(true)
      , fill_force_(false)
      , fill_force_last_(false)
      , fill_amo_tail_(false)
#endif
  {
    VX_ASSERT(config.dma_clients <= 32, "a DMA client mask holds 32 clients, not " << config.dma_clients);
#ifdef VX_CFG_LMEM_FILL_PORT_ENABLE
    for (auto &q : fill_buf_) {
      q.reserve(kFillBuf);
    }
#endif
    engine_.pending = BitVector<>(config.num_lanes);
#ifdef LMEM_WAVEFRONT_ENABLE
    gathers_.resize(config.num_blocks);
    rsp_last_.assign(config.num_blocks, false);
#endif
  }

  virtual ~Impl() {}

  void reset() {
    // perf_stats_ survives: the MPM counters run from device reset.
#if VX_CFG_EXT_A_ENABLED
    amo_unit_.reset();
#endif
    stall_cycles_ = 0;
    engine_.s0.clear();
    engine_.s1_valid = false;
    engine_.pending.reset();
#ifdef LMEM_WAVEFRONT_ENABLE
    engine_.split = false;
#endif
    engine_.rsp_queue.clear();
    for (auto& r : rsp_regs_) {
      r.valid = false;
    }
#ifdef LMEM_WAVEFRONT_ENABLE
    for (auto &g : gathers_) {
      g.state = GatherState::Empty;
      g.r = Request();
    }
    rsp_hold_.valid = false;
    rsp_hold_.rsps.clear();
    rsp_last_.assign(config_.num_blocks, false);
#endif
    arb_last_ = config_.num_blocks - 1;
    sel_valid_ = false;
    sel_block_ = 0;
    dma_slot_ = false;
    dma_rd_first_ = false;
#ifdef VX_CFG_LMEM_FILL_PORT_ENABLE
    for (auto &q : fill_buf_) {
      q.clear();
    }
    fill_rem_.fill(0);
    fill_rem_valid_.fill(false);
    std::fill(bank_row_.begin(), bank_row_.end(), -1);
    std::fill(bank_row_next_.begin(), bank_row_next_.end(), -1);
    fill_ready_ = true;
    fill_force_ = false;
    fill_force_last_ = false;
    fill_amo_tail_ = false;
#endif
  }

  void tick() {
    auto &e = engine_;
    uint64_t now = SimPlatform::instance().cycles();

    // Responses. Each block's response register goes to the block; a free
    // one then takes the engine's queue head. The engine's slots count the
    // responses in its queue and in the registers.
    uint32_t rsp_count = e.rsp_queue.size();
#ifdef LMEM_WAVEFRONT_ENABLE
    if (LMEM_WAVEFRONT) {
      rsp_count = this->wf_rsp_count();
    } else
#endif
    {
      for (auto &r : rsp_regs_) {
        rsp_count += r.valid;
      }
    }
    for (uint32_t b = 0; b < config_.num_blocks; ++b) {
      auto& r = rsp_regs_.at(b);
      if (r.valid && simobject_->RspOut.at(b).try_send(r.rsp, 0)) {
        DT(4, simobject_->name() << "-rsp" << b << ": " << r.rsp);
        r.valid = false;
      }
    }
#ifdef LMEM_WAVEFRONT_ENABLE
    if (LMEM_WAVEFRONT) {
      this->wf_tick_rsp(now);
    } else
#endif
        if (!e.rsp_queue.empty() && e.rsp_queue.front().ready <= now) {
      auto& r = rsp_regs_.at(e.rsp_queue.front().block);
      if (!r.valid) {
        r.valid = true;
        r.rsp = std::move(e.rsp_queue.front().rsp);
        e.rsp_queue.pop_front();
      }
    }

    // the arbiter's view of the engine, as registered at the cycle start
    bool s0_ready = (e.s0.size() < S0_SIZE);

    // S1: a DMA access, or the engine's pass. A DMA request seen in one
    // cycle takes the banks the next; no pass is issued while one is seen.
    // An engine whose last pass left lanes pending spends this cycle finding
    // the next winners.
    bool s1_ready = !e.s1_valid;
    bool can_pass = e.s1_valid && e.ready;
    if (e.s1_valid && !e.ready) {
      e.ready = true;
    }
    bool rd_side = true; // the read side may take the banks this cycle
#ifdef VX_CFG_LMEM_FILL_PORT_ENABLE
    this->fill_begin();
    rd_side = !fill_force_;
#endif
    if (stall_cycles_ != 0) {
      --stall_cycles_;
      dma_slot_ = false;
    } else {
      bool dma_valid = this->dma_pending();
      if (dma_slot_ && rd_side) {
        this->dma_fire();
      }
      dma_slot_ = dma_valid;
      if (!dma_valid && can_pass && rd_side) {
        s1_ready = this->issue_pass(e, rsp_count);
      }
    }
#ifdef VX_CFG_LMEM_FILL_PORT_ENABLE
    this->fill_tick();
#endif

    // S0 -> S1, with the single-pass check
    if (s1_ready && !e.s0.empty()) {
      e.s1 = std::move(e.s0.front());
      e.s0.pop_front();
      e.s1_valid = true;
      e.pending = this->request_lanes(e.s1);
      e.ready = true;
#ifdef LMEM_WAVEFRONT_ENABLE
      e.split = this->is_split(e.s1, e.pending);
#endif
    }

#ifdef LMEM_WAVEFRONT_ENABLE
    if (LMEM_WAVEFRONT) {
      this->wf_arbitrate(s0_ready);
    } else
#endif
        if (config_.num_blocks == 1) {
      // one block: its request goes straight to the engine
      auto& in = simobject_->ReqIn.at(0);
      if (s0_ready && !in.empty()) {
        this->take(e, 0);
      }
    } else {
      this->arbitrate(s0_ready);
    }
  }

  bool busy() const {
    bool idle = (stall_cycles_ == 0) && !dma_slot_ && !sel_valid_ && engine_.s0.empty() && !engine_.s1_valid && engine_.rsp_queue.empty();
    for (auto& r : rsp_regs_) {
      idle = idle && !r.valid;
    }
#ifdef LMEM_WAVEFRONT_ENABLE
    for (auto &g : gathers_) {
      idle = idle && (g.state == GatherState::Empty);
    }
    idle = idle && !rsp_hold_.valid;
#endif
#ifdef VX_CFG_LMEM_FILL_PORT_ENABLE
    idle = idle && !this->fill_pending() && this->fill_empty();
#endif
    return !idle || this->dma_pending();
  }

  const PerfStats& perf_stats() const {
    return perf_stats_;
  }

#ifdef LMEM_WAVEFRONT_ENABLE
  bool gather_empty(uint32_t b) const {
    return gathers_.at(b).state == GatherState::Empty;
  }
#endif
};

///////////////////////////////////////////////////////////////////////////////

LocalMem::LocalMem(const SimContext& ctx, const char* name, const Config& config)
  : SimObject<LocalMem>(ctx, name)
  , ReqIn(this, config.num_blocks, 2)
  , RspOut(this, config.num_blocks)
  , DmaInputs(this, config.dma_clients * DMA_PORTS, 2)
  , DmaOutputs(this, config.dma_clients * DMA_PORTS)
  , impl_(new Impl(this, config))
{}

LocalMem::~LocalMem() {
  delete impl_;
}

void LocalMem::on_reset() {
  impl_->reset();
}

void LocalMem::on_tick() {
  impl_->tick();
}

bool LocalMem::busy() const {
  return impl_->busy();
}

const LocalMem::PerfStats& LocalMem::perf_stats() const {
  return impl_->perf_stats();
}

#ifdef LMEM_WAVEFRONT_ENABLE
bool LocalMem::gather_empty(uint32_t b) const {
  return impl_->gather_empty(b);
}
#endif
