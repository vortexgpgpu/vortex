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
#include <mem.h>
#include <bitmanip.h>
#include <vector>
#include <array>
#include <deque>
#include <cstring>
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
  // a 4-byte bank word has nothing to merge
  static constexpr bool STORE_MERGE = VX_CFG_LMEM_WR_MERGE || (VX_CFG_LMEM_STORE_MERGE_ENABLED && VX_CFG_XLEN == 64);
#if VX_CFG_EXT_A_ENABLED
  // An atomic reads its word, registers it, then writes the new value back:
  // the two cycles after its pass the banks take nothing else.
  static constexpr uint32_t AMO_STALL_CYCLES = 2;
  // A 64-bit atomic of a 32-bit hart reads its two words from adjacent banks
  // in one pass, but registers its 64-bit result before writing both back,
  // one cycle later.
  static constexpr uint32_t AMO_WIDE_STALL_CYCLES = 3;
#endif

  // Multi-request: the engine takes the requests of two blocks at once, as
  // one request of two contexts, and a pass serves lanes of both, context 0's
  // first.
  static constexpr bool MULTI_REQ = VX_CFG_LMEM_MULTI_REQ_ENABLED;
  static constexpr uint32_t MAX_CTX = MULTI_REQ ? 2 : 1;

  struct Ctx {
    LsuReq   req;
    uint32_t block;
    // its lanes go in one pass on their own
    bool     one_pass;
    Ctx() : req(0), block(0), one_pass(false) {}
  };

  struct Request {
    std::array<Ctx, MAX_CTX> ctx;
    uint32_t n = 0;
    // two contexts that each go in one pass on their own but not together:
    // the first pass serves context 0, the second context 1
    bool split = false;
  };

  struct RspEntry {
    uint64_t ready;
    uint32_t block;
    LsuRsp   rsp;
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
    std::deque<RspEntry> rsp_queue;
    // response slots of the last cycle's pass that it had nothing to answer for
    uint32_t    rsp_empty = 0;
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
  std::vector<Engine> rows_;
  uint32_t first_ = 0;
  struct RspReg {
    bool valid = false;
    LsuRsp   rsp;
    RspReg() : rsp(0) {}
  };
  std::vector<RspReg> rsp_regs_; // per block
  uint32_t arb_last_;            // the round-robin arbiter's last choice
  bool sel_valid_;               // the block the engine takes from next cycle
  uint32_t sel_block_;
  bool pair_ = false;            // multi-request: the second block goes too
  uint32_t sel2_block_ = 0;
  std::vector<bool> ready_sent_; // per block, the level last sent on ReqReadyOut
  bool dma_slot_;     // a DMA request was seen the cycle before
  bool read_held_;
  bool dma_rd_first_; // the shared port's round-robin choice
  std::vector<uint64_t> stores_;
  std::vector<uint64_t> reads_;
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

  // Store merging: the 4-byte units of its bank word lane i writes.
  uint32_t lane_units(const LsuReq& req, uint32_t i) const {
    uint32_t word_offset = req.addrs.at(i) & (VX_CFG_MEM_BLOCK_SIZE - 1) & ~(config_.word_size - 1);
    uint64_t byteen = req.byteen.at(i) >> word_offset;
    if (VX_CFG_LMEM_WR_MERGE) {
      return uint32_t(byteen & ((1u << config_.word_size) - 1));
    }
    return uint32_t((byteen & 0x0f) != 0) | (uint32_t((byteen & 0xf0) != 0) << 1);
  }

  // The lanes one pass serves: each bank goes to its lowest pending lane, and
  // a plain read also serves every pending lane reading the same word. A
  // store or an atomic takes its bank alone, so lanes writing one word land
  // in lane order and the highest lane's bytes are the ones left. With store
  // merging, a store's lane also goes when every lower pending lane of its bank
  // writes the other unit of the same word.
  // Lanes are numbered across the contexts, context 0's first. Lanes from
  // win_lanes on take no bank and go only as reads of a winner's word.
  BitVector<> select_pass(const Request& r, const BitVector<>& pending, uint32_t win_lanes = ~0u) const {
    constexpr uint32_t OTHER_WORD = 1u << 31;
    uint32_t L = config_.num_lanes;
    uint32_t num_banks = 1u << config_.B;
    std::vector<int32_t> winner(num_banks, -1);
    BitVector<> served(pending.size());
    // per bank, the units its lower pending lanes write, and whether one of
    // them is on another word than the first or does not store
    std::vector<uint32_t> written(STORE_MERGE ? num_banks : 0, 0);
    for (uint32_t k = 0; k < pending.size(); ++k) {
      if (!pending.test(k)) {
        continue;
      }
      const LsuReq& req = r.ctx[k / L].req;
      uint32_t i = k % L;
      uint32_t b = this->bank_of(req.addrs.at(i));
      bool first = (winner.at(b) == -1);
      if (k >= win_lanes) {
        if (!first) {
          const LsuReq& wreq = r.ctx[winner.at(b) / L].req;
          uint32_t wi = winner.at(b) % L;
          if (is_plain_read(req) && is_plain_read(wreq)
           && this->bank_word(req.addrs.at(i)) == this->bank_word(wreq.addrs.at(wi))) {
            served.set(k);
          }
        }
        continue;
      }
      if (first) {
        winner.at(b) = k;
      }
      const LsuReq& wreq = r.ctx[winner.at(b) / L].req;
      uint32_t wi = winner.at(b) % L;
      bool same_word = this->bank_word(req.addrs.at(i)) == this->bank_word(wreq.addrs.at(wi));
      bool shares = is_plain_read(req) && is_plain_read(wreq) && same_word;
      if (STORE_MERGE) {
        if (req.is_write() && !req.is_amo()) {
          uint32_t units = this->lane_units(req, i);
          shares = same_word && (written.at(b) & (units | OTHER_WORD)) == 0;
          written.at(b) |= same_word ? units : OTHER_WORD;
        } else {
          written.at(b) |= OTHER_WORD;
        }
      }
      if (first || shares) {
        served.set(k);
      }
    }
    return served;
  }

  // whether a context's lanes go in one pass on their own
  bool one_pass(const Ctx& c) const {
    Request r;
    r.ctx[0] = c;
    r.n = 1;
    BitVector<> pending(config_.num_lanes * MAX_CTX);
    for (uint32_t i = 0; i < config_.num_lanes; ++i) {
      if (c.req.mask.test(i)) {
        pending.set(i);
      }
    }
    return this->select_pass(r, pending) == pending;
  }

  // Two requests share passes unless one is an atomic, which goes alone.
  static bool can_pair(const LsuReq& a, const LsuReq& b) {
    return !a.is_amo() && !b.is_amo();
  }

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
      // word; LR/SC reservations are kept per hart, each on a bank word.
      const uint32_t bmask    = VX_CFG_MEM_BLOCK_SIZE - 1;
      const uint32_t byte_off = (uint32_t)(la & bmask);
      const uint64_t byteen   = req.byteen.at(i);
      const uint32_t wbytes   = byteen ? (uint32_t)__builtin_popcountll(byteen) : 4u;
      const uint8_t  width    = (wbytes >= 8) ? 3 : 2;
      const bool     is_wide  = this->is_wide_amo(req, i);
      const bool     is_lr    = (req.op == MemOp::AMO_LR);
      const bool     is_sc    = (req.op == MemOp::AMO_SC);
      const uint64_t res_word = this->bank_word(req.addrs.at(i));
      const bool     sc_fail  = is_sc && !amo_unit_.check(hart_id, res_word);
      const bool     do_store = !is_lr && !sc_fail;

      uint8_t obuf[8] = {0};
      ram_.read(obuf, la, wbytes);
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
      // LR claims one. A committed store breaks every reservation on the
      // word, or a second hart's stale reservation would survive the first
      // hart's successful SC and one update would be lost.
      if (is_lr) {
        amo_unit_.reserve(hart_id, res_word);
      } else if (is_sc) {
        amo_unit_.clear(hart_id, res_word);
      }
      if (do_store) {
        uint8_t sbuf[8];
        amo_store_word(sbuf, 0, width, rmw.new_word);
        ram_.write(sbuf, la, wbytes);
        amo_unit_.invalidate_all(res_word);
        // a 64-bit atomic on a 32-bit hart writes the words of two banks
        if (is_wide) {
          amo_unit_.invalidate_all(res_word + 1);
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
#if VX_CFG_EXT_A_ENABLED
      // A plain store breaks every reservation on the bank word it writes, as
      // an atomic's commit does, whichever of the word's bytes it writes.
      amo_unit_.invalidate_all(this->bank_word(req.addrs.at(i)));
#endif
      ++perf_stats_.writes;
      return nullptr;
    }
    auto rsp_data = make_mem_block();
    ram_.read(rsp_data->data(), line_addr, VX_CFG_MEM_BLOCK_SIZE);
    ++perf_stats_.reads;
    return rsp_data;
  }

  bool dma_pending() const {
    for (auto& in : simobject_->DmaInputs) {
      if (!in.empty()) {
        return true;
      }
    }
    return false;
  }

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
#ifdef VX_CFG_EXT_DXA_ENABLE
    bool released = false;
#endif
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
        // A row write leaves every LR/SC reservation in place. A row spans
        // the ports; the one that ends a DXA transfer releases its barrier once.
#ifdef VX_CFG_EXT_DXA_ENABLE
        if (req.flags.dxa_notify_done && !released) {
          simobject_->DxaReleaseOut.send(req.flags.dxa_notify_bar_id, 1);
          released = true;
        }
#endif
      } else {
        MemRsp rsp{req.tag, req.hart_id, req.uuid};
        auto rsp_data = make_mem_block();
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
        // Every read is a gather: each bank reads the row its word of the
        // request's data names, at the bank's own column of the row.
        uint32_t word_size = config_.word_size;
        for (uint32_t off = 0; off < VX_CFG_MEM_BLOCK_SIZE; off += word_size) {
          uint64_t row = 0;
          std::memcpy(&row, req.data->data() + off, word_size);
          ram_.read(rsp_data->data() + off, row * DMA_ROW_SIZE + (p * DMA_PORT_BYTES + off) % DMA_ROW_SIZE, word_size);
        }
#else
        ram_.read(rsp_data->data(), line_addr, VX_CFG_MEM_BLOCK_SIZE);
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

  uint64_t row_of(uint64_t addr) const {
    return this->bank_word(addr) >> config_.B;
  }

  uint64_t dma_write_row(const MemReq& req) const {
    // DXA aligns the payload to a block but enables bytes in only one row.
    if constexpr (DMA_ROW_SIZE < VX_CFG_MEM_BLOCK_SIZE) {
      if (req.byteen) {
        return this->row_of(req.addr | __builtin_ctzll(req.byteen));
      }
    }
    return this->row_of(req.addr);
  }

  bool dma_hit(uint32_t bank, uint64_t row) const {
    for (uint32_t c = 0; c < config_.dma_clients; ++c) {
      uint32_t part = bank * config_.word_size / VX_CFG_MEM_BLOCK_SIZE;
      auto &in = simobject_->DmaInputs.at(c * DMA_PORTS + part);
      if (!in.empty() && in.peek().is_write() && this->dma_write_row(in.peek()) == row) {
        return true;
      }
    }
    return false;
  }

  bool tcu_conflict() const {
    for (uint32_t i = 0; i < config_.dma_clients * DMA_PORTS; ++i) {
      auto &in = simobject_->DmaInputs.at(i);
      if (in.empty() || in.peek().is_write()) {
        continue;
      }
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
      if (in.peek().byteen != 0) {
        // A gather tests a different row at each bank.
        uint32_t part = i % DMA_PORTS;
        for (uint32_t off = 0; off < DMA_PORT_BYTES; off += config_.word_size) {
          uint64_t row = 0;
          std::memcpy(&row, in.peek().data->data() + off, config_.word_size);
          uint64_t addr = row * DMA_ROW_SIZE + part * DMA_PORT_BYTES + off;
          if (this->tcu_word_conflict(addr, part)) {
            return true;
          }
        }
        continue;
      }
#endif
      auto row = this->row_of(in.peek().addr);
      for (auto store : stores_) {
        if (this->row_of(store) == row) {
          return true;
        }
      }
      for (auto &wr : simobject_->DmaInputs) {
        if (!wr.empty() && wr.peek().is_write() && this->dma_write_row(wr.peek()) == row) {
          return true;
        }
      }
    }
    return false;
  }

#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
  bool tcu_word_conflict(uint64_t addr, uint32_t part) const {
    for (auto store : stores_) {
      if (this->bank_word(store) == this->bank_word(addr)) {
        return true;
      }
    }
    uint64_t offset = addr & (VX_CFG_MEM_BLOCK_SIZE - 1);
    uint64_t mask = ((1ull << config_.word_size) - 1) << offset;
    for (uint32_t c = 0; c < config_.dma_clients; ++c) {
      auto &wr = simobject_->DmaInputs.at(c * DMA_PORTS + part);
      if (!wr.empty() && wr.peek().is_write() && (wr.peek().byteen & mask)
          && this->dma_write_row(wr.peek()) == this->row_of(addr)) {
        return true;
      }
    }
    return false;
  }
#endif

  void tcu_slots(bool &load_slot, bool &store_slot) {
    bool rd_valid = false;
    bool wr_valid = false;
    if (VX_CFG_LMEM_TCU_RDPORT) {
      for (auto &in : simobject_->DmaInputs) {
        if (!in.empty()) {
          wr_valid |= in.peek().is_write();
          rd_valid |= !in.peek().is_write();
        }
      }
    }
    bool read_only = rd_valid && !wr_valid && !stall_cycles_;
    load_slot = read_only && read_held_;
    store_slot = read_only && !this->tcu_conflict();
    read_held_ = rd_valid && !read_held_;
  }

  void dma_fire() {
    uint32_t n = config_.dma_clients;
    uint32_t can = 0;      // bit c: client c is served this cycle
    uint32_t is_write = 0; // bit c: client c writes rows
    for (uint32_t c = 0; c < n; ++c) {
      bool w = false;
      if (this->dma_client_pending(c) && this->dma_client_ready(c, &w)) {
        can |= (1u << c);
      }
      is_write |= (uint32_t(w) << c);
      if (w && !stores_.empty()) {
        can &= ~(1u << c);
      }
      if (VX_CFG_LMEM_TCU_RDPORT && !VX_CFG_LMEM_DMA_RD_OVERLAP && !reads_.empty()) {
        can &= ~(1u << c);
      } else if (VX_CFG_LMEM_DMA_RD_OVERLAP && !reads_.empty()) {
        for (auto addr : reads_) {
          if (!w || this->dma_hit(this->bank_of(addr), this->row_of(addr))) {
            can &= ~(1u << c);
          }
        }
      }
    }
    if (VX_CFG_LMEM_TCU_RDPORT) {
      bool wait = (can & ~is_write) && this->tcu_conflict() && !dma_rd_first_;
      if (wait) {
        can &= is_write;
      } else if (dma_rd_first_ && (can & ~is_write)) {
        can &= ~is_write;
      }
      dma_rd_first_ = wait;
    } else if (can != 0) {
      // the side served last yields to the other
      if ((can & (can - 1)) != 0) {
        uint32_t lost = can & (dma_rd_first_ ? is_write : ~is_write);
        perf_stats_.dma_wr_stalls += __builtin_popcount(lost & is_write);
        perf_stats_.dma_rd_stalls += __builtin_popcount(lost & ~is_write);
        can &= ~lost;
      }
      for (uint32_t c = 0; c < n; ++c) {
        if (can & (1u << c)) {
          dma_rd_first_ = (is_write >> c) & 1;
        }
      }
    }
    for (uint32_t c = 0; c < n; ++c) {
      if ((can & ~is_write) & (1u << c)) {
        this->dma_serve(c);
        ++perf_stats_.dma_rd_rows;
      }
    }
    for (uint32_t c = 0; c < n; ++c) {
      if ((can & is_write) & (1u << c)) {
        this->dma_serve(c);
        ++perf_stats_.dma_wr_rows;
      }
    }
  }

  // The engine's pass has a response slot for each context that responds.
  bool pass_has_credit(const Engine& e, uint32_t rsp_count) const {
    uint32_t need = 0;
    for (uint32_t c = 0; c < e.s1.n; ++c) {
      auto& req = e.s1.ctx[c].req;
      need += (!req.is_write() || req.is_amo());
    }
    return need == 0 || rsp_count + need <= RSP_QUEUE_SIZE;
  }

  // Issue the engine's next pass. Returns true when it was the request's last,
  // which frees S1 for a new request in the same cycle. The response queue
  // occupancy is the one from the start of the cycle.
  bool issue_pass(Engine& e, uint32_t rsp_count) {
    auto& r = e.s1;
    uint32_t L = config_.num_lanes;
    if (!this->pass_has_credit(e, rsp_count)) {
      return false;
    }
    // a split pair's first pass: context 1's lanes take no bank
    auto served = this->select_pass(r, e.pending, r.split ? L : ~0u);
    r.split = false;
    ++perf_stats_.pass_rows;
    uint64_t ready = SimPlatform::instance().cycles() + RSP_LATENCY;
    for (uint32_t c = 0; c < r.n; ++c) {
      auto& req = r.ctx[c].req;
      bool has_rsp = !req.is_write() || req.is_amo();
#if VX_CFG_EXT_A_ENABLED
      bool wide = false;
#endif
      LsuRsp rsp(L);
      rsp.tag  = req.tag;
      rsp.cid  = req.cid;
      rsp.uuid = req.uuid;
      for (uint32_t i = 0; i < L; ++i) {
        if (!served.test(c * L + i)) {
          continue;
        }
        if (VX_CFG_LMEM_TCU_RDPORT && req.is_write() && !req.is_amo()) {
          stores_.push_back(req.addrs.at(i));
        }
        if ((VX_CFG_LMEM_DMA_RD_OVERLAP || VX_CFG_LMEM_TCU_RDPORT) && is_plain_read(req)) {
          reads_.push_back(req.addrs.at(i));
        }
        auto data = this->access(req, i);
#if VX_CFG_EXT_A_ENABLED
        wide = wide || this->is_wide_amo(req, i);
#endif
        if (has_rsp) {
          rsp.mask.set(i);
          rsp.data.at(i) = data;
        }
        e.pending.reset(c * L + i);
      }
      DT(4, simobject_->name() << " pass: served=" << served << ", " << req);
      // A context none of whose lanes went has nothing to answer; its slot
      // is given back a cycle later.
      if (has_rsp && rsp.mask.any()) {
        e.rsp_queue.push_back({ready, r.ctx[c].block, std::move(rsp)});
      } else if (has_rsp) {
        ++e.rsp_empty;
      }
#if VX_CFG_EXT_A_ENABLED
      if (req.is_amo()) {
        stall_cycles_ = wide ? AMO_WIDE_STALL_CYCLES : AMO_STALL_CYCLES;
      }
#endif
    }
    if (e.pending.none()) {
      e.s1_valid = false;
      return true;
    }
    ++perf_stats_.bank_stalls;
    // A pair of contexts that each go in one pass on their own leaves only the
    // second's lanes, whose winners are known: the next pass follows at once.
    // Otherwise the next cycle finds the next winners.
    bool known = (r.n > 1);
    for (uint32_t c = 0; c < r.n; ++c) {
      known = known && r.ctx[c].one_pass;
    }
    e.ready = known;
    return false;
  }

  // block b's next request, off its port, as a context
  Ctx pop_ctx(uint32_t b) {
    auto& in = simobject_->ReqIn.at(b);
    Ctx c;
    c.req = in.peek();
    c.block = b;
    DT(4, simobject_->name() << "-req" << b << ": " << c.req);
    in.pop();
    if (MAX_CTX > 1) {
      c.one_pass = this->one_pass(c);
    }
    return c;
  }

  void take(Engine& e, uint32_t b) {
    Request r;
    r.ctx[0] = this->pop_ctx(b);
    r.n = 1;
    e.s0.push_back(std::move(r));
  }

  // Multi-request: the engine takes the two blocks chosen the cycle before,
  // as one request of two contexts when they were chosen as a pair, else the
  // first alone. The first choice is the single arbiter's, and the second is
  // the next requesting block after it; a pair taken moves the order past
  // its second block. A second block left out is then the next first choice.
  // The two are a pair only if both requests waiting now stay for the next
  // cycle, untaken, and neither is an atomic: a request that arrives next
  // cycle is not known now.
  void arbitrate_multi(bool s0_ready) {
    uint32_t n = config_.num_blocks;
    std::vector<bool> in_valid(n);
    for (uint32_t b = 0; b < n; ++b) {
      in_valid.at(b) = !simobject_->ReqIn.at(b).empty();
    }
    if (sel_valid_ && s0_ready && in_valid.at(sel_block_)) {
      Request r;
      r.ctx[0] = this->pop_ctx(sel_block_);
      r.n = 1;
      if (pair_) {
        VX_ASSERT(can_pair(r.ctx[0].req, simobject_->ReqIn.at(sel2_block_).peek()), "a pair's requests changed");
        r.ctx[1] = this->pop_ctx(sel2_block_);
        r.n = 2;
        arb_last_ = sel2_block_;
      }
      engine_.s0.push_back(std::move(r));
    }
    int32_t next = this->pick(in_valid, arb_last_);
    sel_valid_ = (next != -1);
    sel_block_ = (next != -1) ? next : 0;
    int32_t next2 = -1;
    if (next != -1) {
      uint32_t last = next;
      in_valid.at(next) = false;
      next2 = this->pick(in_valid, last);
    }
    auto stays = [&](int32_t b) {
      auto& in = simobject_->ReqIn.at(b);
      return !in.empty() && !in.peek().is_amo();
    };
    pair_ = (next2 != -1) && stays(next) && stays(next2);
    sel2_block_ = (next2 != -1) ? next2 : 0;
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
      , ready_sent_(config.num_blocks, false)
      , dma_slot_(false)
      , read_held_(false)
      , dma_rd_first_(false) {
    VX_ASSERT(config.dma_clients <= 32, "a DMA client mask holds 32 clients, not " << config.dma_clients);
    engine_.pending = BitVector<>(config.num_lanes * MAX_CTX);
    if (VX_CFG_LMEM_WR_ROW) {
      rows_.resize(config.num_blocks);
    }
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
    engine_.rsp_queue.clear();
    engine_.rsp_empty = 0;
    first_ = 0;
    stores_.clear();
    reads_.clear();
    for (auto &e : rows_) {
      e = Engine();
      e.pending = BitVector<>(config_.num_lanes);
    }
    for (auto& r : rsp_regs_) {
      r.valid = false;
    }
    arb_last_ = config_.num_blocks - 1;
    sel_valid_ = false;
    sel_block_ = 0;
    pair_ = false;
    sel2_block_ = 0;
    dma_slot_ = false;
    read_held_ = false;
    dma_rd_first_ = false;
    for (uint32_t b = 0; b < config_.num_blocks; ++b) {
      ready_sent_.at(b) = this->req_ready(b);
    }
  }

  // The engine takes block b's waiting request next cycle.
  bool req_ready(uint32_t b) const {
    if (VX_CFG_LMEM_WR_ROW) {
      return rows_.at(b).s0.size() < S0_SIZE;
    }
    bool chosen = (config_.num_blocks == 1)
               || (sel_valid_ && (sel_block_ == b || (pair_ && sel2_block_ == b)));
    return chosen && (engine_.s0.size() < S0_SIZE);
  }

  void send_ready() {
    for (uint32_t b = 0; b < config_.num_blocks; ++b) {
      bool ready = this->req_ready(b);
      if (ready != ready_sent_.at(b)) {
        simobject_->ReqReadyOut.at(b).send(ready);
        ready_sent_.at(b) = ready;
      }
    }
  }

  void tick_rows(bool load_slot, bool store_slot) {
    uint64_t now = SimPlatform::instance().cycles();
    std::vector<bool> read_allow(config_.num_blocks, false);
    if (VX_CFG_LMEM_DMA_RD_OVERLAP && !stall_cycles_ && this->dma_pending()) {
      bool write_only = true;
      for (auto &in : simobject_->DmaInputs) {
        write_only &= in.empty() || in.peek().is_write();
      }
      for (uint32_t b = 0; write_only && b < config_.num_blocks; ++b) {
        auto &e = rows_.at(b);
        if (!e.s1_valid || !e.ready || !is_plain_read(e.s1.ctx[0].req)) {
          continue;
        }
        auto &req = e.s1.ctx[0].req;
        auto served = this->select_pass(e.s1, e.pending);
        read_allow.at(b) = true;
        for (uint32_t i = 0; i < config_.num_lanes; ++i) {
          if (served.test(i) && this->dma_hit(this->bank_of(req.addrs.at(i)), this->row_of(req.addrs.at(i)))) {
            read_allow.at(b) = false;
            break;
          }
        }
      }
    }
    bool can_issue = !stall_cycles_ && !this->dma_pending();
    bool dma_blocked = !stall_cycles_ && !can_issue;
    if (stall_cycles_) {
      --stall_cycles_;
      dma_slot_ = false;
    } else {
      if (dma_slot_) {
        this->dma_fire();
      }
      dma_slot_ = !can_issue;
    }

    stores_.clear();
    reads_.clear();
    const uint32_t count = config_.num_blocks;
    const uint32_t start = first_;
    BitVector<> used(1u << config_.B);
    for (uint32_t j = 0; j < count; ++j) {
      uint32_t b = (start + j) % count;
      auto &e = rows_.at(b);
      auto &r = rsp_regs_.at(b);
      uint32_t credits_used = e.rsp_queue.size() + r.valid;
      if (r.valid && simobject_->RspOut.at(b).try_send(r.rsp, 0)) {
        r.valid = false;
      }
      if (!r.valid && !e.rsp_queue.empty() && e.rsp_queue.front().ready <= now) {
        r.valid = true;
        r.rsp = std::move(e.rsp_queue.front().rsp);
        e.rsp_queue.pop_front();
      }

      bool s0_ready = e.s0.size() < S0_SIZE;
      if (e.s1_valid && !e.ready) {
        e.ready = true;
      } else if (e.s1_valid && (can_issue || read_allow.at(b) || (load_slot && is_plain_read(e.s1.ctx[0].req)) || (store_slot && e.s1.ctx[0].req.is_write() && !e.s1.ctx[0].req.is_amo()))) {
        const auto &req = e.s1.ctx[0].req;
        bool exclusive = req.is_amo() || (!VX_CFG_LMEM_RD_ROW && is_plain_read(req));
        bool credit = (req.is_write() && !req.is_amo()) || credits_used < RSP_QUEUE_SIZE;
        if (credit && (!exclusive || used.none())) {
          auto served = this->select_pass(e.s1, e.pending);
          BitVector<> banks(1u << config_.B);
          for (uint32_t lane = 0; lane < config_.num_lanes; ++lane) {
            if (served.test(lane)) {
              banks.set(this->bank_of(req.addrs.at(lane)));
            }
          }
          if ((banks & used).none()) {
            if (used.none()) {
              first_ = (b + 1) % count;
            }
            used |= banks;
            this->issue_pass(e, credits_used);
            can_issue &= !exclusive;
          }
        }
      } else if (e.s1_valid && dma_blocked && this->pass_has_credit(e, credits_used)) {
        ++perf_stats_.pass_dma_stalls;
        dma_blocked = false;
      }
      if (!e.s1_valid && !e.s0.empty()) {
        e.s1 = std::move(e.s0.front());
        e.s0.pop_front();
        e.s1_valid = true;
        e.pending = e.s1.ctx[0].req.mask;
        e.ready = true;
      }
      if (s0_ready && !simobject_->ReqIn.at(b).empty()) {
        this->take(e, b);
      }
    }
    this->send_ready();
  }

  void tick() {
    bool load_slot, store_slot;
    this->tcu_slots(load_slot, store_slot);
    if (VX_CFG_LMEM_WR_ROW) {
      this->tick_rows(load_slot, store_slot);
      return;
    }
    auto &e = engine_;
    uint64_t now = SimPlatform::instance().cycles();

    // Responses. Each block's response register goes to the block; a free
    // one then takes the engine's queue head. The engine's slots count the
    // responses in its queue and in the registers.
    uint32_t rsp_count = e.rsp_queue.size() + e.rsp_empty;
    e.rsp_empty = 0;
    for (auto& r : rsp_regs_) {
      rsp_count += r.valid;
    }
    for (uint32_t b = 0; b < config_.num_blocks; ++b) {
      auto& r = rsp_regs_.at(b);
      if (r.valid && simobject_->RspOut.at(b).try_send(r.rsp, 0)) {
        DT(4, simobject_->name() << "-rsp" << b << ": " << r.rsp);
        r.valid = false;
      }
    }
    // with two contexts a pass, up to two responses a cycle, in order
    for (uint32_t j = 0; j < MAX_CTX; ++j) {
      if (e.rsp_queue.empty() || e.rsp_queue.front().ready > now) {
        break;
      }
      auto& r = rsp_regs_.at(e.rsp_queue.front().block);
      if (r.valid) {
        break;
      }
      r.valid = true;
      r.rsp = std::move(e.rsp_queue.front().rsp);
      e.rsp_queue.pop_front();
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
    if (stall_cycles_ != 0) {
      --stall_cycles_;
      dma_slot_ = false;
    } else {
      bool dma_valid = this->dma_pending();
      if (dma_slot_) {
        this->dma_fire();
      }
      dma_slot_ = dma_valid;
      stores_.clear();
      reads_.clear();
      bool has_read = false;
      for (uint32_t c = 0; can_pass && c < e.s1.n; ++c) {
        has_read |= is_plain_read(e.s1.ctx[c].req);
      }
      if (can_pass && (!dma_valid || (load_slot && has_read) || (store_slot && !has_read && !e.s1.ctx[0].req.is_amo()))) {
        s1_ready = this->issue_pass(e, rsp_count);
      } else if (dma_valid && can_pass && this->pass_has_credit(e, rsp_count)) {
        ++perf_stats_.pass_dma_stalls;
      }
    }

    // S0 -> S1, with the single-pass check
    if (s1_ready && !e.s0.empty()) {
      e.s1 = std::move(e.s0.front());
      e.s0.pop_front();
      e.s1_valid = true;
      e.pending.reset();
      for (uint32_t c = 0; c < e.s1.n; ++c) {
        for (uint32_t i = 0; i < config_.num_lanes; ++i) {
          if (e.s1.ctx[c].req.mask.test(i)) {
            e.pending.set(c * config_.num_lanes + i);
          }
        }
      }
      e.ready = true;
      if (e.s1.n > 1 && e.s1.ctx[0].one_pass && e.s1.ctx[1].one_pass) {
        e.s1.split = (this->select_pass(e.s1, e.pending) != e.pending);
      }
    }

    if (config_.num_blocks == 1) {
      // one block: its request goes straight to the engine
      auto& in = simobject_->ReqIn.at(0);
      if (s0_ready && !in.empty()) {
        this->take(e, 0);
      }
    } else if (MULTI_REQ) {
      this->arbitrate_multi(s0_ready);
    } else {
      this->arbitrate(s0_ready);
    }
    this->send_ready();
  }

  bool holds_store() const {
    auto pending_write = [](const Engine &e) {
      auto has_write = [](const Request &r) {
        for (uint32_t c = 0; c < r.n; ++c) {
          if (!is_plain_read(r.ctx[c].req)) {
            return true;
          }
        }
        return false;
      };
      if (e.s1_valid && has_write(e.s1)) {
        return true;
      }
      for (const auto &r : e.s0) {
        if (has_write(r)) {
          return true;
        }
      }
      return false;
    };
    for (auto &in : simobject_->ReqIn) {
      if (!in.empty() && !is_plain_read(in.peek())) {
        return true;
      }
    }
    for (const auto &e : rows_) {
      if (pending_write(e)) {
        return true;
      }
    }
    return pending_write(engine_);
  }

  bool busy() const {
    bool idle = (stall_cycles_ == 0) && !dma_slot_ && !sel_valid_ && !pair_ && engine_.s0.empty() && !engine_.s1_valid && engine_.rsp_queue.empty();
    for (auto& r : rsp_regs_) {
      idle = idle && !r.valid;
    }
    for (const auto &e : rows_) {
      idle = idle && e.s0.empty() && !e.s1_valid && e.rsp_queue.empty();
    }
    return !idle || this->dma_pending();
  }

  const PerfStats& perf_stats() const {
    return perf_stats_;
  }
};

///////////////////////////////////////////////////////////////////////////////

LocalMem::LocalMem(const SimContext &ctx, const char *name, const Config &config)
    : SimObject<LocalMem>(ctx, name)
    , ReqIn(this, config.num_blocks, 2)
    , RspOut(this, config.num_blocks)
    , ReqReadyOut(this, config.num_blocks)
    , StoreEmptyOut(this)
    , DmaInputs(this, config.dma_clients * DMA_PORTS, 2)
    , DmaOutputs(this, config.dma_clients * DMA_PORTS)
#ifdef VX_CFG_EXT_DXA_ENABLE
    , DxaReleaseOut(this)
#endif
    , impl_(new Impl(this, config)) {}

LocalMem::~LocalMem() {
  delete impl_;
}

void LocalMem::on_reset() {
  impl_->reset();
  store_empty_ = true;
}

void LocalMem::on_tick() {
  impl_->tick();
  if (VX_CFG_BAR_DRAIN_SCOPE != 0) {
    bool empty = !impl_->holds_store();
    if (store_empty_ != empty) {
      StoreEmptyOut.send(empty);
      store_empty_ = empty;
    }
  }
}

bool LocalMem::busy() const {
  return impl_->busy();
}

const LocalMem::PerfStats& LocalMem::perf_stats() const {
  return impl_->perf_stats();
}
