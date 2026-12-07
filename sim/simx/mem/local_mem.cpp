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
    Request() : req(0), block(0) {}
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
  };

#ifdef VX_CFG_LMEM_MATRIX_PORT_ENABLE
  // The matrix port (VX_CFG_LMEM_MATRIX_PORT_ENABLE). Each block's local path
  // pairs two consecutive fragment-load packets into one request of twice the
  // lanes, which a read-only engine of its own serves in passes over the same
  // banks: a pair of 16-lane packets of 4-byte words fills a 128-byte bank
  // row in one pass. Lane i of a pair is lane i of its first packet, lane
  // N + i lane i of its second.
  //
  // The pair stage, per block: a fragment packet at its input is held; the
  // next cycle the held packet is presented with the packet then at the
  // input, if that is a fragment packet too, or alone; the choice holds until
  // the request is taken. Other requests pass through while nothing is held.
  enum class PairState { Idle,
                         Hold,
                         Alone };
  struct PairStage {
    PairState state = PairState::Idle;
    LsuReq hold;
    PairStage()
        : hold(0) {}
  };

  struct MtxRequest {
    LsuReq req0;
    LsuReq req1;
    bool has1 = false;
    uint32_t block = 0;
    MtxRequest()
        : req0(0)
        , req1(0) {}
  };

  struct MtxRspEntry {
    uint64_t ready;
    uint32_t block;
    LsuRsp rsp0;
    LsuRsp rsp1;
  };

  struct MtxEngine {
    std::deque<MtxRequest> s0;
    bool s1_valid = false;
    MtxRequest s1;
    BitVector<> pending;
    bool ready = false;
    std::deque<MtxRspEntry> rsp_queue;
  };

  std::vector<PairStage> pair_stages_; // per block
  MtxEngine mtx_engine_;
  // the engine of every request taken and not yet retired, oldest first
  // (true: the matrix engine); only the oldest one's engine issues passes, so
  // the banks see the requests in the order they were taken
  std::deque<bool> order_;
  // per block: a response's second packet, waiting for the response register
  struct RspHold {
    bool valid = false;
    LsuRsp rsp;
    RspHold()
        : rsp(0) {}
  };
  std::vector<RspHold> rsp_holds_;
#endif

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
#ifdef VX_CFG_LMEM_MATRIX_PORT_ENABLE
    bool src_mtx = false;  // a matrix-engine response
    bool mtx_last = false; // its last packet: taking it frees the engine's slot
#endif
    RspReg() : rsp(0) {}
  };
  std::vector<RspReg> rsp_regs_; // per block
  uint32_t arb_last_;            // the round-robin arbiter's last choice
  bool sel_valid_;               // the block the engine takes from next cycle
  uint32_t sel_block_;
  bool dma_slot_;     // a DMA request was seen the cycle before
  bool dma_rd_first_; // the shared port's round-robin choice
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

  // The lanes one pass serves: each bank goes to its lowest pending lane, and
  // a plain read also serves every pending lane reading the same word. A
  // store or an atomic takes its bank alone, so lanes writing one word land
  // in lane order and the highest lane's bytes are the ones left.
  BitVector<> select_pass(const LsuReq& req, const BitVector<>& pending) const {
    uint32_t num_banks = 1u << config_.B;
    std::vector<int32_t> winner(num_banks, -1);
    BitVector<> served(pending.size());
    bool join = is_plain_read(req);
    for (uint32_t i = 0; i < pending.size(); ++i) {
      if (!pending.test(i)) {
        continue;
      }
      uint32_t b = this->bank_of(req.addrs.at(i));
      if (winner.at(b) == -1) {
        winner.at(b) = i;
        served.set(i);
      } else if (join && this->bank_word(req.addrs.at(i)) == this->bank_word(req.addrs.at(winner.at(b)))) {
        served.set(i);
      }
    }
    return served;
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
          }
        } else
#endif
          ram_.read(rsp_data->data(), line_addr, VX_CFG_MEM_BLOCK_SIZE);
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
        can |= (1u << c);
      }
      is_write |= (uint32_t(w) << c);
    }
    if (can != 0) {
      // the side served last yields to the other
      if ((can & (can - 1)) != 0) {
        can &= dma_rd_first_ ? ~is_write : is_write;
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
    auto served = this->select_pass(req, e.pending);
#if VX_CFG_EXT_A_ENABLED
    bool wide = false;
#endif
    LsuRsp rsp(config_.num_lanes);
    rsp.tag  = req.tag;
    rsp.cid  = req.cid;
    rsp.uuid = req.uuid;
    for (uint32_t i = 0; i < config_.num_lanes; ++i) {
      if (!served.test(i)) {
        continue;
      }
      auto data = this->access(req, i);
#if VX_CFG_EXT_A_ENABLED
      wide = wide || this->is_wide_amo(req, i);
#endif
      if (has_rsp) {
        rsp.mask.set(i);
        rsp.data.at(i) = data;
      }
      e.pending.reset(i);
    }
    DT(4, simobject_->name() << " pass: served=" << served << ", " << req);
    if (has_rsp) {
      e.rsp_queue.push_back({SimPlatform::instance().cycles() + RSP_LATENCY, e.s1.block, std::move(rsp)});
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
    e.ready = false;
    return false;
  }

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

#ifdef VX_CFG_LMEM_MATRIX_PORT_ENABLE
  uint32_t mtx_lanes() const {
    return 2 * config_.num_lanes;
  }

  const LsuReq &mtx_part(const MtxRequest &r, uint32_t i) const {
    return (i < config_.num_lanes) ? r.req0 : r.req1;
  }

  uint64_t mtx_addr(const MtxRequest &r, uint32_t i) const {
    uint32_t n = config_.num_lanes;
    return (i < n) ? r.req0.addrs.at(i) : r.req1.addrs.at(i - n);
  }

  // a pass of reads: each bank to its lowest pending lane, with every pending
  // lane of the same word
  BitVector<> mtx_select(const MtxRequest &r, const BitVector<> &pending) const {
    uint32_t num_banks = 1u << config_.B;
    std::vector<int32_t> winner(num_banks, -1);
    BitVector<> served(pending.size());
    for (uint32_t i = 0; i < pending.size(); ++i) {
      if (!pending.test(i)) {
        continue;
      }
      uint32_t b = this->bank_of(this->mtx_addr(r, i));
      if (winner.at(b) == -1) {
        winner.at(b) = i;
        served.set(i);
      } else if (this->bank_word(this->mtx_addr(r, i)) == this->bank_word(this->mtx_addr(r, winner.at(b)))) {
        served.set(i);
      }
    }
    return served;
  }

  bool mtx_issue_pass(uint32_t rsp_count) {
    auto &e = mtx_engine_;
    if (rsp_count >= RSP_QUEUE_SIZE) {
      return false;
    }
    uint32_t n = config_.num_lanes;
    auto served = this->mtx_select(e.s1, e.pending);
    MtxRspEntry ent{SimPlatform::instance().cycles() + RSP_LATENCY, e.s1.block, LsuRsp(n), LsuRsp(n)};
    for (auto *p : {&ent.rsp0, &ent.rsp1}) {
      auto &req = (p == &ent.rsp0) ? e.s1.req0 : e.s1.req1;
      p->tag = req.tag;
      p->cid = req.cid;
      p->uuid = req.uuid;
    }
    for (uint32_t i = 0; i < this->mtx_lanes(); ++i) {
      if (!served.test(i)) {
        continue;
      }
      uint32_t lane = i % n;
      auto data = this->access(this->mtx_part(e.s1, i), lane);
      auto &rsp = (i < n) ? ent.rsp0 : ent.rsp1;
      rsp.mask.set(lane);
      rsp.data.at(lane) = data;
      e.pending.reset(i);
    }
    DT(4, simobject_->name() << " mtx pass: served=" << served << ", " << e.s1.req0);
    e.rsp_queue.push_back(std::move(ent));
    if (e.pending.none()) {
      e.s1_valid = false;
      return true;
    }
    ++perf_stats_.bank_stalls;
    e.ready = false;
    return false;
  }

  // Take block b's presented matrix request: the held packet, and the packet
  // at the input if the pair stage pairs them.
  void mtx_take(uint32_t b, bool pair) {
    auto &ps = pair_stages_.at(b);
    MtxRequest r;
    r.req0 = ps.hold;
    r.block = b;
    if (pair) {
      auto &in = simobject_->ReqIn.at(b);
      r.req1 = in.peek();
      r.has1 = true;
      in.pop();
    }
    DT(4, simobject_->name() << "-mtx" << b << ": pair=" << pair << ", " << r.req0);
    mtx_engine_.s0.push_back(std::move(r));
    order_.push_back(true);
    ps.state = PairState::Idle;
  }

  // The blocks' requests as their pair stages present them, the engines take
  // the block chosen the cycle before, then the pair stages and the arbiter
  // move on from the state at the start of the cycle.
  void mtx_arbitrate(bool s0_ready, bool m_s0_ready) {
    uint32_t n = config_.num_blocks;
    std::vector<bool> head_mtx(n), head_valid(n), pres_valid(n), pres_mtx(n);
    for (uint32_t b = 0; b < n; ++b) {
      auto &in = simobject_->ReqIn.at(b);
      auto st = pair_stages_.at(b).state;
      head_valid.at(b) = !in.empty();
      head_mtx.at(b) = head_valid.at(b) && in.peek().flags.matrix;
      pres_mtx.at(b) = (st != PairState::Idle);
      pres_valid.at(b) = pres_mtx.at(b) || (head_valid.at(b) && !head_mtx.at(b));
    }
    int32_t taken = -1;
    bool taken_mtx = false;
    bool sel_ok = (n == 1) ? pres_valid.at(0) : (sel_valid_ && pres_valid.at(sel_block_));
    uint32_t sel = (n == 1) ? 0 : sel_block_;
    if (sel_ok) {
      if (pres_mtx.at(sel)) {
        if (m_s0_ready) {
          bool pair = (pair_stages_.at(sel).state == PairState::Hold) && head_mtx.at(sel);
          this->mtx_take(sel, pair);
          taken = sel;
          taken_mtx = true;
        }
      } else if (s0_ready) {
        this->take(engine_, sel);
        order_.push_back(false);
        taken = sel;
      }
    }
    for (uint32_t b = 0; b < n; ++b) {
      if (taken_mtx && taken == (int32_t)b) {
        continue;
      }
      auto &ps = pair_stages_.at(b);
      switch (ps.state) {
      case PairState::Idle:
        if (head_mtx.at(b)) {
          auto &in = simobject_->ReqIn.at(b);
          ps.hold = in.peek();
          ps.state = PairState::Hold;
          in.pop();
        }
        break;
      case PairState::Hold:
        ps.state = head_mtx.at(b) ? PairState::Hold : PairState::Alone;
        break;
      case PairState::Alone:
        break;
      }
    }
    if (n > 1) {
      int32_t next = this->pick(pres_valid, arb_last_);
      sel_valid_ = (next != -1);
      sel_block_ = (next != -1) ? next : 0;
    }
  }

  void mtx_tick_rsp(uint64_t now) {
    // A block's response register takes, in order of priority: its held
    // second packet, the engine's queue head, the matrix engine's queue head.
    // The matrix head's first packet with lanes goes to the register, and its
    // second, if it has lanes too, waits in the block's hold.
    for (uint32_t b = 0; b < config_.num_blocks; ++b) {
      auto &r = rsp_regs_.at(b);
      auto &h = rsp_holds_.at(b);
      if (h.valid && !r.valid) {
        r.valid = true;
        r.rsp = std::move(h.rsp);
        r.src_mtx = true;
        r.mtx_last = true;
        h.valid = false;
      }
    }
    auto &e = engine_;
    if (!e.rsp_queue.empty() && e.rsp_queue.front().ready <= now) {
      auto &r = rsp_regs_.at(e.rsp_queue.front().block);
      if (!r.valid) {
        r.valid = true;
        r.rsp = std::move(e.rsp_queue.front().rsp);
        r.src_mtx = false;
        e.rsp_queue.pop_front();
      }
    }
    auto &m = mtx_engine_;
    if (!m.rsp_queue.empty() && m.rsp_queue.front().ready <= now) {
      auto &ent = m.rsp_queue.front();
      auto &r = rsp_regs_.at(ent.block);
      auto &h = rsp_holds_.at(ent.block);
      if (!r.valid && !h.valid) {
        bool lo = ent.rsp0.mask.any();
        bool hi = ent.rsp1.mask.any();
        r.valid = true;
        r.rsp = std::move(lo ? ent.rsp0 : ent.rsp1);
        r.src_mtx = true;
        r.mtx_last = !(lo && hi);
        if (lo && hi) {
          h.valid = true;
          h.rsp = std::move(ent.rsp1);
        }
        m.rsp_queue.pop_front();
      }
    }
  }

  void mtx_tick() {
    auto &e = engine_;
    auto &m = mtx_engine_;
    uint64_t now = SimPlatform::instance().cycles();

    // Each engine's slots count its responses in its queue and in the
    // registers and holds; a matrix response's slot is freed with its last
    // packet.
    uint32_t rsp_count = e.rsp_queue.size();
    uint32_t m_rsp_count = m.rsp_queue.size();
    for (uint32_t b = 0; b < config_.num_blocks; ++b) {
      auto &r = rsp_regs_.at(b);
      rsp_count += r.valid && !r.src_mtx;
      m_rsp_count += (r.valid && r.src_mtx && r.mtx_last) || rsp_holds_.at(b).valid;
    }
    for (uint32_t b = 0; b < config_.num_blocks; ++b) {
      auto &r = rsp_regs_.at(b);
      if (r.valid && simobject_->RspOut.at(b).try_send(r.rsp, 0)) {
        DT(4, simobject_->name() << "-rsp" << b << ": " << r.rsp);
        r.valid = false;
      }
    }
    this->mtx_tick_rsp(now);

    bool s0_ready = (e.s0.size() < S0_SIZE);
    bool m_s0_ready = (m.s0.size() < S0_SIZE);

    bool head_mtx = !order_.empty() && order_.front();
    bool head_a = !order_.empty() && !order_.front();
    bool s1_ready = !e.s1_valid;
    bool m_s1_ready = !m.s1_valid;
    bool can_pass = e.s1_valid && e.ready && head_a;
    bool m_can_pass = m.s1_valid && m.ready && head_mtx;
    if (e.s1_valid && !e.ready) {
      e.ready = true;
    }
    if (m.s1_valid && !m.ready) {
      m.ready = true;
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
      if (!dma_valid && can_pass) {
        s1_ready = this->issue_pass(e, rsp_count);
        if (s1_ready) {
          order_.pop_front();
        }
      }
      if (!dma_valid && m_can_pass) {
        m_s1_ready = this->mtx_issue_pass(m_rsp_count);
        if (m_s1_ready) {
          order_.pop_front();
        }
      }
    }

    if (s1_ready && !e.s0.empty()) {
      e.s1 = std::move(e.s0.front());
      e.s0.pop_front();
      e.s1_valid = true;
      e.pending = e.s1.req.mask;
      e.ready = true;
    }
    if (m_s1_ready && !m.s0.empty()) {
      m.s1 = std::move(m.s0.front());
      m.s0.pop_front();
      m.s1_valid = true;
      m.pending = BitVector<>(this->mtx_lanes());
      for (uint32_t i = 0; i < config_.num_lanes; ++i) {
        if (m.s1.req0.mask.test(i)) {
          m.pending.set(i);
        }
        if (m.s1.has1 && m.s1.req1.mask.test(i)) {
          m.pending.set(config_.num_lanes + i);
        }
      }
      m.ready = true;
    }

    this->mtx_arbitrate(s0_ready, m_s0_ready);
  }

  bool mtx_busy() const {
    if (!order_.empty() || !mtx_engine_.s0.empty() || mtx_engine_.s1_valid || !mtx_engine_.rsp_queue.empty()) {
      return true;
    }
    for (auto &ps : pair_stages_) {
      if (ps.state != PairState::Idle) {
        return true;
      }
    }
    for (auto &h : rsp_holds_) {
      if (h.valid) {
        return true;
      }
    }
    return false;
  }
#endif

public:
  Impl(LocalMem *simobject, const Config &config)
      :
#ifdef VX_CFG_LMEM_MATRIX_PORT_ENABLE
      pair_stages_(config.num_blocks)
      , rsp_holds_(config.num_blocks)
      ,
#endif
      simobject_(simobject)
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
      , dma_rd_first_(false) {
    VX_ASSERT(config.dma_clients <= 32, "a DMA client mask holds 32 clients, not " << config.dma_clients);
    engine_.pending = BitVector<>(config.num_lanes);
#ifdef VX_CFG_LMEM_MATRIX_PORT_ENABLE
    // a pair of packets fills one bank row
    VX_ASSERT(2 * config.num_lanes * 4 <= (1u << config.B) * config.word_size,
              "the matrix port needs a bank row of two LSU packets' 4-byte words");
    mtx_engine_.pending = BitVector<>(this->mtx_lanes());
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
    engine_.rsp_queue.clear();
    for (auto& r : rsp_regs_) {
      r.valid = false;
    }
    arb_last_ = config_.num_blocks - 1;
    sel_valid_ = false;
    sel_block_ = 0;
    dma_slot_ = false;
    dma_rd_first_ = false;
#ifdef VX_CFG_LMEM_MATRIX_PORT_ENABLE
    for (auto &ps : pair_stages_) {
      ps.state = PairState::Idle;
    }
    for (auto &h : rsp_holds_) {
      h.valid = false;
    }
    for (auto &r : rsp_regs_) {
      r.src_mtx = false;
      r.mtx_last = false;
    }
    mtx_engine_.s0.clear();
    mtx_engine_.s1_valid = false;
    mtx_engine_.pending.reset();
    mtx_engine_.rsp_queue.clear();
    order_.clear();
#endif
  }

  void tick() {
#ifdef VX_CFG_LMEM_MATRIX_PORT_ENABLE
    this->mtx_tick();
    return;
#endif
    auto &e = engine_;
    uint64_t now = SimPlatform::instance().cycles();

    // Responses. Each block's response register goes to the block; a free
    // one then takes the engine's queue head. The engine's slots count the
    // responses in its queue and in the registers.
    uint32_t rsp_count = e.rsp_queue.size();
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
    if (stall_cycles_ != 0) {
      --stall_cycles_;
      dma_slot_ = false;
    } else {
      bool dma_valid = this->dma_pending();
      if (dma_slot_) {
        this->dma_fire();
      }
      dma_slot_ = dma_valid;
      if (!dma_valid && can_pass) {
        s1_ready = this->issue_pass(e, rsp_count);
      }
    }

    // S0 -> S1, with the single-pass check
    if (s1_ready && !e.s0.empty()) {
      e.s1 = std::move(e.s0.front());
      e.s0.pop_front();
      e.s1_valid = true;
      e.pending = e.s1.req.mask;
      e.ready = true;
    }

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
#ifdef VX_CFG_LMEM_MATRIX_PORT_ENABLE
    idle = idle && !this->mtx_busy();
#endif
    return !idle || this->dma_pending();
  }

  const PerfStats& perf_stats() const {
    return perf_stats_;
  }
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
