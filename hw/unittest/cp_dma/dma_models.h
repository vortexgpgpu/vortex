// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

// Cycle models of CP DMA engines over AxiPort: drive() sets the master
// outputs of the cycle from registered state, update() is the clock edge.
//   LineDma    - the line-granular engine: whole lines, one chunk read then
//                written. Aligned transfers must not exceed its cycles.
//   CpDmaModel - VX_cp_dma's timing: the same state machine and chunking,
//                byte-exact, the realigner's state carried from chunk to
//                chunk.

#pragma once

#include "axi_mem_model.h"
#include "perf_cases.h"
#include <algorithm>
#include <cstdint>

namespace cpdma {

struct Cmd {
  uint8_t  op   = 0;
  uint64_t dst  = 0;
  uint64_t src  = 0;
  uint64_t size = 0;
};

class DmaModel {
public:
  virtual ~DmaModel() = default;
  virtual void grant(const Cmd& c) = 0;            // presented this cycle
  virtual void drive(AxiPort& h, AxiPort& d) = 0;
  virtual void update(const AxiPort& h, const AxiPort& d) = 0;
  virtual bool done() const = 0;                   // after the last edge
  virtual uint64_t hazards() const { return 0; }    // model self-checks
};

inline void clear_master(AxiPort& p) {
  p.arvalid = false;
  p.awvalid = false;
  p.wvalid  = false;
  p.rready  = false;
  p.bready  = false;
}

// Byte `i` of the 128-byte pair {hi, lo}.
inline uint8_t pair_byte(const Line& hi, const Line& lo, int i) {
  return (i < LINE) ? lo[i] : hi[i - LINE];
}

inline uint64_t mask_from(int b) { return ~uint64_t(0) << b; }
inline uint64_t mask_to(int b) { return ~uint64_t(0) >> (63 - b); }

// ---------------------------------------------------------------------------
class LineDma : public DmaModel {
public:
  void grant(const Cmd& c) override { pending_ = true; cmd_ = c; }

  bool done() const override { return st_ == DONE; }

  void drive(AxiPort& h, AxiPort& d) override {
    clear_master(h);
    clear_master(d);
    AxiPort& rp = rd_host() ? h : d;
    AxiPort& wp = wr_host() ? h : d;
    if (st_ == REQ_AR) {
      rp.arvalid = true;
      rp.araddr  = src_;
      rp.arlen   = chunk_ - 1;
    }
    rp.rready = (st_ == READ);
    if (st_ == FLUSH_AR) {
      h.arvalid = true;
      h.araddr  = dst_ - 64;
      h.arlen   = 0;
    }
    if (st_ == FLUSH_R) {
      h.rready = true;
    }
    wp.awvalid = (st_ == REQ_AW);
    wp.awaddr  = dst_;
    wp.awlen   = chunk_ - 1;
    wp.wvalid  = (st_ == WRITE);
    wp.wdata   = buf_[beat_ & 63];
    wp.wstrb   = ~uint64_t(0);
    wp.wlast   = (beat_ == chunk_ - 1);
    wp.bready  = (st_ == WAIT_B);
  }

  void update(const AxiPort& h, const AxiPort& d) override {
    const AxiPort& rp = rd_host() ? h : d;
    const AxiPort& wp = wr_host() ? h : d;
    bool last = (beat_ == chunk_ - 1);
    switch (st_) {
    case IDLE:
      if (pending_) {
        op_  = cmd_.op;
        dst_ = cmd_.dst;
        src_ = cmd_.src;
        rem_ = (cmd_.size + 63) >> 6;
        st_  = SETUP;
      }
      break;
    case SETUP:
      if (rem_ == 0) {
        st_ = DONE;
      } else {
        uint32_t cl  = std::max<uint32_t>((src_ >> 6) & 63, (dst_ >> 6) & 63);
        uint32_t lim = 64 - cl;
        chunk_ = (rem_ < lim) ? uint32_t(rem_) : lim;
        beat_  = 0;
        st_    = REQ_AR;
      }
      break;
    case REQ_AR:
      if (rp.ar_fire()) {
        beat_ = 0;
        st_   = READ;
      }
      break;
    case READ:
      if (rp.r_fire()) {
        buf_[beat_] = rp.rdata;
        if (last) {
          beat_ = 0;
          st_   = REQ_AW;
        } else {
          ++beat_;
        }
      }
      break;
    case REQ_AW:
      if (wp.aw_fire()) {
        beat_ = 0;
        st_   = WRITE;
      }
      break;
    case WRITE:
      if (wp.w_fire()) {
        if (last) {
          st_ = WAIT_B;
        } else {
          ++beat_;
        }
      }
      break;
    case WAIT_B:
      if (wp.b_fire()) {
        src_ += uint64_t(chunk_) << 6;
        dst_ += uint64_t(chunk_) << 6;
        rem_ -= chunk_;
        st_ = wr_host() ? FLUSH_AR : SETUP;
      }
      break;
    case FLUSH_AR:
      if (h.ar_fire()) {
        st_ = FLUSH_R;
      }
      break;
    case FLUSH_R:
      if (h.r_fire()) {
        st_ = (h.rdata == buf_[chunk_ - 1]) ? SETUP : FLUSH_AR;
      }
      break;
    case DONE:
      st_ = IDLE;
      break;
    }
    pending_ = false;
  }

private:
  enum State { IDLE, SETUP, REQ_AR, READ, REQ_AW, WRITE, WAIT_B, FLUSH_AR, FLUSH_R, DONE };
  bool rd_host() const { return op_ == OP_WRITE; }
  bool wr_host() const { return op_ == OP_READ; }

  State    st_ = IDLE;
  bool     pending_ = false;
  Cmd      cmd_;
  uint8_t  op_ = 0;
  uint64_t dst_ = 0, src_ = 0, rem_ = 0;
  uint32_t chunk_ = 0, beat_ = 0;
  Line     buf_[64]{};
};

// ---------------------------------------------------------------------------
// Destination line k pairs with source beat k + skip (skip: the source
// offset in its line exceeds the destination's), so a chunk reads one beat
// per destination line and is sized as the line engine's, with the paired
// source line index src_cl in place of src[11:6]. The realigner keeps the
// chunk's last beat for the next chunk; the transfer reads one extra beat
// first when skip (prime) and none for its last line when that line's pair
// lies past the source (tail). Physical operands only.
//
// One clock edge per step, nothing chained:
//   IDLE:   latch cmd and (size+63)>>6; skip, shift, tail, src_cl, the
//           first/last masks and the line-count correction from cmd fields.
//   SETUP:  first, an unaligned transfer's line count corrected by +-1; then
//           the chunk: min(rem, 64 - max(src_cl, dst[11:6])).
//   REQ_AR: the prime line as a burst of its own, then the chunk's lines
//           (arlen = chunk - 1) from READ; the read cursor advances at each
//           AR handshake.
//   READ:   R beat -> cur (prev <= cur); next edge: {cur,prev} realigned ->
//           chunk_buf[widx]. A tail line is one more such edge without R.
//   REQ_AW: one-line chunks wait for their line to be written.
//   WRITE:  wdata = chunk_buf[wbeat]; wstrb from the first/last masks.
//   WAIT_B / FLUSH_*: the host-direction read-back compared under the strobe.
// The hardware's ranges are self-checked: at most 64 lines in chunk_buf, 64
// write beats and 65 read beats (64 and the prime) per chunk.
class CpDmaModel : public DmaModel {
public:
  void grant(const Cmd& c) override { pending_ = true; cmd_ = c; }
  bool done() const override { return st_ == DONE; }
  uint64_t hazards() const override { return hazards_; }

  void drive(AxiPort& h, AxiPort& d) override {
    clear_master(h);
    clear_master(d);
    AxiPort& rp = rd_host() ? h : d;
    AxiPort& wp = wr_host() ? h : d;
    if ((st_ == REQ_AR && this->rd_beats() != 0) || (st_ == READ && ar_more_)) {
      rp.arvalid = true;
      rp.araddr  = src_ & ~uint64_t(63);
      rp.arlen   = this->ar_len() - 1;
    }
    rp.rready = rp.rready || (st_ == READ);
    if (st_ == FLUSH_AR) {
      h.arvalid = true;
      h.araddr  = (dst_ & ~uint64_t(63)) - 64;
      h.arlen   = 0;
    }
    h.rready = h.rready || (st_ == FLUSH_R);
    wp.awvalid = (st_ == REQ_AW) && (this->wr_lines() > 1 || lines_written_ >= 1
                                     || (stage_valid_ && stage_idx_ == 0));
    wp.awaddr  = dst_ & ~uint64_t(63);
    wp.awlen   = this->wr_lines() - 1;
    wp.wvalid  = (st_ == WRITE);
    wp.wdata   = buf_[wbeat_ & 63];
    wp.wstrb   = this->strb(wbeat_);
    wp.wlast   = (wbeat_ == this->wr_lines() - 1);
    wp.bready  = (st_ == WAIT_B);
  }

  void update(const AxiPort& h, const AxiPort& d) override {
    const AxiPort& rp = rd_host() ? h : d;
    const AxiPort& wp = wr_host() ? h : d;
    // Realign stage: last edge's capture lands in the chunk buffer.
    bool stage_valid = stage_valid_;
    if (stage_valid_) {
      if (stage_idx_ >= 64) {
        ++hazards_;
      }
      Line l;
      for (int i = 0; i < LINE; ++i) {
        l[i] = (shift_ == 0) ? cur_[i] : pair_byte(cur_, prev_, i + int(shift_));
      }
      buf_[stage_idx_ & 63] = l;
      ++lines_written_;
    }
    stage_valid_ = false;
    if (st_ == WRITE && wp.w_fire() && lines_written_ - (stage_valid ? 1 : 0) <= wbeat_) {
      ++hazards_;
    }

    switch (st_) {
    case IDLE:
      if (pending_) {
        op_   = cmd_.op;
        dst_  = cmd_.dst;
        src_  = cmd_.src;
        uint32_t so = uint32_t(cmd_.src & 63), dof = uint32_t(cmd_.dst & 63);
        uint64_t W = (cmd_.size == 0) ? 0 : (dof + cmd_.size + 63) >> 6;
        uint64_t R = (cmd_.size == 0) ? 0 : (so + cmd_.size + 63) >> 6;
        skip_  = (so > dof) ? 1 : 0;
        shift_ = uint32_t(cmd_.src - cmd_.dst) & 63;
        bool tail = (W + skip_ > R);
        tail_merge_ = tail && W > 1;
        tail_sep_   = tail && W == 1;
        tail_only_pending_ = false;
        src_cl_ = uint32_t(((cmd_.src >> 6) + skip_) & 63);
        first_mask_ = mask_from(int(dof));
        last_mask_  = mask_to(int((cmd_.dst + cmd_.size - 1) & 63));
        // The line count of whole lines, corrected by SETUP's first cycle.
        rem_   = (cmd_.size + 63) >> 6;
        adj_   = int64_t(W - (tail_merge_ ? 1 : 0)) - int64_t(rem_);
        first_ = true;
        prime_pending_ = (skip_ != 0);
        st_ = SETUP;
      }
      break;
    case SETUP:
      if (adj_ != 0) {
        rem_ = uint64_t(int64_t(rem_) + adj_);
        adj_ = 0;
      } else if (rem_ == 0) {
        st_ = DONE;
      } else {
        uint32_t cl  = std::max<uint32_t>(src_cl_, uint32_t(dst_ >> 6) & 63);
        uint64_t lim = 64 - cl;
        chunk_ = uint32_t(std::min<uint64_t>(rem_, lim));
        final_ = (rem_ <= lim);
        tail_only_ = tail_only_pending_;
        tail_only_pending_ = false;
        chunk_first_ = first_;
        first_ = false;
        ar_split_done_ = false;
        widx_ = 0;
        lines_written_ = 0;
        st_ = REQ_AR;
      }
      break;
    case REQ_AR: {
      // The write burst's shape, registered here from the chunk's registers.
      wr_lines_  = chunk_ + (this->tail_add() ? 1 : 0);
      last_line_ = tail_only_ || (final_ && (!tail_merge_ || this->tail_add()));
      uint32_t n = this->rd_beats();
      if (n > 65 || wr_lines_ > 64) {
        ++hazards_;
      }
      if (n == 0) {
        tail_pending_ = true;
        st_ = REQ_AW;
      } else if (rp.ar_fire()) {
        // A split's second burst goes out from READ: a port holding one
        // read burst takes it only once the first one's beat is accepted.
        uint32_t len = this->ar_len();
        src_ += uint64_t(len) << 6;
        ar_more_ = (len < n);
        ar_split_done_ = ar_more_;
        beat_ = 0;
        st_ = READ;
      }
      break;
    }
    case READ:
      if (ar_more_ && rp.ar_fire()) {
        src_ += uint64_t(this->ar_len()) << 6;
        ar_more_ = false;
      }
      break;
    case REQ_AW:
      if (wp.aw_fire()) {
        wbeat_ = 0;
        st_ = WRITE;
      }
      break;
    case WRITE:
      if (wp.w_fire()) {
        if (wbeat_ == this->wr_lines() - 1) {
          st_ = WAIT_B;
        } else {
          ++wbeat_;
        }
      }
      break;
    case WAIT_B:
      if (wp.b_fire()) {
        // A tail line that would cross the destination page gets a chunk
        // of its own: rem keeps it (carry-in of the subtract).
        bool tail_left = final_ && tail_merge_ && !tail_only_ && wr_lines_ == chunk_;
        dst_ += uint64_t(this->wr_lines()) << 6;
        src_cl_ = (src_cl_ + chunk_) & 63;
        rem_ = rem_ - chunk_ + (tail_left ? 1 : 0);
        tail_only_pending_ = tail_left;
        st_ = wr_host() ? FLUSH_AR : SETUP;
      }
      break;
    case FLUSH_AR:
      if (h.ar_fire()) {
        st_ = FLUSH_R;
      }
      break;
    case FLUSH_R:
      if (h.r_fire()) {
        uint32_t lb = this->wr_lines() - 1;
        uint64_t m = this->strb(lb);
        bool ok = true;
        for (int i = 0; i < LINE; ++i) {
          if (((m >> i) & 1) && h.rdata[i] != buf_[lb & 63][i]) {
            ok = false;
          }
        }
        st_ = ok ? SETUP : FLUSH_AR;
      }
      break;
    case DONE:
      st_ = IDLE;
      break;
    }

    // Capture: an R beat of the chunk, or the tail's empty one.
    if (st_ == READ && rp.r_fire() && read_active_) {
      prev_ = cur_;
      cur_  = rp.rdata;
      if (prime_pending_) {
        prime_pending_ = false;
      } else {
        stage_valid_ = true;
        stage_idx_   = widx_++;
      }
      if (++beat_ == rd_total_) {
        if (final_ && (tail_sep_ || wr_lines_ != chunk_)) {
          tail_pending_ = true;
        }
        st_ = REQ_AW;
      }
    } else if (tail_pending_ && !(st_ == READ)) {
      prev_ = cur_;
      stage_valid_ = true;
      stage_idx_   = widx_++;
      tail_pending_ = false;
    }
    if (st_ == READ && !read_active_) {
      read_active_ = true;
      rd_total_ = this->rd_beats();
    } else if (st_ != READ) {
      read_active_ = false;
    }
    pending_ = false;
  }

private:
  enum State { IDLE, SETUP, REQ_AR, READ, REQ_AW, WRITE, WAIT_B,
               FLUSH_AR, FLUSH_R, DONE };
  bool rd_host() const { return op_ == OP_WRITE; }
  bool wr_host() const { return op_ == OP_READ; }
  uint32_t prime() const { return (chunk_first_ && skip_) ? 1 : 0; }
  uint32_t rd_beats() const {
    if (tail_only_) {
      return 0;
    }
    return chunk_ + this->prime() - ((final_ && tail_sep_) ? 1 : 0);
  }
  // The last chunk also writes the tail line when it stays in the page.
  bool tail_add() const {
    return final_ && tail_merge_ && !tail_only_ && (((dst_ >> 6) & 63) + chunk_ < 64);
  }
  uint32_t wr_lines() const { return wr_lines_; }
  // The prime line is a burst of its own, ahead of the chunk's lines.
  uint32_t ar_len() const {
    uint32_t n = this->rd_beats();
    if (this->prime() && !ar_split_done_ && n > 1) {
      return 1;
    }
    return ar_split_done_ ? n - 1 : n;
  }
  uint64_t strb(uint32_t beat) const {
    uint64_t m = ~uint64_t(0);
    if (chunk_first_ && beat == 0) {
      m &= first_mask_;
    }
    if (last_line_ && beat == wr_lines_ - 1) {
      m &= last_mask_;
    }
    return m;
  }

  State    st_ = IDLE;
  bool     pending_ = false;
  Cmd      cmd_;
  uint8_t  op_ = 0;
  uint64_t dst_ = 0, src_ = 0, rem_ = 0;
  int64_t  adj_ = 0;
  uint32_t src_cl_ = 0, shift_ = 0, skip_ = 0;
  bool     tail_merge_ = false, tail_sep_ = false, tail_only_ = false, tail_only_pending_ = false;
  bool     first_ = false, prime_pending_ = false;
  uint64_t first_mask_ = 0, last_mask_ = 0;
  uint32_t chunk_ = 0;
  uint32_t wr_lines_ = 0;
  bool     last_line_ = false;
  bool     chunk_first_ = false, final_ = false, ar_split_done_ = false, ar_more_ = false;
  uint32_t beat_ = 0, rd_total_ = 0, wbeat_ = 0, widx_ = 0, lines_written_ = 0;
  bool     read_active_ = false;
  bool     stage_valid_ = false, tail_pending_ = false;
  uint32_t stage_idx_ = 0;
  Line     cur_{}, prev_{};
  Line     buf_[64]{};
  uint64_t hazards_ = 0;
};

} // namespace cpdma
