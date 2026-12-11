// Copyright © 2019-2026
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

// Mirrors: VX_tex_desc

#pragma once

// The TEX core's descriptor cache, as the device builds it: the descriptor
// rows of its texture-state store (VX_tex_desc), at the TEX core's request
// input. TexCore::Impl::desc_stage models the D stage around it (the compare
// cycle every head takes, the stage rows and their refresh):
//
//  - In order and blocking, at the head of the TEX input. A head that names a
//    descriptor (TexReq::desc, its address in `handle`) takes one cycle of tag
//    compare against the kSlots tags (fully associative, handle[HB-1:3], HB
//    the memory address width), then
//      hit:  its slot is registered (and the slot RAM read, registered); the
//            head enters the core the cycle after, its stage the slot's
//            (VX_TEX_STAGE_COUNT + slot), and its stage state the RAM's. The
//            next head compares once it has left: one request every two
//            cycles at most.
//      miss: the D stage fills the victim -- an invalid slot, else the least
//            recently used one; the head and every request behind it wait
//            until the fill is done (no hit under miss), then the head
//            compares again and hits.
//    Only the head ever resolves, and never while a fill runs, so no slot is
//    ever held while another is chosen: there are no references.
//  - The fill reads the descriptor as tcache words (TCACHE_WORD_SIZE: 16 bytes
//    under the format extension, else 4) -- in the LAYOUT form bytes [0,100)
//    from an 8-byte aligned handle, 7 words of 16 bytes or 25 of 4 --
//    through the TEX core's one tcache port, one word a cycle, ahead of the
//    memory scheduler's word walk (and at the rate VX_DBG_TEX_PORT_HALF
//    allows). Each response writes the descriptor words it holds into a
//    staging register (handle[3] picks each one's position in a 16-byte
//    word), in any arrival order. The cycle after the last word is written a finalize
//    step decodes the staged words (DIM from logdim where a dimension is 0,
//    LAYOUT from the layout index, FORMAT clamped as a DCR write clamps it)
//    and writes the slot RAM and its tag.
//  - The stage state is read once, as the request enters the core: it rides
//    with the request after that, so the slot may be refilled while the
//    request is still in flight.
//  - Every slot is invalidated by a device reset and by the tcache flush,
//    and by nothing else -- the RTL's rule. A launch reset keeps the slots, as
//    it keeps the tcache's lines: the command processor flushes the L1s, the
//    tcache included, between any two launches (Device::cp_ring_append_), so
//    a launch never meets a slot filled by an earlier one. LRU order is a use
//    count, not a cycle (the RTL's ages are relative and survive a launch).
//
// Model-level known-bad controls (VX_DBG_TEX_DESC_BAD=<n>): 1 the tag compares
// only address bits [6:3] (a 4-bit tag: descriptors 16 table entries apart
// alias); 2 no invalidation (the tcache flush leaves the slots valid, so they
// survive launches and flushes); 3 a stale resolve (the row a head resolved
// to outlives it: the next head skips its compare and samples that row;
// TexCore::Impl::desc_stage).

#include "gfx_tex_desc.h"
#include <VX_config.h>
#include <array>
#include <cstdint>
#include <cstring>
#include <unordered_map>

#ifndef VX_DBG_TEX_DESC_BAD
#define VX_DBG_TEX_DESC_BAD 0
#endif

namespace vortex {

class TexDescCache {
public:
  // VX_DBG_TEX_DESC_SLOTS overrides the slot count (sensitivity runs).
#ifdef VX_DBG_TEX_DESC_SLOTS
  static constexpr uint32_t kSlots = VX_DBG_TEX_DESC_SLOTS;
#else
  static constexpr uint32_t kSlots = VX_TEX_DESC_SLOTS;
#endif
  static constexpr uint32_t kLineBytes = VX_CFG_MEM_BLOCK_SIZE;
  // A fill reads tcache words (TCACHE_WORD_SIZE): 16 bytes under the format
  // extension, else 4.
#ifdef VX_CFG_EXT_TEX_FMT_ENABLE
  static constexpr uint32_t kWordBytes = 16;
#else
  static constexpr uint32_t kWordBytes = 4;
#endif
  static constexpr uint32_t kMaxWords = (GFX_TEX_DESC_EXPLICIT_BYTES + kWordBytes - 1) / kWordBytes + 1;

  struct Stats {
    uint64_t lookups = 0, hits = 0, misses = 0, fill_words = 0;
    uint64_t cmp_free_cycles = 0;                  // compare cycles a hit spent while the front was free
    uint64_t block_cycles = 0;                     // cycles the D stage held the input on a miss
    uint64_t lanes_layout = 0, lanes_explicit = 0; // active lanes per form, for the per-form lane share
    uint64_t reqs_layout = 0, reqs_explicit = 0;
  };

  struct Entry {
    bool valid = false;
    uint64_t handle = 0;
    uint64_t last_use = 0;
    bool layout_form = true;
  };

  // The fill in progress (one at a time: the D stage blocks on a miss).
  struct Fill {
    bool active = false;
    int slot = -1;
    uint64_t handle = 0;
    uint32_t words = 0;
    uint32_t issued = 0;
    uint32_t arrived = 0;
    uint32_t hold = 0;        // VX_DBG_TEX_DESC_FILL_REPEAT's port cycles left
    uint64_t start_cycle = 0; // the compare cycle that missed
    uint64_t done_at = 0;     // the cycle the last word was written
    std::array<uint8_t, kMaxWords * kWordBytes> bytes = {};
  };

  void invalidate() {
    if (VX_DBG_TEX_DESC_BAD == 2) {
      return; // known-bad: no invalidation
    }
    for (auto &e : entries_) {
      e.valid = false;
    }
  }

  // Device reset.
  void reset() {
    this->invalidate();
    this->launch_reset();
  }

  // A launch reset (not a device reset): the slots keep their descriptors and
  // LRU order. The unit is idle at a launch boundary, so no fill is in flight;
  // a fill cut short leaves its slot invalid (start_fill cleared it).
  void launch_reset() {
    fill_ = Fill{};
    tags_.clear();
  }

  // The LRU clock: one tick per slot use (hit or fill).
  uint64_t touch() { return ++use_clock_; }

  static uint64_t tag_of(uint64_t handle) {
    return (VX_DBG_TEX_DESC_BAD == 1) ? (handle & 0x78u) : (handle >> 3);
  }

  // Tag compare: the valid slot holding `handle`, or -1.
  int lookup(uint64_t handle) const {
    for (uint32_t i = 0; i < kSlots; ++i) {
      if (entries_[i].valid && tag_of(entries_[i].handle) == tag_of(handle)) {
        return (int)i;
      }
    }
    return -1;
  }

  // The victim: an invalid slot, else the least recently used one. (No slot
  // is ever held: only the head request resolves, and it never does while a
  // fill runs.)
  int victim() const {
    int v = -1;
    for (uint32_t i = 0; i < kSlots; ++i) {
      const Entry &e = entries_[i];
      if (!e.valid) {
        return (int)i;
      }
      if (v < 0 || e.last_use < entries_[v].last_use) {
        v = (int)i;
      }
    }
    return v;
  }

  // Start filling slot `v` with the descriptor at `handle`, `bytes` long.
  void start_fill(int v, uint64_t handle, uint32_t bytes, uint64_t now) {
    entries_[v].valid = false;
    fill_ = Fill{};
    fill_.active = true;
    fill_.start_cycle = now;
    fill_.slot = v;
    fill_.handle = handle;
    const uint64_t first = handle & ~uint64_t(kWordBytes - 1);
    const uint64_t last = (handle + bytes - 1) & ~uint64_t(kWordBytes - 1);
    fill_.words = (uint32_t)((last - first) / kWordBytes + 1);
  }

  Fill &fill() { return fill_; }
  Entry &entry(int i) { return entries_[i]; }
  const Entry &entry(int i) const { return entries_[i]; }

  // Fill word k's byte address (the tcache request names its line).
  uint64_t word_addr(uint32_t k) const {
    return (fill_.handle & ~uint64_t(kWordBytes - 1)) + uint64_t(k) * kWordBytes;
  }

  void track(uint32_t tag, uint32_t k) { tags_[tag] = k; }

  // A tcache response (`data`: its line): true if it is a fill word, whose 16
  // bytes are written into the slot.
  bool on_response(uint32_t tag, const uint8_t *data, uint64_t now) {
    auto it = tags_.find(tag);
    if (it == tags_.end()) {
      return false;
    }
    const uint32_t k = it->second;
    tags_.erase(it);
    if (data) {
      const uint32_t at = (uint32_t)(this->word_addr(k) & (kLineBytes - 1));
      std::memcpy(fill_.bytes.data() + k * kWordBytes, data + at, kWordBytes);
    }
    if (++fill_.arrived == fill_.words) {
      fill_.done_at = now;
    }
    return true;
  }

  bool fill_written() const { return fill_.active && fill_.arrived == fill_.words; }

  // Finalize: decode the filled slot (the descriptor bytes the fill read).
  int finalize(gfx_tex_desc_state_t *st) {
    gfx_sw_texstate_t ts;
    std::memset(&ts, 0, sizeof ts);
    const uint32_t off = (uint32_t)(fill_.handle & (kWordBytes - 1));
    const uint32_t avail = fill_.words * kWordBytes - off;
    std::memcpy(&ts, fill_.bytes.data() + off,
                std::min<uint32_t>(avail, (uint32_t)GFX_TEX_DESC_EXPLICIT_BYTES));
    gfx_tex_desc_decode(&ts, st);
    Entry &e = entries_[fill_.slot];
    e.valid = true;
    e.handle = fill_.handle;
    e.last_use = this->touch();
    e.layout_form = !st->explicit_pitch;
    const int v = fill_.slot;
    fill_.active = false;
    return v;
  }

  Stats &stats() { return stats_; }
  const Stats &stats() const { return stats_; }

private:
  std::array<Entry, kSlots> entries_;
  Fill fill_;
  std::unordered_map<uint32_t, uint32_t> tags_;
  uint64_t use_clock_ = 0;
  Stats stats_;
};

} // namespace vortex
