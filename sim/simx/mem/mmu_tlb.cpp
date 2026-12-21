// Copyright © 2019-2025
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

#include <VX_config.h>

#ifdef VX_CFG_VM_ENABLE

#include "mmu_tlb.h"
#include "tlb_types.h"
#include <VX_types.h>
#include <algorithm>
#include <cassert>
#include <cstddef>

namespace vortex {

Tlb::Tlb(uint32_t size)
    : entries_(size)
{}

static constexpr uint32_t VPN_LEVEL_BITS = TLB_VPN_LEVEL_BITS;
static_assert((VX_VM_PT_SIZE / VX_VM_PTE_SIZE) == (1u << VPN_LEVEL_BITS),
              "TLB_VPN_LEVEL_BITS must match the page-table fan-out");

Tlb::Result Tlb::lookup(uint64_t vpn) const {
  // An entry matches when its vpn and the lookup's agree above its level's
  // offset; of all matching entries the lowest index wins, as in a scan of
  // the array in index order.
  uint32_t best = UINT32_MAX;
  for (uint32_t level = 0, n = index_.size(); level < n; ++level) {
    const auto &li = index_[level];
    if (li.count == 0) {
      continue;
    }
    auto it = li.keys.find(vpn >> (level * VPN_LEVEL_BITS));
    if (it != li.keys.end() && it->second.front() < best) {
      best = it->second.front();
    }
  }
  if (best != UINT32_MAX) {
    const auto &e = entries_[best];
    uint32_t shift = e.level * VPN_LEVEL_BITS;
    uint64_t low_mask = (uint64_t(1) << shift) - 1;
    return {true, e.ppn | (vpn & low_mask), e.flags, e.level, best};
  }
  return {};
}

void Tlb::index_insert(uint32_t id) {
  const auto &e = entries_[id];
  if (e.level >= index_.size()) {
    index_.resize(e.level + 1);
  }
  auto &li = index_[e.level];
  auto &ids = li.keys[e.vpn >> (e.level * VPN_LEVEL_BITS)];
  ids.insert(std::lower_bound(ids.begin(), ids.end(), id), id);
  ++li.count;
}

void Tlb::index_erase(uint32_t id) {
  const auto &e = entries_[id];
  auto &li = index_.at(e.level);
  auto it = li.keys.find(e.vpn >> (e.level * VPN_LEVEL_BITS));
  assert(it != li.keys.end());
  auto &ids = it->second;
  ids.erase(std::lower_bound(ids.begin(), ids.end(), id));
  if (ids.empty()) {
    li.keys.erase(it);
  }
  --li.count;
}

void Tlb::hit(uint32_t index) {
  entries_.at(index).mru = true;
  ++reads_;
  ++hits_;
}

void Tlb::miss() {
  ++reads_;
  ++misses_;
}
void Tlb::fill(uint64_t vpn, uint64_t ppn, uint16_t flags, uint8_t level) {
  // Prefer an invalid slot; fall back to a non-MRU victim. If all slots
  // are valid AND every slot has mru=true, clear all MRU bits and evict slot 0.
  int victim = -1;
  for (size_t i = 0; i < entries_.size(); ++i) {
    if (!entries_[i].valid) { victim = (int)i; break; }
  }
  if (victim < 0) {
    for (size_t i = 0; i < entries_.size(); ++i) {
      if (!entries_[i].mru) { victim = (int)i; break; }
    }
  }
  if (victim < 0) {
    // All entries are valid + MRU. Clear MRU bits and pick slot 0.
    for (auto& e : entries_) e.mru = false;
    victim = 0;
  }

  if (entries_[victim].valid) {
    ++evictions_;
    this->index_erase(victim);
  }

  uint64_t low_mask = (uint64_t(1) << (level * VPN_LEVEL_BITS)) - 1;
  entries_[victim].valid = true;
  entries_[victim].mru   = true;
  entries_[victim].vpn   = vpn;
  entries_[victim].ppn   = ppn & ~low_mask;
  entries_[victim].flags = flags;
  entries_[victim].level = level;
  this->index_insert(victim);
}

void Tlb::flush() {
  for (auto& e : entries_) {
    e.valid = false;
    e.mru = false;
  }
  index_.clear();
}

} // namespace vortex

#endif // VX_CFG_VM_ENABLE
