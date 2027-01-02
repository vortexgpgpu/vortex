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
#include <cstddef>
#include <util.h>

namespace vortex {

Tlb::Tlb(uint32_t size)
    : entries_(size)
{}

static constexpr uint32_t VPN_LEVEL_BITS = TLB_VPN_LEVEL_BITS;
static_assert((VX_VM_PT_SIZE / VX_VM_PTE_SIZE) == (1u << VPN_LEVEL_BITS),
              "TLB_VPN_LEVEL_BITS must match the page-table fan-out");

Tlb::Result Tlb::lookup(uint64_t vpn) const {
  for (uint32_t i = 0; i < entries_.size(); ++i) {
    const auto &e = entries_[i];
    if (!e.valid) {
      continue;
    }
    uint32_t shift = e.level * VPN_LEVEL_BITS;
    if ((e.vpn >> shift) == (vpn >> shift)) {
      uint64_t low_mask = (uint64_t(1) << shift) - 1;
      return {true, e.ppn | (vpn & low_mask), e.flags, e.level, i};
    }
  }
  return {};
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
  VX_ASSERT(!pending_, "TLB install before the previous one landed");
  // Prefer an invalid slot; fall back to a non-MRU victim. If all slots
  // are valid AND every slot has mru=true, clear all MRU bits and evict slot 0.
  int victim = -1;
  for (size_t i = 0; i < entries_.size(); ++i) {
    if (!entries_[i].valid) { victim = (int)i; break; }
  }
  bool clear_mru = false;
  if (victim < 0) {
    for (size_t i = 0; i < entries_.size(); ++i) {
      if (!entries_[i].mru) { victim = (int)i; break; }
    }
  }
  if (victim < 0) {
    clear_mru = true;
    victim = 0;
  }

  if (entries_[victim].valid) {
    ++evictions_;
  }

  uint64_t low_mask = (uint64_t(1) << (level * VPN_LEVEL_BITS)) - 1;
  pending_ = true;
  pending_clear_mru_ = clear_mru;
  pending_victim_ = (uint32_t)victim;
  pending_entry_.valid = true;
  pending_entry_.mru   = true;
  pending_entry_.vpn   = vpn;
  pending_entry_.ppn   = ppn & ~low_mask;
  pending_entry_.flags = flags;
  pending_entry_.level = level;
}

void Tlb::commit() {
  if (!pending_) {
    return;
  }
  // Clearing the MRU bits also drops the hits of the install's cycle.
  if (pending_clear_mru_) {
    for (auto& e : entries_) {
      e.mru = false;
    }
  }
  entries_[pending_victim_] = pending_entry_;
  pending_ = false;
}

void Tlb::flush() {
  pending_ = false;
  for (auto& e : entries_) {
    e.valid = false;
    e.mru = false;
  }
}

} // namespace vortex

#endif // VX_CFG_VM_ENABLE
