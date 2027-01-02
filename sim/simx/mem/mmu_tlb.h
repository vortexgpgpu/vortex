// Copyright © 2019-2025
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

#pragma once

#include <VX_config.h>

#ifdef VX_CFG_VM_ENABLE

#include <cstdint>
#include <vector>

namespace vortex {

// Per-core TLB. Small fully-associative CAM of {vpn → ppn} translations
// with MRU-style eviction. Tracks MMU perf counters (VX_DCR_MPM_CLASS_MEM).
class Tlb {
public:
  explicit Tlb(uint32_t size = VX_CFG_TLB_SIZE);

  struct Result {
    bool     hit = false;
    uint64_t ppn = 0;     // 4KB-granule translation (superpage entries
                          // splice the vpn low bits back in)
    uint16_t flags = 0;
    uint8_t  level = 0;
    uint32_t index = 0; // the hit entry
  };

  // The translation of a page, if an entry holds it; changes nothing.
  Result lookup(uint64_t vpn) const;

  // A hit whose request is forwarded: one read and one hit, and its entry
  // becomes most recently used. A hit the request does not leave on this
  // cycle is looked up again and counts when it leaves.
  void hit(uint32_t index);

  // A miss that parks: one read and one miss.
  void miss();

  // Install a new translation at the given page level (0 = base page,
  // 1 = mega, 2 = giga); one superpage entry covers its whole range.
  // Evicts a non-MRU entry when the TLB is full; updates `evictions_`
  // if the chosen slot was previously valid. The victim is chosen now, but
  // the entry changes at commit(): lookups in the install's cycle still see
  // the entry it replaces, as the RTL's registered entries do.
  void fill(uint64_t vpn, uint64_t ppn, uint16_t flags, uint8_t level);

  // Land the install of the cycle before, ahead of this cycle's lookups.
  void commit();

  // Invalidate every entry (sfence.vma equivalent).
  void flush();

  uint64_t reads()     const { return reads_; }
  uint64_t hits()      const { return hits_; }
  uint64_t misses()    const { return misses_; }
  uint64_t evictions() const { return evictions_; }

private:
  struct Entry {
    bool     valid = false;
    bool     mru   = false;
    uint64_t vpn   = 0;
    uint64_t ppn   = 0;   // aligned down to the entry's level
    uint16_t flags = 0;
    uint8_t  level = 0;
  };

  // Linear flat array; small enough (typ. 32 entries) for a per-cycle
  // linear scan to model CAM lookup behavior.
  std::vector<Entry> entries_;

  // The install waiting for commit(); clear_mru when every entry was MRU.
  bool     pending_ = false;
  bool     pending_clear_mru_ = false;
  uint32_t pending_victim_ = 0;
  Entry    pending_entry_;

  uint64_t reads_     = 0;
  uint64_t hits_      = 0;
  uint64_t misses_    = 0;
  uint64_t evictions_ = 0;
};

} // namespace vortex

#endif // VX_CFG_VM_ENABLE
