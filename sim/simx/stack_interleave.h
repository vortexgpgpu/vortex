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

#pragma once

#include "types.h"
#include "constants.h"

namespace vortex {

// Thread t's stack is the STACK_SIZE bytes below STACK_TOP - t*STACK_SIZE.
// Within each group of NUM_THREADS stacks, offset {thread, word, byte} is
// stored as {word ^ (group * SKEW), thread, byte}, so one frame slot across a
// warp's threads is contiguous. The XOR keeps equal frame slots of different
// warps out of the same cache set, since a group spans a power of two; SKEW
// steps it by whole dcache lines when a slot row is narrower than one. The map
// depends on the address alone, so any thread may dereference another
// thread's stack pointer.
class StackInterleave {
public:
#ifdef VX_CFG_LSU_STACK_INTERLEAVE_ENABLE
  static constexpr bool ENABLED = (VX_CFG_NUM_THREADS > 1);
#else
  static constexpr bool ENABLED = false;
#endif

  static constexpr uint64_t WORD_SIZE   = sizeof(Word);
  static constexpr uint64_t STACK_SIZE  = uint64_t(1) << VX_MEM_STACK_LOG2_SIZE;
  static constexpr uint64_t NUM_THREADS = VX_CFG_NUM_THREADS;
  static constexpr uint64_t NUM_STACKS  = uint64_t(VX_CFG_NUM_CLUSTERS) * NUM_SOCKETS * VX_CFG_SOCKET_SIZE
                                        * VX_CFG_NUM_WARPS * NUM_THREADS;
  static constexpr uint64_t GROUP_SIZE = NUM_THREADS * STACK_SIZE;
  static constexpr uint64_t ROW_SIZE   = NUM_THREADS * WORD_SIZE;
  static constexpr uint64_t SKEW       = (VX_CFG_DCACHE_LINE_SIZE > ROW_SIZE) ? (VX_CFG_DCACHE_LINE_SIZE / ROW_SIZE) : 1;
  static constexpr uint64_t TOP        = VX_MEM_STACK_BASE_ADDR;
  static constexpr uint64_t SPAN       = NUM_STACKS * STACK_SIZE;
  static constexpr uint64_t BOTTOM     = TOP - SPAN;

  static_assert(ispow2(NUM_THREADS), "stack interleave needs a power-of-two thread count");
  static_assert(SPAN <= TOP, "stack window underflows the address space");
  // The stacks stay clear of the fixed regions: below the OM aperture (XLEN
  // 32), or above the page tables (XLEN 64).
  static_assert(TOP <= uint64_t(VX_MEM_OM_BASE_ADDR) || BOTTOM >= uint64_t(VX_MEM_PAGE_TABLE_BASE_ADDR) + VX_VM_PT_SIZE_LIMIT,
                "stack window reaches into the OM aperture or the page-table region");
  static_assert(!ENABLED || TOP % GROUP_SIZE == 0, "stack window top is not aligned to a group of stacks");

  static bool contains(uint64_t addr) {
    return ENABLED && addr >= BOTTOM && addr < TOP;
  }

  // An access wider than a word in the window, a register-pair atomic of a
  // 32-bit hart, would take its words a row of NUM_THREADS words apart, which
  // no one access holds: it faults (the atomic's check) instead.
  static bool splits(uint64_t addr, uint64_t size) {
    return size > WORD_SIZE && contains(addr);
  }

  static uint64_t map(uint64_t addr) {
    if (!contains(addr)) {
      return addr;
    }
    // The window is group-aligned, so the group index is the address's own.
    uint64_t group  = addr / GROUP_SIZE;
    uint64_t thread = (addr / STACK_SIZE) % NUM_THREADS;
    uint64_t words  = STACK_SIZE / WORD_SIZE;
    uint64_t word   = ((addr % STACK_SIZE) / WORD_SIZE) ^ ((group * SKEW) % words);
    return group * GROUP_SIZE + (word * NUM_THREADS + thread) * WORD_SIZE + (addr % WORD_SIZE);
  }
};

}
