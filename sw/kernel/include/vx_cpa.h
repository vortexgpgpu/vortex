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

#ifndef __VX_CPA_H__
#define __VX_CPA_H__

#include <stdint.h>
#include <vx_intrinsics.h>

// Asynchronous global-to-shared copies (VX_CFG_EXT_CPA_ENABLE), the cp.async
// model: custom0, funct7 7, R type.
//
//   funct3 3 / 4  vx.cp.async.ca / .cg: each active thread copies 2^rd-field
//                 bytes (4, 8 or 16) from global rs1 to shared rs2, both
//                 aligned to the size. The copy joins its warp's open group.
//   funct3 1      vx.cp.commit: closes the warp's open group.
//   funct3 2      vx.cp.wait N (rs2 field): retires once at most N of the
//                 warp's committed groups are still landing, writing rd. rd is
//                 0, or the fault bits of the warp's copies since its last
//                 wait: VX_CPA_FAULT_SRC (a source misaligned, outside global
//                 memory or in the stack) and VX_CPA_FAULT_DST (a destination
//                 misaligned or outside shared memory). A faulting thread
//                 copies nothing.
//
// Groups are per warp. A copy reads and writes after the warp's earlier loads
// and stores. A barrier does not wait for copies. The wait does not stall the
// warp: an instruction that reads rd, a barrier (it waits for the warp's
// earlier instructions to retire) or vx_wsync orders what follows it after the
// groups the wait waited for. vx_cp_wait() is the wait and a vx_wsync.

#define VX_CPA_FUNCT7 7
#define VX_CPA_FAULT_SRC 0x1
#define VX_CPA_FAULT_DST 0x2

#ifdef __cplusplus

template <uint32_t BYTES, bool CG = false>
inline __attribute__((always_inline)) void vx_cp_async(void *dst, const void *src) {
  static_assert(BYTES == 4 || BYTES == 8 || BYTES == 16, "cp.async copies 4, 8 or 16 bytes");
  constexpr uint32_t lg = (BYTES == 4) ? 2 : ((BYTES == 8) ? 3 : 4);
  __asm__ volatile(".insn r %0, %1, %2, x%3, %4, %5" ::"i"(RISCV_CUSTOM0), "i"(CG ? 4 : 3), "i"(VX_CPA_FUNCT7), "i"(lg), "r"(src), "r"(dst) : "memory");
}

inline __attribute__((always_inline)) void vx_cp_commit() {
  __asm__ volatile(".insn r %0, 1, %1, x0, x0, x0" ::"i"(RISCV_CUSTOM0), "i"(VX_CPA_FUNCT7) : "memory");
}

// Waits until at most N of the warp's committed groups are landing and orders
// the warp's later instructions after them. Returns the fault bits (0 when
// every copy was valid).
template <uint32_t N>
inline __attribute__((always_inline)) uintptr_t vx_cp_wait() {
  static_assert(N < 32, "the group count is a 5-bit field");
  uintptr_t ret;
  __asm__ volatile(".insn r %1, 2, %2, %0, x0, x%3"
                   : "=r"(ret) : "i"(RISCV_CUSTOM0), "i"(VX_CPA_FUNCT7), "i"(N) : "memory");
  vx_wsync();
  return ret;
}

#endif

#endif // __VX_CPA_H__
