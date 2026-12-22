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

#ifndef __VX_DTENSOR_H__
#define __VX_DTENSOR_H__

#include <stdint.h>
#include <dtcu_cfg.h>      // dtensor_desc_t + DTENSOR_FLAG_* (shared with host/simulator)
#include "vx_intrinsics.h" // RISCV_CUSTOM2

// -----------------------------------------------------------------------------
// Disaggregated Tensor Core (DTCU) control intrinsics.
//
// Encoding: opcode = RISCV_CUSTOM2 (EXT3, 0x5B), funct3 = 1 (start) / 2 (poll),
// funct7 = 0 (ignored by the decoder). This is a SEPARATE opcode space from the
// in-core TCU's RISCV_CUSTOM0/funct3=2 (WMMA/WGMMA/TCU_LD) group, so the DTCU and
// the in-core TCU can coexist in one binary — required by dtcu_compare.
//
// Software model: a single leader thread issues dtensor_start(&desc) once, then spins
// on dtensor_poll() until it returns non-zero. The DTCU engine (cluster-level) runs
// the whole tiled GEMM autonomously from the 64-byte descriptor.
// -----------------------------------------------------------------------------

#ifdef __cplusplus
extern "C" {
#endif

// dtensor_desc_t, DTENSOR_FLAG_*, and the native-tile geometry come from
// <dtcu_cfg.h>: the descriptor layout is an ABI the host, this kernel header, and
// the simulator all have to agree on, so it has exactly one definition. This header
// contributes only the intrinsics, which is why the config cannot live here -- the
// vx_intrinsics.h it includes is RISC-V inline asm and will not compile for x86.

// Submit the GEMM described by *desc_addr* (a device pointer to a dtensor_desc_t).
//
// Non-blocking: the engine runs the GEMM after this instruction retires. Returns a
// 1-based ticket, or 0 when the descriptor queue is full -- the caller MUST check,
// because a rejected submission is not queued anywhere and its GEMM never runs.
//
// Before submitting, zero the descriptor's `done` field: the engine sets it once the
// output is visible, and a consumer distinguishes "finished" from "not started" by
// that transition alone.
//
// The engine reads the descriptor, A and B at the last-level cache, not through the cache
// of the core that submits. A store issued shortly before the start may still be on its
// way there, and the start does not wait for it: the engine then runs with the old
// contents and nothing reports it (the model and the RTL behave alike here). Descriptors
// and operands that the host uploaded before the launch are safe. A kernel that writes a
// descriptor itself must see its stores arrive before it submits: zero `done` with an
// atomic exchange, then read the last words it wrote back with an atomic (as
// dtensor_check does for the flag) until they hold the new values. An AMO resolves at
// the last-level cache and takes the same way as the stores to that line, so every
// earlier store to the line has arrived when it returns them. A fence in front of the
// start is not enough, the start does not wait for the fence either.
// tests/regression/dtcu_kdesc does exactly this.
//
// C is read where D goes: by the cluster engine at the last-level cache, by the socket
// engine through the dcache of its socket, like a load of a core there. If something
// outside that socket wrote C last (the cluster engine, another socket, the DXA) and this
// dcache still holds an older copy of a line, the engine uses the older copy, even when
// the writer's `done` has been seen. Drop such copies first: an atomic on the line (OR
// with 0) from a core of that socket does it.
//
// Queued descriptors are independent of each other. The engine may fetch the operand
// lines of a queued descriptor before the D of the one ahead of it has been stored (the
// first tile's lines under the descriptor lookahead; every later line too when the
// engine is built with DTCU_DONE_LOAD_GATE=0), and it computes with each line as it was
// when fetched. So a descriptor whose A, B or C overlaps the D of another descriptor
// must not be submitted until that one's `done` has been seen: submitted earlier it can
// use the old contents, and nothing reports it. Descriptors that read no pending D may
// be queued together freely.
// The engine is chosen by WHICH of these you call, not by a descriptor field, so the
// same descriptor can be replayed on either. They differ in where D lands (the socket's
// L1 vs L2) and therefore in the native tile they accept -- ask
// vx_dev_caps(VX_CAPS_ISA_FLAGS) for VX_ISA_EXT_DTCU_{SOCKET,CLUSTER} before choosing,
// and size the shape with the matching dtcu_config_t.
static inline uint32_t dtensor_socket_start(uint64_t desc_addr) {
  uint32_t ticket;
  __asm__ volatile (".insn r %[insn], 1, 0, %0, %[addr], x0"
    : "=r"(ticket)
    : [insn] "i"(RISCV_CUSTOM2), [addr] "r"(desc_addr)
    : "memory");
  return ticket;
}

static inline uint32_t dtensor_cluster_start(uint64_t desc_addr) {
  uint32_t ticket;
  __asm__ volatile (".insn r %[insn], 2, 0, %0, %[addr], x0"
    : "=r"(ticket)
    : [insn] "i"(RISCV_CUSTOM2), [addr] "r"(desc_addr)
    : "memory");
  return ticket;
}

// Non-zero once the GEMM described at *desc_addr* has finished AND its output is
// visible in memory.
//
// This is an ordinary atomic load, not a DTCU instruction, and that is the point:
// completion has to be observable by cores that never issued the descriptor, so it
// lives in memory rather than in engine state. The atomic matters -- a plain load
// installs the line in this core's L1 and every later read returns that stale copy,
// whereas an atomic access invalidates the local line and resolves at the last-level
// cache where the engine's write landed.
// It must be a read-modify-write, not an atomic *load*: RISC-V lowers an acquire load
// to `lw` plus a fence, which still hits the core's own cached copy. Only an AMO takes
// the cache's AmoProbe path, which invalidates that copy and resolves at the LLC.
// OR-with-zero is the read-only RMW -- it returns the value and changes nothing.
//
// Poll with one thread and pause between two checks. Each check is an AMO that keeps a
// bank of the last-level cache busy for several cycles, and the engine needs that cache
// for its operands. When many threads poll without a pause the RTL still guarantees that
// the engine moves on, but it gets only a small share of the cache and runs many times
// slower.
static inline uint32_t dtensor_check(uint64_t desc_addr) {
  uint32_t* flag = (uint32_t*)(uintptr_t)(desc_addr + DTENSOR_DONE_OFFSET);
  return __atomic_fetch_or(flag, 0u, __ATOMIC_ACQUIRE);
}

#ifdef __cplusplus
}
#endif

#endif // __VX_DTENSOR_H__
