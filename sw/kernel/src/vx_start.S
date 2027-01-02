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

#include <VX_types.h>
#include <newlib.h>
#include "common.h"

.section .init, "ax"
.global _start
.type   _start, @function
_start:

#ifdef KMU_ENABLE

// ===========================================================================
// KMU entry model.
//
// The KMU launches every warp of every kernel at the image base, where _start
// (= __vx_cta_entry) sits, and every launch runs the same fixed prologue:
// - gp, when the image has data: an image constant;
// - sp, and tp when the image has thread-locals, from VX_CSR_STACK_PTR and
//   VX_CSR_TLS_PTR, which the CSR unit derives from the lane's hart id;
// - the kernel entry and its arguments from VX_CSR_CTA_ENTRY and
//   VX_CSR_MSCRATCH, which the KMU supplies per CTA; then the call.
// The host programs satp. A launch's instruction count is therefore a fixed
// number per warp, whatever the timing. Module-scope initialization is not on
// this path: when the runtime loads the module it fills the harts' TLS blocks
// and launches __vx_module_init once for the constructors.
// ===========================================================================

  .global __vx_cta_entry
  .type   __vx_cta_entry, @function
__vx_cta_entry:
#ifdef NEED_GP
  .option push
  .option norelax
  la    gp, __global_pointer
  .option pop
#endif
  csrr  sp, VX_CSR_STACK_PTR
#ifdef NEED_TLS
  csrr  tp, VX_CSR_TLS_PTR
#endif
  csrr  t0, VX_CSR_CTA_ENTRY
  csrr  a0, VX_CSR_MSCRATCH
  jalr  ra, t0
  # drain all pending instruction this warp issued before retiring warp
  .insn r RISCV_CUSTOM0, 7, 0, x0, x0, x0  # wsync
  # shutdown warp.
  .insn r RISCV_CUSTOM0, 0, 0, x0, x0, x0  # tmc x0
  .size __vx_cta_entry, .-__vx_cta_entry

#ifdef NEED_INITFINI
  # The module's constructors: the runtime launches this once per loaded
  # module, as one thread, through the prologue above, after it has filled
  # every hart's TLS block.
  .global __vx_module_init
  .type   __vx_module_init, @function
__vx_module_init:
  tail  __libc_init_array
  .size __vx_module_init, .-__vx_module_init
#endif

#ifdef NEED_TLS
  # vxbin.py reads the TLS block size from __tls_block_size, which the linker
  # script provides only when it is referenced: this word, in a section that is
  # not loaded, is that reference.
  .section .vx_tls_ref, "", @progbits
#if __riscv_xlen == 64
  .dword __tls_block_size
#else
  .word  __tls_block_size
#endif
#endif

#else

  # initialize per-thread registers
  csrr  t0, VX_CSR_RESIDENT_WARPS  # get the warps whose registers fit
  la    t1, init_regs_all
  .insn r RISCV_CUSTOM0, 1, 0, x0, t0, t1  # wspawn t0, t1
  li    t0, -1
  .insn r RISCV_CUSTOM0, 0, 0, x0, t0, x0  # tmc t0
  jal   init_regs
  li    t0, 1
  .insn r RISCV_CUSTOM0, 0, 0, x0, t0, x0  # tmc t0

#ifdef NEED_TLS
  # initialize TLS for all warps, if the image has thread-locals
  lui   t1, %hi(__tls_block_size)
  addi  t1, t1, %lo(__tls_block_size)
  beqz  t1, 3f
  csrr  t0, VX_CSR_RESIDENT_WARPS  # get the warps whose registers fit
  la    t1, init_tls_all
  .insn r RISCV_CUSTOM0, 1, 0, x0, t0, t1  # wspawn t0, t1
  li    t0, -1
  .insn r RISCV_CUSTOM0, 0, 0, x0, t0, x0  # tmc t0
  call  __init_tls
  li    t0, 1
  .insn r RISCV_CUSTOM0, 0, 0, x0, t0, x0  # tmc t0
3:
#endif


#ifdef NEED_INITFINI
  # run global initialization functions
  call  __libc_init_array
#endif

  # call main program routine
  call  main

  # call exit routine
  tail  exit
.size _start, .-_start

.section .text
.type _Exit, @function
.global _Exit
_Exit:
  li t0, VX_MEM_IO_EXIT_CODE
  sw a0, 0(t0)
  # drain all pending instruction this warp issued before retiring warp
  .insn r RISCV_CUSTOM0, 7, 0, x0, x0, x0  # wsync
  # shutdown warp
  .insn r RISCV_CUSTOM0, 0, 0, x0, x0, x0  # tmc x0

.section .text
.type init_regs, @function
.local init_regs
init_regs:
#ifdef NEED_GP
  # set global pointer register
  .option push
  .option norelax
  la    gp, __global_pointer
  .option pop
#endif
  csrr  sp, VX_CSR_STACK_PTR
#ifdef NEED_TLS
  # the hart's TLS block after the image: _end + mhartid * __tls_block_size
  csrr  t0, VX_CSR_MHARTID
  lui   t1, %hi(__tls_block_size)
  addi  t1, t1, %lo(__tls_block_size)
  mul   t0, t0, t1
  la    tp, _end
  add   tp, tp, t0
#endif
  ret

.section .text
.type init_regs_all, @function
.local init_regs_all
init_regs_all:
  li    t0, -1
  .insn r RISCV_CUSTOM0, 0, 0, x0, t0, x0  # tmc t0
  jal   init_regs
  .insn r RISCV_CUSTOM0, 0, 0, x0, x0, x0  # tmc x0
  ret

#ifdef NEED_TLS
.section .text
.type init_tls_all, @function
.local init_tls_all
init_tls_all:
  li    t0, -1
  .insn r RISCV_CUSTOM0, 0, 0, x0, t0, x0  # tmc t0
  call  __init_tls
  .insn r RISCV_CUSTOM0, 0, 0, x0, x0, x0  # tmc x0
  ret
#endif

#endif

.section .data

	.weak __dso_handle
#if __riscv_xlen == 64
	.p2align 3
__dso_handle:
	.dword	0
#else
__dso_handle:
	.long	0
#endif
