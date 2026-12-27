#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

// Steps mepc past the ECALL and returns (the probes below build without C).
// Uses only t6.
asm(".section .text\n"
    ".align 4\n"
    ".global trap_war_handler\n"
    "trap_war_handler:\n"
    "  csrr t6, mepc\n"
    "  addi t6, t6, 4\n"
    "  csrw mepc, t6\n"
    "  mret\n");
extern "C" void trap_war_handler();

// A CSR read and the trap right behind it: the read must return the value from
// before the trap. The read executes in the CSR unit, behind the SFU's queue,
// and the trap in the ALU, which a busy SFU lets run ahead. Each probe first
// writes the CSR (XREG_2 orders that write before the read), so the expected
// value is known: the read returns it, or the trap's value if the trap ran
// ahead of it. The other warps keep the SFU busy with `flood` CSR reads per
// round.
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto dst_ptr = reinterpret_cast<uint32_t*>(arg->dst_addr);
  uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  uintptr_t handler = (uintptr_t)trap_war_handler;

  if (threadIdx.x < (uint32_t)vx_num_threads()) {
    csr_write(VX_CSR_MTVEC, handler);
  }
  __syncthreads();
  uint32_t bad = (csr_read(VX_CSR_MTVEC) != handler) ? WAR_BAD_TVEC : 0;

  for (uint32_t i = 0; bad == 0 && i < arg->iters; ++i) {
    // Keep the SFU queue busy for the other warps' probes.
    for (uint32_t f = 0; f < arg->flood; ++f) {
      uintptr_t c;
      __asm__ volatile("csrr %0, %1" : "=r"(c) : "i"(VX_CSR_THREAD_ID));
      (void)c;
    }

    // mcause: 9 or 5 is written, the ECALL writes 11.
    uintptr_t want_cause = (i & 1) ? 9 : 5, got_cause;
    __asm__ volatile(".option push\n\t.option norvc\n\t"
                     "csrw mcause, %1\n\t"
                     "csrr %0, mcause\n\t"
                     "ecall\n\t"
                     ".option pop"
                     : "=&r"(got_cause) : "r"(want_cause) : "t6", "memory");
    bad |= (got_cause != want_cause) ? WAR_BAD_MCAUSE : 0;

    // mepc: this warp's own label is written, the ECALL writes its own PC.
    uintptr_t want_epc, got_epc;
    __asm__ volatile(".option push\n\t.option norvc\n\t"
                     "la   %1, 2f\n\t"
                     "csrw mepc, %1\n\t"
                     "csrr %0, mepc\n\t"
                     "ecall\n"
                     "2:\n\t"
                     ".option pop"
                     : "=&r"(got_epc), "=&r"(want_epc) :: "t6", "memory");
    bad |= (got_epc != want_epc) ? WAR_BAD_MEPC : 0;

#ifndef __riscv_compressed
    // mcause again, with a jump to a misaligned target as the trap (cause 0):
    // without C a jump or branch can trap as well.
    uintptr_t want_jcause = (i & 1) ? 5 : 9, got_jcause;
    __asm__ volatile(".option push\n\t.option norvc\n\t"
                     "la   t5, 3f\n\t"
                     "addi t5, t5, 2\n\t"
                     "csrw mcause, %1\n\t"
                     "csrr %0, mcause\n\t"
                     "jr   t5\n"
                     "3:\n\t"
                     ".option pop"
                     : "=&r"(got_jcause) : "r"(want_jcause) : "t5", "t6", "memory");
    bad |= (got_jcause != want_jcause) ? WAR_BAD_MCAUSE_BR : 0;

    // The same with a JAL, then a taken branch, whose offset has bit 1 set.
    uintptr_t got_jal, got_br;
    __asm__ volatile(".option push\n\t.option norvc\n\t"
                     "csrw mcause, %1\n\t"
                     "csrr %0, mcause\n\t"
                     "jal  x0, 4f + 2\n"
                     "4:\n\t"
                     ".option pop"
                     : "=&r"(got_jal) : "r"(want_jcause) : "t6", "memory");
    __asm__ volatile(".option push\n\t.option norvc\n\t"
                     "csrw mcause, %1\n\t"
                     "csrr %0, mcause\n\t"
                     "beq  x0, x0, 5f + 2\n"
                     "5:\n\t"
                     ".option pop"
                     : "=&r"(got_br) : "r"(want_jcause) : "t6", "memory");
    bad |= (got_jal != want_jcause || got_br != want_jcause) ? WAR_BAD_MCAUSE_OFF : 0;
#endif

    // mstatus: after an MRET, MPIE is 1; trap entry clears it.
    uintptr_t st;
    __asm__ volatile(".option push\n\t.option norvc\n\t"
                     "csrr %0, mstatus\n\t"
                     "ecall\n\t"
                     ".option pop"
                     : "=&r"(st) :: "t6", "memory");
    bad |= ((st & (1u << 7)) == 0) ? WAR_BAD_MSTATUS : 0;
  }

  if (idx < arg->num_points) {
    dst_ptr[idx] = bad;
  }
}
