#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

// the cycle counter's low XLEN bits: the timed spans are far shorter than a wrap
static inline __attribute__((always_inline)) uintptr_t clk() {
  uintptr_t t;
  __asm__ volatile ("csrr %0, %1" : "=r"(t) : "i"(VX_CSR_MCYCLE) : "memory");
  return t;
}

#define A8(op) op " a0,a0,a1\n\t" op " a2,a2,a1\n\t" op " a3,a3,a1\n\t" op " a4,a4,a1\n\t" \
               op " a5,a5,a1\n\t" op " a6,a6,a1\n\t" op " a7,a7,a1\n\t" op " t0,t0,a1\n\t"
#define F8 "fmadd.s ft0,fa0,fa1,ft0,rne\n\tfmadd.s ft1,fa0,fa1,ft1,rne\n\tfmadd.s ft2,fa0,fa1,ft2,rne\n\t" \
           "fmadd.s ft3,fa0,fa1,ft3,rne\n\tfmadd.s ft4,fa0,fa1,ft4,rne\n\tfmadd.s ft5,fa0,fa1,ft5,rne\n\t" \
           "fmadd.s ft6,fa0,fa1,ft6,rne\n\tfmadd.s ft7,fa0,fa1,ft7,rne\n\t"
#define D8 "add a0,a0,a1\n\tadd a0,a0,a1\n\tadd a0,a0,a1\n\tadd a0,a0,a1\n\t" \
           "add a0,a0,a1\n\tadd a0,a0,a1\n\tadd a0,a0,a1\n\tadd a0,a0,a1\n\t"
#define L8 "lw a2,0(a1)\n\tadd a0,a0,a1\n\tadd a6,a6,a1\n\tadd a7,a7,a1\n\t" \
           "lw a3,4(a1)\n\tadd a0,a0,a1\n\tadd a6,a6,a1\n\tadd a7,a7,a1\n\t"
#define C8 "add a0,a0,a1\n\tadd a2,a2,a1\n\tadd a3,a3,a1\n\tbne zero,zero,9f\n9:\n\t" \
           "add a4,a4,a1\n\tadd a5,a5,a1\n\tadd a6,a6,a1\n\t.insn r 0x0b, 0, 0, x0, t1, x0\n\t"
#define X8(s) s s s s s s s s
#define CLOB "a0", "a2", "a3", "a4", "a5", "a6", "a7", "t0", "t2", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fa0", "fa1"

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t bar_id = get_local_group_id();
  const uint32_t bar_n  = get_num_sub_groups();
  const uint32_t iters = arg->iters;
  const uintptr_t line = arg->line;
  const uint32_t nt = vx_num_threads();
  // the warp's full thread mask, for vx_tmc
  uint32_t mask = (nt >= 32) ? ~0u : ((1u << nt) - 1);
  vx_barrier(bar_id, bar_n);
  uintptr_t t0 = clk();
  switch (arg->kind) {
  case K_ALU:
    __asm__ volatile ("li a1,1\n\tmv t2,%0\n1:\n\t" X8(A8("add")) "addi t2,t2,-1\n\tbnez t2,1b" :: "r"(iters) : "a1", CLOB);
    break;
  case K_FFMA:
    __asm__ volatile ("fmv.w.x fa0,zero\n\tfmv.w.x fa1,zero\n\tmv t2,%0\n1:\n\t" X8(F8) "addi t2,t2,-1\n\tbnez t2,1b" :: "r"(iters) : "a1", CLOB);
    break;
  case K_DEP:
    __asm__ volatile ("li a1,1\n\tmv t2,%0\n1:\n\t" X8(D8) "addi t2,t2,-1\n\tbnez t2,1b" :: "r"(iters) : "a1", CLOB);
    break;
  case K_LOOP:
    __asm__ volatile ("li a1,1\n\tslli t2,%0,4\n1:\n\tadd a0,a0,a1\n\tadd a2,a2,a1\n\taddi t2,t2,-1\n\tbnez t2,1b" :: "r"(iters) : "a1", CLOB);
    break;
  case K_LDALU:
    __asm__ volatile ("mv a1,%1\n\tmv t2,%0\n1:\n\t" X8(L8) "addi t2,t2,-1\n\tbnez t2,1b" :: "r"(iters), "r"(line) : "a1", CLOB);
    break;
  case K_CTRL:
    __asm__ volatile ("li a1,1\n\tmv t1,%1\n\tmv t2,%0\n1:\n\t" X8(C8) "addi t2,t2,-1\n\tbnez t2,1b" :: "r"(iters), "r"(mask) : "a1", "t1", CLOB);
    break;
  default:
    __asm__ volatile ("li a1,1\n\t" X8(X8(A8("add"))) :: : "a1", CLOB);
    break;
  }
  uintptr_t t1 = clk();
  vx_barrier(bar_id, bar_n);
  uintptr_t t2 = clk();
  auto out = reinterpret_cast<uint64_t*>(arg->out);
  uint32_t w = threadIdx.x / nt;
  if (threadIdx.x % nt == 0) { out[2 * w] = t1 - t0; out[2 * w + 1] = t2 - t0; }
}
