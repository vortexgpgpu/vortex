#include <vx_spawn2.h>
#include "common.h"

#ifndef VX_CFG_NUM_RV_REGS
#error "the test needs the register count of the build"
#endif

#define FOREACH_IREG(X) X(0, t3) X(1, t4) X(2, t5) X(3, t6)
// X(word, field): register x(32 + field), named by its field under window 1
#define FOREACH_WREG(X)                                                       \
  X(4, 0) X(5, 1) X(6, 2) X(7, 3) X(8, 4) X(9, 5) X(10, 6) X(11, 7)           \
  X(12, 8) X(13, 9) X(14, 10) X(15, 11) X(16, 12) X(17, 13) X(18, 14)         \
  X(19, 15) X(20, 16) X(21, 17) X(22, 18) X(23, 19) X(24, 20) X(25, 21)       \
  X(26, 22) X(27, 23) X(28, 24) X(29, 25) X(30, 26) X(31, 27) X(32, 28)       \
  X(33, 29) X(34, 30) X(35, 31)

#define CLOBBER(i, r) , #r

static inline uint32_t global_id() {
  return blockIdx.x * blockDim.x + threadIdx.x;
}

// Leaves a tag in each register and exits.
__kernel void fill_k(kernel_arg_t* __UNIFORM__ arg) {
  (void)arg;
  uint32_t tag = TAG(global_id(), 0);
#if VX_CFG_NUM_RV_REGS >= 64
#define FILL_W(i, f) "vx_rpfx 1, 0, 0, 0\n\taddi x" #f ", %0, " #i "\n\t"
  __asm__ volatile(".option push\n\t.option norvc\n\t" FOREACH_WREG(FILL_W) ".option pop" :: "r"(tag)
                   : "x32", "x33", "x34", "x35", "x36", "x37", "x38", "x39", "x40", "x41", "x42", "x43", "x44",
                     "x45", "x46", "x47", "x48", "x49", "x50", "x51", "x52", "x53", "x54", "x55", "x56", "x57",
                     "x58", "x59", "x60", "x61", "x62", "x63");
#endif
#define FILL_I(i, r) "addi " #r ", %0, " #i "\n\t"
  __asm__ volatile(FOREACH_IREG(FILL_I) :: "r"(tag) : "memory" FOREACH_IREG(CLOBBER));
}

// Stores the registers as it finds them. The code before the asm (the startup,
// the address of the lane's row) may have written some of them; none of it writes
// a tag.
__kernel void read_k(kernel_arg_t* __UNIFORM__ arg) {
  auto dst = reinterpret_cast<uint32_t*>(arg->dst_addr) + global_id() * NUM_WORDS;
#define READ_I(i, r) "sw " #r ", 4*" #i "(%0)\n\t"
  __asm__ volatile(FOREACH_IREG(READ_I) :: "r"(dst) : "memory");
#if VX_CFG_NUM_RV_REGS >= 64
#define READ_W(i, f) "vx_rpfx 0, 0, 1, 0\n\tsw x" #f ", 4*" #i "(%0)\n\t"
  __asm__ volatile(".option push\n\t.option norvc\n\t" FOREACH_WREG(READ_W) ".option pop" :: "r"(dst)
                   : "memory");
#endif
}
