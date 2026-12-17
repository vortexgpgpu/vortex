#include "common.h"
#include <vx_intrinsics.h>
#include <vx_spawn2.h>

// A shuffle reads any lane of the warp. On a warp wider than the ALU the
// threads reach the ALU in several packets, so most of these shuffles read a
// lane of another packet.

// One shuffle of value with only the threads in mask active.
template <int kMode>
static inline size_t masked_shfl(size_t value, size_t sel, size_t mask, size_t full_mask) {
  size_t r = 0;
  __asm__ volatile(
      ".insn r %[c0], 0, 0, x0, %[mask], x0\n\t"
      ".insn r %[c0], %[f3], 1, %[r], %[v], %[sel]\n\t"
      ".insn r %[c0], 0, 0, x0, %[full], x0\n\t"
      : [r] "+&r"(r)
      : [c0] "i"(RISCV_CUSTOM0), [f3] "i"(4 + kMode), [mask] "r"(mask), [full] "r"(full_mask),
        [v] "r"(value), [sel] "r"(sel)
      : "memory");
  return r;
}

static inline size_t pack_sel(const shfl_op_t &op) {
  return ((size_t)op.mask << 12) | ((size_t)op.cval << 6) | (size_t)op.bval;
}

__kernel void kernel_main(kernel_arg_t *__UNIFORM__ arg) {
  uint32_t tid = threadIdx.x;
  uint32_t wid = blockIdx.x;
  uint32_t nt = blockDim.x;
  auto out = reinterpret_cast<uint64_t *>(arg->dst_addr) + (wid * nt + tid) * SHFL_WORDS;
  size_t value = (size_t)shfl_value(wid, tid);
  size_t full_mask = vx_active_threads();

  for (uint32_t m = 0; m < SHFL_MASKS; ++m) {
    size_t mask = (size_t)shfl_mask(m, nt);
    for (uint32_t c = 0; c < SHFL_CASES; ++c) {
      shfl_op_t op = shfl_op(c, tid, nt);
      size_t sel = pack_sel(op);
      size_t r;
      switch (op.mode) {
      case SHFL_UP:   r = masked_shfl<SHFL_UP>(value, sel, mask, full_mask); break;
      case SHFL_DOWN: r = masked_shfl<SHFL_DOWN>(value, sel, mask, full_mask); break;
      case SHFL_BFLY: r = masked_shfl<SHFL_BFLY>(value, sel, mask, full_mask); break;
      default:        r = masked_shfl<SHFL_IDX>(value, sel, mask, full_mask); break;
      }
      *out++ = r;
    }
  }

  // One shuffle of each mode and a ballot, back to back: each takes the ALU
  // while the one before it is still leaving.
  size_t b0, b1, b2, b3, b4;
  __asm__ volatile(
      ".insn r %[c0], 4, 1, %[b0], %[v], %[s0]\n\t"
      ".insn r %[c0], 5, 1, %[b1], %[v], %[s1]\n\t"
      ".insn r %[c0], 6, 1, %[b2], %[v], %[s2]\n\t"
      ".insn r %[c0], 3, 1, %[b4], %[v], x0\n\t"
      ".insn r %[c0], 7, 1, %[b3], %[v], %[s3]\n\t"
      : [b0] "=&r"(b0), [b1] "=&r"(b1), [b2] "=&r"(b2), [b3] "=&r"(b3), [b4] "=&r"(b4)
      : [c0] "i"(RISCV_CUSTOM0), [v] "r"(value),
        [s0] "r"(pack_sel(shfl_op(1, tid, nt))), [s1] "r"(pack_sel(shfl_op(3, tid, nt))),
        [s2] "r"(pack_sel(shfl_op(6, tid, nt))), [s3] "r"(pack_sel(shfl_op(9, tid, nt))));
  *out++ = b0;
  *out++ = b1;
  *out++ = b2;
  *out++ = b3;
  *out++ = b4;

  // An inclusive prefix sum over the warp, as a compiler builds one.
  size_t sum = 0;
  for (uint32_t i = 0; i < arg->scans; ++i) {
    sum = tid + 1;
    for (uint32_t d = 1; d < nt; d *= 2) {
      size_t below = vx_shfl_up(sum, d, nt - 1, 0);
      sum += (tid >= d) ? below : 0;
    }
  }
  *out++ = sum;
}
