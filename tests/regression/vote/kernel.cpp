#include "common.h"
#include <vx_intrinsics.h>
#include <vx_spawn2.h>

// Every vote reduces over the warp's active threads, so every lane gets the
// same result and a thread's ballot bit is its index in the warp. On a warp
// wider than the ALU the threads reach the ALU in several packets; the
// predicates are chosen so that the packets disagree.

static inline void store_vote(uint32_t *out, int pred) {
  out[0] = (uint32_t)vx_vote_all(pred);
  out[1] = (uint32_t)vx_vote_any(pred);
  out[2] = (uint32_t)vx_vote_uni(pred);
  out[3] = (uint32_t)vx_vote_ballot(pred);
}

// The four votes on pred with only the threads in mask active.
static inline void masked_vote(uint32_t *out, size_t mask, size_t full_mask, size_t pred) {
  size_t r_all = 0, r_any = 0, r_uni = 0, r_bal = 0;
  __asm__ volatile(
      ".insn r %[c0], 0, 0, x0, %[mask], x0\n\t"
      ".insn r %[c0], 0, 1, %[all], %[p], x0\n\t"
      ".insn r %[c0], 1, 1, %[any], %[p], x0\n\t"
      ".insn r %[c0], 2, 1, %[uni], %[p], x0\n\t"
      ".insn r %[c0], 3, 1, %[bal], %[p], x0\n\t"
      ".insn r %[c0], 0, 0, x0, %[full], x0\n\t"
      : [all] "+&r"(r_all), [any] "+&r"(r_any), [uni] "+&r"(r_uni), [bal] "+&r"(r_bal)
      : [c0] "i"(RISCV_CUSTOM0), [mask] "r"(mask), [full] "r"(full_mask), [p] "r"(pred)
      : "memory");
  if ((mask >> vx_thread_id()) & 1) {
    out[0] = (uint32_t)r_all;
    out[1] = (uint32_t)r_any;
    out[2] = (uint32_t)r_uni;
    out[3] = (uint32_t)r_bal;
  }
}

__kernel void kernel_main(kernel_arg_t *__UNIFORM__ arg) {
  uint32_t tid = threadIdx.x;
  uint32_t wid = blockIdx.x;
  uint32_t nt = blockDim.x;
  auto out = reinterpret_cast<uint32_t *>(arg->dst_addr) + (wid * nt + tid) * VOTE_CASES * VOTE_WORDS;

  // Lower half true: the first packets vote true, the last ones false.
  store_vote(out + 0 * VOTE_WORDS, tid < nt / 2);
  // Upper half true: the reverse.
  store_vote(out + 1 * VOTE_WORDS, tid >= nt / 2);
  // Thread 0 and the first thread of the last group of 4: one true lane in
  // the first and in the last packet, none between.
  store_vote(out + 2 * VOTE_WORDS, (tid == 0) || (tid == nt - 4));

  // Only the odd threads active, voting on tid % 4 == 1: every packet holds
  // masked lanes, and the vote is over the active threads only.
  size_t full_mask = vx_active_threads();
  size_t odd_mask = 0;
  for (uint32_t l = 1; l < nt; l += 2)
    odd_mask |= size_t(1) << l;
  masked_vote(out + 3 * VOTE_WORDS, odd_mask, full_mask, (tid & 3) == 1);

  // Only the lower half active, voting on even threads: on a warp wider
  // than the ALU the last packet is all masked and still carries the result.
  size_t low_mask = (size_t(1) << (nt / 2)) - 1;
  masked_vote(out + 4 * VOTE_WORDS, low_mask, full_mask, (tid & 1) == 0);
}
