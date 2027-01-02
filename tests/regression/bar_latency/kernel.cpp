#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

// One warp per core times a barrier's release: from a read of mcycle just
// before the barrier to one just after it, the warp waits for the barrier
// unit to release it and the scheduler to pick it again. The barrier's id is
// computed from the first read, so the barrier issues only once that read
// has written back: by the time it reaches the SFU, every older instruction
// of the warp has committed and it waits on no drain, and the cycles measure
// its release. Each core runs the sequence several rounds and keeps the last,
// so instruction fetch is warm.
// Barrier ids: the slot in bits 8 and up, the CTA slot (0, one CTA per core)
// below, bit 31 for a global barrier. Slot 0 is left to __syncthreads().
#define SYNC_ID  (1 << 8)
#define WAIT_ID  (2 << 8)
#define ALIGN_ID ((3 << 8) | 0x80000000)
#define GBAR_ID  ((4 << 8) | 0x80000000)

// mcycle, then the barrier op (funct3 4: barrier, 6: wait) on an id that
// depends on that read, then mcycle again
#define TIME_BAR(_f3, _id, _arg, _t)                                          \
  do {                                                                        \
    uint64_t _tmp;                                                            \
    __asm__ volatile ("csrr %0, 0xb00\n\t"                                    \
                      "and  %2, %0, zero\n\t"                                 \
                      "or   %2, %2, %3\n\t"                                   \
                      ".insn r 0x0b, " #_f3 ", 0, x0, %2, %4\n\t"              \
                      "csrr %1, 0xb00"                                        \
                      : "=&r"(_t[0]), "=&r"(_t[1]), "=&r"(_tmp)               \
                      : "r"((uint64_t)(_id)), "r"((uint64_t)(_arg))           \
                      : "memory");                                            \
  } while (0)

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto lat = reinterpret_cast<uint32_t*>(arg->lat_addr) + vx_core_id() * LAT_COUNT;
  const int cores = static_cast<int>(arg->num_cores);
  uint64_t t[LAT_COUNT][2] = {};
  for (uint32_t r = 0; r < arg->rounds; ++r) {
    t[LAT_CSR][0] = csr_read(VX_CSR_MCYCLE);
    t[LAT_CSR][1] = csr_read(VX_CSR_MCYCLE);

    TIME_BAR(4, SYNC_ID, 1, t[LAT_SYNC]);

    // a count-1 arrival completes its generation, so its phase has passed
    int phase = vx_barrier_arrive(WAIT_ID, 1);
    TIME_BAR(6, WAIT_ID, phase, t[LAT_WAIT]);

    // the last core to arrive at the timed barrier waits only for its release
    vx_barrier(ALIGN_ID, cores);
    TIME_BAR(4, GBAR_ID, cores, t[LAT_GBAR]);
  }
  if (vx_thread_id() == 0) {
    for (int i = 0; i < LAT_COUNT; ++i) {
      lat[i] = static_cast<uint32_t>(t[i][1] - t[i][0]);
    }
  }
}
