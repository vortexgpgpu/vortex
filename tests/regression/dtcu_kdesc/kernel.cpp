#include "common.h"
#include <vx_spawn2.h>
#include <vx_dtensor.h>

// dtcu_kdesc: the KERNEL writes the descriptor and starts the engine on it.
//
// The other DTCU tests take descriptors the host uploaded before the launch. A kernel
// that fills a descriptor itself has to know one thing about the engines: they read the
// descriptor, A and B at the last-level cache, not through the cache of the core that
// issued the start. A plain store is still on its way there when the next instruction
// executes, so a start issued right after the stores can make the engine read the
// descriptor as it was before them. A fence does not help: the start does not wait for it.
//
// What does help is reading the descriptor back with an AMO. An AMO resolves at the
// last-level cache and travels the same way as the stores to that line, so once it
// returns the values just written, every earlier store to the line has arrived.
//
// Each round copies one descriptor from the host's template into a slot nobody has
// touched before, orders it (-o1, the default), starts the engine and waits for the
// completion flag. With -o0 the last store and the start stand back to back and nothing
// orders them: the engine overtakes the store and the test fails. That mode is there to
// show that the rule is needed; it is not a regression case.

static inline uint32_t amo_read(uint64_t addr) {
  return __atomic_fetch_or((uint32_t*)(uintptr_t)addr, 0u, __ATOMIC_ACQUIRE);
}

// -o0: the M|N word comes from a load that misses in every cache. The store waits for
// it, the start waits behind the store, and the two leave in consecutive cycles.
template <int FUNCT3>
static inline uint32_t store_and_start(uint64_t slot, uint64_t shape) {
  uint32_t word, ticket;
  __asm__ volatile ("lw %[w], 0(%[s])\n\t"
                    "sw %[w], 48(%[d])\n\t"
                    ".insn r %[op], %[f3], 0, %[t], %[d], x0"
    : [w] "=&r"(word), [t] "=r"(ticket)
    : [s] "r"(shape), [d] "r"(slot), [op] "i"(RISCV_CUSTOM2), [f3] "i"(FUNCT3)
    : "memory");
  return ticket;
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  for (uint32_t r = 0; r < arg->rounds; ++r) {
    const uint64_t slot  = arg->desc_addr + uint64_t(r) * sizeof(dtensor_desc_t);
    const uint64_t tmpl  = arg->tmpl_addr + uint64_t(r) * sizeof(dtensor_desc_t);
    const uint64_t shape = arg->shape_addr + uint64_t(r) * 64;
    const uint64_t* t64 = (const uint64_t*)(uintptr_t)tmpl;
    const uint32_t* t32 = (const uint32_t*)(uintptr_t)tmpl;
    uint64_t* d64 = (uint64_t*)(uintptr_t)slot;
    uint32_t* d32 = (uint32_t*)(uintptr_t)slot;
    const bool cluster = (arg->engine == DTCU_ENGINE_CLUSTER);

    // Every field except M|N and the completion flag, with plain stores.
    const uint32_t w13 = t32[13], w14 = t32[14]; // K|formats, flags|shape
    d64[0] = t64[0];   // ptrA
    d64[1] = t64[1];   // ptrB
    d64[2] = t64[2];   // ptrC
    d64[3] = t64[3];   // ptrD
    d32[8]  = t32[8];  // ldmA
    d32[9]  = t32[9];  // ldmB
    d32[10] = t32[10]; // ldmC
    d32[11] = t32[11]; // ldmD
    d32[13] = w13;
    d32[14] = w14;

    uint32_t ticket;
    if (arg->order == KDESC_ORDER_READBACK) {
      const uint32_t w12 = *(const volatile uint32_t*)(uintptr_t)shape;
      d32[12] = w12;   // M|N
      (void)__atomic_exchange_n(&d32[DTENSOR_DONE_OFFSET / 4], 0u, __ATOMIC_ACQUIRE); // done = 0, at the LLC
      while (amo_read(slot + 48) != w12 || amo_read(slot + 52) != w13 || amo_read(slot + 56) != w14)
        ;
      ticket = cluster ? dtensor_cluster_start(slot) : dtensor_socket_start(slot);
    } else {
      d32[DTENSOR_DONE_OFFSET / 4] = 0;
      ticket = cluster ? store_and_start<2>(slot, shape) : store_and_start<1>(slot, shape);
    }
    while (ticket == 0) // the queue was full
      ticket = cluster ? dtensor_cluster_start(slot) : dtensor_socket_start(slot);

    while (0 == dtensor_check(slot))
      ;
  }
}
