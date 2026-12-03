#ifndef _COMMON_H_
#define _COMMON_H_

// Slots in the compare-and-swap ladder. The shared buffer is sized from the
// hart count, and one hart still gives 64 bytes, so 16 words always fit
// whatever the launch shape or the iteration count.
#define CAS_LADDER_SLOTS 16

// Slots in the local-memory compare-and-swap ladder (64 bytes of a group's
// local memory), and the marker a group leader folds into its published win
// count so the host can count groups. Wins never exceed the slot count, so
// the marker is unambiguous.
#define CAS_LMEM_SLOTS      16
#define CAS_LMEM_GROUP_MARK 0x10000u

// Value thread t of a warp stores with its store-conditional in the LR/SC
// hart-isolation case: LRSC_ISO_MARK + t. The word starts at 0.
#define LRSC_ISO_MARK 0x5c000000u

// Starting value of the compare-and-swap counters: nonzero, so no comparand a
// swap uses is ever zero.
#define CAS_COUNTER_BASE    0x5a000000u

// amoadd_scatter: AMO_SCATTER_LINES lines past the per-hart region, more than
// a dcache holds, so most atomics miss.
#define AMO_SCATTER_LINES 1024u
static inline uint32_t amo_scatter_line(uint32_t h, uint32_t i, uint32_t n) {
  return (i * n + h * 7u) % AMO_SCATTER_LINES;
}

// amo_line_burst: in the same region, each group of AMO_BURST_HARTS harts
// adds into one line per iteration, each hart its own word.
#define AMO_BURST_HARTS 16u
static inline uint32_t amo_burst_line(uint32_t i, uint32_t g) {
  return (i * 37u + g * 101u + 11u) % AMO_SCATTER_LINES;
}

// Initial word of the local-memory swap chain in the AMO op sweep.
#define AMO_OPS_SWAP_INIT 0x5EED5EEDu

// amo_misaligned: each hart's words at shared + hid * AMO_MIS_BYTES, the value
// an atomic that does not perform leaves in rd, and the RISC-V trap causes.
#define AMO_MIS_BYTES 64
#define AMO_MIS_RD    0x7777u
#define AMO_MIS_CAUSE_LOAD 4u   // load address misaligned (LR)
#define AMO_MIS_CAUSE_AMO  6u   // store/AMO address misaligned
static inline uint32_t amo_mis_word(uint32_t h, uint32_t k) {
  return 0xa5000000u | ((h & 0xffffu) << 8) | k;
}

// Args shared between host (main.cpp) and the GPU kernel (kernel.cpp).
// Layout matches dogfood's, with `iters` added for the contention loops.
typedef struct {
  uint32_t testid;
  uint32_t num_harts;     // total harts hammering the shared word
  uint32_t iters;         // per-hart iteration count
  uint64_t shared_addr;   // single-word AMO target (4 or 8 bytes)
  uint64_t per_hart_addr; // per-hart scratch / observed-old buffer
} kernel_arg_t;

#endif
