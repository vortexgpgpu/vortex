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

// lrsc_word_lmem: per case, the byte offsets in local memory of the word a
// hart reserves and of a write between its load-reserved and its
// store-conditional, the write's size in bytes, and who writes how. The
// reservation set is the local-memory bank word, XLEN bits wide: the write
// breaks the reservation exactly when it falls in the reserved bank word,
// whoever makes it.
#define LRSC_WORD_STORE 0 // another hart stores
#define LRSC_WORD_AMO   1 // another hart adds atomically (amoadd.w)
#define LRSC_WORD_OWN   2 // the reserving hart stores
typedef struct {
  uint8_t lr_off;
  uint8_t wr_off;
  uint8_t wr_size;
  uint8_t writer;
} lrsc_word_case_t;
static const lrsc_word_case_t lrsc_word_cases[] = {
    {0, 1, 1, LRSC_WORD_STORE},  // a byte of the reserved word
    {0, 2, 2, LRSC_WORD_STORE},  // a half-word of it
    {0, 0, 4, LRSC_WORD_STORE},  // the word itself
    {0, 4, 4, LRSC_WORD_STORE},  // the other half of 8 bytes: the bank word on a 64-bit core
    {0, 8, 4, LRSC_WORD_STORE},  // the next bank word
    {4, 7, 1, LRSC_WORD_STORE},  // a byte of a reserved upper half
    {4, 0, 2, LRSC_WORD_STORE},  // the lower half of 8 bytes: the bank word on a 64-bit core
    {4, 12, 1, LRSC_WORD_STORE}, // a later bank word
    {0, 0, 4, LRSC_WORD_AMO},    // the word itself
    {0, 4, 4, LRSC_WORD_AMO},    // the other half of 8 bytes
    {4, 8, 4, LRSC_WORD_AMO},    // the next bank word
    {0, 1, 1, LRSC_WORD_OWN},    // a byte of its own reserved word
    {0, 8, 4, LRSC_WORD_OWN},    // the next bank word
};
#define LRSC_WORD_CASES (sizeof(lrsc_word_cases) / sizeof(lrsc_word_cases[0]))
static inline bool lrsc_word_breaks(uint32_t c) {
  const uint32_t word_bytes = VX_CFG_XLEN / 8;
  return lrsc_word_cases[c].lr_off / word_bytes == lrsc_word_cases[c].wr_off / word_bytes;
}
// The words the reserving hart writes before its load-reserved, the bytes a
// store writes, the amount an atomic adds, and case c's store-conditional value.
#define LRSC_WORD_INIT  0x3a3a0000u
#define LRSC_WORD_DATA  0xc6c6c6c6u
#define LRSC_WORD_ADD   0x01010101u
#define LRSC_WORD_MARK  0x5d000000u

// lrsc_own_line: per case, the byte offset from the reserved word of the
// reserving hart's own write between its load-reserved and its
// store-conditional, the write's size in bytes, and whether it is an atomic
// add. The reservation set is the last-level cache line, so the write breaks
// the reservation exactly when it falls in that line. LRSC_LINE_FAR is past
// any cache line.
#define LRSC_LINE_FAR 1024u
typedef struct {
  uint16_t wr_off;
  uint8_t wr_size;
  uint8_t amo;
} lrsc_line_case_t;
static const lrsc_line_case_t lrsc_line_cases[] = {
    {0, 4, 0},             // the reserved word
    {1, 1, 0},             // a byte of it
    {8, 4, 0},             // another word of the line
    {8, 4, 1},             // an atomic on another word of the line
    {LRSC_LINE_FAR, 4, 0}, // another line
    {LRSC_LINE_FAR, 4, 1}, // an atomic on another line
};
#define LRSC_LINE_CASES (sizeof(lrsc_line_cases) / sizeof(lrsc_line_cases[0]))
static inline bool lrsc_line_breaks(uint32_t c) {
  return lrsc_line_cases[c].wr_off < LRSC_LINE_FAR;
}
#define LRSC_LINE_MARK 0x5e000000u

// Starting value of the compare-and-swap counters: nonzero, so no comparand a
// swap uses is ever zero.
#define CAS_COUNTER_BASE    0x5a000000u

// 64-bit atomics: native on a 64-bit hart, register pairs on a 32-bit hart
// with the AMO64 extension.
#define AMO64_TESTS ((VX_CFG_XLEN == 64) || VX_CFG_EXT_AMO64_ENABLED)

// ldst64_illegal: the destination and store data a refused LD/LWU/SD holds.
#define LDST64_SENTINEL 0x3c3c3c3cu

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

// 64-bit counters start below 2^32 so the low word wraps and the carry into the
// high word is exercised. The add step moves both halves by one, which keeps
// every intermediate value decodable without a division: after k steps the low
// word is base + k and the high word is k, plus one once the low word wrapped.
#define AMO64_ADD_BASE   0x00000000fffffff0ull
#define AMO64_ADD_STEP   0x0000000100000001ull
#define AMO64_CAS_BASE   0x00000000ffffff00ull
#define AMO64_XOR_INIT   0x0123456789abcdefull
#define AMO64_SWAP_INIT  0x5a5a5a5aa5a5a5a5ull
// Marks a group leader's published record in the shared region.
#define AMO64_LMEM_MARK  0x4c4d454d00000000ull

// min/max operands: harts pair up on the high word, so equal high words are
// decided by the low word, and every other pair flips the sign bit, so signed
// and unsigned order disagree. The low word (h + 1) identifies the hart.
static inline uint64_t amo64_minmax_value(uint32_t h) {
  uint32_t g  = h >> 1;
  uint32_t hi = (g * 0x9e3779b1u) ^ ((g & 1) ? 0x80000000u : 0u);
  return ((uint64_t)hi << 32) | (h + 1);
}

// Bit operands: one bit in each half, so a lost half shows in the result.
static inline uint64_t amo64_bit_value(uint32_t h) {
  return (1ull << (h % 32)) | (1ull << (32 + ((h * 7 + 3) % 32)));
}

// Exchange operand: both halves name the hart, so a torn old value is caught.
static inline uint64_t amo64_swap_value(uint32_t h) {
  return ((uint64_t)(h + 1) << 32) | ((h + 1) * 0x01010101u);
}

// The word hart h stores on iteration i of amo64_x0: its low word carries into
// the high one when AMO64_ADD_STEP is added.
static inline uint64_t amo64_x0_value(uint32_t h, uint32_t i) {
  return ((uint64_t)(h + 1 + i) << 32) | (0xfffffff0u + (h & 7));
}

// Compare-and-swap ladder claim; zero is the unclaimed marker.
static inline uint64_t amo64_claim_value(uint32_t h) {
  return ((uint64_t)(h + 1) << 32) | (h + 1);
}

// Initial word of the local-memory swap chain in the AMO op sweep.
#define AMO_OPS_SWAP_INIT 0x5EED5EEDu

// amo_misaligned: each hart's words at shared + hid * AMO_MIS_BYTES, the value
// an atomic that does not perform leaves in rd, and the RISC-V trap causes.
#define AMO_MIS_BYTES 64
#define AMO_MIS_RD    0x7777u
#define AMO_MIS_CAUSE_LOAD 4u   // load address misaligned (LR)
#define AMO_MIS_CAUSE_AMO  6u   // store/AMO address misaligned
#define AMO_ACC_CAUSE_AMO  7u   // store/AMO access fault
// amo_io: the word an atomic to the I/O window would touch, beyond the console
// and the exit code
#define AMO_IO_ADDR (VX_MEM_IO_END_ADDR - 64)
// amo64_misaligned: a register-pair atomic on the stack faults where the stack
// window interleaves the threads' stacks word by word, and performs elsewhere.
#define AMO64_STACK_FAULTS (VX_CFG_LSU_STACK_INTERLEAVE_ENABLED && (VX_CFG_NUM_THREADS > 1))
static inline uint64_t amo64_stack_value(uint32_t h) {
  return 0x57ac000000000000ull | ((uint64_t)(h & 0xffffu) << 32) | 0xfffffffeu;
}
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
