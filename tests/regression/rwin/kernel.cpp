#include <vx_spawn2.h>
#include "common.h"

// The probes name windows up to 7 (x69, x102, x200, x225). With fewer than 256
// registers a window field keeps only its low bits, so windows 2 to 7 become
// windows 0 and 1: the probe for x200 then writes s0 and the one for x69 writes
// t0, registers the compiled code around the asm holds values in.
#if !defined(VX_CFG_NUM_RV_REGS) || VX_CFG_NUM_RV_REGS < 256
#error "the rwin test names windows up to 7: build it with VX_CFG_NUM_RV_REGS=256"
#endif

// vx_rwin: custom-2, funct7 1; the window of each field is written into that
// field, rs3's into funct3. Every asm block but RWIN_LEAVE leaves the windows
// at zero.
#define RWIN(d, s1, s2, s3) ".insn r 0x5B, " #s3 ", 1, x" #d ", x" #s1 ", x" #s2 "\n\t"
// vx_rpfx: funct7 2, the same fields, for the next instruction only.
#define RPFX(d, s1, s2, s3) ".insn r 0x5B, " #s3 ", 2, x" #d ", x" #s1 ", x" #s2 "\n\t"

// Windowed asm is assembled without C: the window applies to the fields of
// the expanded instruction, and a compressed form can move a register to
// another field (c.mv reads rs2, c.add may swap its sources), which the
// assembler, seeing only x0-x31, does not know is windowed.
#define NORVC_BEGIN ".option push\n\t.option norvc\n\t"
#define NORVC_END ".option pop\n\t"

// The trap handler, in window 0. mtvec is one per core, so every warp installs
// this same handler and none puts the old value back (another warp may not
// have trapped yet); each probe tells it what to do in t4, its warp's own:
// - RWIN_SKIP: return past the trapping instruction with t0 + 1. A trap under
//   a vx_rpfx restarts at the prefix (mepc is the prefix's PC), so the handler
//   skips the prefix too when mepc names one. t3 = the trap's mepc.
// - RWIN_SKIP_PFX: the same with a vx_rpfx before the mret: the prefix's
//   windows are the mret's, and the word mret returns to runs in the windows
//   the trap saved.
// - RWIN_RESTART: align x38, the target register of the jalr in RPFX_RESTART,
//   and return to mepc to run the trapping code again. t1 is left as it was.
#define RWIN_SKIP 0
#define RWIN_SKIP_PFX 1
#define RWIN_RESTART 2
#define RWIN_STR_(x) #x
#define RWIN_STR(x) RWIN_STR_(x)
__asm__(".section .text.rwin_trap_handler,\"ax\",@progbits\n"
        ".balign 4\n"
        ".globl rwin_trap_handler\n"
        "rwin_trap_handler:\n"
        ".option push\n"
        ".option norvc\n"
        "  addi t2, t4, -" RWIN_STR(RWIN_RESTART) "\n"
        "  beqz t2, 3f\n"
        "  csrr t1, mepc\n"
        "  mv t3, t1\n"
        "  lw t2, 0(t1)\n"
        "  li t5, 0xfe00007f\n"
        "  and t2, t2, t5\n"
        "  li t5, 0x0400005b\n"
        "  bne t2, t5, 1f\n"
        "  addi t1, t1, 4\n"
        "1:\n"
        "  addi t1, t1, 4\n"
        "  csrw mepc, t1\n"
        "  addi t0, t0, 1\n"
        "  bnez t4, 2f\n"
        "  mret\n"
        "2:\n"
        "  .insn r 0x5B, 2, 2, x2, x2, x2\n"
        "  mret\n"
        "3:\n"
        "  .insn r 0x5B, 0, 2, x1, x1, x0\n"
        "  andi x6, x6, -4\n"
        "  mret\n"
        ".option pop\n"
        ".previous\n");
extern "C" void rwin_trap_handler();

// Takes an illegal-instruction trap with every field in window 1: x5 (t0) = a
// and x37 = b before it. The handler, which must run in window 0, adds 1 to t0
// and returns past the trap; back in window 1, x5 names x37 again and gets 2
// added. hv = t0 = a + 1 and rv = x37 = b + 2 when the trap saves the windows,
// enters the handler in window 0 and mret restores them. pad sets where the
// window write sits in its 8-byte fetch word: at the lower half it fuses with
// the trapping word, at the upper half decode takes it alone. With C the
// alignment is emitted under rvc: linker relaxation moves the code after it,
// and only a pad that allows a 2-byte nop can be trimmed to the final boundary
// (a norvc pad is fixed at assembly time).
#ifdef __riscv_compressed
#define RWIN_ALIGN8 ".option rvc\n\t.balign 8\n\t.option norvc\n\t"
#else
#define RWIN_ALIGN8 ".balign 8\n\t"
#endif

// clang-format off
#define RWIN_TRAP_H(mode, pad, hv, rv)                                     \
  __asm__ volatile(                                                     \
    NORVC_BEGIN                                                         \
    "csrw mtvec, %[tv]\n\t"                                             \
    "li t4, " RWIN_STR(mode) "\n\t"                                      \
    "mv t0, %[a]\n\t"                                                   \
    RWIN(1, 0, 0, 0) "addi x5, %[b], 0\n\t"                             \
    RWIN(0, 0, 0, 0)                                                    \
    RWIN_ALIGN8                                                         \
    pad                                                                 \
    RWIN(1, 1, 1, 1)                                                    \
    ".word 0\n\t"                                                       \
    "addi x5, x5, 2\n\t"                                                \
    RWIN(0, 0, 0, 0)                                                    \
    "mv %[h], t0\n\t"                                                   \
    RWIN(0, 1, 0, 0) "addi %[r], x5, 0\n\t"                             \
    RWIN(0, 0, 0, 0)                                                    \
    ".option pop"                                                       \
    : [h] "=&r"(hv), [r] "=&r"(rv)                                      \
    : [a] "r"(a), [b] "r"(b), [tv] "r"(rwin_trap_handler)               \
    : "t0", "t1", "t2", "t3", "t4", "t5", "memory")
#define RWIN_TRAP(pad, hv, rv) RWIN_TRAP_H(RWIN_SKIP, pad, hv, rv)

// A vx_rpfx before a trapping word: x5 (t0) = a and x37 = b. The prefix's
// windows are the trapping word's only, so the handler adds 1 to t0 in
// window 0, and the word after the trap, back in the windows of before
// (window 0), adds 2 to t0 as well: hv = a + 3, and x37 keeps b (rv). The
// trap's mepc is the prefix's PC: mv = mepc - the prefix's address = 0.
#define RPFX_TRAP(pad, hv, rv, mv)                                      \
  __asm__ volatile(                                                     \
    NORVC_BEGIN                                                         \
    "csrw mtvec, %[tv]\n\t"                                             \
    "li t4, " RWIN_STR(RWIN_SKIP) "\n\t"                                 \
    "mv t0, %[a]\n\t"                                                   \
    RWIN(1, 0, 0, 0) "addi x5, %[b], 0\n\t"                             \
    RWIN(0, 0, 0, 0)                                                    \
    RWIN_ALIGN8                                                         \
    pad                                                                 \
    "1:\n\t"                                                            \
    RPFX(1, 1, 1, 1)                                                    \
    ".word 0\n\t"                                                       \
    "addi x5, x5, 2\n\t"                                                \
    "mv %[h], t0\n\t"                                                   \
    RWIN(0, 1, 0, 0) "addi %[r], x5, 0\n\t"                             \
    RWIN(0, 0, 0, 0)                                                    \
    "la t2, 1b\n\t"                                                     \
    "sub %[m], t3, t2\n\t"                                              \
    ".option pop"                                                       \
    : [h] "=&r"(hv), [r] "=&r"(rv), [m] "=&r"(mv)                       \
    : [a] "r"(a), [b] "r"(b), [tv] "r"(rwin_trap_handler)               \
    : "t0", "t1", "t2", "t3", "t4", "t5", "memory")

// A trap under a vx_rpfx restarts at the prefix. The prefix puts rd and rs1
// of a jalr in window 1 (x37, x38); x38 points 2 bytes past label 2, so the
// jump traps (instruction address misaligned). The restart handler, in
// window 0, aligns x38 and returns to mepc: the prefix runs again and the
// jalr reaches label 2, rv = 1. Returning to the jalr alone would jump through
// x6 (t1) to label 3, rv = 2. With C a target needs only 2-byte alignment, so
// the jump does not trap and only the prefixed jalr is checked.
#ifdef __riscv_compressed
#define RPFX_MISALIGN ""
#else
#define RPFX_MISALIGN "addi x6, x6, 2\n\t"
#endif
#define RPFX_RESTART(pad, rv)                                           \
  __asm__ volatile(                                                     \
    NORVC_BEGIN                                                         \
    "csrw mtvec, %[tv]\n\t"                                             \
    "li t4, " RWIN_STR(RWIN_RESTART) "\n\t"                              \
    "la t1, 3f\n\t"                                                     \
    RWIN(1, 1, 0, 0) "la x6, 2f\n\t"                                    \
    RPFX_MISALIGN                                                       \
    RWIN(0, 0, 0, 0)                                                    \
    RWIN_ALIGN8                                                         \
    pad                                                                 \
    RPFX(1, 1, 0, 0) "jalr x5, 0(x6)\n\t"                               \
    "3:\n\t"                                                            \
    "li %[r], 2\n\t"                                                    \
    "j 4f\n\t"                                                          \
    "2:\n\t"                                                            \
    "li %[r], 1\n\t"                                                    \
    "4:\n\t"                                                            \
    ".option pop"                                                       \
    : [r] "=&r"(rv)                                                     \
    : [tv] "r"(rwin_trap_handler)                                       \
    : "t0", "t1", "t2", "t4", "memory")
// clang-format on

// A warp starts each life (CTA launch, wspawn) in window 0, whatever windows
// its previous life left. Each life ends with rs3 in window 1 and x38 (t1 in
// window 1) = 100.0f (RWIN_LEAVE), and starts with an FMA whose rs3 is t1 =
// 0.5f (RWIN_LIFE): 1 * 2 + 0.5 = 2.5f in window 0, 102.0f with the previous
// life's windows. Only rs3 is left windowed, which the code between the two
// (the kernel's return, the warp's exit and the next CTA's entry) never reads.
// The test runs two CTAs per warp, so every warp slot starts a second life.
// clang-format off
#define RWIN_LIFE(r)                                                    \
  __asm__ volatile(                                                     \
    NORVC_BEGIN                                                         \
    "li t1, 0x3f000000\n\t"                                             \
    "fmadd.s %[o], %[x], %[y], t1\n\t"                                  \
    NORVC_END                                                           \
    : [o] "=&r"(r) : [x] "r"(0x3f800000u), [y] "r"(0x40000000u) : "t1")
#define RWIN_LEAVE()                                                    \
  __asm__ volatile(                                                     \
    NORVC_BEGIN                                                         \
    "li t1, 0x42c80000\n\t"                                             \
    RWIN(1, 0, 0, 0) "addi x6, t1, 0\n\t"                               \
    RWIN(0, 0, 0, 1)                                                    \
    NORVC_END                                                           \
    ::: "t1", "memory")
// clang-format on

// Fusion probe: two loops of the same instructions, FUSION_PAIRS vx_rpfx + add
// pairs, a counter decrement and a branch an iteration, timed with mcycle.
// In the first, every vx_rpfx is the lower half of its 8-byte fetch word, so
// decode takes it with its add in one step (fused). The second starts with the
// decrement, which puts every vx_rpfx at the upper half: decode takes it alone,
// in a schedule, fetch and decode step of its own. With C the fetch word is
// 4 bytes and both loops take every window write alone.
// clang-format off
#define FUSION_PAIR(r) RPFX(0, 1, 0, 0) "add " r ", x5, x0\n\t"
#define FUSION_BODY                                                     \
  FUSION_PAIR("t1") FUSION_PAIR("t2") FUSION_PAIR("t3") FUSION_PAIR("t4") \
  FUSION_PAIR("t1") FUSION_PAIR("t2") FUSION_PAIR("t3") FUSION_PAIR("t4")
#define FUSION_PROBE(fused, alone)                                      \
  __asm__ volatile(                                                     \
    NORVC_BEGIN                                                         \
    RWIN(1, 0, 0, 0) "addi x5, %[a], 0\n\t"                             \
    RWIN(0, 0, 0, 0)                                                    \
    "li t0, %[n]\n\t"                                                   \
    "csrr %[c0], %[cyc]\n\t"                                            \
    RWIN_ALIGN8                                                         \
    "1:\n\t"                                                            \
    FUSION_BODY                                                         \
    "addi t0, t0, -1\n\t"                                               \
    "bnez t0, 1b\n\t"                                                   \
    "csrr %[c1], %[cyc]\n\t"                                            \
    "li t0, %[n]\n\t"                                                   \
    RWIN_ALIGN8                                                         \
    "2:\n\t"                                                            \
    "addi t0, t0, -1\n\t"                                               \
    FUSION_BODY                                                         \
    "bnez t0, 2b\n\t"                                                   \
    "csrr %[c2], %[cyc]\n\t"                                            \
    "sub %[f], %[c1], %[c0]\n\t"                                        \
    "sub %[l], %[c2], %[c1]\n\t"                                        \
    ".option pop"                                                       \
    : [f] "=&r"(fused), [l] "=&r"(alone),                               \
      [c0] "=&r"(c0), [c1] "=&r"(c1), [c2] "=&r"(c2)                    \
    : [a] "r"(a), [n] "i"(FUSION_ITERS), [cyc] "i"(VX_CSR_MCYCLE)       \
    : "t0", "t1", "t2", "t3", "t4", "memory")
// clang-format on
static_assert(FUSION_PAIRS == 8, "FUSION_BODY holds 8 pairs");

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  uint32_t life;
  RWIN_LIFE(life);
  auto src = reinterpret_cast<const uint32_t*>(arg->src_addr);
  auto dst = reinterpret_cast<uint32_t*>(arg->dst_addr);
  uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= arg->num_points)
    return;
  uint32_t a = src[gid];
  uint32_t b = a * 3 + 1;
  uint32_t* out = dst + gid * OUT_COUNT;
  uint32_t r0, r1, r2, r3, r4, h5, r5, h6, r6;

  // clang-format off
  // x37 = a, x69 = b, r0 = x37 + x69 (rs1 and rs2 in different windows)
  __asm__ volatile (
    NORVC_BEGIN
    RWIN(1, 0, 0, 0) "addi x5, %[a], 0\n\t"
    RWIN(2, 0, 0, 0) "addi x5, %[b], 0\n\t"
    RWIN(0, 1, 2, 0) "add %[r], x5, x5\n\t"
    RWIN(0, 0, 0, 0)
    NORVC_END
    : [r] "=&r"(r0) : [a] "r"(a), [b] "r"(b));

  // x102 = a + 1, x103 = b * b, x96 = a + 2, r1 = x102 + x103,
  // r2 = x96 + x102 + x0: field 0 is x96 in window 3, x0 only in window 0
  __asm__ volatile (
    NORVC_BEGIN
    RWIN(3, 0, 0, 0)
    "addi x6, %[a], 1\n\t"
    "mul x7, %[b], %[b]\n\t"
    "addi x0, %[a], 2\n\t"
    RWIN(0, 3, 3, 0)
    "add %[r1], x6, x7\n\t"
    "add %[r2], x0, x6\n\t"
    RWIN(0, 0, 0, 0)
    "addi x0, %[a], 5\n\t"
    "add %[r2], %[r2], x0\n\t"
    NORVC_END
    : [r1] "=&r"(r1), [r2] "=&r"(r2) : [a] "r"(a), [b] "r"(b));

  // x225 = a, r3 = x225, through FP moves (Zfinx FP operands are x registers)
  __asm__ volatile (
    NORVC_BEGIN
    RWIN(7, 0, 0, 0) "fsgnj.s x1, %[a], %[a]\n\t"
    RWIN(0, 7, 7, 0) "fsgnj.s %[r], x1, x1\n\t"
    RWIN(0, 0, 0, 0)
    NORVC_END
    : [r] "=&r"(r3) : [a] "r"(a));

  // x200 = a ^ 0x55; normal code in between cannot reach it
  __asm__ volatile (NORVC_BEGIN RWIN(6, 0, 0, 0) "xori x8, %[a], 0x55\n\t" RWIN(0, 0, 0, 0) NORVC_END :: [a] "r"(a));
  uint32_t sum = 0;
  for (uint32_t i = 0; i < (a & 7) + 4; ++i) {
    sum += src[(gid + i) % arg->num_points] ^ i;
  }
  __asm__ volatile ("" :: "r"(sum));
  __asm__ volatile (NORVC_BEGIN RWIN(0, 6, 0, 0) "addi %[r], x8, 0\n\t" RWIN(0, 0, 0, 0) NORVC_END : [r] "=&r"(r4));

  // clang-format on

  RWIN_TRAP("", h5, r5);
  RWIN_TRAP("nop\n\t", h6, r6);

  // Window writes in divergent code: odd lanes write x42 (window 1), even
  // lanes x74 (window 2), each path setting and clearing the warp's windows
  // under its own thread mask; after the paths join, each lane reads its own.
  uint32_t odd, even;
  // clang-format off
  if (gid & 1) {
    __asm__ volatile (NORVC_BEGIN RWIN(1, 0, 0, 0) "addi x10, %[a], 7\n\t" RWIN(0, 0, 0, 0) NORVC_END :: [a] "r"(a) : "memory");
  } else {
    __asm__ volatile (NORVC_BEGIN RWIN(2, 0, 0, 0) "addi x10, %[a], 9\n\t" RWIN(0, 0, 0, 0) NORVC_END :: [a] "r"(a) : "memory");
  }
  __asm__ volatile (NORVC_BEGIN RWIN(0, 1, 0, 0) "addi %[o], x10, 0\n\t" RWIN(0, 2, 0, 0) "addi %[e], x10, 0\n\t" RWIN(0, 0, 0, 0) NORVC_END
                    : [o] "=&r"(odd), [e] "=&r"(even) :: "memory");
  // clang-format on
  uint32_t r7 = (gid & 1) ? odd : even;

  // The scoreboard table: in each of windows 1 to 7 a multiply into x9 and two
  // loads, each from its own line, into x17 and x25: 21 writes to 21 register
  // sectors, more than the 12 entries the table has at 256 registers. The
  // block runs twice, on two sets of lines: the first pass brings its code
  // into the I-cache, so that the second issues back to back while its loads
  // miss, and a write waits for a table entry where the memory is slow
  // enough (rwin-sb-full).
  uint32_t sb = 0, sbt, sbn;
  const uint32_t* sbp = src + SB_BASE(arg->num_points);
  // clang-format off
#define SB_LD(w) RWIN(w, 0, 0, 0) "fmul.s x9, %[one], %[one]\n\t" \
                 "lw x17, " #w "*256-256(%[p])\n\t" "lw x25, " #w "*256-128(%[p])\n\t"
#define SB_ADD(w) RWIN(0, w, w, 0) "add %[t], x9, x17\n\t" RWIN(0, 0, 0, 0) "add %[s], %[s], %[t]\n\t" \
                  RWIN(0, w, 0, 0) "add %[t], x25, x0\n\t" RWIN(0, 0, 0, 0) "add %[s], %[s], %[t]\n\t"
  __asm__ volatile (
    NORVC_BEGIN
    "li %[n], " RWIN_STR(SB_PASSES) "\n\t"
    "5:\n\t"
    SB_LD(1) SB_LD(2) SB_LD(3) SB_LD(4) SB_LD(5) SB_LD(6) SB_LD(7)
    RWIN(0, 0, 0, 0)
    SB_ADD(1) SB_ADD(2) SB_ADD(3) SB_ADD(4) SB_ADD(5) SB_ADD(6) SB_ADD(7)
    "addi %[p], %[p], " RWIN_STR(SB_PASS_BYTES) "\n\t"
    "addi %[n], %[n], -1\n\t"
    "bnez %[n], 5b\n\t"
    NORVC_END
    : [s] "+&r"(sb), [t] "=&r"(sbt), [n] "=&r"(sbn), [p] "+&r"(sbp) : [one] "r"(SB_ONE) : "memory");
#undef SB_LD
#undef SB_ADD
  // clang-format on
  static_assert(SB_LOADS == 14 && SB_MULS == 7 && SB_PASS_BYTES == SB_LOADS * SB_STRIDE * 4,
                "a pass of the probe's asm multiplies 7 times and loads 14 words 128 bytes apart");

  uint32_t h8, r8, m8, h9, r9, m9, h10, r10, x11, x12;
  RPFX_TRAP("", h8, r8, m8);
  RPFX_TRAP("nop\n\t", h9, r9, m9);
  RWIN_TRAP_H(RWIN_SKIP_PFX, "", h10, r10);
  RPFX_RESTART("", x11);
  RPFX_RESTART("nop\n\t", x12);

  uint32_t fused, alone, c0, c1, c2;
  FUSION_PROBE(fused, alone);

  out[CHK_TRAP_HANDLER]    = h5;
  out[CHK_TRAP_RESUME]     = r5;
  out[CHK_TRAP_HANDLER_HI] = h6;
  out[CHK_TRAP_RESUME_HI]  = r6;
  out[CHK_FIELDS]   = r0;
  out[CHK_STICKY]   = r1;
  out[CHK_X0]       = r2;
  out[CHK_FP]       = r3;
  out[CHK_ISOLATED] = r4;
  out[CHK_LIFE]     = life;
  out[CHK_DIVERGE]  = r7;
  out[CHK_PFX_TRAP_HANDLER]    = h8;
  out[CHK_PFX_TRAP_KEEP]       = r8;
  out[CHK_PFX_TRAP_HANDLER_HI] = h9;
  out[CHK_PFX_TRAP_KEEP_HI]    = r9;
  out[CHK_MRET_PFX_HANDLER]    = h10;
  out[CHK_MRET_PFX_RESUME]     = r10;
  out[CHK_PFX_TRAP_MEPC]       = m8;
  out[CHK_PFX_TRAP_MEPC_HI]    = m9;
  out[CHK_PFX_RESTART]         = x11;
  out[CHK_PFX_RESTART_HI]      = x12;
  out[CHK_SB_FULL]             = sb;
  out[OUT_FUSED_CYCLES] = fused;
  out[OUT_ALONE_CYCLES] = alone;
  RWIN_LEAVE();
}
