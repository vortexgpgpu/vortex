#include <vx_spawn2.h>
#include "common.h"

// FR(n) names the test's register n. Under Zfinx the groups live in x
// registers, so each aligned group of four maps onto one the kernel may
// clobber (never x0-x4); a test block never uses two groups that collide.
#define FR(n) FR_##n
#define FR_0  "x20"
#define FR_1  "x21"
#define FR_2  "x22"
#define FR_3  "x23"
#define FR_4  "x24"
#define FR_5  "x25"
#define FR_6  "x26"
#define FR_7  "x27"
#define FR_8  "x12"
#define FR_9  "x13"
#define FR_10 "x14"
#define FR_11 "x15"
#define FR_12 "x16"
#define FR_13 "x17"
#define FR_14 "x18"
#define FR_15 "x19"
#define FR_16 "x20"
#define FR_17 "x21"
#define FR_18 "x22"
#define FR_19 "x23"
#define FR_20 "x24"
#define FR_21 "x25"
#define FR_22 "x26"
#define FR_23 "x27"
#define FR_24 "x28"
#define FR_25 "x29"
#define FR_26 "x30"
#define FR_27 "x31"
#define FR_28 "x28"
#define FR_29 "x29"
#define FR_30 "x30"
#define FR_31 "x31"
#define MV_X_F "mv"
#define MV_F_X "mv"

// vx_flw.d/.q (custom-3 funct3 3/4, I-type like fld/flq) and vx_fsw.d/.q
// (funct3 5/6, S-type like fsd/fsq), written as .insn so the encodings are
// tested independently of the compiler. fd/fs2 is an aligned pair or quad and
// imm a multiple of 8 or 16. A wide load is one instruction whose words the
// LSU reads as XLEN-bit slots, so each word needs 4-byte alignment at XLEN 32
// and each word pair 8-byte alignment at XLEN 64; a wide store is one store
// per word.

// generic accesses that move the same words
#define VX_GENERIC_LD(n, off, p, w) \
  do { \
    auto _a = reinterpret_cast<volatile const uint32_t*>((p) + (off)); \
    for (uint32_t _k = 0; _k < (n); ++_k) { \
      (w)[_k] = _a[_k]; \
    } \
  } while (0)
#define VX_GENERIC_ST(n, off, p, w) \
  do { \
    auto _a = reinterpret_cast<volatile uint32_t*>((p) + (off)); \
    for (uint32_t _k = 0; _k < (n); ++_k) { \
      _a[_k] = (w)[_k]; \
    } \
  } while (0)

#if defined(VX_CFG_EXT_LDST_WIDE_ENABLE) && (VX_CFG_XLEN == 64)
#define WIDE_LD_ALIGNED_ONLY 1
#else
#define WIDE_LD_ALIGNED_ONLY 0
#endif

#if defined(VX_CFG_EXT_LDST_WIDE_ENABLE) && defined(__VX_GROUP_LDST)
// The register-group builtins: the compiler picks the group, so the register
// names only name the test case.
#define VX_FLW_Q(r0, r1, r2, r3, off, p, w) \
  do { \
    __vx_u32x4 _v = __builtin_riscv_vx_flw_q(reinterpret_cast<const char*>((p) + (off))); \
    for (uint32_t _k = 0; _k < 4; ++_k) (w)[_k] = _v[_k]; \
  } while (0)
#define VX_FLW_D(r0, r1, off, p, w) \
  do { \
    __vx_u32x2 _v = __builtin_riscv_vx_flw_d(reinterpret_cast<const char*>((p) + (off))); \
    for (uint32_t _k = 0; _k < 2; ++_k) (w)[_k] = _v[_k]; \
  } while (0)
#define VX_FSW_Q(r0, r1, r2, r3, off, p, w) \
  __builtin_riscv_vx_fsw_q(__vx_u32x4{(w)[0], (w)[1], (w)[2], (w)[3]}, reinterpret_cast<char*>((p) + (off)))
#define VX_FSW_D(r0, r1, off, p, w) \
  __builtin_riscv_vx_fsw_d(__vx_u32x2{(w)[0], (w)[1]}, reinterpret_cast<char*>((p) + (off)))
#elif defined(VX_CFG_EXT_LDST_WIDE_ENABLE)
// A wide load and the reads of its registers sit in one asm block, so the
// compiler cannot reuse them in between. The last uop's register is read first.
#define VX_FLW_Q(r0, r1, r2, r3, off, p, w) \
  asm volatile (".insn i 0x7b, 4, " r0 ", %4, %5\n\t" \
                MV_X_F " %3, " r3 "\n\t" \
                MV_X_F " %0, " r0 "\n\t" \
                MV_X_F " %1, " r1 "\n\t" \
                MV_X_F " %2, " r2 \
                : "=&r"((w)[0]), "=&r"((w)[1]), "=&r"((w)[2]), "=&r"((w)[3]) \
                : "r"(p), "i"(off) \
                : r0, r1, r2, r3, "memory")

#define VX_FLW_D(r0, r1, off, p, w) \
  asm volatile (".insn i 0x7b, 3, " r0 ", %2, %3\n\t" \
                MV_X_F " %1, " r1 "\n\t" \
                MV_X_F " %0, " r0 \
                : "=&r"((w)[0]), "=&r"((w)[1]) \
                : "r"(p), "i"(off) \
                : r0, r1, "memory")

#if VX_CFG_XLEN == 64
// The registers' upper halves hold junk, not a sign extension: a wide store
// takes the low word of each.
#define VX_FMV_ST(r, x) MV_F_X " " r ", " x "\n\t"
#define VX_ST_WORD(x) "r"(0xDEADBEEF00000000ull | (uint64_t)(x))
#else
#define VX_FMV_ST(r, x) MV_F_X " " r ", " x "\n\t"
#define VX_ST_WORD(x) "r"(x)
#endif

#define VX_FSW_Q(r0, r1, r2, r3, off, p, w) \
  asm volatile (VX_FMV_ST(r0, "%0") \
                VX_FMV_ST(r1, "%1") \
                VX_FMV_ST(r2, "%2") \
                VX_FMV_ST(r3, "%3") \
                ".insn s 0x7b, 6, " r0 ", %5(%4)" \
                : \
                : VX_ST_WORD((w)[0]), VX_ST_WORD((w)[1]), VX_ST_WORD((w)[2]), VX_ST_WORD((w)[3]), "r"(p), "i"(off) \
                : r0, r1, r2, r3, "memory")

#define VX_FSW_D(r0, r1, off, p, w) \
  asm volatile (VX_FMV_ST(r0, "%0") \
                VX_FMV_ST(r1, "%1") \
                ".insn s 0x7b, 5, " r0 ", %3(%2)" \
                : \
                : VX_ST_WORD((w)[0]), VX_ST_WORD((w)[1]), "r"(p), "i"(off) \
                : r0, r1, "memory")
#else
#define VX_FLW_Q(r0, r1, r2, r3, off, p, w) VX_GENERIC_LD(4, off, p, w)
#define VX_FLW_D(r0, r1, off, p, w)         VX_GENERIC_LD(2, off, p, w)
#define VX_FSW_Q(r0, r1, r2, r3, off, p, w) VX_GENERIC_ST(4, off, p, w)
#define VX_FSW_D(r0, r1, off, p, w)         VX_GENERIC_ST(2, off, p, w)
#endif

// a wide load at a 4-byte aligned address, which XLEN 64 does not allow
#if WIDE_LD_ALIGNED_ONLY
#define VX_FLW_Q_A4(r0, r1, r2, r3, off, p, w) VX_GENERIC_LD(4, off, p, w)
#define VX_FLW_D_A4(r0, r1, off, p, w)         VX_GENERIC_LD(2, off, p, w)
#else
#define VX_FLW_Q_A4 VX_FLW_Q
#define VX_FLW_D_A4 VX_FLW_D
#endif

static inline uint32_t ro_misses(const uint32_t* w, uint32_t n, uint32_t first, uint32_t salt) {
  uint32_t misses = 0;
  for (uint32_t k = 0; k < n; ++k) {
    if (w[k] != (ro_word(first + k) ^ salt)) {
      ++misses;
    }
  }
  return misses;
}

// Wide loads of the read-only words at ro (local or global), checked against
// the words the host defines:
//   - a warp-uniform group (broadcast), a 16-byte lane stride (every lane on
//     the same banks), a lane permutation, divergent branches that leave a
//     packet's leading, middle or trailing passes empty, a .q 8- but not
//     16-byte aligned, and (XLEN 32) addresses 4-
//     but not 8- or 16-byte aligned
//   - fd = FR(0) and FR(28); two wide loads back to back
//   - scalar writes to fd + 2 just before and just after a wide load
//   - a wide load, an FP op on fd + 2 that waits for it, and a wide load of
//     the same group again
//   - the offset limits, -2048 and 2032 (.q) or 2040 (.d)
static inline uint32_t check_loads(uintptr_t ro, uint32_t salt, uint32_t lid) {
  // gs + 8, gp + 5 and gq + 3 stay in the read-only words for any block
  // size, and gq * 4 exceeds the largest offset
  const uint32_t gu = 384;
  const uint32_t gs = 256 + (lid % 128) * 4;
  const uint32_t gp = 512 + ((lid * 7 + 3) % 64) * 4;
  const uint32_t go = 512;
  const uint32_t gq = 512 + (lid % 128) * 4;
  uint32_t errors = 0;
  uint32_t w[8];

  VX_FLW_Q(FR(8), FR(9), FR(10), FR(11), 0, ro + gu * 4, w);
  errors += ro_misses(w, 4, gu, salt);
  VX_FLW_D(FR(8), FR(9), 8, ro + gu * 4, w);
  errors += ro_misses(w, 2, gu + 2, salt);

  VX_FLW_Q(FR(12), FR(13), FR(14), FR(15), 0, ro + gs * 4, w);
  errors += ro_misses(w, 4, gs, salt);
  VX_FLW_D(FR(14), FR(15), 0, ro + gs * 4, w);
  errors += ro_misses(w, 2, gs, salt);
  VX_FLW_Q(FR(12), FR(13), FR(14), FR(15), 16, ro + gs * 4, w);
  errors += ro_misses(w, 4, gs + 4, salt);

  VX_FLW_Q(FR(16), FR(17), FR(18), FR(19), 0, ro + gp * 4, w);
  errors += ro_misses(w, 4, gp, salt);
  VX_FLW_D(FR(16), FR(17), 8, ro + gp * 4, w);
  errors += ro_misses(w, 2, gp + 2, salt);

  if (lid & 1) {
    VX_FLW_Q(FR(20), FR(21), FR(22), FR(23), 0, ro + gs * 4, w);
    errors += ro_misses(w, 4, gs, salt);
    VX_FLW_D(FR(22), FR(23), 8, ro + gp * 4, w);
    errors += ro_misses(w, 2, gp + 2, salt);
  }
  // with 4 LSU lanes a .q's pass j holds thread j of its packet at XLEN 32
  // and threads 2j and 2j + 1 at XLEN 64: these masks leave a packet's last
  // passes empty (trailing), or its first pass empty at XLEN 64
  if ((lid & 3) != 3) {
    VX_FLW_Q(FR(20), FR(21), FR(22), FR(23), 0, ro + gp * 4, w);
    errors += ro_misses(w, 4, gp, salt);
  }
  if ((lid & 2) == 0) {
    VX_FLW_Q(FR(20), FR(21), FR(22), FR(23), 0, ro + gs * 4, w);
    errors += ro_misses(w, 4, gs, salt);
    VX_FLW_D(FR(22), FR(23), 8, ro + gs * 4, w);
    errors += ro_misses(w, 2, gs + 2, salt);
  }
  if (lid & 2) {
    VX_FLW_Q(FR(20), FR(21), FR(22), FR(23), 16, ro + gp * 4, w);
    errors += ro_misses(w, 4, gp + 4, salt);
  }

  VX_FLW_Q(FR(20), FR(21), FR(22), FR(23), 0, ro + (gs + 2) * 4, w);
  errors += ro_misses(w, 4, gs + 2, salt);
  VX_FLW_Q_A4(FR(20), FR(21), FR(22), FR(23), 16, ro + (gs + 1) * 4, w);
  errors += ro_misses(w, 4, gs + 5, salt);
  VX_FLW_Q_A4(FR(24), FR(25), FR(26), FR(27), 0, ro + (gp + 2) * 4, w);
  errors += ro_misses(w, 4, gp + 2, salt);
  VX_FLW_D_A4(FR(26), FR(27), 8, ro + (gq - 1) * 4, w);
  errors += ro_misses(w, 2, gq + 1, salt);

  VX_FLW_Q(FR(0), FR(1), FR(2), FR(3), 0, ro + gp * 4, w);
  errors += ro_misses(w, 4, gp, salt);
  VX_FLW_Q(FR(28), FR(29), FR(30), FR(31), 0, ro + gs * 4, w);
  errors += ro_misses(w, 4, gs, salt);
  VX_FLW_D(FR(30), FR(31), 0, ro + gu * 4, w);
  errors += ro_misses(w, 2, gu, salt);

  VX_FLW_Q(FR(4), FR(5), FR(6), FR(7), -2048, ro + go * 4 + 2048, w);
  errors += ro_misses(w, 4, go, salt);
  VX_FLW_Q(FR(4), FR(5), FR(6), FR(7), 2032, ro + go * 4 - 2032, w);
  errors += ro_misses(w, 4, go, salt);
  VX_FLW_Q_A4(FR(24), FR(25), FR(26), FR(27), -2048, ro + (gs + 1) * 4 + 2048, w);
  errors += ro_misses(w, 4, gs + 1, salt);
  VX_FLW_Q(FR(24), FR(25), FR(26), FR(27), 2032, ro + gq * 4 - 2032, w);
  errors += ro_misses(w, 4, gq, salt);
  VX_FLW_D(FR(26), FR(27), -2048, ro + gp * 4 + 2048, w);
  errors += ro_misses(w, 2, gp, salt);
  VX_FLW_D_A4(FR(26), FR(27), 2040, ro + (gq + 1) * 4 - 2040, w);
  errors += ro_misses(w, 2, gq + 1, salt);
  // the last read-only words, at the end of a group of rows
  VX_FLW_Q(FR(8), FR(9), FR(10), FR(11), 0, ro + (RO_WORDS - 4) * 4, w);
  errors += ro_misses(w, 4, RO_WORDS - 4, salt);
  VX_FLW_D(FR(30), FR(31), 8, ro + (RO_WORDS - 4) * 4, w);
  errors += ro_misses(w, 2, RO_WORDS - 2, salt);

#ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
  asm volatile (".insn i 0x7b, 4, " FR(8) ", %8, 0\n\t"
                ".insn i 0x7b, 4, " FR(12) ", %8, 16\n\t"
                MV_X_F " %0, " FR(8) "\n\t"
                MV_X_F " %1, " FR(9) "\n\t"
                MV_X_F " %2, " FR(10) "\n\t"
                MV_X_F " %3, " FR(11) "\n\t"
                MV_X_F " %4, " FR(12) "\n\t"
                MV_X_F " %5, " FR(13) "\n\t"
                MV_X_F " %6, " FR(14) "\n\t"
                MV_X_F " %7, " FR(15)
                : "=&r"(w[0]), "=&r"(w[1]), "=&r"(w[2]), "=&r"(w[3]),
                  "=&r"(w[4]), "=&r"(w[5]), "=&r"(w[6]), "=&r"(w[7])
                : "r"(ro + gs * 4)
                : FR(8), FR(9), FR(10), FR(11), FR(12), FR(13), FR(14), FR(15), "memory");
  errors += ro_misses(w, 8, gs, salt);

  const uint32_t marker = 0x7F00D000u | lid;
  asm volatile (MV_F_X " " FR(10) ", %1\n\t"
                ".insn i 0x7b, 4, " FR(8) ", %2, 0\n\t"
                MV_X_F " %0, " FR(10)
                : "=&r"(w[2])
                : "r"(marker), "r"(ro + gp * 4)
                : FR(8), FR(9), FR(10), FR(11), "memory");
  errors += (w[2] != (ro_word(gp + 2) ^ salt));
  asm volatile (".insn i 0x7b, 4, " FR(8) ", %4, 0\n\t"
                MV_F_X " " FR(10) ", %5\n\t"
                MV_X_F " %0, " FR(8) "\n\t"
                MV_X_F " %1, " FR(9) "\n\t"
                MV_X_F " %2, " FR(10) "\n\t"
                MV_X_F " %3, " FR(11)
                : "=&r"(w[0]), "=&r"(w[1]), "=&r"(w[2]), "=&r"(w[3])
                : "r"(ro + gp * 4), "r"(marker)
                : FR(8), FR(9), FR(10), FR(11), "memory");
  errors += (w[0] != (ro_word(gp) ^ salt)) + (w[1] != (ro_word(gp + 1) ^ salt))
          + (w[2] != marker) + (w[3] != (ro_word(gp + 3) ^ salt));
  asm volatile (".insn i 0x7b, 4, " FR(8) ", %4, 0\n\t"
                "fadd.s " FR(10) ", " FR(10) ", " FR(10) "\n\t"
                ".insn i 0x7b, 4, " FR(8) ", %4, 16\n\t"
                MV_X_F " %0, " FR(8) "\n\t"
                MV_X_F " %1, " FR(9) "\n\t"
                MV_X_F " %2, " FR(10) "\n\t"
                MV_X_F " %3, " FR(11)
                : "=&r"(w[0]), "=&r"(w[1]), "=&r"(w[2]), "=&r"(w[3])
                : "r"(ro + gs * 4)
                : FR(8), FR(9), FR(10), FR(11), "memory");
  errors += ro_misses(w, 4, gs + 4, salt);
#endif
#if defined(VX_CFG_EXT_LDST_WIDE_ENABLE) && (VX_CFG_XLEN == 64)
  // Each register a wide load writes holds its word sign-extended (Zfinx),
  // whatever the register held before: a quad over 64-bit junk, then a pair.
  {
    const uint64_t junk = 0x0123456789ABCDEFull ^ lid;
    auto sext = [](uint32_t x) { return (uint64_t)(int64_t)(int32_t)x; };
    uint64_t r[4];
    asm volatile ("mv " FR(8) ", %4\n\t"
                  "mv " FR(9) ", %4\n\t"
                  "mv " FR(10) ", %4\n\t"
                  "mv " FR(11) ", %4\n\t"
                  ".insn i 0x7b, 4, " FR(8) ", %5, 0\n\t"
                  "mv %0, " FR(8) "\n\t"
                  "mv %1, " FR(9) "\n\t"
                  "mv %2, " FR(10) "\n\t"
                  "mv %3, " FR(11)
                  : "=&r"(r[0]), "=&r"(r[1]), "=&r"(r[2]), "=&r"(r[3])
                  : "r"(junk), "r"(ro + gp * 4)
                  : FR(8), FR(9), FR(10), FR(11), "memory");
    for (uint32_t k = 0; k < 4; ++k) {
      errors += (r[k] != sext(ro_word(gp + k) ^ salt));
    }
    asm volatile ("mv " FR(26) ", %2\n\t"
                  "mv " FR(27) ", %2\n\t"
                  ".insn i 0x7b, 3, " FR(26) ", %3, 8\n\t"
                  "mv %1, " FR(27) "\n\t"
                  "mv %0, " FR(26)
                  : "=&r"(r[0]), "=&r"(r[1])
                  : "r"(junk), "r"(ro + gs * 4)
                  : FR(26), FR(27), "memory");
    errors += (r[0] != sext(ro_word(gs + 2) ^ salt));
    errors += (r[1] != sext(ro_word(gs + 3) ^ salt));
  }
#endif
  return errors;
}

// Wide stores into the thread's slot (local or global), then wide loads of
// the same words:
//   - .q at the slot, then on odd lanes (divergent) .q again over it at the
//     -2048 offset limit
//   - .q at a 4- but not 16-byte aligned word, then a scalar store into it
//   - .d at the 2040 offset limit and at a 4- but not 8-byte aligned word
//   - scalar stores between the wide ones
static inline uint32_t check_stores(uintptr_t slot, uint32_t tid, uint32_t lid) {
  auto s = reinterpret_cast<volatile uint32_t*>(slot);
  uint32_t v[16];
  for (uint32_t k = 0; k < 16; ++k) {
    v[k] = wide_word(tid, k);
  }
  uint32_t a[4];
  for (uint32_t k = 0; k < 4; ++k) {
    a[k] = alt_word(tid, k);
  }

  VX_FSW_Q(FR(8), FR(9), FR(10), FR(11), 0, slot, v);
  if (lid & 1) {
    VX_FSW_Q(FR(12), FR(13), FR(14), FR(15), -2048, slot + 2048, a);
  }
  s[4] = v[4];
  VX_FSW_Q(FR(16), FR(17), FR(18), FR(19), 16, slot + 4, v + 5);
  s[7] = alt_word(tid, 7);
  s[9] = v[9];
  VX_FSW_D(FR(20), FR(21), 2040, slot + 40 - 2040, v + 10);
  s[12] = v[12];
  VX_FSW_D(FR(22), FR(23), 0, slot + 52, v + 13);
  s[15] = v[15];

  uint32_t errors = 0;
  uint32_t w[4];
  VX_FLW_Q(FR(24), FR(25), FR(26), FR(27), 0, slot, w);
  for (uint32_t k = 0; k < 4; ++k) {
    errors += (w[k] != slot_word(tid, lid, k));
  }
  VX_FLW_Q_A4(FR(0), FR(1), FR(2), FR(3), 0, slot + 20, w);
  for (uint32_t k = 0; k < 4; ++k) {
    errors += (w[k] != slot_word(tid, lid, 5 + k));
  }
  VX_FLW_D(FR(4), FR(5), 8, slot + 32, w);
  for (uint32_t k = 0; k < 2; ++k) {
    errors += (w[k] != slot_word(tid, lid, 10 + k));
  }
  VX_FLW_D_A4(FR(6), FR(7), 0, slot + 52, w);
  for (uint32_t k = 0; k < 2; ++k) {
    errors += (w[k] != slot_word(tid, lid, 13 + k));
  }
  VX_FLW_Q(FR(28), FR(29), FR(30), FR(31), 32, slot + 16, w);
  for (uint32_t k = 0; k < 4; ++k) {
    errors += (w[k] != slot_word(tid, lid, 12 + k));
  }
  return errors;
}

// The kernel library's wide intrinsics (vx_intrinsics.h) rather than the
// encodings: vx_flw_q/d of the read-only words, then vx_fsw_q/d of the words
// check_stores left in the slot (the same values, so the slot ends unchanged
// and the host checks what they stored) and vx_flw_q/d of them. A kernel built
// for fewer than 64 registers at XLEN 64 moves these words with plain loads
// and stores.
static inline uint32_t check_intrinsics(uintptr_t ro, uintptr_t slot, uint32_t salt, uint32_t tid, uint32_t lid) {
  uint32_t errors = 0;
#ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
  const uint32_t gs = 256 + (lid % 128) * 4;
  uint32_t w[4];
  const vx_float4 lq = vx_flw_q(reinterpret_cast<const void*>(ro + gs * 4));
  for (uint32_t k = 0; k < 4; ++k) {
    w[k] = __builtin_bit_cast(uint32_t, lq[k]);
  }
  errors += ro_misses(w, 4, gs, salt);
  const vx_float2 ld = vx_flw_d<30, 8>(reinterpret_cast<const void*>(ro + gs * 4));
  for (uint32_t k = 0; k < 2; ++k) {
    w[k] = __builtin_bit_cast(uint32_t, ld[k]);
  }
  errors += ro_misses(w, 2, gs + 2, salt);

  vx_float4 sq, sq2;
  vx_float2 sd;
  for (uint32_t k = 0; k < 4; ++k) {
    sq[k] = __builtin_bit_cast(float, slot_word(tid, lid, k));
    sq2[k] = __builtin_bit_cast(float, slot_word(tid, lid, 12 + k));
  }
  for (uint32_t k = 0; k < 2; ++k) {
    sd[k] = __builtin_bit_cast(float, slot_word(tid, lid, 8 + k));
  }
  vx_fsw_q(reinterpret_cast<void*>(slot), sq);
  vx_fsw_d<30, 32>(reinterpret_cast<void*>(slot), sd);
  vx_fsw_q<24, 16>(reinterpret_cast<void*>(slot + 32), sq2);

  const vx_float4 rq = vx_flw_q(reinterpret_cast<const void*>(slot));
  const vx_float2 rd = vx_flw_d<30, 32>(reinterpret_cast<const void*>(slot));
  const vx_float4 rq2 = vx_flw_q<24, 16>(reinterpret_cast<const void*>(slot + 32));
  for (uint32_t k = 0; k < 4; ++k) {
    errors += (__builtin_bit_cast(uint32_t, rq[k]) != slot_word(tid, lid, k));
    errors += (__builtin_bit_cast(uint32_t, rq2[k]) != slot_word(tid, lid, 12 + k));
  }
  for (uint32_t k = 0; k < 2; ++k) {
    errors += (__builtin_bit_cast(uint32_t, rd[k]) != slot_word(tid, lid, 8 + k));
  }
#else
  (void)ro;
  (void)slot;
  (void)salt;
  (void)tid;
  (void)lid;
#endif
  return errors;
}

// A register group at x0 names x0 for each of its registers, as a register
// pair at x0 does: a wide load into it writes nothing, so x1-x3 keep their
// values (the asm puts them back should the load write them), and a wide
// store of it stores zeros. Runs before check_stores, which writes every word
// of the slot.
static inline uint32_t check_x0_group(uintptr_t slot, uintptr_t ro) {
  uint32_t errors = 0;
#ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
  auto s = reinterpret_cast<volatile uint32_t*>(slot);
  for (uint32_t k = 0; k < 8; ++k) {
    s[k] = ~0u;
  }
  uintptr_t t[3], diff;
  // x1 is listed as clobbered so that no operand is placed in it: the
  // compiler may allocate ra
  // clang-format off
  asm volatile ("mv %0, x1\n\t" "mv %1, x2\n\t" "mv %2, x3\n\t"
                ".insn i 0x7b, 4, x0, %4, 0\n\t"
                "xor %0, %0, x1\n\t" "xor x1, x1, %0\n\t" "xor %1, %1, x2\n\t" "xor x2, x2, %1\n\t"
                "xor %2, %2, x3\n\t" "xor x3, x3, %2\n\t"
                "or %3, %0, %1\n\t" "or %3, %3, %2\n\t"
                ".insn s 0x7b, 6, x0, 0(%5)\n\t"
                ".insn s 0x7b, 5, x0, 24(%5)"
                : "=&r"(t[0]), "=&r"(t[1]), "=&r"(t[2]), "=&r"(diff)
                : "r"(ro), "r"(slot)
                : "x1", "memory");
  // clang-format on
  errors += (diff != 0);
  for (uint32_t k = 0; k < 8; ++k) {
    errors += (s[k] != ((k == 4 || k == 5) ? ~0u : 0u));
  }
#else
  (void)slot;
  (void)ro;
#endif
  return errors;
}

// Wide loads from the thread's own stack. With the stack interleave a
// stack word's address is not its memory address: the LSU maps each XLEN-bit
// slot of a wide load on its own, so a pair or quad that is contiguous in the
// thread's frame still reads the thread's words; a divergent branch leaves
// half the passes empty.
static inline uint32_t check_stack(uint32_t tid, uint32_t lid) {
  uint32_t errors = 0;
  volatile uint32_t sbuf[8] __attribute__((aligned(16)));
  for (uint32_t k = 0; k < 8; ++k) {
    sbuf[k] = tid * 8 + k + 1;
  }
  const uintptr_t sp = reinterpret_cast<uintptr_t>(sbuf);
  uint32_t w[4];
  VX_FLW_Q(FR(28), FR(29), FR(30), FR(31), 0, sp, w);
  for (uint32_t k = 0; k < 4; ++k) {
    errors += (w[k] != tid * 8 + k + 1);
  }
  VX_FLW_Q(FR(24), FR(25), FR(26), FR(27), 16, sp, w);
  for (uint32_t k = 0; k < 4; ++k) {
    errors += (w[k] != tid * 8 + k + 5);
  }
  VX_FLW_D(FR(20), FR(21), 8, sp, w);
  for (uint32_t k = 0; k < 2; ++k) {
    errors += (w[k] != tid * 8 + k + 3);
  }
  if (lid & 1) {
    VX_FLW_Q(FR(16), FR(17), FR(18), FR(19), 16, sp, w);
    for (uint32_t k = 0; k < 4; ++k) {
      errors += (w[k] != tid * 8 + k + 5);
    }
  }
  return errors;
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto lmem = reinterpret_cast<volatile uint32_t*>(__local_mem());
  auto err  = reinterpret_cast<uint32_t*>(arg->err_addr);
  auto dump = reinterpret_cast<uint32_t*>(arg->dump_addr);
  const uint32_t lid   = threadIdx.x;
  const uint32_t bsize = blockDim.x;
  const uint32_t tid   = blockIdx.x * bsize + lid;
  const uint32_t words = arg->lmem_words;

  if (tid == 0) {
  #ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
    *reinterpret_cast<uint32_t*>(arg->wide_addr) = 1;
  #else
    *reinterpret_cast<uint32_t*>(arg->wide_addr) = 0;
  #endif
  }

  for (uint32_t i = lid; i < RO_WORDS; i += bsize) {
    lmem[i] = ro_word(i);
  }
  __syncthreads();

  const uintptr_t lmem_ro = reinterpret_cast<uintptr_t>(lmem);
  const uintptr_t lmem_slot = lmem_ro + (RO_WORDS + lid * SLOT_WORDS) * 4;
  const uintptr_t glob_slot = static_cast<uintptr_t>(arg->dst_addr) + tid * SLOT_WORDS * 4;

  uint32_t errors = 0;
  errors += check_loads(lmem_ro, 0, lid);
  errors += check_loads(static_cast<uintptr_t>(arg->src_addr), GLOBAL_SALT, lid);
  errors += check_x0_group(lmem_slot, lmem_ro);
  errors += check_x0_group(glob_slot, lmem_ro);
  errors += check_stores(lmem_slot, tid, lid);
  errors += check_stores(glob_slot, tid, lid);
  errors += check_intrinsics(lmem_ro, lmem_slot, 0, tid, lid);
  errors += check_intrinsics(static_cast<uintptr_t>(arg->src_addr), glob_slot, GLOBAL_SALT, tid, lid);
  errors += check_stack(tid, lid);
  err[tid] = errors;

  __syncthreads();
  for (uint32_t i = lid; i < words; i += bsize) {
    dump[blockIdx.x * words + i] = lmem[i];
  }
}
