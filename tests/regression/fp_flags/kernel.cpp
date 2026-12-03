#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

#define FOP_S(insn, r, a, b) __asm__ volatile(insn " %0, %1, %2" : "=f"(r) : "f"(a), "f"(b))
#define FCMP(insn, r, a, b)  __asm__ volatile(insn " %0, %1, %2" : "=r"(r) : "f"(a), "f"(b))

static inline __attribute__((always_inline)) float mv_w_x(uint64_t x) {
  float f;
  __asm__ volatile("fmv.w.x %0, %1" : "=f"(f) : "r"((long)x));
  return f;
}

static inline __attribute__((always_inline)) uint64_t mv_x_w(float f) {
  long r;
  __asm__ volatile("fmv.x.w %0, %1" : "=r"(r) : "f"(f));
  return (uint32_t)r;
}

#if __riscv_xlen == 64
// A single-precision op on raw 64-bit register values, result read in full.
#define FOP_S_RAW(insn, r, a, b) __asm__ volatile( \
    "fmv.d.x ft0, %1\n\tfmv.d.x ft1, %2\n\t" insn " ft2, ft0, ft1\n\tfmv.x.d %0, ft2" \
    : "=r"(r) : "r"(a), "r"(b) : "ft0", "ft1", "ft2")
#define FCMP_S_RAW(insn, r, a, b) __asm__ volatile( \
    "fmv.d.x ft0, %1\n\tfmv.d.x ft1, %2\n\t" insn " %0, ft0, ft1" \
    : "=r"(r) : "r"(a), "r"(b) : "ft0", "ft1")

static uint64_t run_raw(uint32_t op, uint64_t a, uint64_t b) {
  uint64_t r = 0;
  switch (op) {
  case FF_OP_FSGNJ:  FOP_S_RAW("fsgnj.s", r, a, b);  break;
  case FF_OP_FSGNJN: FOP_S_RAW("fsgnjn.s", r, a, b); break;
  case FF_OP_FSGNJX: FOP_S_RAW("fsgnjx.s", r, a, b); break;
  case FF_OP_FMIN:   FOP_S_RAW("fmin.s", r, a, b);   break;
  case FF_OP_FMAX:   FOP_S_RAW("fmax.s", r, a, b);   break;
  case FF_OP_FEQ:    FCMP_S_RAW("feq.s", r, a, b);   break;
  case FF_OP_FLT:    FCMP_S_RAW("flt.s", r, a, b);   break;
  case FF_OP_FLE:    FCMP_S_RAW("fle.s", r, a, b);   break;
  default: break;
  }
  return r;
}

static inline __attribute__((always_inline)) double mv_d_x(uint64_t x) {
  double d;
  __asm__ volatile("fmv.d.x %0, %1" : "=f"(d) : "r"(x));
  return d;
}

static inline __attribute__((always_inline)) uint64_t mv_x_d(double d) {
  uint64_t r;
  __asm__ volatile("fmv.x.d %0, %1" : "=r"(r) : "f"(d));
  return r;
}
#endif

static void run_case(const kernel_arg_t* arg, uint32_t i) {
  auto src = reinterpret_cast<const ff_case_t*>(arg->src_addr);
  auto dst = reinterpret_cast<ff_out_t*>(arg->dst_addr);
  uint32_t op = src[i].op;
  float fa = mv_w_x(src[i].a);
  float fb = mv_w_x(src[i].b);
  float fr = 0;
  long cmp = 0;
  uint64_t res = 0;
  long fflags;
#if __riscv_xlen == 64
  if (src[i].raw) {
    __asm__ volatile("csrw fflags, zero");
    res = run_raw(op, src[i].a, src[i].b);
    __asm__ volatile("csrr %0, fflags" : "=r"(fflags));
    dst[i].result = res;
    dst[i].fflags = (uint32_t)fflags;
    return;
  }
#endif
  __asm__ volatile("csrw fflags, zero");
  switch (op) {
  case FF_OP_FSGNJ:  FOP_S("fsgnj.s", fr, fa, fb);  res = mv_x_w(fr); break;
  case FF_OP_FSGNJN: FOP_S("fsgnjn.s", fr, fa, fb); res = mv_x_w(fr); break;
  case FF_OP_FSGNJX: FOP_S("fsgnjx.s", fr, fa, fb); res = mv_x_w(fr); break;
  case FF_OP_FMIN:   FOP_S("fmin.s", fr, fa, fb);   res = mv_x_w(fr); break;
  case FF_OP_FMAX:   FOP_S("fmax.s", fr, fa, fb);   res = mv_x_w(fr); break;
  case FF_OP_FEQ:    FCMP("feq.s", cmp, fa, fb);    res = cmp; break;
  case FF_OP_FLT:    FCMP("flt.s", cmp, fa, fb);    res = cmp; break;
  case FF_OP_FLE:    FCMP("fle.s", cmp, fa, fb);    res = cmp; break;
  case FF_OP_OVERLAP_FMA: {
    float one = mv_w_x(0x3f800000);   // 1.0f
    float tiny = mv_w_x(0x2f800000);  // 2^-32 (inexact when added to 1.0)
    float zero = mv_w_x(0x00000000);  // 0.0f
    float inf = mv_w_x(0x7f800000);   // +inf
    float huge = mv_w_x(0x7f7fffff);  // FLT_MAX (overflows when * 2)
    float two = mv_w_x(0x40000000);   // 2.0f
    float r0, r1, r2, r3, r4;
    long f1 = 0, f2 = 0;
    __asm__ volatile(
        "fmadd.s %0, %4, %4, %5, rne\n\t"   // NX (0x01)
        "fmadd.s %1, %6, %7, %4, rne\n\t"   // NV (0x10): 0 * inf + 1
        "fmadd.s %2, %8, %9, %4, rne\n\t"   // OF|NX (0x05): FLT_MAX * 2 + 1
        "fmadd.s %3, %4, %9, %9, rne\n\t"   // exact (0x00): 1 * 2 + 2
        "csrr %10, fflags\n\t"
        : "=&f"(r0), "=&f"(r1), "=&f"(r2), "=&f"(r3),
          "+f"(one), "+f"(tiny), "+f"(zero), "+f"(inf), "+f"(huge), "+f"(two),
          "=r"(f1));
    __asm__ volatile(
        "csrw fflags, zero\n\t"
        "fmadd.s %0, %1, %1, %2, rne\n\t"   // NX (0x01) after clear
        : "=f"(r4) : "f"(one), "f"(tiny));
    __asm__ volatile("csrr %0, fflags" : "=r"(f2));
    // Heterogeneous-latency overlap: an FMA-latency fmul.s (OF|NX=0x05)
    // followed by a 2-cycle flt.s (NV=0x10) that finishes first, before csrr
    // fflags.
    float qnan = mv_w_x(0x7fc00000);
    float q0;
    long lt = 0, f3 = 0;
    __asm__ volatile(
        "csrw fflags, zero\n\t"
        "fmul.s %0, %2, %3, rne\n\t"       // OF|NX (0x05): FLT_MAX * 2
        "flt.s %1, %4, %5\n\t"             // NV (0x10): ordered compare with a NaN
        "csrr %6, fflags\n\t"
        : "=&f"(q0), "=&r"(lt), "+f"(huge), "+f"(two), "+f"(one), "+f"(qnan), "=r"(f3));
    (void)r0; (void)r1; (void)r2; (void)r3; (void)r4; (void)q0; (void)lt;
    res = ((uint32_t)f1 << 16) | ((uint32_t)f2 << 8) | (uint32_t)f3;
    dst[i].result = res;
    dst[i].fflags = (uint32_t)f3;
    return;
  }
  case FF_OP_FRM_WAR: {
    // A divider slower than the warp's issue (the D-enabled one) backs the
    // divides up in the FPU, so the dynamic-rounding fadd still waits at its
    // input when the younger csrwi frm executes. The fadd must round with the
    // frm in effect when it issued (RNE), not RTZ. The result is read before
    // frm is restored, so a late restore cannot mask a late read.
    float one = mv_w_x(0x3f800000);   // 1.0f
    float three = mv_w_x(0x40400000); // 3.0f
    float frac = mv_w_x(0x33c00000);  // 1.5 * 2^-24: RNE rounds up, RTZ down
    float q0, q1, q2, q3, q4, q5, r;
    long bits = 0;
    __asm__ volatile(
        "csrwi frm, 0\n\t"
        "fdiv.s %0, %8, %9, rne\n\t"
        "fdiv.s %1, %8, %9, rne\n\t"
        "fdiv.s %2, %8, %9, rne\n\t"
        "fdiv.s %3, %8, %9, rne\n\t"
        "fdiv.s %4, %8, %9, rne\n\t"
        "fdiv.s %5, %8, %9, rne\n\t"
        "fadd.s %6, %8, %10, dyn\n\t"
        "csrwi frm, 1\n\t"
        "fmv.x.w %7, %6\n\t"
        "csrwi frm, 0\n\t"
        : "=&f"(q0), "=&f"(q1), "=&f"(q2), "=&f"(q3), "=&f"(q4), "=&f"(q5), "=&f"(r), "=&r"(bits)
        : "f"(one), "f"(three), "f"(frac));
    (void)q0; (void)q1; (void)q2; (void)q3; (void)q4; (void)q5;
    res = (uint32_t)bits;
  } break;
  case FF_OP_FCVT_WU: {
    // The integer result is XLEN wide: on RV64 a W result is sign-extended.
    long r;
    __asm__ volatile("csrw frm, %2\n\tfcvt.wu.s %0, %1, dyn\n\tcsrwi frm, 0"
                     : "=r"(r) : "f"(fa), "r"((long)src[i].rm));
    res = (unsigned long)r;
  } break;
  case FF_OP_FCVT_W: {
    long r;
    __asm__ volatile("csrw frm, %2\n\tfcvt.w.s %0, %1, dyn\n\tcsrwi frm, 0"
                     : "=r"(r) : "f"(fa), "r"((long)src[i].rm));
    res = (unsigned long)r;
  } break;
  case FF_OP_FMADD:
  case FF_OP_FMSUB:
  case FF_OP_FNMSUB:
  case FF_OP_FNMADD: {
    float fc = mv_w_x(src[i].c);
    long rm = src[i].rm;
    __asm__ volatile("csrw frm, %0" :: "r"(rm));
    switch (op) {
    case FF_OP_FMADD:  __asm__ volatile("fmadd.s %0, %1, %2, %3, dyn"  : "=f"(fr) : "f"(fa), "f"(fb), "f"(fc)); break;
    case FF_OP_FMSUB:  __asm__ volatile("fmsub.s %0, %1, %2, %3, dyn"  : "=f"(fr) : "f"(fa), "f"(fb), "f"(fc)); break;
    case FF_OP_FNMSUB: __asm__ volatile("fnmsub.s %0, %1, %2, %3, dyn" : "=f"(fr) : "f"(fa), "f"(fb), "f"(fc)); break;
    default:           __asm__ volatile("fnmadd.s %0, %1, %2, %3, dyn" : "=f"(fr) : "f"(fa), "f"(fb), "f"(fc)); break;
    }
    res = mv_x_w(fr);
    __asm__ volatile("csrwi frm, 0");
  } break;
  case FF_OP_FMUL:
  case FF_OP_FDIV: {
    long rm = src[i].rm;
    __asm__ volatile("csrw frm, %0" :: "r"(rm));
    if (op == FF_OP_FMUL) {
      __asm__ volatile("fmul.s %0, %1, %2, dyn" : "=f"(fr) : "f"(fa), "f"(fb));
    } else {
      __asm__ volatile("fdiv.s %0, %1, %2, dyn" : "=f"(fr) : "f"(fa), "f"(fb));
    }
    res = mv_x_w(fr);
    __asm__ volatile("csrwi frm, 0");
  } break;
#if __riscv_xlen == 64
  case FF_OP_FCVT_L: {
    long r;
    __asm__ volatile("csrw frm, %2\n\tfcvt.l.s %0, %1, dyn\n\tcsrwi frm, 0"
                     : "=r"(r) : "f"(fa), "r"((long)src[i].rm));
    res = (unsigned long)r;
  } break;
  default: {
    double da = mv_d_x(src[i].a);
    double db = mv_d_x(src[i].b);
    double dr = 0;
    switch (op - FF_NUM_OPS) {
    case FF_OP_FSGNJ:  FOP_S("fsgnj.d", dr, da, db);  res = mv_x_d(dr); break;
    case FF_OP_FSGNJN: FOP_S("fsgnjn.d", dr, da, db); res = mv_x_d(dr); break;
    case FF_OP_FSGNJX: FOP_S("fsgnjx.d", dr, da, db); res = mv_x_d(dr); break;
    case FF_OP_FMIN:   FOP_S("fmin.d", dr, da, db);   res = mv_x_d(dr); break;
    case FF_OP_FMAX:   FOP_S("fmax.d", dr, da, db);   res = mv_x_d(dr); break;
    case FF_OP_FEQ:    FCMP("feq.d", cmp, da, db);    res = cmp; break;
    case FF_OP_FLT:    FCMP("flt.d", cmp, da, db);    res = cmp; break;
    case FF_OP_FLE:    FCMP("fle.d", cmp, da, db);    res = cmp; break;
    case FF_OP_FCVT_WU: {
      long r;
      __asm__ volatile("csrw frm, %2\n\tfcvt.wu.d %0, %1, dyn\n\tcsrwi frm, 0"
                       : "=r"(r) : "f"(da), "r"((long)src[i].rm));
      res = (unsigned long)r;
    } break;
    case FF_OP_FCVT_W: {
      long r;
      __asm__ volatile("csrw frm, %2\n\tfcvt.w.d %0, %1, dyn\n\tcsrwi frm, 0"
                       : "=r"(r) : "f"(da), "r"((long)src[i].rm));
      res = (unsigned long)r;
    } break;
    case FF_OP_FCVT_L: {
      long r;
      __asm__ volatile("csrw frm, %2\n\tfcvt.l.d %0, %1, dyn\n\tcsrwi frm, 0"
                       : "=r"(r) : "f"(da), "r"((long)src[i].rm));
      res = (unsigned long)r;
    } break;
    default: break;
    }
  } break;
#else
  default: break;
#endif
  }
  __asm__ volatile("csrr %0, fflags" : "=r"(fflags));
  dst[i].result = res;
  dst[i].fflags = (uint32_t)fflags;
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  // fflags is shared by the warp: run one lane at a time so each case sees only its own flags.
  int nt = vx_num_threads();
  for (int l = 0; l < nt; ++l) {
    if (vx_thread_id() == l && i < arg->count) {
      run_case(arg, i);
    }
  }
}
