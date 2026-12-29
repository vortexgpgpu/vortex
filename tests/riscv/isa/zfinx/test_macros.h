// Zfinx/Zdinx/Zhinxmin variants of the riscv-tests floating-point macros.
//
// The upstream rv*uf/rv64ud tests load their operands into f registers and
// move results out with fmv.x.*, neither of which exists without F. This
// header takes the upstream test_macros.h (#include_next) and redefines only
// the floating-point macros, so the upstream test bodies run unchanged with
// their operands and results in x registers: operands in t3, t4, t5, the
// result in t6.
//
// Narrower values follow the Zfinx rules: an operation ignores the operand
// bits above its format's width and sign-extends a narrower result to XLEN.
// The single (on RV64) and half operands therefore arrive with their upper
// bits set to a pattern that is not their sign extension, and every result
// is compared over the whole register against the sign-extended expectation.

#include_next "test_macros.h"

// Upper bits for a narrower operand: not the sign extension of any value.
#if __riscv_xlen == 64
#define ZFINX_UPPER_S(reg) \
  li t2, 0x5a5a5a5a00000000; \
  slli reg, reg, 32; srli reg, reg, 32; \
  or reg, reg, t2
#else
#define ZFINX_UPPER_S(reg)
#endif
#define ZFINX_UPPER_H(reg) \
  li t2, -0x5a5b0000; \
  slli reg, reg, __riscv_xlen - 16; srli reg, reg, __riscv_xlen - 16; \
  or reg, reg, t2

#undef TEST_FP_OP_H_INTERNAL
#define TEST_FP_OP_H_INTERNAL( testnum, flags, result, val1, val2, val3, code... ) \
test_ ## testnum: \
  li  TESTNUM, testnum; \
  la  a0, test_ ## testnum ## _data ;\
  lh  t3, 0(a0); ZFINX_UPPER_H(t3); \
  lh  t4, 2(a0); ZFINX_UPPER_H(t4); \
  lh  t5, 4(a0); ZFINX_UPPER_H(t5); \
  lh  a3, 6(a0); \
  code; \
  fsflags a1, x0; \
  li a2, flags; \
  bne a0, a3, fail; \
  bne a1, a2, fail; \
  .pushsection .data; \
  .align 1; \
  test_ ## testnum ## _data: \
  .val1; \
  .val2; \
  .val3; \
  .result; \
  .popsection

#undef TEST_FP_OP_S_INTERNAL
#define TEST_FP_OP_S_INTERNAL( testnum, flags, result, val1, val2, val3, code... ) \
test_ ## testnum: \
  li  TESTNUM, testnum; \
  la  a0, test_ ## testnum ## _data ;\
  lw  t3, 0(a0); ZFINX_UPPER_S(t3); \
  lw  t4, 4(a0); ZFINX_UPPER_S(t4); \
  lw  t5, 8(a0); ZFINX_UPPER_S(t5); \
  lw  a3, 12(a0); \
  code; \
  fsflags a1, x0; \
  li a2, flags; \
  bne a0, a3, fail; \
  bne a1, a2, fail; \
  .pushsection .data; \
  .align 2; \
  test_ ## testnum ## _data: \
  .val1; \
  .val2; \
  .val3; \
  .result; \
  .popsection

// Zdinx keeps a double in one x register: RV64 only (RV32 would need
// register pairs, which Vortex does not build).
#undef TEST_FP_OP_D_INTERNAL
#define TEST_FP_OP_D_INTERNAL( testnum, flags, result, val1, val2, val3, code... ) \
test_ ## testnum: \
  li  TESTNUM, testnum; \
  la  a0, test_ ## testnum ## _data ;\
  ld  t3, 0(a0); \
  ld  t4, 8(a0); \
  ld  t5, 16(a0); \
  ld  a3, 24(a0); \
  code; \
  fsflags a1, x0; \
  li a2, flags; \
  bne a0, a3, fail; \
  bne a1, a2, fail; \
  .pushsection .data; \
  .align 3; \
  test_ ## testnum ## _data: \
  .val1; \
  .val2; \
  .val3; \
  .result; \
  .popsection

#undef TEST_FCVT_S_D
#define TEST_FCVT_S_D( testnum, result, val1 ) \
  TEST_FP_OP_D_INTERNAL( testnum, 0, double result, double val1, double 0, double 0, \
                    fcvt.s.d t6, t3; fcvt.d.s t6, t6; mv a0, t6)

#undef TEST_FCVT_D_S
#define TEST_FCVT_D_S( testnum, result, val1 ) \
  TEST_FP_OP_S_INTERNAL( testnum, 0, float result, float val1, float 0, float 0, \
                    fcvt.d.s t6, t3; fcvt.s.d t6, t6; mv a0, t6)

#undef TEST_FCVT_H_S
#define TEST_FCVT_H_S( testnum, result, val1 ) \
  TEST_FP_OP_H_INTERNAL( testnum, 0, float16 result, float16 val1, float16 0, float16 0, \
                    fcvt.s.h t6, t3; fcvt.h.s t6, t6; mv a0, t6)

#undef TEST_FCVT_H_D
#define TEST_FCVT_H_D( testnum, result, val1 ) \
  TEST_FP_OP_H_INTERNAL( testnum, 0, float16 result, float16 val1, float16 0, float16 0, \
                    fcvt.d.h t6, t3; fcvt.h.d t6, t6; mv a0, t6)

#undef TEST_FP_OP1_S
#define TEST_FP_OP1_S( testnum, inst, flags, result, val1 ) \
  TEST_FP_OP_S_INTERNAL( testnum, flags, float result, float val1, float 0, float 0, \
                    inst t6, t3; mv a0, t6)

#undef TEST_FP_OP1_D
#define TEST_FP_OP1_D( testnum, inst, flags, result, val1 ) \
  TEST_FP_OP_D_INTERNAL( testnum, flags, double result, double val1, double 0, double 0, \
                    inst t6, t3; mv a0, t6)

#undef TEST_FP_OP1_S_DWORD_RESULT
#define TEST_FP_OP1_S_DWORD_RESULT( testnum, inst, flags, result, val1 ) \
  TEST_FP_OP_S_INTERNAL( testnum, flags, dword result, float val1, float 0, float 0, \
                    inst t6, t3; mv a0, t6)

#undef TEST_FP_OP1_D_DWORD_RESULT
#define TEST_FP_OP1_D_DWORD_RESULT( testnum, inst, flags, result, val1 ) \
  TEST_FP_OP_D_INTERNAL( testnum, flags, dword result, double val1, double 0, double 0, \
                    inst t6, t3; mv a0, t6)

#undef TEST_FP_OP2_S
#define TEST_FP_OP2_S( testnum, inst, flags, result, val1, val2 ) \
  TEST_FP_OP_S_INTERNAL( testnum, flags, float result, float val1, float val2, float 0, \
                    inst t6, t3, t4; mv a0, t6)

#undef TEST_FP_OP2_S_HEX
#define TEST_FP_OP2_S_HEX( testnum, inst, flags, result, val1, val2 ) \
  TEST_FP_OP_S_INTERNAL( testnum, flags, word result, word val1, word val2, float 0, \
                    inst t6, t3, t4; mv a0, t6)

#undef TEST_FP_OP2_D
#define TEST_FP_OP2_D( testnum, inst, flags, result, val1, val2 ) \
  TEST_FP_OP_D_INTERNAL( testnum, flags, double result, double val1, double val2, double 0, \
                    inst t6, t3, t4; mv a0, t6)

#undef TEST_FP_OP2_D_HEX
#define TEST_FP_OP2_D_HEX( testnum, inst, flags, result, val1, val2 ) \
  TEST_FP_OP_D_INTERNAL( testnum, flags, dword result, dword val1, dword val2, double 0, \
                    inst t6, t3, t4; mv a0, t6)

#undef TEST_FP_OP3_S
#define TEST_FP_OP3_S( testnum, inst, flags, result, val1, val2, val3 ) \
  TEST_FP_OP_S_INTERNAL( testnum, flags, float result, float val1, float val2, float val3, \
                    inst t6, t3, t4, t5; mv a0, t6)

#undef TEST_FP_OP3_D
#define TEST_FP_OP3_D( testnum, inst, flags, result, val1, val2, val3 ) \
  TEST_FP_OP_D_INTERNAL( testnum, flags, double result, double val1, double val2, double val3, \
                    inst t6, t3, t4, t5; mv a0, t6)

#undef TEST_FP_INT_OP_S
#define TEST_FP_INT_OP_S( testnum, inst, flags, result, val1, rm ) \
  TEST_FP_OP_S_INTERNAL( testnum, flags, word result, float val1, float 0, float 0, \
                    inst a0, t3, rm)

#undef TEST_FP_INT_OP_D
#define TEST_FP_INT_OP_D( testnum, inst, flags, result, val1, rm ) \
  TEST_FP_OP_D_INTERNAL( testnum, flags, dword result, double val1, double 0, double 0, \
                    inst a0, t3, rm)

#undef TEST_FP_CMP_OP_S
#define TEST_FP_CMP_OP_S( testnum, inst, flags, result, val1, val2 ) \
  TEST_FP_OP_S_INTERNAL( testnum, flags, word result, float val1, float val2, float 0, \
                    inst a0, t3, t4)

#undef TEST_FP_CMP_OP_S_HEX
#define TEST_FP_CMP_OP_S_HEX( testnum, inst, flags, result, val1, val2 ) \
  TEST_FP_OP_S_INTERNAL( testnum, flags, word result, word val1, word val2, float 0, \
                    inst a0, t3, t4)

#undef TEST_FP_CMP_OP_D
#define TEST_FP_CMP_OP_D( testnum, inst, flags, result, val1, val2 ) \
  TEST_FP_OP_D_INTERNAL( testnum, flags, dword result, double val1, double val2, double 0, \
                    inst a0, t3, t4)

#undef TEST_FP_CMP_OP_D_HEX
#define TEST_FP_CMP_OP_D_HEX( testnum, inst, flags, result, val1, val2 ) \
  TEST_FP_OP_D_INTERNAL( testnum, flags, dword result, dword val1, dword val2, double 0, \
                    inst a0, t3, t4)

// li zero-extends a single's bit pattern on RV64: upper bits that fclass.s
// must ignore.
#undef TEST_FCLASS_S
#define TEST_FCLASS_S(testnum, correct, input) \
  TEST_CASE(testnum, a0, correct, li a0, input; fclass.s a0, a0)

#undef TEST_FCLASS_D
#define TEST_FCLASS_D(testnum, correct, input) \
  TEST_CASE(testnum, a0, correct, li a0, input; fclass.d a0, a0)

#undef TEST_INT_FP_OP_S
#define TEST_INT_FP_OP_S( testnum, inst, result, val1 ) \
test_ ## testnum: \
  li  TESTNUM, testnum; \
  la  a0, test_ ## testnum ## _data ;\
  lw  a3, 0(a0); \
  li  a0, val1; \
  inst t6, a0; \
  fsflags x0; \
  mv  a0, t6; \
  bne a0, a3, fail; \
  .pushsection .data; \
  .align 2; \
  test_ ## testnum ## _data: \
  .float result; \
  .popsection

#undef TEST_INT_FP_OP_D
#define TEST_INT_FP_OP_D( testnum, inst, result, val1 ) \
test_ ## testnum: \
  li  TESTNUM, testnum; \
  la  a0, test_ ## testnum ## _data ;\
  ld  a3, 0(a0); \
  li  a0, val1; \
  inst t6, a0; \
  fsflags x0; \
  mv  a0, t6; \
  bne a0, a3, fail; \
  .pushsection .data; \
  .align 3; \
  test_ ## testnum ## _data: \
  .double result; \
  .popsection
