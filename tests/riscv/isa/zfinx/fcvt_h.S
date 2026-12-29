# See LICENSE for license details.

#*****************************************************************************
# fcvt_h.S
#-----------------------------------------------------------------------------
#
# Zhinxmin: fcvt.s.h, fcvt.h.s and, with Zdinx, fcvt.d.h and fcvt.h.d on x
# registers. A half operand is the low 16 bits of its register (the upper bits
# arrive set to a pattern the conversion must ignore), and a half result is
# sign-extended to XLEN. Values, rounding and fflags follow IEEE 754 with the
# default round-to-nearest-even.
#

#include "riscv_test.h"
#include "test_macros.h"

#if __riscv_xlen == 32
#undef RVTEST_RV64UF
#define RVTEST_RV64UF RVTEST_RV32UF
#endif

#define TEST_ZH_CVT( testnum, inst, flags, ldop, upper, opdir, opval, ldres, resdir, resval ) \
test_ ## testnum: \
  li  TESTNUM, testnum; \
  la  a0, test_ ## testnum ## _data; \
  ldop t3, 0(a0); upper(t3); \
  ldres a3, 8(a0); \
  inst t6, t3; \
  fsflags a1, x0; \
  li  a2, flags; \
  mv  a0, t6; \
  bne a0, a3, fail; \
  bne a1, a2, fail; \
  .pushsection .data; \
  .align 3; \
  test_ ## testnum ## _data: \
  opdir opval; \
  .align 3; \
  resdir resval; \
  .popsection

#define ZH_NONE(reg)

// half -> single: exact; a signaling NaN raises NV.
#define TEST_CVT_S_H( n, flags, res, op ) \
  TEST_ZH_CVT( n, fcvt.s.h, flags, lh, ZFINX_UPPER_H, .half, op, lw, .word, res )
// single -> half, sign-extended.
#define TEST_CVT_H_S( n, flags, res, op ) \
  TEST_ZH_CVT( n, fcvt.h.s, flags, lw, ZFINX_UPPER_S, .word, op, lh, .half, res )
#define TEST_CVT_D_H( n, flags, res, op ) \
  TEST_ZH_CVT( n, fcvt.d.h, flags, lh, ZFINX_UPPER_H, .half, op, ld, .dword, res )
#define TEST_CVT_H_D( n, flags, res, op ) \
  TEST_ZH_CVT( n, fcvt.h.d, flags, ld, ZH_NONE, .dword, op, lh, .half, res )

RVTEST_RV64UF
RVTEST_CODE_BEGIN

  TEST_CVT_S_H( 2, 0x00, 0x3f800000, 0x3c00)   #  1.0
  TEST_CVT_S_H( 3, 0x00, 0xbfc00000, 0xbe00)   # -1.5
  TEST_CVT_S_H( 4, 0x00, 0x477fe000, 0x7bff)   #  65504, the largest half
  TEST_CVT_S_H( 5, 0x00, 0x33800000, 0x0001)   #  2^-24, the smallest subnormal
  TEST_CVT_S_H( 6, 0x00, 0x80000000, 0x8000)   # -0
  TEST_CVT_S_H( 7, 0x00, 0xff800000, 0xfc00)   # -inf
  TEST_CVT_S_H( 8, 0x00, 0x7fc00000, 0x7e00)   #  qNaN
  TEST_CVT_S_H( 9, 0x10, 0x7fc00000, 0x7c01)   #  sNaN: NV, canonical NaN

  TEST_CVT_H_S(12, 0x00, 0x3c00, 0x3f800000)   #  1.0
  TEST_CVT_H_S(13, 0x00, 0xbe00, 0xbfc00000)   # -1.5, sign-extended
  TEST_CVT_H_S(14, 0x01, 0x7bff, 0x477fef00)   #  65519 rounds down: NX
  TEST_CVT_H_S(15, 0x05, 0x7c00, 0x477ff000)   #  65520 overflows: OF NX
  TEST_CVT_H_S(16, 0x00, 0x0001, 0x33800000)   #  2^-24, exact subnormal
  TEST_CVT_H_S(17, 0x03, 0x0000, 0x322bcc77)   #  1e-8 underflows to 0: UF NX
  TEST_CVT_H_S(18, 0x00, 0xfc00, 0xff800000)   # -inf
  TEST_CVT_H_S(19, 0x00, 0x7e00, 0x7fc00000)   #  qNaN
  TEST_CVT_H_S(20, 0x10, 0x7e00, 0x7f800001)   #  sNaN: NV, canonical NaN

#ifdef __riscv_zdinx
  TEST_CVT_D_H(22, 0x00, 0xbff8000000000000, 0xbe00)   # -1.5
  TEST_CVT_D_H(23, 0x00, 0x3e70000000000000, 0x0001)   #  2^-24
  TEST_CVT_D_H(24, 0x10, 0x7ff8000000000000, 0x7c01)   #  sNaN: NV

  TEST_CVT_H_D(26, 0x00, 0x3c00, 0x3ff0000000000000)   #  1.0
  TEST_CVT_H_D(27, 0x00, 0xbe00, 0xbff8000000000000)   # -1.5, sign-extended
  TEST_CVT_H_D(28, 0x05, 0x7c00, 0x40effe0000000000)   #  65520 overflows: OF NX
  TEST_CVT_H_D(29, 0x10, 0x7e00, 0x7ff0000000000001)   #  sNaN: NV
#endif

  TEST_PASSFAIL

RVTEST_CODE_END

  .data
RVTEST_DATA_BEGIN

  TEST_DATA

RVTEST_DATA_END
