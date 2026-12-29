# See LICENSE for license details.

#*****************************************************************************
# move_d.S
#-----------------------------------------------------------------------------
#
# Zdinx: fsgnj.d, fsgnjn.d and fsgnjx.d on x registers (rv64ud/move.S's
# double-precision cases; its single-precision cases test NaN-boxing, which
# Zdinx does not have).
#

#include "riscv_test.h"
#include "test_macros.h"

RVTEST_RV64UF
RVTEST_CODE_BEGIN

#define TEST_FSGNJD(n, insn, new_sign, rs1_sign, rs2_sign) \
  TEST_CASE(n, a0, 0x123456789abcdef0 | (-(new_sign) << 63), \
    li a1, ((rs1_sign) << 63) | 0x123456789abcdef0; \
    li a2, -(rs2_sign); \
    insn a0, a1, a2)

  TEST_FSGNJD(10, fsgnj.d, 0, 0, 0)
  TEST_FSGNJD(11, fsgnj.d, 1, 0, 1)
  TEST_FSGNJD(12, fsgnj.d, 0, 1, 0)
  TEST_FSGNJD(13, fsgnj.d, 1, 1, 1)

  TEST_FSGNJD(20, fsgnjn.d, 1, 0, 0)
  TEST_FSGNJD(21, fsgnjn.d, 0, 0, 1)
  TEST_FSGNJD(22, fsgnjn.d, 1, 1, 0)
  TEST_FSGNJD(23, fsgnjn.d, 0, 1, 1)

  TEST_FSGNJD(30, fsgnjx.d, 0, 0, 0)
  TEST_FSGNJD(31, fsgnjx.d, 1, 0, 1)
  TEST_FSGNJD(32, fsgnjx.d, 1, 1, 0)
  TEST_FSGNJD(33, fsgnjx.d, 0, 1, 1)

  # A single-precision result is sign-extended; its operands' upper bits
  # are ignored (no NaN-boxing under Zdinx).
  TEST_CASE(40, a0, 0x0000000012345678, li a1, 0x7ffffffe12345678; li a2, 0; fsgnj.s a0, a1, a2)
  TEST_CASE(41, a0, 0xffffffff92345678, li a1, 0x0000000012345678; li a2, 0x80000000; fsgnj.s a0, a1, a2)
  TEST_CASE(42, a0, 0xffffffffffc00000, li a1, 0x123456787fc00000; li a2, 0x7fffffff; fsgnjn.s a0, a1, a2)

  TEST_PASSFAIL

RVTEST_CODE_END

  .data
RVTEST_DATA_BEGIN

  TEST_DATA

RVTEST_DATA_END
