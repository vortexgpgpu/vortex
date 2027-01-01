#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// Sign-injection, min/max, compare and conversion ops, single then double
// precision.
enum {
  FF_OP_FSGNJ = 0,
  FF_OP_FSGNJN,
  FF_OP_FSGNJX,
  FF_OP_FMIN,
  FF_OP_FMAX,
  FF_OP_FEQ,
  FF_OP_FLT,
  FF_OP_FLE,
  FF_OP_OVERLAP_FMA,
  FF_OP_FRM_WAR,
  FF_OP_FCVT_WU,
  FF_OP_FCVT_W,
  FF_OP_FCVT_L,
  FF_OP_FMADD,
  FF_OP_FMSUB,
  FF_OP_FNMSUB,
  FF_OP_FNMADD,
  FF_OP_FMUL,
  FF_OP_FDIV,
  FF_NUM_OPS,
};

#define FF_OP_D(op) ((op) + FF_NUM_OPS)

// raw: 64-bit FP registers only; a single-precision op reads its operands as
// the raw 64-bit register values, which may be improperly NaN-boxed, and the
// result is checked in full, boxing included.
// rm: the rounding mode a conversion or FMA runs with (written to frm, op uses
// dyn). c: the FMA addend.
typedef struct {
  uint32_t op;
  uint32_t raw;
  uint64_t a;
  uint64_t b;
  uint32_t rm;
  uint32_t pad;
  uint64_t c;
} ff_case_t;

typedef struct {
  uint64_t result;
  uint32_t fflags;
  uint32_t pad;
} ff_out_t;

// The read_war launch writes one uint32_t per thread, each in its own cache
// line, so that the stores of a warp do not merge.
#define FF_WAR_STRIDE 16
// Set by the warp that probes, so that the host knows that one did.
#define FF_WAR_PROBED (1u << 16)

// war_rounds: 0 runs the cases in src, else run_read_war.
typedef struct {
  uint32_t count;
  uint32_t war_rounds;
  uint64_t src_addr;
  uint64_t dst_addr;
} kernel_arg_t;

#endif
