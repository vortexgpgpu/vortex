#include <math.h>
#include <vx_spawn2.h>
#include "common.h"

// One out-of-line function per operation, so the Makefile's disassembly check
// can find each one's own instruction (check_lowering.sh).
#define TFU_OP1(name, expr)                                    \
  extern "C" __attribute__((noinline)) float name(float x) { \
    return expr;                                             \
  }

TFU_OP1(op_exp2, exp2f(x))
TFU_OP1(op_exp, expf(x))
TFU_OP1(op_exp10, __builtin_exp10f(x))
TFU_OP1(op_log2, log2f(x))
TFU_OP1(op_log, logf(x))
TFU_OP1(op_log10, log10f(x))
TFU_OP1(op_sin, sinf(x))
TFU_OP1(op_cos, cosf(x))
TFU_OP1(op_tanh, tanhf(x))
TFU_OP1(op_recip, 1.0f / x)
TFU_OP1(op_rsqrt, 1.0f / sqrtf(x))
TFU_OP1(op_sqrt, sqrtf(x))

extern "C" __attribute__((noinline)) float op_div(float a, float b) {
  return a / b;
}

// A normalize: three divides by one length, which share one reciprocal.
static volatile float g_components[2];
extern "C" __attribute__((noinline)) float op_div_shared(float a, float len) {
  g_components[0] = (a + 1.0f) / len;
  g_components[1] = (a - 1.0f) / len;
  return a / len;
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto src = reinterpret_cast<const float*>(arg->src_addr);
  auto src2 = reinterpret_cast<const float*>(arg->src2_addr);
  auto dst = reinterpret_cast<float*>(arg->dst_addr);
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= arg->num_points) {
    return;
  }
  float x = src[i];
  float y;
  switch (arg->op) {
  case OP_EXP2:  y = op_exp2(x); break;
  case OP_EXP:   y = op_exp(x); break;
  case OP_EXP10: y = op_exp10(x); break;
  case OP_LOG2:  y = op_log2(x); break;
  case OP_LOG:   y = op_log(x); break;
  case OP_LOG10: y = op_log10(x); break;
  case OP_SIN:   y = op_sin(x); break;
  case OP_COS:   y = op_cos(x); break;
  case OP_TANH:  y = op_tanh(x); break;
  case OP_DIV:   y = op_div(x, src2[i]); break;
  case OP_DIV_SHARED: y = op_div_shared(x, src2[i]); break;
  case OP_RECIP: y = op_recip(x); break;
  case OP_RSQRT: y = op_rsqrt(x); break;
  case OP_SQRT:  y = op_sqrt(x); break;
  default:       y = 0.0f; break;
  }
  dst[i] = y;
}
