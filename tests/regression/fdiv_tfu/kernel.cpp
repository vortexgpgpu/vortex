#include <vx_spawn2.h>
#include "common.h"

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= arg->num_points) {
    return;
  }
  float a = reinterpret_cast<const float*>(arg->a_addr)[i];
  float b = reinterpret_cast<const float*>(arg->b_addr)[i];
  float r;
  switch (arg->op) {
  case OP_DIV:
    __asm__ volatile ("fdiv.s %0, %1, %2" : "=&f"(r) : "f"(a), "f"(b));
    break;
  case OP_DIV_RD_RS1:
    __asm__ volatile ("fdiv.s %0, %0, %1" : "+f"(a) : "f"(b));
    r = a;
    break;
  case OP_DIV_RD_RS2:
    __asm__ volatile ("fdiv.s %0, %1, %0" : "+f"(b) : "f"(a));
    r = b;
    break;
  case OP_DIV_SELF:
    __asm__ volatile ("fdiv.s %0, %0, %0" : "+f"(a));
    r = a;
    break;
  case OP_DIV_SRC_EQ:
    __asm__ volatile ("fdiv.s %0, %1, %1" : "=&f"(r) : "f"(a));
    break;
  case OP_SQRT:
    __asm__ volatile ("fsqrt.s %0, %1" : "=&f"(r) : "f"(a));
    break;
  default:
    __asm__ volatile ("fsqrt.s %0, %0" : "+f"(a));
    r = a;
    break;
  }
  reinterpret_cast<float*>(arg->dst_addr)[i] = r;
}
