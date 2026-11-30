#include <vx_spawn2.h>
#include "common.h"

// Every construct below makes the linker emit a word that holds an address
// inside the image, which the loader must rebase when it places the image
// away from its link address.

__attribute__((noinline)) static uint32_t add_k(uint32_t x) { return x + 0x11; }
__attribute__((noinline)) static uint32_t mul_k(uint32_t x) { return x * 3; }
__attribute__((noinline)) static uint32_t xor_k(uint32_t x) { return x ^ 0x5a5a; }

// A read-only function-pointer table (.rodata).
static uint32_t (* const ops[3])(uint32_t) = {add_k, mul_k, xor_k};

// A writable pointer to image data (.data).
uint32_t g_bias = BIAS_VALUE;
uint32_t* volatile g_bias_ptr = &g_bias;

// A global constructor (.init_array), run by __vx_cta_entry's prologue. The
// volatile seed keeps the compiler from folding it into static data.
static volatile uint32_t ctor_seed = CTOR_VALUE;
uint32_t g_ctor_value;
__attribute__((constructor)) static void set_ctor_value() {
  g_ctor_value = ctor_seed;
}

// Per-hart TLS blocks, which the prologue places after the image's end.
thread_local uint32_t t_scratch[TLS_WORDS] = {1};

__attribute__((noinline)) static uint32_t tls_sum(uint32_t i) {
  t_scratch[0] += i;
  t_scratch[TLS_WORDS - 1] += 2 * i;
  const uint32_t sum = t_scratch[0] + t_scratch[TLS_WORDS - 1];
  t_scratch[0] = 1;
  t_scratch[TLS_WORDS - 1] = 0;
  return sum;
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= arg->count) {
    return;
  }
  auto src = reinterpret_cast<const uint32_t*>(arg->src_addr);
  auto dst = reinterpret_cast<uint32_t*>(arg->dst_addr);
  dst[i] = ops[blockIdx.x % 3](src[i]) + *g_bias_ptr + g_ctor_value + tls_sum(i);
}
