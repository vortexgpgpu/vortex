// One kernel per operation, named <PREFIX>_<operation>: the host builds this file
// once per set of build options, each with its own PREFIX and operations.

#define CONCAT_(a, b) a##b
#define CONCAT(a, b) CONCAT_(a, b)

// The names are only ever pasted: pocl defines the builtins' names as macros.
#define KERNEL(name, expr)                                                     \
  __kernel void CONCAT(PREFIX, _##name)(__global const float *x,               \
                                        __global const float *y,               \
                                        __global float *out) {                 \
    const size_t i = get_global_id(0);                                         \
    const float a = x[i], b = y[i];                                            \
    out[i] = expr;                                                             \
  }

#ifdef DIVSQRT
KERNEL(div, a / b)
KERNEL(recip, 1.0f / a)
KERNEL(sqrt, sqrt(a))
KERNEL(rsqrt, rsqrt(a))
KERNEL(invsqrt, 1.0f / sqrt(a))
#endif

#ifdef ELEMENTARY
KERNEL(exp, exp(a))
KERNEL(exp2, exp2(a))
KERNEL(exp10, exp10(a))
KERNEL(log, log(a))
KERNEL(log2, log2(a))
KERNEL(log10, log10(a))
KERNEL(sin, sin(a))
KERNEL(cos, cos(a))
KERNEL(tanh, tanh(a))
#endif

#define FAMILY(f)                                                              \
  KERNEL(f##exp, f##exp(a))                                                    \
  KERNEL(f##exp2, f##exp2(a))                                                  \
  KERNEL(f##exp10, f##exp10(a))                                                \
  KERNEL(f##log, f##log(a))                                                    \
  KERNEL(f##log2, f##log2(a))                                                  \
  KERNEL(f##log10, f##log10(a))                                                \
  KERNEL(f##sin, f##sin(a))                                                    \
  KERNEL(f##cos, f##cos(a))                                                    \
  KERNEL(f##tan, f##tan(a))                                                    \
  KERNEL(f##powr, f##powr(a, b))                                               \
  KERNEL(f##recip, f##recip(a))                                                \
  KERNEL(f##divide, f##divide(a, b))                                           \
  KERNEL(f##rsqrt, f##rsqrt(a))                                                \
  KERNEL(f##sqrt, f##sqrt(a))

#ifdef NATIVE
FAMILY(native_)
#endif

#ifdef HALF
FAMILY(half_)
#endif
