#include "common.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fedp.h>
#include <iostream>
#include <rvfloats.h>
#include <string.h>
#include <tensor_cfg.h>
#include <unistd.h>
#include <util.h>
#include <vector>
#include <vortex2.h>

#ifndef FLOAT_ULP
#define FLOAT_ULP 10
#endif
#define MAX_ERRORS 100

// fp32 output from fp16, bf16 or tf32 inputs: the error against the reference
// (a double sum, rounded once) grows with K, because the TFR datapath truncates.
// A FEDP uop adds n = tcK * i_ratio products to the running C in a window of
// ALIGN_BITS (>= 24) fraction bits below the largest term. Each product drops
// its bits under the window, on average a quarter of an ULP of the running C,
// and RTZ truncates the sum, on average another quarter (RNE rounds it, which
// only lowers the error). The inputs are non-negative, so every loss points the
// same way and they add up: K / n uops lose (n + 1) / 4 ULP of the running C
// each. The running C grows linearly to the result and its ULP halves with each
// binade below, so in ULP of the result a uop counts at most 2/3 on average:
// the expected error is at most K * (n + 1) / (6 * n) ULP. Measured (SimX,
// 256 x 256 outputs, RTZ): 99, 199 and 398 ULP at K = 512, 1024 and 2048 for
// n = 8 (model 96, 192, 384), 225 at K = 1024 for n = 4 (model 213). The
// bound, K * (n + 1) / (5 * n) and never below FLOAT_ULP, is 1.2x the model and
// at least 13% above each measured maximum. The datapath itself is checked bit
// for bit against its reference by hw/unittest/tcu_fedp.
static uint32_t g_float_ulp = FLOAT_ULP;  // 0 for the sparse float reference, which is bit-exact
static uint32_t g_max_ulp = 0;

#define RT_CHECK(_expr)                                      \
  do {                                                       \
    int _ret = _expr;                                        \
    if (0 == _ret)                                           \
      break;                                                 \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret); \
    cleanup();                                               \
    exit(-1);                                                \
  } while (false)

using namespace vortex;
namespace vt = tensor;

#include "mx.h"
#include "sparse.h"

constexpr bool kSparse = SPARSE != 0;
constexpr bool kMX = vt::mx_scale_format(vt::ITYPE::id);

///////////////////////////////////////////////////////////////////////////////

template <typename T>
static void convert_row_to_col_major(T *dst, const T *src, uint32_t rows, uint32_t cols) {
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t c = 0; c < cols; ++c) {
      dst[c * rows + r] = src[r * cols + c];
    }
  }
}

static void convert_row_to_col_major_4bit(uint8_t *dst, uint32_t width, uint32_t height, const uint8_t *src) {
  // Calculate output size and stride
  uint32_t out_bytes = (width * height + 1) / 2;
  memset(dst, 0, out_bytes);
  uint32_t dst_stride = (height + 1) / 2; // Bytes per column in output

  // For each column in source (which becomes row in destination)
  for (uint32_t c = 0; c < width; ++c) {
    uint32_t base = c * dst_stride;

    // For each row in source (which becomes column in destination)
    for (uint32_t r = 0; r < height; r += 2) {
      // Calculate source indices (row-major)
      uint32_t idx_even = r * width + c;
      uint32_t idx_odd = (r + 1) * width + c;

      // Extract nibbles - consistent with data_accessor_t
      uint8_t b_even = src[idx_even / 2];
      uint8_t b_odd = (r + 1 < height) ? src[idx_odd / 2] : 0;

      uint8_t nib_even = (idx_even & 1) ? (b_even >> 4) : (b_even & 0x0F);
      uint8_t nib_odd = (r + 1 < height)
                            ? ((idx_odd & 1) ? (b_odd >> 4) : (b_odd & 0x0F))
                            : 0;

      // Pack into destination: even row in low nibble, odd row in high nibble
      dst[base + r / 2] = (nib_odd << 4) | nib_even;
    }
  }
}

///////////////////////////////////////////////////////////////////////////////

template <typename T>
struct data_accessor_t {
  using Type = typename T::dtype;
  static Type read(const Type *ptr, uint32_t offset) {
    return ptr[offset];
  }
  static void write(Type *ptr, uint32_t offset, Type value) {
    ptr[offset] = value;
  }
};

template <>
struct data_accessor_t<vt::int4> {
  static uint8_t read(const uint8_t *ptr, uint32_t offset) {
    uint32_t row_off = offset / 2;
    bool odd = offset & 0x1;
    uint8_t value8 = ptr[row_off];
    return odd ? (value8 >> 4) : (value8 & 0x0f); // to nibble
  }
  static void write(uint8_t *ptr, uint32_t offset, int32_t value) {
    uint32_t row_off = offset / 2;
    bool odd = offset & 0x1;
    uint8_t old_value = ptr[row_off];
    uint8_t new_value = odd ? ((old_value & 0x0f) | (value << 4))
                            : ((old_value & 0xf0) | (value & 0x0f));
    ptr[offset / 2] = new_value;
  }
};

template <>
struct data_accessor_t<vt::uint4> {
  static uint8_t read(const uint8_t *ptr, uint32_t offset) {
    uint32_t row_off = offset / 2;
    bool odd = offset & 0x1;
    uint8_t value8 = ptr[row_off];
    return odd ? (value8 >> 4) : (value8 & 0x0f); // to nibble
  }
  static void write(uint8_t *ptr, uint32_t offset, int32_t value) {
    uint32_t row_off = offset / 2;
    bool odd = offset & 0x1;
    uint8_t old_value = ptr[row_off];
    uint8_t new_value = odd ? ((old_value & 0x0f) | (value << 4))
                            : ((old_value & 0xf0) | (value & 0x0f));
    ptr[offset / 2] = new_value;
  }
};

///////////////////////////////////////////////////////////////////////////////

template <typename Type>
class Comparator {};

template <>
class Comparator<vt::int8> {
public:
  static int8_t generate() {
    return (int8_t)rand();
  }
  static bool compare(int8_t a, int8_t b, int index, int errors) {
    if (a != b) {
      if (errors < MAX_ERRORS) {
        printf("*** error: [%d] expected=0x%x, actual=0x%x\n", index, b, a);
      }
      return false;
    }
    return true;
  }
};

template <>
class Comparator<vt::uint8> {
public:
  static uint8_t generate() {
    return (uint8_t)rand();
  }
  static bool compare(uint8_t a, uint8_t b, int index, int errors) {
    if (a != b) {
      if (errors < MAX_ERRORS) {
        printf("*** error: [%d] expected=0x%x, actual=0x%x\n", index, b, a);
      }
      return false;
    }
    return true;
  }
};

template <>
class Comparator<vt::int4> {
public:
  static uint8_t generate() {
    return (uint8_t)rand(); // store 2 nibbles in a byte
  }
  static bool compare(uint8_t a, uint8_t b, int index, int errors) {
    if (a != b) {
      if (errors < MAX_ERRORS) {
        printf("*** error: [%d] expected=0x%x, actual=0x%x\n", index, b, a);
      }
      return false;
    }
    return true;
  }
};

template <>
class Comparator<vt::uint4> {
public:
  static uint8_t generate() {
    return (uint8_t)rand(); // store 2 nibbles in a byte
  }
  static bool compare(uint8_t a, uint8_t b, int index, int errors) {
    if (a != b) {
      if (errors < MAX_ERRORS) {
        printf("*** error: [%d] expected=0x%x, actual=0x%x\n", index, b, a);
      }
      return false;
    }
    return true;
  }
};

template <>
class Comparator<vt::int32> {
public:
  static int32_t generate() {
    return (int32_t)rand();
  }
  static bool compare(int32_t a, int32_t b, int index, int errors) {
    if (a != b) {
      if (errors < MAX_ERRORS) {
        printf("*** error: [%d] expected=0x%x, actual=0x%x\n", index, b, a);
      }
      return false;
    }
    return true;
  }
};

template <>
class Comparator<vt::fp16> {
public:
  static uint16_t generate() {
    auto fvalue = float(rand()) / RAND_MAX;
    return rv_ftoh_s(bit_cast<uint32_t>(fvalue), 0, nullptr);
  }
  static bool compare(uint16_t a, uint16_t b, int index, int errors) {
    if (a != b) {
      if (errors < MAX_ERRORS) {
        printf("*** error: [%d] expected=0x%x, actual=0x%x\n", index, b, a);
      }
      return false;
    }
    return true;
  }
};

template <>
class Comparator<vt::bf16> {
public:
  static uint16_t generate() {
    auto fvalue = float(rand()) / RAND_MAX;
    return rv_ftob_s(bit_cast<uint32_t>(fvalue), 0, nullptr);
  }
  static bool compare(uint16_t a, uint16_t b, int index, int errors) {
    if (a != b) {
      if (errors < MAX_ERRORS) {
        printf("*** error: [%d] expected=0x%x, actual=0x%x\n", index, b, a);
      }
      return false;
    }
    return true;
  }
};

template <>
class Comparator<vt::fp8> {
public:
  static uint8_t generate() {
    auto fvalue = float(rand()) / RAND_MAX;
    return rv_ftoe4m3_s(bit_cast<uint32_t>(fvalue), 0, nullptr);
  }
  static bool compare(uint8_t a, uint8_t b, int index, int errors) {
    if (a != b) {
      if (errors < MAX_ERRORS) {
        printf("*** error: [%d] expected=0x%x, actual=0x%x\n", index, b, a);
      }
      return false;
    }
    return true;
  }
};

template <>
class Comparator<vt::bf8> {
public:
  static uint8_t generate() {
    auto fvalue = float(rand()) / RAND_MAX;
    return rv_ftoe5m2_s(bit_cast<uint32_t>(fvalue), 0, nullptr);
  }
  static bool compare(uint8_t a, uint8_t b, int index, int errors) {
    if (a != b) {
      if (errors < MAX_ERRORS) {
        printf("*** error: [%d] expected=0x%x, actual=0x%x\n", index, b, a);
      }
      return false;
    }
    return true;
  }
};

template <>
class Comparator<vt::tf32> {
public:
  static uint32_t generate() {
    auto fvalue = float(rand()) / RAND_MAX;
    return rv_ftotf32_s(bit_cast<uint32_t>(fvalue), 0, nullptr);
  }
  static bool compare(uint32_t a, uint32_t b, int index, int errors) {
    if (a != b) {
      if (errors < MAX_ERRORS) {
        printf("*** error: [%d] expected=0x%x, actual=0x%x\n", index, b, a);
      }
      return false;
    }
    return true;
  }
};

template <>
class Comparator<vt::fp32> {
public:
  static float generate() {
    return static_cast<float>(rand()) / RAND_MAX;
  }
  static bool compare(float a, float b, int index, int errors) {
    if (g_float_ulp == 0) {
      // The reference applies the device's own arithmetic: the bits must match.
      if (bit_cast<uint32_t>(a) != bit_cast<uint32_t>(b)) {
        if (errors < MAX_ERRORS) {
          printf("*** error: [%d] expected=%f(0x%x), actual=%f(0x%x)\n", index, b, bit_cast<uint32_t>(b), a,
                 bit_cast<uint32_t>(a));
        }
        return false;
      }
      return true;
    }
    if constexpr (std::is_same<vt::ITYPE, vt::fp8>::value || std::is_same<vt::ITYPE, vt::bf8>::value) {
      if (a == 0.0f && b == 0.0f) {
        return true;
      }
      auto diff = std::abs((a - b) / b);
      if (diff < 0.01f) {
        return true;
      }
      if (errors < MAX_ERRORS) {
        printf("*** error: [%d] expected=%f, actual=%f\n", index, b, a);
      }
      return false;
    } else {
      union fi_t {
        float f;
        int32_t i;
      };
      fi_t fa, fb;
      fa.f = a;
      fb.f = b;
      auto d = std::abs(fa.i - fb.i);
      g_max_ulp = std::max(g_max_ulp, static_cast<uint32_t>(d));
      if (d > static_cast<int32_t>(g_float_ulp)) {
        if (errors < MAX_ERRORS) {
          printf("*** error: [%d] expected=%f, actual=%f\n", index, fb.f, fa.f);
        }
        return false;
      }
      return true;
    }
  }
};

///////////////////////////////////////////////////////////////////////////////

template <typename S, typename D>
struct muladd_t {
  using stype = typename S::dtype;
  using dtype = typename D::dtype;
  static dtype eval(stype a, stype b, dtype c) {
    return static_cast<dtype>(a) * static_cast<dtype>(b) + c;
  }
};

template <>
struct muladd_t<vt::fp16, vt::fp32> {
  static float eval(uint16_t a, uint16_t b, float c) {
    auto fa = bit_cast<float>(rv_htof_s(a, 0, nullptr));
    auto fb = bit_cast<float>(rv_htof_s(b, 0, nullptr));
    return fa * fb + c;
  }
};

template <>
struct muladd_t<vt::bf16, vt::fp32> {
  static float eval(uint16_t a, uint16_t b, float c) {
    auto fa = bit_cast<float>(rv_btof_s(a, 0, nullptr));
    auto fb = bit_cast<float>(rv_btof_s(b, 0, nullptr));
    return fa * fb + c;
  }
};

template <>
struct muladd_t<vt::fp8, vt::fp32> {
  static float eval(uint8_t a, uint8_t b, float c) {
    auto fa = bit_cast<float>(rv_e4m3tof_s(a, 0, nullptr));
    auto fb = bit_cast<float>(rv_e4m3tof_s(b, 0, nullptr));
    return fa * fb + c;
  }
};

template <>
struct muladd_t<vt::bf8, vt::fp32> {
  static float eval(uint8_t a, uint8_t b, float c) {
    auto fa = bit_cast<float>(rv_e5m2tof_s(a, 0, nullptr));
    auto fb = bit_cast<float>(rv_e5m2tof_s(b, 0, nullptr));
    return fa * fb + c;
  }
};

template <>
struct muladd_t<vt::tf32, vt::fp32> {
  static float eval(uint32_t a, uint32_t b, float c) {
    auto fa = bit_cast<float>(rv_tf32tof_s(a, 0, nullptr));
    auto fb = bit_cast<float>(rv_tf32tof_s(b, 0, nullptr));
    return fa * fb + c;
  }
};

template <>
struct muladd_t<vt::int4, vt::int32> {
  static int32_t eval(uint8_t a, uint8_t b, int32_t c) {
    int32_t a_val = a & 0xF;
    if (a & 0x8) {
      a_val |= 0xFFFFFFF0; // sign extend
    }
    int32_t b_val = b & 0xF;
    if (b & 0x8) {
      b_val |= 0xFFFFFFF0; // sign extend
    }
    return a_val * b_val + c;
  }
};

template <>
struct muladd_t<vt::uint4, vt::int32> {
  static int32_t eval(uint8_t a, uint8_t b, int32_t c) {
    int32_t a_val = a & 0xF;
    int32_t b_val = b & 0xF;
    return a_val * b_val + c;
  }
};

template<typename T>
inline typename T::dtype generate_A_value() {
  return Comparator<T>::generate();
}

template<typename T>
inline typename T::dtype generate_B_value() {
  return Comparator<T>::generate();
}

///////////////////////////////////////////////////////////////////////////////

static_assert(vt::tcu_output_valid(vt::ITYPE::id, vt::OTYPE::id),
              "TCU output type must be fp32 (int32 for integer inputs)");

using cfg = vt::wmma_config_t<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE>;

using itype_t = typename vt::ITYPE::dtype;
using otype_t = typename vt::OTYPE::dtype;


static void matmul_cpu(otype_t *C, const itype_t *A, const itype_t *B, uint32_t M, uint32_t N, uint32_t K) {
  uint32_t subbytes = 8 / vt::ITYPE::bits;
  uint32_t KS = subbytes ? (K * subbytes) : K;
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      if constexpr (std::is_same<vt::OTYPE, vt::fp32>::value) {
        // The tensor core accumulates the K products in a wide accumulator
        // and rounds to fp32 once; a per-step-rounded reference drifts by
        // several ULP over K. Each product is exact in fp32, so a double
        // accumulation reproduces the single-rounding dot product.
        double acc = 0.0;
        for (uint32_t k = 0; k < KS; ++k) {
          auto a = data_accessor_t<vt::ITYPE>::read(A, m * KS + k);
          auto b = data_accessor_t<vt::ITYPE>::read(B, k * N + n);
          acc += static_cast<double>(muladd_t<vt::ITYPE, vt::OTYPE>::eval(a, b, otype_t(0)));
        }
        data_accessor_t<vt::OTYPE>::write(C, m * N + n, static_cast<otype_t>(acc));
      } else {
        // int32 output (integer inputs): exact accumulation.
        otype_t sum(0);
        for (uint32_t k = 0; k < KS; ++k) {
          auto a = data_accessor_t<vt::ITYPE>::read(A, m * KS + k);
          auto b = data_accessor_t<vt::ITYPE>::read(B, k * N + n);
          sum = muladd_t<vt::ITYPE, vt::OTYPE>::eval(a, b, sum);
        }
        data_accessor_t<vt::OTYPE>::write(C, m * N + n, sum);
      }
    }
  }
}

///////////////////////////////////////////////////////////////////////////////

// SPARSE with fp32 output: the reference applies the device's own
// arithmetic, so the bits must match (g_float_ulp = 0).
// Exponent and mantissa widths of the float inputs on the TFR datapath.
template <typename It> struct tfr_format;
template <> struct tfr_format<vt::fp16> { static constexpr int eb = 5, sb = 10, align = VX_CFG_TCU_ALIGN_BITS_FP16; };
template <> struct tfr_format<vt::bf16> { static constexpr int eb = 8, sb = 7,  align = VX_CFG_TCU_ALIGN_BITS_FP16; };
template <> struct tfr_format<vt::fp8>  { static constexpr int eb = 4, sb = 3,  align = VX_CFG_TCU_ALIGN_BITS_FP8; };
template <> struct tfr_format<vt::bf8>  { static constexpr int eb = 5, sb = 2,  align = VX_CFG_TCU_ALIGN_BITS_FP8; };
template <> struct tfr_format<vt::tf32> { static constexpr int eb = 8, sb = 10, align = VX_CFG_TCU_ALIGN_BITS_TF32; };

template <typename It>
static uint32_t to_fp32(typename It::dtype x) {
  if constexpr (std::is_same_v<It, vt::fp16>) {
    return rv_htof_s(x, 0, nullptr);
  } else if constexpr (std::is_same_v<It, vt::bf16>) {
    return rv_btof_s(x, 0, nullptr);
  } else if constexpr (std::is_same_v<It, vt::fp8>) {
    return rv_e4m3tof_s(x, 0, nullptr);
  } else if constexpr (std::is_same_v<It, vt::bf8>) {
    return rv_e5m2tof_s(x, 0, nullptr);
  } else {
    static_assert(std::is_same_v<It, vt::tf32>, "unsupported float input");
    return rv_tf32tof_s(x, 0, nullptr);
  }
}

// One FEDP uop: d = c + sum(a[z] . b[z]) over `words` packed input words.
// The TFR datapath aligns the products to the largest exponent in a fixed
// window, sums them as integers, and rounds once (TfrFedp, which the RTL is
// checked against); bits below the window are dropped, so each uop truncates.
// The other datapaths add each word's products in fp32, then the words, then c.
template <typename It>
static uint32_t fedp_uop(const uint32_t *a, const uint32_t *b, uint32_t c, uint32_t words) {
#ifdef VX_CFG_TCU_FEDP_TYPE_TFR
#ifdef VX_CFG_TCU_ROUND_MODE_RTZ
  constexpr int frm = 1;
#else
  constexpr int frm = 0;
#endif
  TfrFedp fedp(tfr_format<It>::eb, tfr_format<It>::sb, frm, VX_CFG_TCU_ALIGN_BITS_MAX + 1, false, false,
               tfr_format<It>::align);
  return bit_cast<uint32_t>(fedp(a, b, bit_cast<float>(c), words));
#else
  constexpr uint32_t ebits = It::bits;
  constexpr uint32_t emask = (ebits < 32) ? ((1u << (ebits % 32)) - 1) : ~0u;
  uint32_t acc = 0;
  for (uint32_t z = 0; z < words; ++z) {
    uint32_t prod = 0;
    for (uint32_t e = 0; e < cfg::i_ratio; ++e) {
      auto av = static_cast<typename It::dtype>((a[z] >> (e * ebits)) & emask);
      auto bv = static_cast<typename It::dtype>((b[z] >> (e * ebits)) & emask);
      auto p = rv_fmul_s(to_fp32<It>(av), to_fp32<It>(bv), 0, nullptr);
      prod = rv_fadd_s(p, prod, 0, nullptr);
    }
    acc = rv_fadd_s(prod, acc, 0, nullptr);
  }
  return rv_fadd_s(c, acc, 0, nullptr);
#endif
}

// The device's arithmetic, uop by uop: a uop reduces tcK words of compressed A
// against the B elements the 2:4 masks select, in a FEDP fedpK words wide (the
// unused words are zero), and adds the running C; the uops chain over K in
// order. The result drifts from the exact dot product as K grows, so only the
// device's own arithmetic is exact.
template <typename It = vt::ITYPE>
static void matmul_sp_cpu(otype_t *C, const itype_t *A_comp, const std::vector<uint8_t> &masks, const itype_t *B,
                          uint32_t M, uint32_t N, uint32_t K) {
  using wg_cfg = vt::wgmma_config_t<VX_CFG_NUM_THREADS, vt::fp32, vt::fp32>;
  constexpr uint32_t fedp_words = wg_cfg::fedpK;
  constexpr uint32_t uop_elems = cfg::tcK * cfg::i_ratio;
  static_assert(fedp_words >= cfg::tcK, "FEDP narrower than a uop");
  uint32_t KC = K / 2;
  uint32_t groups = K / 4;
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      uint32_t c = 0;
      for (uint32_t u = 0; u < KC; u += uop_elems) {
        uint32_t a[fedp_words] = {};
        uint32_t b[fedp_words] = {};
        for (uint32_t t = 0; t < uop_elems; ++t) {
          uint32_t idx = u + t;
          uint32_t mask = masks[m * groups + idx / 2];
          uint32_t pos = (idx % 2) ? (31 - __builtin_clz(mask)) : __builtin_ctz(mask);
          uint32_t k = (idx / 2) * 4 + pos;
          uint32_t shift = (t % cfg::i_ratio) * vt::ITYPE::bits;
          a[t / cfg::i_ratio] |= uint32_t(data_accessor_t<vt::ITYPE>::read(A_comp, m * KC + idx)) << shift;
          b[t / cfg::i_ratio] |= uint32_t(data_accessor_t<vt::ITYPE>::read(B, k * N + n)) << shift;
        }
        c = fedp_uop<It>(a, b, c, fedp_words);
      }
      data_accessor_t<vt::OTYPE>::write(C, m * N + n, bit_cast<float>(c));
    }
  }
}

const char *kernel_file = "kernel.vxbin";

uint32_t xm = 128;
uint32_t xn = 128;
uint32_t xk = 128;
uint32_t xr = 1; // repeat count: relaunch the same kernel N times on one device session
bool xz = false;  // bf8: zeros next to small values in K pairs of A row 0
bool xu = false;  // fp16: subnormals in A row 0; MX: a first K block whose products underflow

vx_device_h device = nullptr;
vx_buffer_h A_buffer = nullptr;
vx_buffer_h B_buffer = nullptr;
vx_buffer_h C_buffer = nullptr;
vx_buffer_h sp_buffer = nullptr;
vx_buffer_h mxA_buffer = nullptr;
vx_buffer_h mxB_buffer = nullptr;
#ifdef PROFILE_ENABLE
vx_buffer_h cycles_buffer = nullptr;
#endif
vx_queue_h  queue = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex SGEMM WMMA Test: a two-stage shared-memory pipeline." << std::endl;
  std::cout << "Usage: [-m: m] [-n N] [-k: K] [-r: repeat] [-z: bf8 zero pairs] [-u: fp16 subnormals / MX underflowing first K block] [-h: help]" << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "m:n:k:r:i:o:hszu")) != -1) {
    switch (c) {
    case 'm':
      xm = atoi(optarg);
      break;
    case 'n':
      xn = atoi(optarg);
      break;
    case 'k':
      xk = atoi(optarg);
      break;
    case 'r':
      xr = atoi(optarg);
      break;
    case 'z':
      xz = true;
      break;
    case 'u':
      xu = true;
      break;
    case 'h':
      show_usage();
      exit(0);
      break;
    default:
      show_usage();
      exit(-1);
    }
  }
}

void cleanup() {
  if (device) {
    if (A_buffer) vx_buffer_release(A_buffer);
    if (B_buffer) vx_buffer_release(B_buffer);
    if (C_buffer) vx_buffer_release(C_buffer);
    if (sp_buffer) vx_buffer_release(sp_buffer);
    if (mxA_buffer) vx_buffer_release(mxA_buffer);
    if (mxB_buffer) vx_buffer_release(mxB_buffer);
#ifdef PROFILE_ENABLE
    if (cycles_buffer) vx_buffer_release(cycles_buffer);
#endif
    if (kernel)  vx_kernel_release(kernel);
    if (module_) vx_module_release(module_);
    if (queue)   vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

int main(int argc, char *argv[]) {
  parse_args(argc, argv);
  if (xz && !std::is_same<vt::ITYPE, vt::bf8>::value) {
    std::cout << "Error: -z requires ITYPE=bf8!" << std::endl;
    return -1;
  }
  if (xu && !std::is_same<vt::ITYPE, vt::fp16>::value && !kMX) {
    std::cout << "Error: -u requires ITYPE=fp16 or an MX type!" << std::endl;
    return -1;
  }
  // -z and fp16 -u set A after its 2:4 pruning would have run
  if (kSparse && (xz || (xu && !kMX))) {
    std::cout << "Error: -z and fp16 -u take a dense A!" << std::endl;
    return -1;
  }

  std::srand(50);

  std::cout << "open device connection" << std::endl;
  RT_CHECK(vx_device_open(0, &device));

  // create the command queue used for the async enqueue chain
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t isa_flags;
  RT_CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa_flags));
  bool has_ext = (isa_flags & VX_ISA_EXT_TCU) != 0;
  if (!has_ext) {
    std::cout << "TCU extension not supported!" << std::endl;
    cleanup();
    return -1;
  }
  // the kernel's fragment moves and stage copy follow the build's knobs
  uint64_t ldst_needed = 0;
#ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
  ldst_needed |= VX_ISA_EXT_LDST_MATRIX;
#endif
#ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
  ldst_needed |= VX_ISA_EXT_LDST_WIDE;
#endif
  if ((isa_flags & ldst_needed) != ldst_needed) {
    std::cout << "Error: the device lacks the wide or matrix loads and stores the kernel was built with;"
              << " rebuild with -DVX_CFG_EXT_LDST_MATRIX_DISABLE -DVX_CFG_EXT_LDST_WIDE_DISABLE" << std::endl;
    cleanup();
    return -1;
  }

  uint64_t NT;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &NT));
  if (NT != VX_CFG_NUM_THREADS) {
    std::cout << "Error: device warp size (" << NT << ") must match VX_CFG_NUM_THREADS=" << VX_CFG_NUM_THREADS << "!" << std::endl;
    return -1;
  }

  uint32_t M = xm;
  uint32_t N = xn;
  // K counts stored elements (int4: bytes), but an MX type's -k is logical
  const uint32_t K_logical = xk;
  uint32_t K = kMX ? K_logical / sgemm_mx::kElemsPerByte : K_logical;
  if (kMX && (K_logical % sgemm_mx::block_elems<vt::ITYPE>()) != 0) {
    std::cout << "Error: K must be a multiple of the MX block size=" << sgemm_mx::block_elems<vt::ITYPE>() << "!"
              << std::endl;
    return -1;
  }

  uint64_t num_warps;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps));
  const uint32_t warps = kWM * kWN;
  if (warps > num_warps) {
    std::cout << "Error: WM x WN warps (" << warps << ") exceeds device's capacity (" << num_warps << ")" << std::endl;
    return -1;
  }
  uint32_t cta_M = kWM * kTM * cfg::tileM;
  uint32_t cta_N = kWN * kTN * cfg::tileN;
  uint32_t bk = kKT * cfg::tileK;
  // the main loop runs K blocks in pairs, one per stage
  if ((N % cta_N) != 0 || (K % (2 * bk)) != 0 || K == 0) {
    std::cout << "Error: N must be a multiple of the CTA tile N=" << cta_N << " and K of two K blocks ("
              << 2 * bk << ")!" << std::endl;
    return -1;
  }
  if ((M % cta_M) != 0) {
    std::cout << "Error: M (" << M << ") must be a multiple of cta_M=" << cta_M << "!" << std::endl;
    return -1;
  }

  size_t sizeA = M * (kSparse ? K / 2 : K);  // the device's A
  size_t sizeB = K * N;
  size_t sizeC = M * N;
  uint32_t grid_dim[2]  = {N / cta_N, M / cta_M};
  uint32_t block_dim[2] = {warps * (uint32_t)NT, 1};

  std::cout << "input data type: " << vt::ITYPE::name << " (id=" << vt::ITYPE::id << ")"
            << (kSparse ? ", 2:4 sparse A" : "") << std::endl;
  std::cout << "output data type: " << vt::OTYPE::name << " (id=" << vt::OTYPE::id << ")" << std::endl;
  std::cout << "WMMA Core Dimension: M=" << cfg::tcM << ", N=" << cfg::tcN << ", K=" << cfg::tcK << std::endl;
  std::cout << "WMMA Per-Warp Tile: M=" << cfg::tileM << ", N=" << cfg::tileN << ", K=" << cfg::tileK << std::endl;
  std::cout << "WMMA CTA Tile: M=" << cta_M << ", N=" << cta_N << ", K=" << bk << std::endl;
  std::cout << "Grid dimension: " << grid_dim[0] << "x" << grid_dim[1] << std::endl;
  std::cout << "Block dimension: " << block_dim[0] << "x" << block_dim[1] << std::endl;
  std::cout << "matrix A: " << M << "x" << K_logical << std::endl;
  std::cout << "matrix B: " << K_logical << "x" << N << std::endl;
  std::cout << "matrix C: " << M << "x" << N << std::endl;

  // set matrix dimensions
  kernel_arg.M = M;
  kernel_arg.N = N;
  kernel_arg.K = K;

  std::cout << "allocate device memory" << std::endl;
  RT_CHECK(vx_buffer_create(device, sizeA * sizeof(itype_t), VX_MEM_READ, &A_buffer));
  RT_CHECK(vx_buffer_address(A_buffer, &kernel_arg.A_addr));
  RT_CHECK(vx_buffer_create(device, sizeB * sizeof(itype_t), VX_MEM_READ, &B_buffer));
  RT_CHECK(vx_buffer_address(B_buffer, &kernel_arg.B_addr));
  RT_CHECK(vx_buffer_create(device, sizeC * sizeof(otype_t), VX_MEM_WRITE, &C_buffer));
  RT_CHECK(vx_buffer_address(C_buffer, &kernel_arg.C_addr));

#ifdef PROFILE_ENABLE
  uint32_t num_blocks = grid_dim[0] * grid_dim[1];
  RT_CHECK(vx_buffer_create(device, num_blocks * sizeof(uint32_t), VX_MEM_WRITE, &cycles_buffer));
  RT_CHECK(vx_buffer_address(cycles_buffer, &kernel_arg.cycles_addr));
#endif

  std::cout << "A_addr=0x" << std::hex << kernel_arg.A_addr << std::endl;
  std::cout << "B_addr=0x" << std::hex << kernel_arg.B_addr << std::endl;
  std::cout << "C_addr=0x" << std::hex << kernel_arg.C_addr << std::endl;

  // generate source data: A M x K and B K x N for the reference (MX: the
  // quantized operands, B N x K)
  std::vector<itype_t> h_A(size_t(M) * K);
  std::vector<itype_t> h_B(sizeB);
  sgemm_mx::operands_t mx;
  if constexpr (kMX) {
    if (!sgemm_mx::prepare<vt::ITYPE>(mx, M, N, K_logical, xu)) {
      std::cout << "Error: MX quantization failed!" << std::endl;
      cleanup();
      return -1;
    }
    h_A = mx.A;
    kernel_arg.tensor_scale = mx.tensor_scale_a * mx.tensor_scale_b;
  } else {
    for (auto &a : h_A) {
      a = generate_A_value<vt::ITYPE>();
    }
    for (auto &b : h_B) {
      b = generate_B_value<vt::ITYPE>();
    }
  }
  // SPARSE: A pruned to 2:4 in place (the reference's), compressed for the device
  std::vector<itype_t> h_A_sp;
  std::vector<uint32_t> h_sp_meta;
  std::vector<uint8_t> h_sp_masks;
  if constexpr (kSparse) {
    if (!sgemm_sp::prepare(h_A.data(), h_A_sp, h_sp_meta, h_sp_masks, M, K)) {
      std::cout << "Error: 2:4 sparse preparation failed!" << std::endl;
      cleanup();
      return -1;
    }
    if constexpr (kMX) {
      mx.A = h_A;
    }
  }
  if constexpr (std::is_same<vt::ITYPE, vt::bf8>::value) {
    if (xz) {
      // Row 0 of A is 0 at even k and 1.75 * 2^-11 at odd k; B is 57344 in
      // even rows and 1.75 * 2^-11 in odd rows. The zero products must not
      // set the exponent of their K pair.
      for (uint32_t k = 0; k < K; ++k)
        h_A[k] = (k & 1) ? 0x13 : 0x00;
      for (uint32_t i = 0; i < sizeB; ++i)
        h_B[i] = ((i / N) & 1) ? 0x13 : 0x7b;
    }
  }

  if constexpr (std::is_same<vt::ITYPE, vt::fp16>::value) {
    if (xu) {
      // Row 0 of A holds fp16 subnormals, 2^-24 up to 1023 * 2^-24.
      for (uint32_t k = 0; k < K; ++k) {
        h_A[k] = uint16_t(1 + (k * 97) % 0x3ff);
      }
    }
  }

  // h_B_col must outlive the async write below — declared at function scope
  // to cover both sub-byte (1 B/elem) and wide-element layouts.
  std::vector<uint8_t> h_B_col(sizeB * sizeof(itype_t));
  {
    std::cout << "upload matrix A buffer" << std::endl;
    RT_CHECK(vx_enqueue_write(queue, A_buffer, 0, kSparse ? h_A_sp.data() : h_A.data(),
                              sizeA * sizeof(itype_t), 0, nullptr, nullptr));
  }
  if constexpr (kSparse) {
    RT_CHECK(vx_buffer_create(device, h_sp_meta.size() * sizeof(uint32_t), VX_MEM_READ, &sp_buffer));
    RT_CHECK(vx_buffer_address(sp_buffer, &kernel_arg.sp_meta_addr));
    RT_CHECK(vx_enqueue_write(queue, sp_buffer, 0, h_sp_meta.data(), h_sp_meta.size() * sizeof(uint32_t), 0,
                              nullptr, nullptr));
  }
  if constexpr (kMX) {
    RT_CHECK(vx_buffer_create(device, mx.meta_a.size() * sizeof(uint32_t), VX_MEM_READ, &mxA_buffer));
    RT_CHECK(vx_buffer_address(mxA_buffer, &kernel_arg.mx_A_addr));
    RT_CHECK(vx_buffer_create(device, mx.meta_b.size() * sizeof(uint32_t), VX_MEM_READ, &mxB_buffer));
    RT_CHECK(vx_buffer_address(mxB_buffer, &kernel_arg.mx_B_addr));
    RT_CHECK(vx_enqueue_write(queue, mxA_buffer, 0, mx.meta_a.data(), mx.meta_a.size() * sizeof(uint32_t), 0,
                              nullptr, nullptr));
    RT_CHECK(vx_enqueue_write(queue, mxB_buffer, 0, mx.meta_b.data(), mx.meta_b.size() * sizeof(uint32_t), 0,
                              nullptr, nullptr));
  }

  {
    std::cout << "upload matrix B buffer" << std::endl;
    if constexpr (kMX) {
      // quantized N x K already
      RT_CHECK(vx_enqueue_write(queue, B_buffer, 0, mx.B.data(), sizeB * sizeof(itype_t), 0, nullptr, nullptr));
    } else if constexpr (std::is_same<vt::ITYPE, vt::int4>::value ||
                  std::is_same<vt::ITYPE, vt::uint4>::value) {
      // sub-byte matrix B must be in col-major format
      convert_row_to_col_major_4bit(h_B_col.data(), N, 2 * K, (uint8_t*)h_B.data());
      RT_CHECK(vx_enqueue_write(queue, B_buffer, 0, h_B_col.data(),
                                sizeB, 0, nullptr, nullptr));
    } else {
      convert_row_to_col_major((itype_t*)h_B_col.data(), h_B.data(), K, N);
      RT_CHECK(vx_enqueue_write(queue, B_buffer, 0, h_B_col.data(),
                                sizeB * sizeof(itype_t), 0, nullptr, nullptr));
    }
  }

  std::cout << "load kernel module" << std::endl;
  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  // two stages: the kernel copies the next K tile while it computes on the other
  uint32_t smem_size = 2 * (cta_M + cta_N) * (bk + PAD) * sizeof(itype_t);
  std::cout << std::dec << "Tiled CTA: warps=" << kWM << "x" << kWN << ", BK=" << bk << ", pad=" << PAD
            << ", smem=" << smem_size << std::endl;
  {
    // only -DWM, -DWN or -DKT can pick stages the local memory cannot hold
    uint64_t lmem_cap;
    RT_CHECK(vx_device_query(device, VX_CAPS_LOCAL_MEM_SIZE, &lmem_cap));
    if (smem_size > lmem_cap) {
      std::cout << "Error: the CTA's two stages (" << smem_size << " B) exceed the local memory (" << lmem_cap
                << " B)" << std::endl;
      cleanup();
      return -1;
    }
  }
#if OCC > 0
  {
    // the CTA's request raised to floor(LMEM / OCC), 1 KB aligned, so that the
    // dispatcher's slot count (LMEM / request) and with it the resident CTAs
    // per SM is exactly OCC
    uint64_t lmem_cap;
    RT_CHECK(vx_device_query(device, VX_CAPS_LOCAL_MEM_SIZE, &lmem_cap));
    uint32_t lmem_req = std::max(smem_size, uint32_t(lmem_cap / OCC) & ~1023u);
    uint32_t lmem_slots = uint32_t(lmem_cap / lmem_req);
    uint32_t warp_slots = uint32_t(num_warps / warps);
    uint32_t resident = std::min(lmem_slots, warp_slots);
    std::cout << "OCC " << OCC << ": lmem request " << lmem_req << " -> resident CTAs/SM " << resident
              << ", resident warps " << resident * warps << std::endl;
    if (resident != uint32_t(OCC)) {
      std::cout << "Error: OCC=" << OCC << " gives " << resident << " resident CTAs" << std::endl;
      cleanup();
      return -1;
    }
    smem_size = lmem_req;
  }
#endif

  // Host result buffers — must outlive the async reads enqueued below.
  std::vector<otype_t> h_C(sizeC);
#ifdef PROFILE_ENABLE
  std::vector<uint32_t> h_cycles(num_blocks);
#endif

  // launch args are constant across repeats — args passed as a host blob (UVA)
  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = kernel;
  li.args_host    = &kernel_arg;
  li.args_size    = sizeof(kernel_arg);
  li.ndim         = 2;
  li.grid_dim[0]  = grid_dim[0];
  li.grid_dim[1]  = grid_dim[1];
  li.block_dim[0] = block_dim[0];
  li.block_dim[1] = block_dim[1];
  li.lmem_size    = smem_size;

  {
    constexpr uint32_t n = cfg::tcK * cfg::i_ratio;  // products per FEDP uop
    g_float_ulp = std::max<uint32_t>(FLOAT_ULP, (uint64_t(K) * (n + 1) + 5 * n - 1) / (5 * n));
  }

  // reference is input-invariant across repeats — compute once
  std::vector<otype_t> h_ref(sizeC);
  std::vector<float> h_ref_abs;
  if constexpr (kMX) {
    h_ref_abs.resize(sizeC);
    sgemm_mx::matmul_cpu<vt::ITYPE>(h_ref.data(), h_ref_abs.data(), mx, M, N, K_logical);
  } else if constexpr (kSparse && std::is_same_v<vt::OTYPE, vt::fp32>) {
    matmul_sp_cpu(h_ref.data(), h_A_sp.data(), h_sp_masks, h_B.data(), M, N, K);
    g_float_ulp = 0;
  } else {
    matmul_cpu(h_ref.data(), h_A.data(), h_B.data(), M, N, K);
  }

  // Every iteration recomputes the same result from the same inputs, so a
  // mismatch on a later iteration means device state leaked across launches.
  int errors = 0;
  for (uint32_t iter = 0; iter < xr; ++iter) {
    std::fill(h_C.begin(), h_C.end(), otype_t(0));

    auto time_start = std::chrono::high_resolution_clock::now();

    std::cout << "[iter " << iter << "] launch kernel" << std::endl;
    vx_event_h launch_ev = nullptr;
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));

    // read results back — chained after the launch on the same queue
    std::cout << "[iter " << iter << "] download destination buffer" << std::endl;
    vx_event_h read_ev = nullptr;
    RT_CHECK(vx_enqueue_read(queue, h_C.data(), C_buffer, 0,
                             sizeC * sizeof(otype_t), 1, &launch_ev, &read_ev));
#ifdef PROFILE_ENABLE
    vx_event_h cyc_ev = nullptr;
    RT_CHECK(vx_enqueue_read(queue, h_cycles.data(), cycles_buffer, 0,
                             num_blocks * sizeof(uint32_t), 1, &read_ev, &cyc_ev));
#endif

    std::cout << "[iter " << iter << "] wait for completion" << std::endl;
#ifdef PROFILE_ENABLE
    RT_CHECK(vx_event_wait_value(cyc_ev, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(cyc_ev);
#else
    RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
#endif
    vx_event_release(read_ev);
    vx_event_release(launch_ev);

    auto time_end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(time_end - time_start).count();
    printf("[iter %u] Elapsed time: %lg ms\n", iter, elapsed);

#ifdef PROFILE_ENABLE
    // report TCU cycle counts
    {
      uint32_t max_cycles = 0;
      for (auto c : h_cycles) {
        max_cycles = std::max(max_cycles, c);
      }
      printf("[iter %u] TCU_CYCLES: max=%u (across %u blocks)\n", iter, max_cycles, num_blocks);
    }
#endif

    std::cout << "[iter " << iter << "] verify result" << std::endl;
    int iter_errors = 0;
    for (uint32_t i = 0; i < h_ref.size(); ++i) {
      bool ok;
      if constexpr (kMX) {
        ok = sgemm_mx::compare<vt::ITYPE>(h_C[i], h_ref[i], h_ref_abs[i], (int)i, iter_errors, MAX_ERRORS);
      } else {
        ok = Comparator<vt::OTYPE>::compare(h_C[i], h_ref[i], i, iter_errors);
      }
      if (!ok) {
        ++iter_errors;
      }
    }
    printf("[iter %u] %s (%d errors)\n", iter, iter_errors ? "MISMATCH" : "match", iter_errors);
    errors += iter_errors;

    // cumulative counters: a cycle count that stops advancing across
    // iterations means the device is no longer retiring work
    if (xr > 1) {
      vx_device_dump_perf(device, stdout);
    }
  }

  if constexpr (std::is_same<vt::OTYPE, vt::fp32>::value && !std::is_same<vt::ITYPE, vt::fp8>::value &&
                !std::is_same<vt::ITYPE, vt::bf8>::value && !kMX) {
    std::cout << std::dec << "reference drift: max=" << g_max_ulp << " ULP, bound=" << g_float_ulp << " ULP (K=" << K
              << ")" << std::endl;
  }

  std::cout << "cleanup" << std::endl;
  cleanup();

  if (errors != 0) {
    std::cout << "Found " << std::dec << errors << " / " << sizeC << " errors!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return errors != 0;
  }

  std::cout << "PASSED!" << std::endl;

  return 0;
}
