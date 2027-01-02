// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#if defined(VX_CFG_TCU_FEDP_TYPE_TFR)
#include "VVX_tcu_fedp_tfr.h"
#define MODULE VVX_tcu_fedp_tfr
#elif defined(VX_CFG_TCU_FEDP_TYPE_FPNEW)
#include "VVX_tcu_fedp_fpnew.h"
#define MODULE VVX_tcu_fedp_fpnew
#elif defined(VX_CFG_TCU_FEDP_TYPE_DSP)
#include "VVX_tcu_fedp_dsp.h"
#define MODULE VVX_tcu_fedp_dsp
#else
#include "VVX_tcu_fedp_dpi.h"
#define MODULE VVX_tcu_fedp_dpi
#endif

#include <verilated.h>

#ifdef VCD_OUTPUT
#include <verilated_vcd_c.h>
#endif
#ifdef SAIF_OUTPUT
#include <verilated_saif_c.h>
#endif

#if defined(VCD_OUTPUT) && defined(SAIF_OUTPUT)
#error "VCD_OUTPUT and SAIF_OUTPUT cannot both be defined"
#endif

#include "softfloat_ext.h"
#include <algorithm>
#include <bitmanip.h>
#include <bitset>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef USE_FEDP
#include "fedp.h"
#endif

bool sim_trace_enabled() {
  return true;
}

static uint64_t timestamp = 0;

double sc_time_stamp() {
  return timestamp;
}

#ifndef NUM_REGS
#define NUM_REGS 2
#endif

#ifndef LATENCY
#define LATENCY 4
#endif

#if (NUM_REGS * 32 <= 64)
struct wdata_t {
  uint32_t data[NUM_REGS];
};
#define WRITE_WDATA(dst, i, src) \
  ((wdata_t *)&dst)->data[i] = src
#else
#define WRITE_WDATA(dst, i, src) \
  dst[i] = src
#endif

template <class To, class From>
std::enable_if_t<
    sizeof(To) == sizeof(From) &&
        std::is_trivially_copyable_v<From> &&
        std::is_trivially_copyable_v<To>,
    To>
// constexpr support needs compiler magic
bit_cast(const From &src) noexcept {
  static_assert(std::is_trivially_constructible_v<To>,
                "This implementation additionally requires "
                "destination type to be trivially constructible");
  To dst;
  std::memcpy(&dst, &src, sizeof(To));
  return dst;
}

enum class RoundingMode {
  RNE = 0,
  RTZ = 1,
  RDN = 2,
  RUP = 3,
  RMM = 4
};

std::string frm_to_string(RoundingMode frm) {
  switch (frm) {
    case RoundingMode::RNE: return "RNE";
    case RoundingMode::RTZ: return "RTZ";
    case RoundingMode::RDN: return "RDN";
    case RoundingMode::RUP: return "RUP";
    case RoundingMode::RMM: return "RMM";
    default: return "UNKNOWN";
  }
}

RoundingMode frm_from_string(const std::string &frm_str) {
  if (frm_str == "RNE") return RoundingMode::RNE;
  if (frm_str == "RTZ") return RoundingMode::RTZ;
  if (frm_str == "RDN") return RoundingMode::RDN;
  if (frm_str == "RUP") return RoundingMode::RUP;
  if (frm_str == "RMM") return RoundingMode::RMM;
  throw std::invalid_argument("Invalid RoundingMode: " + frm_str);
}

void init_default_fp_format(uint32_t fmt, int *exp_bits, int *sig_bits) {
  switch (fmt) {
    case 0: // fp32
      *exp_bits = 8;
      *sig_bits = 23;
      break;
    case 1: // tf32
      *exp_bits = 8;
      *sig_bits = 10;
      break;
    case 2: // fp16
      *exp_bits = 5;
      *sig_bits = 10;
      break;
    case 3: // bf16
      *exp_bits = 8;
      *sig_bits = 7;
      break;
    case 4: // fp8 (E4M3)
      *exp_bits = 4;
      *sig_bits = 3;
      break;
    case 5: // bf8 (E5M2)
      *exp_bits = 5;
      *sig_bits = 2;
      break;
    case 8: // mxfp8 (E4M3, E8M0 block scale)
      *exp_bits = 4;
      *sig_bits = 3;
      break;
    case 9: // mxbf8 (E5M2, E8M0 block scale)
      *exp_bits = 5;
      *sig_bits = 2;
      break;
    case 10: // mxfp4 (E2M1, E8M0 block scale)
    case 11: // nvfp4 (E2M1, E4M3 block scale)
    case 12: // lnsf4 (E2M1, LNS8 block scale)
      *exp_bits = 2;
      *sig_bits = 1;
      break;
    default:
      break;
  }
}

// The DUT's valid mask, N * TCU_MAX_ELT_RATIO bits, is driven from a 64-bit word.
static_assert(NUM_REGS * 8 <= 64, "vld_mask wider than 64 bits");

#ifdef USE_FEDP
// The datapath's aligned-window fraction bits for a source format: the
// format classes the build truncates, the full window (-1) otherwise.
static int tfr_align_bits([[maybe_unused]] uint32_t fmt) {
#ifdef VX_CFG_TCU_FEDP_TYPE_TFR
  switch (fmt) {
  case 1:
    return VX_CFG_TCU_ALIGN_BITS_TF32;
  case 2:
  case 3:
    return VX_CFG_TCU_ALIGN_BITS_FP16;
  case 4:
  case 5:
    return VX_CFG_TCU_ALIGN_BITS_FP8;
  default:
    break;
  }
#endif
  return -1;
}
#endif

struct TestConfig {
  uint64_t max_cycles = 1000;
  bool enable_tracing = true;
  bool fused = true;
  uint64_t trace_start = 0;
  uint64_t trace_end = -1ull;
  unsigned int random_seed = 12345;
  uint32_t fmt_s = 0; // Source format
  uint32_t fmt_d = 0; // Destination format (always 0 for float32)
  std::vector<std::string> test_features = {
      "infinities",
      "nans",
      "subnormals",
      "normals",
      "underflow",
      "zeros"};
  int exp_bits = 0; // Exponent bits
  int sig_bits = 0; // Significand bits
#if defined(VX_CFG_TCU_FEDP_TYPE_TFR) && defined(VX_CFG_TCU_ROUND_MODE_RTZ)
  RoundingMode frm = RoundingMode::RTZ; // Rounding mode
#else
  RoundingMode frm = RoundingMode::RNE; // Rounding mode
#endif
#ifdef VX_CFG_TCU_FEDP_TYPE_TFR
  int W = VX_CFG_TCU_ALIGN_BITS_MAX + 1; // Accumulator window width
#else
  int W = 53; // Accumulator window width
#endif
  bool renorm = false; // renormalize product
  uint32_t num_tests = 100000; // Number of tests per feature
  int ulp = 1; // float precision error bits
  int sparsity = 0; // % of zero inputs
  int32_t test_id = -1; // Specific test ID to run (for debugging)
  int sf_a = -1, sf_b = -1; // fixed block scales (debugging), random when negative
  bool scale_sweep = false; // NVFP4: every block scale against its exact value
  bool stream = false;      // a new dot product every cycle instead of one at a time
};

std::ostream &operator<<(std::ostream &os, const TestConfig &config) {
  os << "{max_cycles: " << config.max_cycles
     << ", enable_tracing: " << (config.enable_tracing ? "true" : "false")
     << ", trace_start: " << config.trace_start
     << ", trace_end: " << config.trace_end
     << ", random_seed: " << config.random_seed
     << ", fmt_s: " << config.fmt_s
     << ", fmt_d: " << config.fmt_d
     << ", exp_bits: " << config.exp_bits
     << ", sig_bits: " << config.sig_bits
     << ", frm: " << frm_to_string(config.frm)
     << ", sparsity: " << config.sparsity
     << ", stream: " << (config.stream ? "true" : "false")
     << ", num_tests: " << config.num_tests
     << ", test_id: " << config.test_id
     << ", test_features: {";
  int i = 0;
  for (const auto &f : config.test_features) {
    if (i++ > 0) os << ", ";
    os << f;
  }
  os << "}}";
  return os;
}

static void print_float(const std::string &prefix, float value, bool newline = false) {
  std::cout << prefix << value << " (0x" << std::hex << bit_cast<uint32_t>(value) << ")" << std::dec;
  if (newline) {
    std::cout << std::endl;
  }
}

static void print_float(const std::string &prefix, std::vector<float> &values, bool newline = false) {
  std::cout << prefix << "{";
  for (size_t i = 0; i < values.size(); i++) {
    if (i > 0)
      std::cout << ", ";
    print_float("", values[i], false);
  }
  std::cout << "}";
  if (newline) {
    std::cout << std::endl;
  }
}

static void print_format(const std::string& prefix, uint32_t value, bool newline = false) {
  std::cout << prefix << std::hex << "0x" << value << std::dec;
  if (newline) {
    std::cout << std::endl;
  }
}

static void print_format(const std::string& prefix, std::vector<uint32_t>& values, bool newline = false) {
  std::cout << prefix << "{";
  for (size_t i = 0; i < values.size(); i++) {
    if (i > 0)
      std::cout << ", ";
    print_format("", values[i], false);
  }
  std::cout << "}";
  if (newline) {
    std::cout << std::endl;
  }
}

static int float_fmt_width(int exp_bits, int sig_bits) {
  int element_bits = 1 + exp_bits + sig_bits;
  if (element_bits <= 4) return 4; // fp4 packs eight to a register
  return 8 * ((element_bits + 7) / 8);
}

// Block-scaled (MX/NV) formats carry the 2nd MSB of the format code.
static bool is_mx_fmt(uint32_t fmt) { return (fmt & 0x18) == 0x8; }

#ifdef USE_FEDP
static TfrFedp::Scale mx_scale(uint32_t fmt) {
  switch (fmt) {
  case 11:
    return TfrFedp::Scale::UE4M3;
  case 12:
    return TfrFedp::Scale::LNS8;
  default:
    return TfrFedp::Scale::E8M0;
  }
}
#endif

#ifndef SF
#define SF 1
#endif

static int int_fmt_width(int fmt) {
  switch (fmt) {
  case 16: return 32; // int32
  case 17: return 8;  // int8
  case 18: return 8;  // uint8
  case 19: return 4;  // int4
  case 20: return 4;  // uint4
  default:
    std::cerr << "Unsupported integer format: " << fmt << std::endl;
    std::abort();
  }
}

static int int_fmt_sign(int fmt) {
  switch (fmt) {
  case 16: return true;  // int32
  case 17: return true;  // int8
  case 18: return false; // uint8
  case 19: return true;  // int4
  case 20: return false; // uint4
  default:
    std::cerr << "Unsupported integer format: " << fmt << std::endl;
    std::abort();
  }
}

static void pack_elements(const std::vector<uint32_t> &elements, int element_bits, int num_words, uint32_t *packed) {
  int elements_per_word = 32 / element_bits;
  int elements_mask = (1 << element_bits) - 1;

  for (int i = 0; i < num_words; i++) {
    uint32_t tmp(0);
    for (int j = 0; j < elements_per_word; j++) {
      int elem_idx = i * elements_per_word + j;
      assert(elem_idx < elements.size());
      tmp |= (elements[elem_idx] & elements_mask) << (j * element_bits);
    }
    packed[i] = tmp;
  }
}

#ifndef USE_FEDP
static float dot_product(const uint32_t* A, const uint32_t* B, uint32_t C, int n, int eb, int sb, bool fused) {
  auto to_float = [&](uint32_t x, int ebits, int sbits) -> long double {
    uint32_t sign = (x >> (ebits + sbits)) & 1u;
    uint32_t exp  = (x >> sbits) & ((ebits == 32) ? 0xFFFFFFFFu : ((1u << ebits) - 1u));
    uint32_t frac = x & ((sbits == 32) ? 0xFFFFFFFFu : ((1u << sbits) - 1u));
    uint32_t all1 = (ebits == 32) ? 0xFFFFFFFFu : ((1u << ebits) - 1u);
    uint32_t bias = (1u << (ebits - 1)) - 1u;

    // Zero (preserve sign)
    if (exp == 0 && frac == 0) {
      long double z = 0.0L;
      return sign ? -z : z;
    }
    // Inf / NaN
    if (ebits == 4 && sbits == 3) {
      // FP8 E4M3 exception
      if (exp == 15 && frac == 7) return std::numeric_limits<long double>::quiet_NaN();
    } else
    if (exp == all1) {
      if (frac) return std::numeric_limits<long double>::quiet_NaN();
      return sign ? -std::numeric_limits<long double>::infinity()
                  :  std::numeric_limits<long double>::infinity();
    }
    long double mant;
    int ex;
    if (exp == 0) {
        mant = static_cast<long double>(frac) / static_cast<long double>(1ULL << sbits);
        ex = 1 - bias;
    } else {
        mant = 1.0L + static_cast<long double>(frac) / static_cast<long double>(1ULL << sbits);
        ex = static_cast<int>(exp) - bias;
    }
    long double val = ldexpl(mant, ex);
    return sign ? -val : val;
  };
  auto fadd = [&](long double a, long double b) -> long double {
    return fused ? (a + b) : float(a) + float(b);
  };
  long double sum = 0.0L;
  auto dc = to_float(C, 8, 23);
  for (size_t i = 0; i < n; ++i) {
    auto da = to_float(A[i], eb, sb);
    auto db = to_float(B[i], eb, sb);
    auto prod = da * db;
    sum = fadd(sum, prod);

  }
  sum = fadd(sum, dc);
  return static_cast<float>(sum);
}
#endif

static int32_t dot_product(const int32_t *a, const int32_t *b, int32_t c, uint32_t n) {
  int32_t acc(0);
  for (size_t i = 0; i < n; i++) {
    acc += a[i] * b[i];
  }
  acc += c;
  return acc;
}

static int approximately_equal(float a, float b) {
  if (std::isnan(a) && std::isnan(b))
    return 0;

  if (std::isinf(a) && std::isinf(b))
    return (std::signbit(a) == std::signbit(b)) ? 0 : 1;

  uint32_t xa, xb;
  std::memcpy(&xa, &a, sizeof(a));
  std::memcpy(&xb, &b, sizeof(b));
  uint32_t oa = xa ^ 0x80000000u;
  uint32_t ob = xb ^ 0x80000000u;
  int delta = oa - ob;
  return delta;
}

static inline uint32_t pack_fp_bits(uint32_t sign, uint32_t exp, uint32_t frac, uint32_t exp_bits, uint32_t sig_bits) {
  const uint32_t S = 1u;
  const uint32_t W = S + exp_bits + sig_bits;
  assert(W <= 32);
  const uint32_t sign_mask = 1u;
  const uint32_t exp_mask  = (exp_bits == 32 ? 0xFFFFFFFFu : ((1u << exp_bits) - 1u));
  const uint32_t frac_mask = (sig_bits == 32 ? 0xFFFFFFFFu : ((1u << sig_bits) - 1u));

  sign &= sign_mask;
  exp  &= exp_mask;
  frac &= frac_mask;

  const uint32_t sign_shift = exp_bits + sig_bits;
  const uint32_t exp_shift  = sig_bits;

  return (sign << sign_shift) | (exp << exp_shift) | frac;
}

// Floating-point dot product testbench
class Testbench {
private:
  std::unique_ptr<MODULE> dut_;
#ifdef VCD_OUTPUT
  std::unique_ptr<VerilatedVcdC> trace_;
#endif
#ifdef SAIF_OUTPUT
  std::unique_ptr<VerilatedSaifC> saif_;
#endif
  TestConfig config_;
  uint64_t cycle_count_;
  std::mt19937 rng_;

  void tick() {
    dut_->clk = 0;
    dut_->eval();
  #ifdef VCD_OUTPUT
    if (config_.enable_tracing && (timestamp >= config_.trace_start) && (timestamp < config_.trace_end)) {
      trace_->dump(timestamp);
    }
  #endif
  #ifdef SAIF_OUTPUT
    if (config_.enable_tracing && (timestamp >= config_.trace_start) && (timestamp < config_.trace_end)) {
      saif_->dump(timestamp);
    }
  #endif
    ++timestamp;

    dut_->clk = 1;
    dut_->eval();
  #ifdef VCD_OUTPUT
    if (config_.enable_tracing && (timestamp >= config_.trace_start) && (timestamp < config_.trace_end)) {
      trace_->dump(timestamp);
    }
  #endif
  #ifdef SAIF_OUTPUT
    if (config_.enable_tracing && (timestamp >= config_.trace_start) && (timestamp < config_.trace_end)) {
      saif_->dump(timestamp);
    }
  #endif
    ++timestamp;
    ++cycle_count_;
    fflush(stdout);
  }

  void reset() {
    dut_->reset = 1;
    dut_->enable = 0;
    tick();
    dut_->reset = 0;
  }

  int32_t generate_int_value(bool is_signed, int element_bits, int test_id) {
    uint32_t mask = (element_bits < 32) ? ((1u << element_bits) - 1u) : 0xFFFFFFFFu;
    std::uniform_int_distribution<uint32_t> int_dist(0, mask);

    int32_t value;
    if (test_id == -1) {
      value = int_dist(rng_);
    } else {
      switch (test_id % 4) {
      case 0: // zero
        value = 0;
        break;
      case 1: // min
        if (is_signed) {
          value = (element_bits < 32) ? (1u << (element_bits - 1)) : 0x80000000u;
        } else {
          value = 0;
        }
        break;
      case 2: // max
        if (is_signed) {
          value = (element_bits < 32) ? ((1u << (element_bits - 1)) - 1u) : 0x7FFFFFFFu;
        } else {
          value = mask;
        }
        break;
      default: // random
        value = int_dist(rng_);
        break;
      }
    }

    if (is_signed) {
      value = vortex::sext<int32_t>(value, element_bits);
    }
    return value;
  }

  // A block scale: E8M0 (MX), UE4M3 (NVFP4, NaN at 0x7F) or LNS8 (LNSF4, a
  // Q4.3 log2). Half the draws stay within 2^+-8 of one, the rest span the
  // whole encoding.
  uint8_t generate_scale(uint32_t fmt) {
    std::uniform_int_distribution<int> coin(0, 1);
    if (fmt == 12) {
      std::uniform_int_distribution<int> any(0, 0xff);
      std::uniform_int_distribution<int> near(-64, 63);
      return uint8_t(coin(rng_) ? (near(rng_) & 0x7f) : any(rng_));
    }
    if (fmt == 11) {
      std::uniform_int_distribution<int> any(0, 0x7f);
      std::uniform_int_distribution<int> near(0x30, 0x48);
      return uint8_t(coin(rng_) ? near(rng_) : any(rng_));
    }
    std::uniform_int_distribution<int> any(0, 255);
    std::uniform_int_distribution<int> near(127 - 8, 127 + 8);
    return uint8_t(coin(rng_) ? near(rng_) : any(rng_));
  }

  uint32_t generate_fp_value(const std::string &feature, uint32_t exp_bits, uint32_t sig_bits, uint32_t test_id) {
    const uint32_t all_exp = (exp_bits == 32 ? 0xFFFFFFFFu : ((1u << exp_bits) - 1u));
    const uint32_t max_frac = (sig_bits == 32 ? 0xFFFFFFFFu : ((1u << sig_bits) - 1u));

    std::uniform_int_distribution<uint32_t> bit_dist(0, 0xFFFFFFFFu);
    std::uniform_int_distribution<uint32_t> sign_dist(0, 1);
    std::uniform_int_distribution<uint32_t> exp_norm_dist(1, (all_exp > 0 ? all_exp - 1 : 0)); // [1, all_ones-1]
    std::uniform_int_distribution<uint32_t> frac_dist(0, (max_frac > 0 ? max_frac : 0));
    std::uniform_int_distribution<uint32_t> frac_nz_dist(1, (max_frac > 0 ? max_frac : 1)); // nonzero frac

    auto deterministic_sign = [&](uint32_t salt) -> uint32_t {
      // Mix test_id with salt for reproducible sign selection
      return ((test_id ^ (salt * 0x9E3779B9u)) >> 31) & 1u;
    };

    if (feature == "zeros") {
      // +0 and -0; alternate by test_id for coverage
      uint32_t s = (test_id & 1u) ? 1u : 0u;
      return pack_fp_bits(s, 0u, 0u, exp_bits, sig_bits);

    } else if (feature == "normals") {
      if (exp_bits < 2) {
        // No normal numbers exist; fall back to zero
        return pack_fp_bits(0u, 0u, 0u, exp_bits, sig_bits);
      }
      // Spread some directed cases using test_id to hit edges:
      const uint32_t which = test_id % 5u;
      uint32_t s = (which == 0) ? deterministic_sign(1) : sign_dist(rng_);
      uint32_t e, f;
      switch (which) {
      case 0: // random normal
        e = exp_norm_dist(rng_);
        f = frac_dist(rng_);
        break;
      case 1: // smallest normal: exp=1, frac varies
        e = 1u;
        f = frac_dist(rng_);
        break;
      case 2: // largest finite: exp=all_ones-1, frac=all_ones
        e = (all_exp > 0 ? all_exp - 1 : 0);
        f = max_frac;
        break;
      case 3: // near one: exponent=bias, small fraction
        e = (exp_bits ? ((1u << (exp_bits - 1)) - 1u) : 0u);
        f = (sig_bits ? (frac_dist(rng_) & ((1u << (sig_bits > 4 ? 4 : sig_bits)) - 1u)) : 0u);
        break;
      default: // dense random but still normal
        e = exp_norm_dist(rng_);
        f = frac_dist(rng_);
        break;
      }
      return pack_fp_bits(s, e, f, exp_bits, sig_bits);

    } else if (feature == "underflow") {
      // Normals at 2^-75..2^-60, so that products and their sums land near
      // FP32's subnormal range (2^-149..2^-126). Formats whose exponent range
      // cannot reach that far get their smallest normals.
      const int bias = (1 << (exp_bits - 1)) - 1;
      // The FP32 C addend sits in the result's range: 2^-140..2^-120.
      std::uniform_int_distribution<int> exp_tiny_dist((sig_bits == 23) ? -140 : -75, (sig_bits == 23) ? -120 : -60);
      int e = bias + exp_tiny_dist(rng_);
      e = std::max(1, std::min(e, (int)all_exp - 1));
      return pack_fp_bits(sign_dist(rng_), (uint32_t)e, frac_dist(rng_), exp_bits, sig_bits);

    } else if (feature == "subnormals") {
      // exp = 0, frac != 0
      if (sig_bits == 0) {
        // No fraction field -> subnormals don't exist; return zero
        return pack_fp_bits(0u, 0u, 0u, exp_bits, sig_bits);
      }
      uint32_t s = sign_dist(rng_);
      // Bias test_id to sometimes hit smallest and largest subnormals
      const uint32_t which = test_id % 3u;
      uint32_t f;
      if (which == 0)
        f = 1u; // smallest subnormal (lsb)
      else if (which == 1)
        f = max_frac; // largest subnormal
      else
        f = frac_nz_dist(rng_);
      return pack_fp_bits(s, 0u, f, exp_bits, sig_bits);

    } else if (feature == "infinities") {
      // exp = all ones, frac = 0
      uint32_t s = deterministic_sign(2);
      uint32_t e = all_exp;
      uint32_t f = 0u;
      return pack_fp_bits(s, e, f, exp_bits, sig_bits);

    } else if (feature == "nans") {
      // exp = all ones, frac != 0. Prefer quiet NaNs by setting MSB of fraction.
      if (sig_bits == 0) {
        // If there is no fraction field, you can't encode a NaN distinct from Inf; return Inf pattern.
        uint32_t s = deterministic_sign(3);
        return pack_fp_bits(s, all_exp, 0u, exp_bits, sig_bits);
      }
      uint32_t s = sign_dist(rng_);
      uint32_t e = all_exp;
      uint32_t quiet_bit = 1u << (sig_bits - 1); // top frac bit
      uint32_t payload = frac_dist(rng_) & (quiet_bit - 1u);
      if (payload == 0u)
        payload = 1u;                   // ensure nonzero payload
      uint32_t f = quiet_bit | payload; // make it a qNaN
      return pack_fp_bits(s, e, f, exp_bits, sig_bits);

    } else {
      std::cout << "Unknown feature: " << feature << std::endl;
      std::abort();
    }
  }

public:

  Testbench(const TestConfig &cfg)
    : config_(cfg)
    , cycle_count_(0)
    , rng_(config_.random_seed) {
    Verilated::traceEverOn(config_.enable_tracing);
    dut_ = std::make_unique<MODULE>();
#ifdef VCD_OUTPUT
    if (config_.enable_tracing) {
      trace_ = std::make_unique<VerilatedVcdC>();
      dut_->trace(trace_.get(), 99);
      const char* vcd_file = std::getenv("VCD_FILE");
      trace_->open(vcd_file ? vcd_file : "trace.vcd");
    }
#endif
#ifdef SAIF_OUTPUT
    if (config_.enable_tracing) {
      saif_ = std::make_unique<VerilatedSaifC>();
      dut_->trace(saif_.get(), 99);
      const char* saif_file = std::getenv("SAIF_FILE");
      saif_->open(saif_file ? saif_file : "trace.saif");
    }
#endif
    dut_->clk = 0;
    dut_->reset = 0;
    dut_->enable = 0;
  #ifdef VX_CFG_TCU_FEDP_TYPE_TFR
    dut_->vld_mask = 0;
  #endif
    dut_->fmt_s = config_.fmt_s;
    dut_->fmt_d = config_.fmt_d;
    for (int i = 0; i < NUM_REGS; i++) {
      WRITE_WDATA(dut_->a_row, i, 0);
      WRITE_WDATA(dut_->b_col, i, 0);
    }
    dut_->c_val = 0;
  }

  ~Testbench() {
#ifdef VCD_OUTPUT
    if (trace_) {
      trace_->close();
    }
#endif
#ifdef SAIF_OUTPUT
    if (saif_) {
      saif_->close();
    }
#endif
  }

  bool test_integers() {
    std::cout << "Testing integer format" << std::endl;

    // Calculate how many elements we can fit in NUM_REGS VX_CFG_XLEN words
    bool is_signed = int_fmt_sign(config_.fmt_s);
    int element_bits = int_fmt_width(config_.fmt_s);
    int elements_per_word = 32 / element_bits;
    int total_elements = NUM_REGS * elements_per_word;

    // Determine bits per element in vld_mask depending on element packing size
    int vld_bits_per_elem = 32 / elements_per_word / 4;
    uint64_t elem_vld_mask = (1ull << vld_bits_per_elem) - 1;

    std::cout << "  elements_per_word=" << elements_per_word << ", total_elements=" << total_elements << std::endl;

    std::uniform_int_distribution<int> sparsity_dist(0, 99);

    struct IntCase {
      int test_id;
      std::vector<uint32_t> a_values, b_values;
      int32_t c_value, expected;
    };
    auto check_int = [&](IntCase &t, int32_t dut_result) {
      if (dut_result == t.expected)
        return true;
      std::cout << "Test:" << t.test_id << " failed:" << std::endl;
      print_format("  a_values=", t.a_values, true);
      print_format("  b_values=", t.b_values, true);
      print_format("  c_value=", t.c_value, true);
      print_format("  expected=", t.expected, true);
      print_format("  actual=", dut_result, true);
      return false;
    };
    std::deque<IntCase> pending;

    for (int test_id = 0; test_id < config_.num_tests; test_id++) {
      std::vector<uint32_t> a_values(total_elements), b_values(total_elements);

      bool a_enable = (test_id % 3) == 0;
      bool b_enable = (test_id % 3) == 1;
      bool c_enable = (test_id % 3) == 2;
      uint64_t current_vld_mask = 0;

      for (int i = 0; i < total_elements; i++) {
        bool is_sparse = (config_.sparsity > 0) && (sparsity_dist(rng_) < config_.sparsity);

        if (is_sparse) {
          a_values[i] = 0;
        } else {
          a_values[i] = generate_int_value(is_signed, element_bits, (a_enable && i == 0) ? test_id : -1);
          current_vld_mask |= (elem_vld_mask << (i * vld_bits_per_elem));
        }
        b_values[i] = generate_int_value(is_signed, element_bits, (b_enable && i == 0) ? test_id : -1);
      }

      int32_t c_value = generate_int_value(true, 32, c_enable ? test_id : -1);

      // Pack into VX_CFG_XLEN words
      uint32_t a_packed[NUM_REGS], b_packed[NUM_REGS];
      pack_elements(a_values, element_bits, NUM_REGS, a_packed);
      pack_elements(b_values, element_bits, NUM_REGS, b_packed);

      // Apply to DUT
      for (int i = 0; i < NUM_REGS; i++) {
        WRITE_WDATA(dut_->a_row, i, a_packed[i]);
        WRITE_WDATA(dut_->b_col, i, b_packed[i]);
      }
      dut_->c_val = c_value;
      dut_->fmt_s = config_.fmt_s;
      dut_->enable = 1;
    #ifdef VX_CFG_TCU_FEDP_TYPE_TFR
      dut_->vld_mask = current_vld_mask;
    #endif

      int32_t expected = dot_product((const int32_t *)a_values.data(), (const int32_t *)b_values.data(), c_value, total_elements);

      if (config_.stream) {
        // One dot product per cycle: the result of the one issued LATENCY
        // cycles ago is on d_val after this cycle's edge.
        tick();
        pending.push_back({test_id, a_values, b_values, c_value, expected});
        if (pending.size() == size_t(LATENCY)) {
          if (!check_int(pending.front(), dut_->d_val))
            return false;
          pending.pop_front();
        }
        continue;
      }

      // Run for latency cycles
      for (int i = 0; i < LATENCY; i++) {
        tick();
      #ifdef VX_CFG_TCU_FEDP_TYPE_TFR
        dut_->vld_mask = 0;
      #endif
      }
      // Add one idle cycles between tests
      dut_->enable = 0;
      tick();

      IntCase t{test_id, a_values, b_values, c_value, expected};
      if (!check_int(t, dut_->d_val))
        return false;
    }

    // Drain a stream: idle issues push the last results out.
#ifdef VX_CFG_TCU_FEDP_TYPE_TFR
    dut_->vld_mask = 0;
#endif
    while (!pending.empty()) {
      tick();
      if (!check_int(pending.front(), dut_->d_val))
        return false;
      pending.pop_front();
    }

    return true;
  }

  bool test_floating_points(const std::vector<std::string> &features_to_test) {
    if (features_to_test.empty()) return true;

    // Calculate how many elements we can fit in NUM_REGS VX_CFG_XLEN words
    int element_bits = float_fmt_width(config_.exp_bits, config_.sig_bits);
    int elements_per_word = 32 / element_bits;
    int total_elements = NUM_REGS * elements_per_word;

    // Determine bits per element in vld_mask depending on element packing size
    int vld_bits_per_elem = 32 / elements_per_word / 4;
    uint64_t elem_vld_mask = (1ull << vld_bits_per_elem) - 1;

    const uint32_t NT = config_.num_tests;
    const uint32_t NF = features_to_test.size();
    const uint32_t tests_per_feature = (NT + NF - 1) / NF;

  #ifdef USE_FEDP
    TfrFedp fedp(config_.exp_bits, config_.sig_bits, (int)config_.frm, config_.W, config_.renorm, false,
                 tfr_align_bits(config_.fmt_s));
#endif

    uint32_t skipped = 0;
    std::uniform_int_distribution<int> sparsity_dist(0, 99);

    struct FloatCase {
      int test_id;
      std::string feature;
      std::vector<float> a_values_float, b_values_float;
      std::vector<uint32_t> a_value_hex, b_value_hex;
      uint32_t c_value_hex;
      float c_value_float;
      bool mx;
      std::vector<uint8_t> sf_a, sf_b;
      float expected;
    };
    auto check_float = [&](FloatCase &t, float dut_result) {
      int delta = approximately_equal(dut_result, t.expected);
      if (abs(delta) <= config_.ulp)
        return true;
      std::cout << "Test #" << t.test_id << " (" << t.feature << ") failed:" << std::endl;

      std::cout << "  scenario='[";
      for (int i = 0; i < total_elements; i++) {
        if (i > 0)
          std::cout << ",";
        print_format("", t.a_value_hex[i], false);
      }
      std::cout << "];[";
      for (int i = 0; i < total_elements; i++) {
        if (i > 0)
          std::cout << ",";
        print_format("", t.b_value_hex[i], false);
      }
      std::cout << "];" << std::hex << "0x" << t.c_value_hex << std::dec << "';" << std::endl;

      print_float("  af_values=", t.a_values_float, true);
      print_format("  ax_values=", t.a_value_hex, true);
      print_float("  bf_values=", t.b_values_float, true);
      print_format("  bx_values=", t.b_value_hex, true);
      print_float("  c_value=", t.c_value_float, true);
      if (t.mx) {
        std::cout << "  sf_a=" << std::hex;
        for (int k = 0; k < SF; ++k)
          std::cout << " 0x" << int(t.sf_a[k]);
        std::cout << ", sf_b=";
        for (int k = 0; k < SF; ++k)
          std::cout << " 0x" << int(t.sf_b[k]);
        std::cout << std::dec << std::endl;
      }
      print_float("  expected=", t.expected, true);
      print_float("  actual=", dut_result, true);
      std::cout << "  delta=" << delta << std::endl;
      return false;
    };
    std::deque<FloatCase> pending;

    for (int test_id = 0; test_id < NT; test_id++) {
      // select feature to test
      int feature_id = test_id / tests_per_feature;
      if (feature_id >= NF) break; // prevent overflow if division rounding goes out of bounds
      std::string feature = features_to_test[feature_id];

      std::vector<float> a_values_float(total_elements), b_values_float(total_elements);
      std::vector<uint32_t> a_value_hex(total_elements), b_value_hex(total_elements);

      bool a_enable = (test_id % 3) == 0;
      bool b_enable = (test_id % 3) == 1;
      bool c_enable = (test_id % 3) == 2;
      if (feature == "underflow") {
        // every term tiny, or the largest product hides the underflow
        a_enable = b_enable = c_enable = true;
      }
      uint64_t current_vld_mask = 0;

      for (int i = 0; i < total_elements; i++) {
        bool is_sparse = (config_.sparsity > 0) && (sparsity_dist(rng_) < config_.sparsity);

        if (is_sparse) {
          a_value_hex[i] = pack_fp_bits(0u, 0u, 0u, config_.exp_bits, config_.sig_bits);
          a_values_float[i] = 0.0f;
        } else {
          a_value_hex[i] = generate_fp_value((a_enable && ((i & 0x1) == 0 || feature == "underflow")) ? feature : "normals", config_.exp_bits, config_.sig_bits, test_id);
          a_values_float[i] = cvt_custom_to_f32(a_value_hex[i], config_.exp_bits, config_.sig_bits, (int)config_.frm, nullptr);
          current_vld_mask |= (elem_vld_mask << (i * vld_bits_per_elem));
        }

        b_value_hex[i] = generate_fp_value((b_enable && ((i & 0x1) == 0 || feature == "underflow")) ? feature : "normals", config_.exp_bits, config_.sig_bits, test_id);
        b_values_float[i] = cvt_custom_to_f32(b_value_hex[i], config_.exp_bits, config_.sig_bits, (int)config_.frm, nullptr);
      }

      // generate_fp_value returns the FP32 bit pattern, not a value
      uint32_t c_value_hex = generate_fp_value(c_enable ? feature : "normals", 8, 23, test_id);
      float c_value_float;
      std::memcpy(&c_value_float, &c_value_hex, sizeof(float));

      // Block scales, one per scale slot; lane l (two per register) takes
      // slot l * SF / lanes, as the datapath maps them.
      const bool mx = is_mx_fmt(config_.fmt_s);
      const int lanes = 2 * NUM_REGS;
      uint8_t sf_slot_a[SF] = {}, sf_slot_b[SF] = {};
      std::vector<uint8_t> sf_lane_a(lanes), sf_lane_b(lanes);
      if (mx) {
        for (int k = 0; k < SF; ++k) {
          sf_slot_a[k] = generate_scale(config_.fmt_s);
          sf_slot_b[k] = generate_scale(config_.fmt_s);
          if (config_.sf_a >= 0) sf_slot_a[k] = uint8_t(config_.sf_a);
          if (config_.sf_b >= 0) sf_slot_b[k] = uint8_t(config_.sf_b);
        }
        for (int l = 0; l < lanes; ++l) {
          sf_lane_a[l] = sf_slot_a[(l * SF) / lanes];
          sf_lane_b[l] = sf_slot_b[(l * SF) / lanes];
        }
      }
      // skip if not in selected test id
      if (config_.test_id >= 0 && test_id != config_.test_id)
        continue;

      if (config_.test_id >= 0 || (test_id % tests_per_feature) == 0) {
        std::cout << "Testing floating-point feature: " << feature << std::endl;
      }

      // Pack into VX_CFG_XLEN words
      std::vector<uint32_t> a_packed(NUM_REGS), b_packed(NUM_REGS);
      pack_elements(a_value_hex, element_bits, NUM_REGS, a_packed.data());
      pack_elements(b_value_hex, element_bits, NUM_REGS, b_packed.data());

#ifdef USE_FEDP
      float expected = mx ? fedp(a_packed.data(), b_packed.data(), c_value_float, NUM_REGS,
                                 sf_lane_a.data(), sf_lane_b.data(), mx_scale(config_.fmt_s), SF, LNSF4_AL)
                          : fedp(a_packed.data(), b_packed.data(), c_value_float, NUM_REGS);
#else
      float expected = dot_product(a_value_hex.data(), b_value_hex.data(),
        c_value_hex, total_elements, config_.exp_bits, config_.sig_bits, config_.fused);
#endif
      FloatCase t{test_id, feature, a_values_float, b_values_float, a_value_hex, b_value_hex,
                  c_value_hex, c_value_float, mx,
                  std::vector<uint8_t>(sf_slot_a, sf_slot_a + SF),
                  std::vector<uint8_t>(sf_slot_b, sf_slot_b + SF), expected};

      if (config_.stream) {
        // One dot product per cycle, as for integers.
        drive_dut(a_packed.data(), b_packed.data(), c_value_hex, sf_slot_a, sf_slot_b, current_vld_mask);
        tick();
        pending.push_back(std::move(t));
        if (pending.size() == size_t(LATENCY)) {
          if (!check_float(pending.front(), d_float()))
            return false;
          pending.pop_front();
        }
        continue;
      }

      float dut_result = run_dut(a_packed.data(), b_packed.data(), c_value_hex,
                                 sf_slot_a, sf_slot_b, current_vld_mask);
      if (!check_float(t, dut_result))
        return false;
    }

    // Drain a stream: idle issues push the last results out.
#ifdef VX_CFG_TCU_FEDP_TYPE_TFR
    dut_->vld_mask = 0;
#endif
    while (!pending.empty()) {
      tick();
      if (!check_float(pending.front(), d_float()))
        return false;
      pending.pop_front();
    }

    if (skipped > 0) {
      std::cout << "  Skipped " << skipped << " invalid test(s) that produced NaN or Inf" << std::endl;
    }

    return true;
  }

  // Present one dot product's operands for the next edge.
  void drive_dut(const uint32_t *a_packed, const uint32_t *b_packed, uint32_t c_bits,
                 const uint8_t *sf_slot_a, const uint8_t *sf_slot_b, uint64_t vld_mask) {
#ifdef VX_CFG_TCU_MX_ENABLE
    std::memcpy(&dut_->sf_a, sf_slot_a, SF);
    std::memcpy(&dut_->sf_b, sf_slot_b, SF);
#else
    (void)sf_slot_a;
    (void)sf_slot_b;
#endif
    for (int i = 0; i < NUM_REGS; i++) {
      WRITE_WDATA(dut_->a_row, i, a_packed[i]);
      WRITE_WDATA(dut_->b_col, i, b_packed[i]);
    }
    dut_->c_val = c_bits;
    dut_->fmt_s = config_.fmt_s;
    dut_->enable = 1;
#ifdef VX_CFG_TCU_FEDP_TYPE_TFR
    dut_->vld_mask = vld_mask;
#else
    (void)vld_mask;
#endif
  }

  float d_float() {
    uint32_t bits = dut_->d_val;
    float result;
    std::memcpy(&result, &bits, sizeof(float));
    return result;
  }

  // One dot product through the datapath: drive the operands, wait LATENCY
  // cycles plus one idle cycle, and return d.
  float run_dut(const uint32_t *a_packed, const uint32_t *b_packed, uint32_t c_bits,
                const uint8_t *sf_slot_a, const uint8_t *sf_slot_b, uint64_t vld_mask) {
    drive_dut(a_packed, b_packed, c_bits, sf_slot_a, sf_slot_b, vld_mask);
    for (int i = 0; i < LATENCY; i++) {
      tick();
#ifdef VX_CFG_TCU_FEDP_TYPE_TFR
      dut_->vld_mask = 0;
#endif
    }
    dut_->enable = 0;
    tick();
    return d_float();
  }

  // NVFP4 block scales against the UE4M3 definition rather than TfrFedp,
  // which shares the datapath's decode: an exponent field of 0 is subnormal
  // (no hidden bit, exponent 1). With every element 1.0 and c = 0, d is
  // exactly total_elements * scale_a * scale_b. Every byte encoding (0x00..0xFF,
  // bit 7 padding and 0x7F/0xFF NaN included) is swept on A with B at 1.0 (0x38),
  // then on B; the datapath and TfrFedp must both give the exact value.
  bool test_nvfp4_scales() {
    if (config_.fmt_s != 11) {
      std::cout << "--scale-sweep needs --fmt=11 (nvfp4)" << std::endl;
      return false;
    }
    const int element_bits = float_fmt_width(config_.exp_bits, config_.sig_bits);
    const int elements_per_word = 32 / element_bits;
    const int total_elements = NUM_REGS * elements_per_word;
    const int lanes = 2 * NUM_REGS;
    const int vld_bits_per_elem = 32 / elements_per_word / 4;
    uint64_t vld_mask = 0;
    for (int i = 0; i < total_elements; i++)
      vld_mask |= ((1ull << vld_bits_per_elem) - 1) << (i * vld_bits_per_elem);

    std::vector<uint32_t> ones(total_elements, 0x2); // E2M1 1.0
    std::vector<uint32_t> a_packed(NUM_REGS), b_packed(NUM_REGS);
    pack_elements(ones, element_bits, NUM_REGS, a_packed.data());
    pack_elements(ones, element_bits, NUM_REGS, b_packed.data());
#ifdef USE_FEDP
    TfrFedp fedp(config_.exp_bits, config_.sig_bits, (int)config_.frm, config_.W, config_.renorm, false,
                 tfr_align_bits(config_.fmt_s));
#endif
    auto ue4m3 = [](int sf) {
      int e = (sf >> 3) & 0xf, m = sf & 0x7;
      return e ? std::ldexp(double(8 + m), e - 10) : std::ldexp(double(m), -9);
    };

    int checked = 0;
    for (int side = 0; side < 2; ++side) {
      for (int sf = 0; sf < 256; ++sf) { // bit 7 is padding; 0x7f and 0xff are NaN
        const uint8_t sfa = side ? 0x38 : uint8_t(sf);
        const uint8_t sfb = side ? uint8_t(sf) : 0x38;
        const bool expect_nan = (sf & 0x7f) == 0x7f;
        const float expected = expect_nan
            ? NAN
            : float(total_elements * ue4m3(sfa) * ue4m3(sfb));
        uint8_t sf_slot_a[SF], sf_slot_b[SF];
        for (int k = 0; k < SF; ++k) {
          sf_slot_a[k] = sfa;
          sf_slot_b[k] = sfb;
        }
        std::vector<uint8_t> sf_lane_a(lanes, sfa), sf_lane_b(lanes, sfb);

        const float dut_result = run_dut(a_packed.data(), b_packed.data(), 0,
                                         sf_slot_a, sf_slot_b, vld_mask);
#ifdef USE_FEDP
        const float model = fedp(a_packed.data(), b_packed.data(), 0.0f, NUM_REGS,
                                 sf_lane_a.data(), sf_lane_b.data(), TfrFedp::Scale::UE4M3, SF);
#else
        const float model = expected;
#endif
        const bool ok = expect_nan
            ? (std::isnan(dut_result) && std::isnan(model))
            : (dut_result == expected && model == expected && !std::signbit(dut_result));
        if (!ok) {
          std::cout << "NVFP4 scale sweep failed: sf_a=0x" << std::hex << int(sfa)
                    << ", sf_b=0x" << int(sfb) << std::dec << std::endl;
          print_float("  expected=", expected, true);
          print_float("  actual=", dut_result, true);
          print_float("  TfrFedp=", model, true);
          return false;
        }
        ++checked;
      }
    }
    std::cout << "NVFP4 scale sweep: " << checked << " scale(s) exact" << std::endl;
    return true;
  }

  bool run_tests() {
    this->reset();

    if (config_.scale_sweep) {
      if (!test_nvfp4_scales())
        return false;
      std::cout << "Simulation completed in " << cycle_count_ << " cycles" << std::endl;
      return true;
    }

    if (config_.fmt_s >= 16) {
      if (!test_integers()) {
        return false;
      }
    } else {
      if (!test_floating_points(config_.test_features)) {
        return false;
      }
    }

    if (config_.test_id >= 0) {
      std::cout << "Test #" << config_.test_id << " PASSED!" << std::endl;
    } else {
      std::cout << config_.num_tests << " test(s) PASSED!" << std::endl;
    }

    std::cout << "Simulation completed in " << cycle_count_ << " cycles" << std::endl;
    return true;
  }
};

TestConfig parse_args(int argc, char **argv) {
  TestConfig config_;

  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];
    if (arg == "--no-trace") {
      config_.enable_tracing = false;
    } else if (arg == "--no-fused") {
      config_.fused = false;
    } else if (arg.substr(0, 11) == "--features=") {
      config_.test_features.clear();
      std::string features_str = arg.substr(11);
      std::stringstream ss(features_str);
      std::string str = ss.str();
      size_t pos = 0;
      while ((pos = str.find_first_not_of(" ,;", pos)) != std::string::npos) {
        auto end = str.find_first_of(" ,;", pos);
        auto item = str.substr(pos, end - pos);
        config_.test_features.push_back(item);
        pos = end;
      }
    } else if (arg.substr(0, 6) == "--fmt=") {
      config_.fmt_s = std::stoi(arg.substr(6));
    } else if (arg.substr(0, 6) == "--ext=") {
      config_.exp_bits = std::stoi(arg.substr(6));
    } else if (arg.substr(0, 6) == "--sig=") {
      config_.sig_bits = std::stoi(arg.substr(6));
    } else if (arg.substr(0, 6) == "--frm=") {
      config_.frm = frm_from_string(arg.substr(6));
    } else if (arg.substr(0, 4) == "--W=") {
      config_.W = std::stoi(arg.substr(4));
    } else if (arg == "--renorm") {
      config_.renorm = true;
    } else if (arg.substr(0, 6) == "--ulp=") {
      config_.ulp = std::stoi(arg.substr(6));
    } else if (arg == "--stream") {
      config_.stream = true;
    } else if (arg.substr(0, 11) == "--sparsity=") {
      config_.sparsity = std::stoi(arg.substr(11));
    } else if (arg.substr(0, 8) == "--tests=") {
      config_.num_tests = std::stoi(arg.substr(8));
    } else if (arg.substr(0, 7) == "--test=") {
      config_.test_id = std::stoi(arg.substr(7));
    } else if (arg.substr(0, 6) == "--sfa=") {
      config_.sf_a = std::stoi(arg.substr(6), nullptr, 0);
    } else if (arg.substr(0, 6) == "--sfb=") {
      config_.sf_b = std::stoi(arg.substr(6), nullptr, 0);
    } else if (arg == "--scale-sweep") {
      config_.scale_sweep = true;
    } else if (arg.substr(0, 7) == "--seed=") {
      config_.random_seed = std::stoi(arg.substr(7));
    } else {
      std::cout << "Usage: " << argv[0] << " [options]" << std::endl;
      std::cout << "Options:" << std::endl;
      std::cout << "  --no-fused       Enable discrete Mul and Add pipeline" << std::endl;
      std::cout << "  --no-trace       Disable VCD tracing" << std::endl;
      std::cout << "  --features=LIST  Semicolon-separated list of features to test (default: infinities;nans;subnormals;normals;underflow;zeros)" << std::endl;
      std::cout << "  --fmt=<id>       Set source format code" << std::endl;
      std::cout << "  --ext=BITS       Exponent bits for custom format" << std::endl;
      std::cout << "  --sig=BITS       Significand bits for custom format" << std::endl;
      std::cout << "  --frm=MODE       Rounding mode (RNE, RZ, RU, RD, RM)" << std::endl;
      std::cout << "  --W <value>      Accumulator window width W" << std::endl;
      std::cout << "  --renorm         Renormalize product" << std::endl;
      std::cout << "  --ulp=<value>    Adjust floats precision error bits" << std::endl;
      std::cout << "  --sparsity=<%>   Percentage of zero inputs (0-100)" << std::endl;
      std::cout << "  --stream         Issue a dot product every cycle" << std::endl;
      std::cout << "  --seed <value>   Set random seed" << std::endl;
      std::cout << "  --scale-sweep    NVFP4: check every block scale against its exact value" << std::endl;
      std::cout << "  --tests <count>  Number of tests to run (default: 100000)" << std::endl;
      std::cout << "  --test <id>      Run the specified test only" << std::endl;
      std::cout << "  --help           Show this help message" << std::endl;
      exit(0);
    }
  }

  if (config_.fmt_s >= 16) {
    // Integer formats
    config_.fmt_d = 16;
    if (config_.exp_bits != 0 || config_.sig_bits != 0) {
      std::cerr << "Error: Exponent and significand bits should not be set for integer formats" << std::endl;
      exit(1);
    }
  } else {
    // Floating-point formats
    if (config_.exp_bits == 0 && config_.sig_bits == 0) {
      init_default_fp_format(config_.fmt_s, &config_.exp_bits, &config_.sig_bits);
    }

    // Validate parameters
    int total_bits = 1 + config_.exp_bits + config_.sig_bits;
    if (total_bits > 32) {
      std::cout << "Error: Total bits (1 + exp_bits + sig_bits) cannot exceed 32" << std::endl;
      exit(1);
    }
  }

  return config_;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  TestConfig config = parse_args(argc, argv);
  std::cout << "Using configuration: " << config << std::endl;
  Testbench testbench(config);
  if (!testbench.run_tests()) {
    return 1;
  }

  return 0;
}
