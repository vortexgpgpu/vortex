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

#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef FEDP_TRACE
#define FEDP_LOG(...) std::fprintf(stderr, __VA_ARGS__);
#else
#define FEDP_LOG(...)
#endif

#ifdef FEDP_RTL_WATCH
#define RTL_WATCH(...) std::fprintf(stderr, __VA_ARGS__)
#else
#define RTL_WATCH(...)
#endif

class TfrFedp {
public:
  // W - 1 is the aligned window's fraction-bit count; align_bits (default:
  // the full window) truncates this format's terms to fewer.
  explicit TfrFedp(int exp_bits = 5, int sig_bits = 10, int frm = 0, int W = 25, bool renorm = false, bool no_window = false,
                   int align_bits = -1)
      : exp_bits_(exp_bits)
      , sig_bits_(sig_bits)
      , frm_(frm)
      , W_(W)
      , trunc_((align_bits < 0) ? 0 : (W - 1) - align_bits)
      , renorm_(renorm)
      , no_window_(no_window) {
    FEDP_LOG("[ctor] fmt=e%dm%d, frm=%d, W=%d, renorm_=%s, no_window_=%s\n",
        exp_bits_, sig_bits_, frm_, W_, (renorm_ ? "true" : "false"), (no_window_ ? "true" : "false"));
    assert(exp_bits_ > 0 && exp_bits_ <= 8);
    assert(sig_bits_ > 0 && sig_bits_ <= 10);
    assert(frm_ >= 0 && frm_ <= 4);
    assert(W_ >= 25 && W_ <= 49 && trunc_ >= 0 && trunc_ < W_);
  }

  void set_format(int exp_bits, int sig_bits, int align_bits = -1) {
    exp_bits_ = exp_bits;
    sig_bits_ = sig_bits;
    trunc_ = (align_bits < 0) ? 0 : (W_ - 1) - align_bits;
    req_id_ = 0;
    assert(exp_bits_ > 0 && exp_bits_ <= 8);
    assert(sig_bits_ > 0 && sig_bits_ <= 10);
    assert(trunc_ >= 0 && trunc_ < W_);
  }

  // Block-scale encodings: E8M0 (MXFP8/MXBF8/MXFP4), UE4M3 (NVFP4) or LNS8
  // (LNSF4: a Q4.3 log2 scale).
  enum class Scale {
    E8M0,
    UE4M3,
    LNS8
  };

  // Block-scaled formats: one scale byte per lane for A and B, two lanes per
  // 32-bit register (a lane is 16 bits of it: two fp8 or four fp4 elements).
  // sf_slots is the datapath's scale-slot count; the lanes split evenly
  // across the slots, and a UE4M3 or LNS8 slot's lanes are reduced as one
  // term. antilog_bits is the LNS8 antilog table's fraction width
  // (VX_CFG_TCU_LNSF4_ANTILOG_BITS).
  float operator()(const uint32_t *a, const uint32_t *b, float c, uint32_t n,
                   const uint8_t *sf_a, const uint8_t *sf_b,
                   Scale scale = Scale::E8M0, uint32_t sf_slots = 1,
                   int antilog_bits = 5) {
    assert(antilog_bits >= 2 && antilog_bits <= 8);
    sf_a_ = sf_a;
    sf_b_ = sf_b;
    scale_ = scale;
    sf_slots_ = sf_slots;
    antilog_bits_ = antilog_bits;
    float d = (*this)(a, b, c, n);
    sf_a_ = sf_b_ = nullptr;
    scale_ = Scale::E8M0;
    sf_slots_ = 1;
    return d;
  }

  float operator()(const uint32_t *a, const uint32_t *b, float c, uint32_t n) {
    const auto c_enc = bitsFromF32(c);
    rtl_watch_s0(a, b, c_enc, n);

    const auto c_dec = decode_input(c_enc, 8, 23);
    const auto c_term = decodeC_to_common(c_dec);

    const auto &mul_res = (exp_bits_ == 2 && sig_bits_ == 1)
                              ? multiply_f4(a, b, n, c_term)
                              : multiply_to_common(decode_inputs(a, b, n), c_term);

    rtl_watch_s1(mul_res, c_term, c_enc);

    HR_ = 32 - lzcN(mul_res.terms.size() - 1, 32);

    const auto &aln = alignment(mul_res);

    rtl_watch_s2(aln, mul_res, c_term, c_enc);

    const auto acc = accumulate(aln);

    rtl_watch_s3(acc, mul_res, c_term, c_enc);

    const auto nrm = normalize(acc);

    rtl_watch_norm(nrm, acc.flags, mul_res.L);

    const auto out = rounding(nrm);
    rtl_watch_s4(out);

    ++req_id_;

    return f32FromBits(out);
  }

private:
  enum FRM_TYPE { FRM_RNE = 0, FRM_RTZ = 1, FRM_RDN = 2, FRM_RUP = 3, FRM_RMM = 4 };

  static const uint8_t FL_NAN  = 1;
  static const uint8_t FL_PINF = 2;
  static const uint8_t FL_NINF = 4;

  static const int F32_BIAS = 127;
  static const int EXP_POS_BIAS = 128;

  struct dec_t {
    int  sign;
    int  frac;
    int  exp;
    bool is_zero;
    bool is_sub;
  };
  struct cterm_t {
    int sign;
    int Mc;
    int Ec;
    int cls;
    int sp;
  };

  struct pterm_t {
    int sign;
    int Mp;
  };

  struct mul_res_t {
    std::vector<pterm_t> terms;
    int L;
    std::vector<int> shifts;
    uint8_t flags;
  };

  struct align_t {
    std::vector<uint64_t> terms;
    int sticky;
    int L;
    uint8_t flags;
    std::vector<uint64_t> dbg_aln_sigs;
    std::vector<int> dbg_sticky_bits;
  };
  struct acc_t {
    uint64_t V;
    int sticky;
    int L;
    uint8_t flags;
  };
  struct nrm_t {
    int sign;
    uint32_t kept;
    int g;
    int st;
    int e;
    uint8_t flags;
    // Debug info
    uint64_t abs_sum;
    int shift_amt;
    bool round_up;
  };

  // -------- utils --------
  static inline uint32_t bitsFromF32(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
  static inline float f32FromBits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
  static inline int bias(int eb) { return (1 << (eb - 1)) - 1; }
  static inline int sext7(uint32_t x) { return int(int8_t(uint8_t(x << 1))) >> 1; }
  static inline int lzcN(uint32_t x, int w) { if (!x) return w; return __builtin_clz(x) - (32 - w); }
  static inline uint64_t sign_ext(uint64_t x, uint32_t width) {
    uint64_t mask = 1ull << (width - 1);
    x = x & ((1ull << width) - 1);
    return (x ^ mask) - mask;
  }

  // -------- [RTL-WATCH] helpers --------
  inline void rtl_watch_s0([[maybe_unused]] const uint32_t* a, [[maybe_unused]] const uint32_t* b, [[maybe_unused]] uint32_t c_enc, [[maybe_unused]] uint32_t n) {
#ifdef FEDP_RTL_WATCH
    RTL_WATCH("[RTL_WATCH] FEDP-S0(%lu): a_row=", req_id_);
    RTL_WATCH("{");
    for (int i = (int)n - 1; i >= 0; --i) {
      RTL_WATCH("0x%x", a[i]);
      if (i > 0) RTL_WATCH(", ");
    }
    RTL_WATCH("}, b_col={");
    for (int i = (int)n - 1; i >= 0; --i) {
      RTL_WATCH("0x%x", b[i]);
      if (i > 0) RTL_WATCH(", ");
    }
    RTL_WATCH("}, c_val=0x%x\n", c_enc);
#endif
  }

  inline void rtl_watch_s1([[maybe_unused]] const mul_res_t& res, [[maybe_unused]] const cterm_t& c_term, [[maybe_unused]] uint32_t c_enc) {
#ifdef FEDP_RTL_WATCH
    RTL_WATCH("[RTL_WATCH] FEDP-S1(%lu): max_exp=0x%x, shift_amt=", req_id_, res.L);
    RTL_WATCH("{");
    if (!res.shifts.empty()) {
      RTL_WATCH("0x%x", res.shifts.back());
      if (res.shifts.size() > 1) RTL_WATCH(", ");
      for (int i = (int)res.shifts.size() - 2; i >= 0; --i) {
        RTL_WATCH("0x%x", res.shifts[i]);
        if (i > 0) RTL_WATCH(", ");
      }
    }
    RTL_WATCH("}, raw_sig={");
    uint32_t c_raw = c_term.Mc;
    if (c_term.sign) c_raw |= (1u << 24);
    if (c_term.cls == 2 || c_term.cls == 1) c_raw |= (1u << 23);
    RTL_WATCH("0x%x", c_raw);
    if (res.terms.size() > 1) RTL_WATCH(", ");
    for (int i = (int)res.terms.size() - 2; i >= 0; --i) {
      uint32_t raw_val = res.terms[i].Mp;
      if (res.terms[i].sign) raw_val |= (1u << 24);
      RTL_WATCH("0x%x", raw_val);
      if (i > 0) RTL_WATCH(", ");
    }
    RTL_WATCH("}\n");
#endif
  }

  inline void rtl_watch_s2([[maybe_unused]] const align_t& aln, [[maybe_unused]] const mul_res_t& res, [[maybe_unused]] const cterm_t& c_term, [[maybe_unused]] uint32_t c_enc) {
#ifdef FEDP_RTL_WATCH
    RTL_WATCH("[RTL_WATCH] FEDP-S2(%lu): max_exp=0x%x, aln_sig=", req_id_, res.L);
    RTL_WATCH("{");
    if (!aln.dbg_aln_sigs.empty()) {
      uint64_t c_sig = aln.dbg_aln_sigs.back();
      RTL_WATCH("0x%lx", (unsigned long)c_sig);
      if (aln.dbg_aln_sigs.size() > 1) RTL_WATCH(", ");
      for (int i = (int)aln.dbg_aln_sigs.size() - 2; i >= 0; --i) {
        RTL_WATCH("0x%lx", (unsigned long)aln.dbg_aln_sigs[i]);
        if (i > 0) RTL_WATCH(", ");
      }
    }
    RTL_WATCH("}, sticky_bits={");
    if (!aln.dbg_sticky_bits.empty()) {
      RTL_WATCH("0x%x", aln.dbg_sticky_bits.back());
      if (aln.dbg_sticky_bits.size() > 1) RTL_WATCH(", ");
      for (int i = (int)aln.dbg_sticky_bits.size() - 2; i >= 0; --i) {
        RTL_WATCH("0x%x", aln.dbg_sticky_bits[i]);
        if (i > 0) RTL_WATCH(", ");
      }
    }
    RTL_WATCH("}\n");
#endif
  }

  inline void rtl_watch_s3([[maybe_unused]] const acc_t& acc, [[maybe_unused]] const mul_res_t& res, [[maybe_unused]] const cterm_t& c_term, [[maybe_unused]] uint32_t c_enc) {
#ifdef FEDP_RTL_WATCH
    uint32_t sigs_sign = 0;
    for (size_t i = 0; i < res.terms.size() - 1; ++i) {
      if (res.terms[i].sign) sigs_sign |= (1 << i);
    }
    RTL_WATCH("[RTL_WATCH] FEDP-S3(%lu): acc_sig=0x%lx, max_exp=0x%x, sigs_sign=0x%x, sticky=%d\n",
              req_id_, (unsigned long)acc.V, res.L, sigs_sign, acc.sticky ? 1 : 0);
#endif
  }

  inline void rtl_watch_norm([[maybe_unused]] const nrm_t& nrm, [[maybe_unused]] int flags, [[maybe_unused]] int max_exp) {
#ifdef FEDP_RTL_WATCH
    int lsb = nrm.kept & 1;
    RTL_WATCH("[RTL_WATCH] FEDP-NORM(%lu): abs_sum=0x%lx, L=%d, G=%d, R=%d, S=%d, Rup=%d\n",
              req_id_, (unsigned long)nrm.abs_sum, lsb, nrm.g, 0, nrm.st, nrm.round_up);
#endif
  }

  inline void rtl_watch_s4([[maybe_unused]] uint32_t result) {
#ifdef FEDP_RTL_WATCH
    RTL_WATCH("[RTL_WATCH] FEDP-S4(%lu): result=0x%08x\n", req_id_, result);
#endif
  }

  // Exponent of a zero term: it stands for the datapath's exponent 0, which
  // add_c_term places WA - 1 below this model's exponent origin.
  static constexpr int kZeroE = -(1 << 20);

  // The datapath's accumulator width over `lanes` product terms and C.
  int acc_width(uint32_t lanes) const { return W_ + 2 + (32 - lzcN(lanes, 32)); }

  // -------- logic --------
  static inline std::pair<uint64_t, uint64_t> csa(uint64_t a, uint64_t b, uint64_t c) {
    uint64_t s = a ^ b ^ c;
    uint64_t k = ((a & b) | (a & c) | (b & c)) << 1;
    return {s, k};
  }
  static inline uint64_t cpa(uint64_t s, uint64_t c) { return s + c; }

  static dec_t decode_input(uint32_t enc, int eb, int sb) {
    dec_t d{};
    d.sign = (enc >> (eb + sb)) & 1u;
    d.exp = (enc >> sb) & ((1u << eb) - 1u);
    d.frac = enc & ((1u << sb) - 1u);
    d.is_zero = (d.exp == 0 && d.frac == 0);
    d.is_sub = (d.exp == 0 && d.frac != 0);
    return d;
  }

  const std::vector<std::array<dec_t, 2>> &decode_inputs(const uint32_t *a, const uint32_t *b, uint32_t n) {
    const uint32_t width = 1u + exp_bits_ + sig_bits_;
    const bool packed = (width <= 16u) && ((32u % width) == 0u);
    const uint32_t epw = packed ? (32u / width) : 1u;
    auto &out = decoded_;
    out.resize(n * epw);
    for (uint32_t w = 0; w < n; ++w) {
      uint32_t aw = a[w], bw = b[w];
      for (uint32_t i = 0; i < epw; ++i) {
        uint32_t aenc = packed ? (aw & ((1u << width) - 1u)) : aw;
        uint32_t benc = packed ? (bw & ((1u << width) - 1u)) : bw;
        out[w * epw + i] = {decode_input(aenc, exp_bits_, sig_bits_), decode_input(benc, exp_bits_, sig_bits_)};
        if (packed) { aw >>= width; bw >>= width; }
      }
    }
    return out;
  }

  static cterm_t decodeC_to_common(const dec_t &c) {
    const int ebC = 8, sbC = 23;
    int cls = 0, Mc = 0, eC = 0, sp = 0;
    if (c.exp == 255) { sp = c.frac ? 3 : (c.sign ? 2 : 1); }
    else if (c.is_zero) { cls = 0; Mc = 0; eC = 0; }
    else if (c.is_sub) { cls = 1; Mc = c.frac; eC = (1 - bias(ebC)) - sbC; }
    else { cls = 2; Mc = ((1u << sbC) | c.frac); eC = (c.exp - bias(ebC)) - sbC; }
    return {c.sign, Mc, eC, cls, sp};
  }

  const mul_res_t &multiply_to_common(const std::vector<std::array<dec_t, 2>> &v, const cterm_t &c_term) {
    const int sb = sig_bits_, eb = exp_bits_;
    auto &out = mul_.terms;
    auto &eps = eps_;
    auto &sel_eps = sel_eps_;
    auto &nonzero = nonzero_;
    out.clear();
    eps.clear();
    sel_eps.clear();
    nonzero.clear();
    out.reserve(v.size() + 1);
    eps.reserve(v.size() + 1);


    uint8_t c_nan  = (c_term.sp == 3) ? FL_NAN  : 0;
    uint8_t c_pinf = (c_term.sp == 1) ? FL_PINF : 0;
    uint8_t c_ninf = (c_term.sp == 2) ? FL_NINF : 0;
    uint8_t flags  = (c_nan | c_pinf | c_ninf);

    for (const auto &ab : v) {
      auto a = ab[0], b = ab[1];
      int all1 = (1 << eb) - 1;

      bool zA = a.is_zero;
      bool zB = b.is_zero;
      bool p_is_zero = zA || zB;

      bool is_e4m3 = (eb == 4 && sb == 3);
      bool infA, infB, nanA, nanB;
      if (is_e4m3) {
        infA = false; infB = false;
        nanA = (a.exp == 15 && a.frac == 7);
        nanB = (b.exp == 15 && b.frac == 7);
      } else {
        infA = (a.exp == all1 && !a.frac); infB = (b.exp == all1 && !b.frac);
        nanA = (a.exp == all1 && a.frac); nanB = (b.exp == all1 && b.frac);
      }

      bool is_nan = nanA || nanB || (infA && zB) || (infB && zA);
      bool is_inf = (infA || infB) && !is_nan;
      bool sign_xor = ((a.sign ^ b.sign) != 0);

      flags |= is_nan ? FL_NAN : 0;
      flags |= is_inf ? (sign_xor ? FL_NINF : FL_PINF) : 0;

      int Ea = a.is_sub ? (1 - bias(eb)) : (a.exp - bias(eb));
      int Eb = b.is_sub ? (1 - bias(eb)) : (b.exp - bias(eb));
      int Ma = zA ? 0 : (a.is_sub ? a.frac : ((1 << sb) | a.frac));
      int Mb = zB ? 0 : (b.is_sub ? b.frac : ((1 << sb) | b.frac));

      int shift_sf = 22 - (2 * sb);
      int Mp = (Ma * Mb) << shift_sf;
      int Ep = (Ea + Eb) + F32_BIAS + EXP_POS_BIAS + 1 - W_;

      if (renorm_) {
        int lzc_prod = (a.is_sub ? lzcN(Ma, sb) : 0) + (b.is_sub ? lzcN(Mb, sb) : 0);
        Mp <<= lzc_prod;
        Ep -= lzc_prod;
      }

      // the fp8 lane pairs its two products by their exponent fields even
      // when one is zero (a zero field counts as 1, as for a subnormal)
      sel_eps.push_back((std::max(a.exp, 1) - bias(eb)) + (std::max(b.exp, 1) - bias(eb))
                        + F32_BIAS + EXP_POS_BIAS + 1 - W_);
      nonzero.push_back(!p_is_zero);

      if (p_is_zero) {
        Ep = kZeroE;
        Mp = 0;
      }

      out.push_back({sign_xor, Mp});
      eps.push_back(Ep);
    }

    // FP8/BF8: reduce product terms pairwise
    if ((1 + eb + sb) <= 8) {
      auto &red_out = red_out_;
      auto &red_eps = red_eps_;
      red_out.clear();
      red_eps.clear();
      red_out.reserve((out.size() + 1) / 2);
      red_eps.reserve((eps.size() + 1) / 2);

      for (size_t j = 0; j < out.size(); j += 2) {
        if (j + 1 < out.size()) {
          auto r = reduce_f8(out[j], sel_eps[j], nonzero[j], out[j + 1], sel_eps[j + 1], nonzero[j + 1]);
          // MX: the lane's E8M0 scales add to its exponent field, which is
          // 10 bits wide and sits WA - 1 above this model's exponents
          if (sf_a_) {
            // an E8M0 scale of 0xFF is NaN, and so is every element it scales
            if (sf_a_[j / 2] == 0xff || sf_b_[j / 2] == 0xff) {
              flags |= FL_NAN;
            }
            // a lane scaled below the exponent range sits at exponent 0,
            // where it only adds to the sticky bit
            if (r.second != kZeroE) {
              const int WA = acc_width(uint32_t(out.size() / 2));
              int lane_exp = r.second + (WA - 1) + int(sf_a_[j / 2]) + int(sf_b_[j / 2]) - 254;
              r.second = std::max(lane_exp, 0) - (WA - 1);
            }
          }
          red_out.push_back(r.first);
          red_eps.push_back(r.second);
        } else {
          red_out.push_back(out[j]);
          red_eps.push_back(eps[j]);
        }
      }

      out.swap(red_out);
      eps.swap(red_eps);
    }

    return add_c_term(c_term, flags);
  }

  // Append the C term and take every term's shift to the largest exponent.
  const mul_res_t &add_c_term(const cterm_t &c_term, uint8_t flags) {
    auto &out = mul_.terms;
    auto &eps = eps_;
    bool c_is_zero = (c_term.cls == 0 && c_term.sp == 0);
    int Ec = c_term.Ec + F32_BIAS + EXP_POS_BIAS + 24 - W_;
    if (c_is_zero) {
      Ec = kZeroE;
    }

    out.push_back({c_term.sign, c_term.Mc});
    eps.push_back(Ec);
    const int WA = acc_width(uint32_t(out.size() - 1));
    for (auto &e : eps) {
      if (e == kZeroE) e = -(WA - 1);
    }

    int L = *std::max_element(eps.begin(), eps.end());

    auto &shifts = mul_.shifts;
    shifts.clear();
    shifts.reserve(out.size());
    for (size_t i = 0; i < out.size(); ++i) {
      shifts.push_back(L - eps[i]);
    }

    mul_.L = L;
    mul_.flags = flags;
    return mul_;
  }

  // Block-scaled fp4 (E2M1). Each element product is an exact integer in
  // units of 1/4 (E2M1 magnitudes are multiples of 1/2), so the products are
  // summed as integers; E2M1 has no infinity or NaN.
  //   MXFP4: one term per lane (16 bits, four products), its E8M0 scales
  //   joining the lane exponent; 0xFF is NaN.
  //   NVFP4: one term per scale slot, emitted on the slot's first lane: the
  //   slot's products are summed and multiplied once by the UE4M3 scales'
  //   mantissa product, their exponent fields joining a 6-bit field; 0x7F is
  //   NaN. The slot's other lanes are empty.
  //   LNSF4: grouped like NVFP4; the slot's LNS8 scales add as Q4.3 values,
  //   the integer octave joins the exponent and the fraction k selects
  //   round(2^(k/8) * 2^AL) for the one multiply. No NaN.
  const mul_res_t &multiply_f4(const uint32_t *a, const uint32_t *b, uint32_t n, const cterm_t &c_term) {
    assert(sf_a_ && sf_b_ && "fp4 needs block scales");
    const uint32_t lanes = 2 * n;
    // the lane exponent the datapath emits is 10 bits wide; this
    // model's lane exponents sit WA - 1 below it
    const int WA = acc_width(lanes);
    const int bias_base = F32_BIAS + 2 * (23 - 22) - W_ + WA - 1 + EXP_POS_BIAS;
    auto mag_x2 = [](uint32_t x) -> int {
      static constexpr int kMag[8] = {0, 1, 2, 3, 4, 6, 8, 12};
      return kMag[x & 7];
    };
    // The lane's (or slot's) signed sum of element products, in units of 1/4.
    auto lane_dot = [&](uint32_t lane) -> int {
      const uint32_t word = lane / 2, off = (lane % 2) * 16;
      int dot = 0;
      for (int j = 0; j < 4; ++j) {
        uint32_t ra = (a[word] >> (off + 4 * j)) & 0xf;
        uint32_t rb = (b[word] >> (off + 4 * j)) & 0xf;
        int p = mag_x2(ra) * mag_x2(rb);
        dot += ((ra ^ rb) & 8) ? -p : p;
      }
      return dot;
    };
    auto &out = mul_.terms;
    auto &eps = eps_;
    out.assign(lanes, pterm_t{0, 0});
    eps.assign(lanes, kZeroE);
    uint8_t flags = 0;
    if (c_term.sp == 3) flags |= FL_NAN;
    if (c_term.sp == 1) flags |= FL_PINF;
    if (c_term.sp == 2) flags |= FL_NINF;

    if (scale_ == Scale::E8M0) {
      const int exp_adj = 32 - (2 + 10) + 4;
      for (uint32_t lane = 0; lane < lanes; ++lane) {
        const uint32_t sfa = sf_a_[lane], sfb = sf_b_[lane];
        if (sfa == 0xff || sfb == 0xff) {
          flags |= FL_NAN;
        }
        int dot = lane_dot(lane);
        if (dot == 0)
          continue;
        const int lane_exp = (exp_adj + bias_base - (2 + 10) + int(sfa) + int(sfb) - 254) & 1023;
        out[lane] = {dot < 0, (std::abs(dot) << 7) & 0xffffff};
        eps[lane] = lane_exp - (WA - 1);
      }
      return add_c_term(c_term, flags);
    }

    assert(sf_slots_ > 0 && (lanes % sf_slots_) == 0);
    const uint32_t lpg = lanes / sf_slots_;
    const int lpg_w = 32 - lzcN(lpg - 1, 32);
    for (uint32_t g = 0; g < sf_slots_; ++g) {
      const uint32_t lead = g * lpg;
      const uint32_t sfa = sf_a_[lead], sfb = sf_b_[lead];
      int dot = 0;
      for (uint32_t l = 0; l < lpg; ++l) {
        dot += lane_dot(lead + l);
      }
      if (scale_ == Scale::LNS8) {
        if (dot == 0)
          continue;
        const int AL = antilog_bits_;
        const int e_sum = sext7(sfa) + sext7(sfb);
        const uint32_t k = uint32_t(e_sum) & 7;
        const uint32_t antilog = uint32_t(std::lround(std::exp2(k / 8.0) * (1 << AL)));
        const uint32_t mag = (uint32_t(std::abs(dot)) * antilog) << (13 - AL - lpg_w);
        const int lane_exp = ((e_sum >> 3) + bias_base + 6 + lpg_w) & 1023;
        out[lead] = {dot < 0, int(mag & 0xffffff)};
        eps[lead] = lane_exp - (WA - 1);
        continue;
      }
      if ((sfa & 0x7f) == 0x7f || (sfb & 0x7f) == 0x7f) {
        flags |= FL_NAN;
      }
      if (dot == 0)
        continue;
      const int exp_comp = -(2 + 2 * (7 + 3));
      // An exponent field of 0 is subnormal: no hidden bit, exponent 1.
      const uint32_t sfa_e = (sfa >> 3) & 15, sfb_e = (sfb >> 3) & 15;
      const uint32_t sf_man_prod = ((sfa_e ? 8u : 0u) | (sfa & 7)) * ((sfb_e ? 8u : 0u) | (sfb & 7));
      const int exp6 = (32 + exp_comp + 4 + int(sfa_e ? sfa_e : 1) + int(sfb_e ? sfb_e : 1)) & 63;
      const uint32_t mag = (uint32_t(std::abs(dot)) * sf_man_prod) << (7 - lpg_w);
      const int lane_exp = (exp6 + bias_base + exp_comp + lpg_w) & 1023;
      out[lead] = {dot < 0, int(mag & 0xffffff)};
      eps[lead] = lane_exp - (WA - 1);
    }
    return add_c_term(c_term, flags);
  }

  // One fp8 lane: its two products, aligned to the one the datapath picks as
  // larger. A zero product never sets the lane exponent.
  std::pair<pterm_t, int> reduce_f8(const pterm_t& t1, int e1, bool v1, const pterm_t& t2, int e2, bool v2) {
    // Pick max exponent term
    int max_E, max_s, min_E, min_s;
    int64_t max_P, min_P;

    if (!v1 && !v2) {
      return {{0, 0}, kZeroE};
    }
    if (v1 && (!v2 || e1 >= e2)) {
      max_E = e1; max_P = t1.Mp; max_s = t1.sign;
      min_E = e2; min_P = t2.Mp; min_s = t2.sign;
    } else {
      max_E = e2; max_P = t2.Mp; max_s = t2.sign;
      min_E = e1; min_P = t1.Mp; min_s = t1.sign;
    }

    int diff = max_E - min_E;

    // A zero product may carry the larger exponent, giving a negative shift.
    int64_t aligned = 0;
    if (diff < 0 || diff >= 32) {
      aligned = 0;
    } else if (diff == 0) {
      aligned = min_P;
    } else {
      aligned = (min_P >> diff);
    }

    // Signed add
    int64_t val1 = max_s ? -max_P : max_P;
    int64_t val2 = min_s ? -aligned : aligned;
    int64_t val  = val1 + val2;

    if (val == 0) {
      // Only an exact cancellation of two equal-exponent products clears the
      // lane exponent; a product aligned out of the lane keeps it, so the
      // empty lane still sets the largest exponent.
      bool cancel = (max_s != min_s) && (e1 == e2) && (t1.Mp == t2.Mp);
      return {{0, 0}, cancel ? kZeroE : (max_E + 1)};
    }

    int s = (val < 0) ? 1 : 0;
    int64_t P = (val < 0) ? -val : val;
    int E = max_E;

    // scaling by 1 to avoid renormalization
    P >>= 1;
    E += 1;

    FEDP_LOG("[reduce_f8 (%ld)] t1=(%d, %d, %d), t2=(%d, %d, %d) | diff=%d max_P=0x%lx min_P=0x%lx aligned=0x%lx val=0x%lx -> s=%d P=0x%lx E=%d\n",
        req_id_, t1.sign, t1.Mp, e1, t2.sign, t2.Mp, e2, diff, max_P, min_P, aligned, val, s, P, E);

    return {{s, (int)P}, E};
  }

  const align_t &alignment(const mul_res_t &res) {
    const auto& t = res.terms;
    int L = res.L;
    const auto& shifts = res.shifts;

    const int WA = W_ + 2;
    const uint64_t mask = (1ULL << WA) - 1;
    // the window keeps align_bits fraction bits: every term, C included,
    // truncates its lower trunc_ bits
    const uint64_t keep = ~((1ULL << trunc_) - 1);
    auto &dbg_aln_sigs = aligned_.dbg_aln_sigs;
    auto &dbg_sticky_bits = aligned_.dbg_sticky_bits;
    auto &Ts = aligned_.terms;
    dbg_aln_sigs.clear();
    dbg_sticky_bits.clear();
    Ts.clear();
    int global_sticky = 0;

    for (size_t i = 0; i < t.size(); ++i) {
      const int MANT = (i + 1 == t.size()) ? (W_ - 24) : (W_ - 23);

      uint64_t mag = (uint32_t)t[i].Mp;
      int k = shifts[i];

      uint64_t shifted_mag = 0;
      bool sticky_bit = false;

      if (mag != 0) {
        if (k <= MANT) {
          if (k > (MANT - WA)) {
            shifted_mag = mag << (MANT - k);
          }
        } else {
          if (k < (WA + MANT)) {
            int sh = k - MANT;
            shifted_mag = mag >> sh;
            sticky_bit = (mag & ((1ULL << sh) - 1)) != 0;
          } else {
            sticky_bit = true;
          }
        }
      }

      if (shifted_mag & ~keep & mask) {
        sticky_bit = true;
      }
      shifted_mag &= keep;
      // truncation keeps no sticky
      if (frm_ == FRM_RTZ) {
        sticky_bit = false;
      }

      uint64_t final_val = shifted_mag & mask;
      if (t[i].sign) final_val = (~final_val + 1) & mask;

      int s_bit = sticky_bit ? 1 : 0;
      dbg_aln_sigs.push_back(final_val);
      dbg_sticky_bits.push_back(s_bit);

      Ts.push_back(final_val);
      global_sticky |= s_bit;
    }

    aligned_.sticky = global_sticky;
    aligned_.L = L;
    aligned_.flags = res.flags;
    return aligned_;
  }

  acc_t accumulate(const align_t &a) {
    const int Wa = W_ + 2;
    const int Ww = Wa + HR_;
    const uint64_t mask = (1ULL << Ww) - 1;
    uint64_t s_acc = 0, c_acc = 0;
    for (const auto &val : a.terms) {
      uint64_t v = sign_ext(val, Wa) & mask;
      auto sc = csa(s_acc, c_acc, v);
      s_acc = sc.first & mask; c_acc = sc.second & mask;
    }
    return {cpa(s_acc, c_acc) & mask, a.sticky, a.L, a.flags};
  }

  nrm_t normalize(const acc_t &x) {
    const int Ww = (W_ + 2) + HR_;
    const uint64_t mask = (1ULL << Ww) - 1;
    if (x.V == 0) return {0, 0, 0, x.sticky, -1000000000, x.flags, 0, 0, 0};

    int s = ((x.V >> (Ww - 1)) & 1);
    uint64_t Q = -x.V & mask;
    uint64_t X = s ? Q : x.V;
    int msb = 63 - __builtin_clzll(X);
    int e = x.L + msb - EXP_POS_BIAS;
    int sh = (msb + 1) - 24;

    uint32_t kept;
    int g = 0, st = x.sticky;
    if (sh >= 0) {
      kept = (X >> sh) & ((1u << 24) - 1);
      uint64_t rem = X & ((1ULL << sh) - 1);
      g = (sh > 0) ? ((rem >> (sh - 1)) & 1ULL) : 0;
      st = ((rem & ((1ULL << (sh > 1 ? sh - 1 : 0)) - 1)) != 0 || st) ? 1 : 0;
    } else {
      kept = (X << (-sh)) & ((1u << 24) - 1);
    }

    bool lsb_bit = (kept & 1);
    bool round_up = false;
    if (frm_ == FRM_RNE) {
      round_up = (g && (st || lsb_bit));
    }
    return {s, kept, g, st, e, x.flags, X, sh, round_up};
  }

  uint32_t rounding(const nrm_t &r) {
    if (r.flags & FL_NAN) return 0x7fc00000;
    if ((r.flags & FL_PINF) && (r.flags & FL_NINF)) return 0x7fc00000;
    if (r.flags & FL_PINF) return 0x7f800000;
    if (r.flags & FL_NINF) return 0xff800000;

    // a zero sum; whatever was shifted out stays below any result
    if (r.kept == 0) {
      return 0u;
    }

    const uint32_t s_bit = r.sign << 31;
    // the datapath's result exponent is a signed 10-bit quantity
    const int e = ((r.e & 1023) ^ 512) - 512;

    // a sum below the normal range moves onto the subnormal grid first
    uint32_t kept = r.kept;
    int g = r.g, st = r.st;
    if (e <= 0) {
      const int d = std::min(1 - e, 26);
      uint32_t full = (kept << 2) | (uint32_t(g) << 1) | uint32_t(st ? 1 : 0);
      const bool lost = (full & ((1u << d) - 1)) != 0;
      full >>= d;
      kept = full >> 2;
      g = (full >> 1) & 1;
      st = ((full & 1) || lost) ? 1 : 0;
    }

    bool discarded = (g == 1 || st == 1);
    bool round_up = false;
    switch (frm_) {
    case FRM_RNE:
      round_up = (g == 1 && (st == 1 || (kept & 1) == 1));
      break;
    case FRM_RTZ: round_up = false; break;
    case FRM_RDN: round_up = (r.sign == 1 && discarded); break;
    case FRM_RUP: round_up = (r.sign == 0 && discarded); break;
    case FRM_RMM:
      round_up = (g == 1);
      break;
    }

    uint32_t kept_rounded = kept + (round_up ? 1 : 0);
    if (e <= 0) {
      // rounding up into bit 23 gives the smallest normal
      return s_bit | (((kept_rounded >> 23) & 1) << 23) | (kept_rounded & 0x7FFFFFu);
    }

    int be = e;
    if (kept_rounded & (1u << 24)) { kept_rounded >>= 1; be += 1; }
    if (be >= 255) {
      // overflow rounds to infinity only when the mode rounds away from zero
      const bool to_inf = (frm_ == FRM_RNE || frm_ == FRM_RMM) || (frm_ == FRM_RUP && r.sign == 0) || (frm_ == FRM_RDN && r.sign == 1);
      return s_bit | (to_inf ? 0x7f800000u : 0x7f7fffffu);
    }
    return s_bit | ((be & 0xff) << 23) | (kept_rounded & 0x7FFFFFu);
  }

  // Reuse the per-lane scratch across dot products of different formats.
  std::vector<std::array<dec_t, 2>> decoded_;
  std::vector<int> eps_, sel_eps_, red_eps_;
  std::vector<uint8_t> nonzero_;
  std::vector<pterm_t> red_out_;
  mul_res_t mul_;
  align_t aligned_;

  int exp_bits_, sig_bits_, frm_, W_, trunc_, HR_;
  bool renorm_, no_window_;
  const uint8_t *sf_a_ = nullptr; // per-lane block scales, null when unscaled
  const uint8_t *sf_b_ = nullptr;
  Scale scale_ = Scale::E8M0;
  uint32_t sf_slots_ = 1;
  int antilog_bits_ = 5;
  uint64_t req_id_ = 0;
};