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

// VX_tcu_unit end-to-end testbench.
// Drives WMMA operations through VX_dispatch_if and verifies the result
// returned on VX_commit_if against a software floating-point reference.

#include "VVX_tcu_unit_top.h"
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

#include <bitset>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <vector>

#include "VX_config.h"
#include "softfloat_ext.h"
#include <bitmanip.h>
#ifdef USE_FEDP
#include "fedp.h"
#endif

bool sim_trace_enabled() { return true; }

static uint64_t timestamp = 0;
double sc_time_stamp() { return timestamp; }

// ---- TCU block dimensions (derived from VX_CFG_NUM_THREADS) ----------------------
// MTX_BLOCK_CAP = VX_CFG_NUM_THREADS, MTX_LG_BLOCK_CAP = log2(VX_CFG_NUM_THREADS)
// MTX_BLOCK_EM  = LG / 2 (rounded up), MTX_BLOCK_EN = LG - EM
// TCU_TC_M = 2^EM, TCU_TC_N = 2^EN, TCU_TC_K = NT / max(TC_M, TC_N)

static_assert((VX_CFG_NUM_THREADS & (VX_CFG_NUM_THREADS - 1)) == 0, "VX_CFG_NUM_THREADS must be power of 2");

constexpr int log2_floor(int n) {
    return (n <= 1) ? 0 : 1 + log2_floor(n / 2);
}

constexpr int TCU_LG = log2_floor(VX_CFG_NUM_THREADS);
constexpr int TCU_EN = TCU_LG / 2;
constexpr int TCU_EM = TCU_LG - TCU_EN;
constexpr int TCU_TC_M = 1 << TCU_EM;
constexpr int TCU_TC_N = 1 << TCU_EN;
constexpr int TCU_TC_K = VX_CFG_NUM_THREADS / ((TCU_TC_M > TCU_TC_N) ? TCU_TC_M : TCU_TC_N);

static_assert(TCU_TC_M * TCU_TC_N == VX_CFG_NUM_THREADS, "TC dimension check");

// Words per lane in the Verilator signal (VX_CFG_XLEN/32: 1 for 32-bit, 2 for 64-bit)
constexpr int LANE_WORDS = VX_CFG_XLEN / 32;

// At XLEN 64 a WMMA's registers hold two words and a uop runs two passes, one
// per result word (#1098): along K where a B register holds two B sub-blocks
// (B_SB == 2), else along M.
constexpr int TCU_B_SB = VX_CFG_NUM_THREADS / (TCU_TC_K * TCU_TC_N);
constexpr bool PACKED = (LANE_WORDS == 2);
constexpr bool KPAIR = PACKED && (TCU_B_SB == 2);
#ifdef VX_CFG_TCU_FEDP2K
constexpr bool FEDP2K = true;
#else
constexpr bool FEDP2K = false;
#endif

// TCU format IDs (must match VX_tcu_pkg.sv)
constexpr uint32_t TCU_FP32_ID = 0;
constexpr uint32_t TCU_TF32_ID = 1;
constexpr uint32_t TCU_FP16_ID = 2;
constexpr uint32_t TCU_BF16_ID = 3;

// WMMA op_type (INST_TCU_WMMA = 4'h0 from VX_gpu_pkg.sv)
constexpr uint32_t INST_TCU_WMMA = 0;
#ifdef VX_CFG_TCU_SPARSE_ENABLE
// INST_TCU_WMMA_SP = 4'h3: stays one word a register, one pass per micro-op
constexpr uint32_t INST_TCU_WMMA_SP = 3;
#endif

// Wide-signal helpers work on any Verilator type (IData/QData/VlWide<N>).
// Each lane occupies LANE_WORDS 32-bit words, word w at [t * LANE_WORDS + w].
static void write_lane(void *arr_raw, int t, uint32_t val, uint32_t hi = 0) {
    auto *arr = static_cast<uint32_t *>(arr_raw);
    arr[t * LANE_WORDS] = val;
    for (int w = 1; w < LANE_WORDS; w++)
        arr[t * LANE_WORDS + w] = hi;
}

static uint32_t read_lane(const void *arr_raw, int t, int w = 0) {
    const auto *arr = static_cast<const uint32_t *>(arr_raw);
    return arr[t * LANE_WORDS + w];
}

// ---- Helper: bit_cast -------------------------------------------------------
template <class To, class From>
std::enable_if_t<sizeof(To) == sizeof(From) &&
                     std::is_trivially_copyable_v<From> &&
                     std::is_trivially_copyable_v<To>,
                 To>
bit_cast(const From &src) noexcept {
    static_assert(std::is_trivially_constructible_v<To>);
    To dst;
    std::memcpy(&dst, &src, sizeof(To));
    return dst;
}

// ---- Format helpers ---------------------------------------------------------
struct FmtInfo {
    uint32_t id;
    int exp_bits;
    int sig_bits;
    int width_bits; // 16, 19 (tf32), or 32
    // a 32-bit register packs this many elements, element e in bits [e*width +: width]
    int per_word() const { return 32 / width_bits; }
};

static FmtInfo get_fmt_info(uint32_t fmt_id) {
    switch (fmt_id) {
    case TCU_FP32_ID: return {TCU_FP32_ID, 8, 23, 32};
    case TCU_FP16_ID: return {TCU_FP16_ID, 5, 10, 16};
    case TCU_BF16_ID: return {TCU_BF16_ID, 8,  7, 16};
    case TCU_TF32_ID: return {TCU_TF32_ID, 8, 10, 19};
    default:
        std::cerr << "Unsupported format id: " << fmt_id << "\n";
        std::abort();
    }
}

// Convert a packed source-format element to float (for software reference).
[[maybe_unused]] static float elem_to_float(uint32_t raw, const FmtInfo &fi) {
    return cvt_custom_to_f32(raw, fi.exp_bits, fi.sig_bits, 0 /*RNE*/, nullptr);
}

// ---- Software WMMA reference -----------------------------------------------
// D[t] = sum_k(A[i][k] * B[k][j]) + C[t], t = i*TC_N + j. Each register lane
// packs per_word() elements:
//   rs1 lane i*TC_K + w holds A[i][w*per_word() ...]   (row i of A)
//   rs2 lane j*TC_K + w holds B[w*per_word() ...][j]   (column j of B)
//   rs3 lane t holds C[t] (fp32)
// The native TFR datapath is checked against the windowed FEDP model
// (USE_FEDP, as tcu_fedp); the DPI datapath against its discrete fp32 mul/add.
// a: TC_M rows of K words, b: TC_N columns of K words, c: TC_M x TC_N.
static std::vector<float> dot_ref(
    const std::vector<uint32_t> &a,
    const std::vector<uint32_t> &b,
    const std::vector<uint32_t> &c3,
    int K,
    const FmtInfo &fi_s,
    int window)
{
    std::vector<float> result(VX_CFG_NUM_THREADS);
#ifdef USE_FEDP
#ifdef VX_CFG_TCU_ROUND_MODE_RTZ
    constexpr int frm = 1;
#else
    constexpr int frm = 0;
#endif
    int align = -1;
    switch (fi_s.id) {
    case 1:
      align = VX_CFG_TCU_ALIGN_BITS_TF32;
      break;
    case 2:
    case 3:
      align = VX_CFG_TCU_ALIGN_BITS_FP16;
      break;
    case 4:
    case 5:
      align = VX_CFG_TCU_ALIGN_BITS_FP8;
      break;
    default:
      break;
    }
    TfrFedp fedp(fi_s.exp_bits, fi_s.sig_bits, frm, window, false, false, align);
#else
    (void)window;
#endif
    for (int i = 0; i < TCU_TC_M; i++) {
        for (int j = 0; j < TCU_TC_N; j++) {
            int t = i * TCU_TC_N + j;
            float c = bit_cast<float>(c3[t]);
#ifdef USE_FEDP
            result[t] = fedp(&a[i * K], &b[j * K], c, K);
#else
            const int epw = fi_s.per_word();
            const uint32_t emask = (fi_s.width_bits == 32) ? ~0u : ((1u << fi_s.width_bits) - 1u);
            // the DPI datapath's order: each register's products summed in
            // fp32, then the register sums in order, then C
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                float word_sum = 0.0f;
                for (int e = 0; e < epw; e++) {
                    uint32_t ea = (a[i * K + k] >> (e * fi_s.width_bits)) & emask;
                    uint32_t eb = (b[j * K + k] >> (e * fi_s.width_bits)) & emask;
                    word_sum += elem_to_float(ea, fi_s) * elem_to_float(eb, fi_s);
                }
                sum += word_sum;
            }
            result[t] = sum + c;
#endif
        }
    }
    return result;
}

// One uop's operands: word w of each register lane, rsN[w][lane].
struct Operands {
    std::vector<uint32_t> rs1[2], rs2[2], rs3[2];
    uint32_t step_k = 0;
};

// The expected result words of a WMMA uop at step (m 0, n 0, step_k). A word
// of A, B and C is the lane's word w; B sub-block s starts at lane
// s * TC_N * TC_K.
static std::vector<float> wmma_ref(const Operands &op, int word, const FmtInfo &fi_s, int window) {
    const int bsz = TCU_TC_N * TCU_TC_K;
    const uint32_t kq = op.step_k & 1;
    auto a_rows = [&](int w) {
        return std::vector<uint32_t>(op.rs1[w].begin(), op.rs1[w].begin() + TCU_TC_M * TCU_TC_K);
    };
    auto b_cols = [&](int w, int sb) {
        return std::vector<uint32_t>(op.rs2[w].begin() + sb * bsz, op.rs2[w].begin() + (sb + 1) * bsz);
    };
    if (!PACKED) {
        return dot_ref(a_rows(0), b_cols(0, 0), op.rs3[0], TCU_TC_K, fi_s, window);
    }
    if (!KPAIR) {
        // along M: pass p reads A word p, B word k[0], C word p
        return dot_ref(a_rows(word), b_cols(kq, 0), op.rs3[word], TCU_TC_K, fi_s, window);
    }
    if (!FEDP2K) {
        // along K, one k-step: A and B word k[0]; pass s reads B sub-block s, C word s
        return dot_ref(a_rows(kq), b_cols(kq, word), op.rs3[word], TCU_TC_K, fi_s, window);
    }
    // along K with FEDP2K: K half q reads A and B word q
    std::vector<uint32_t> a(TCU_TC_M * 2 * TCU_TC_K), b(TCU_TC_N * 2 * TCU_TC_K);
    for (int h = 0; h < 2; ++h) {
        auto ah = a_rows(h);
        auto bh = b_cols(h, word);
        for (int i = 0; i < TCU_TC_M; ++i)
            for (int z = 0; z < TCU_TC_K; ++z)
                a[i * 2 * TCU_TC_K + h * TCU_TC_K + z] = ah[i * TCU_TC_K + z];
        for (int j = 0; j < TCU_TC_N; ++j)
            for (int z = 0; z < TCU_TC_K; ++z)
                b[j * 2 * TCU_TC_K + h * TCU_TC_K + z] = bh[j * TCU_TC_K + z];
    }
    return dot_ref(a, b, op.rs3[word], 2 * TCU_TC_K, fi_s, window);
}

// ---- Approximate equality (ULP-based) --------------------------------------
static int approx_equal(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return 0;
    if (std::isinf(a) && std::isinf(b))
        return (std::signbit(a) == std::signbit(b)) ? 0 : 1;
    uint32_t xa = bit_cast<uint32_t>(a) ^ 0x80000000u;
    uint32_t xb = bit_cast<uint32_t>(b) ^ 0x80000000u;
    return (int)(xa - xb);
}

// ---- Float printing --------------------------------------------------------
static void print_float(const std::string &prefix, float v, bool nl = true) {
    std::cout << prefix << v << " (0x" << std::hex << bit_cast<uint32_t>(v) << ")" << std::dec;
    if (nl) std::cout << "\n";
}

// ---- RoundingMode ----------------------------------------------------------
enum class RoundingMode { RNE = 0, RTZ = 1, RDN = 2, RUP = 3, RMM = 4 };

static RoundingMode frm_from_string(const std::string &s) {
    if (s == "RNE") return RoundingMode::RNE;
    if (s == "RTZ") return RoundingMode::RTZ;
    if (s == "RDN") return RoundingMode::RDN;
    if (s == "RUP") return RoundingMode::RUP;
    if (s == "RMM") return RoundingMode::RMM;
    throw std::invalid_argument("Unknown rounding mode: " + s);
}

// ---- Test configuration ---------------------------------------------------
struct TestConfig {
    uint64_t    max_cycles  = 2000;
    bool        enable_trace = true;
    uint64_t    trace_start = 0;
    uint64_t    trace_end   = ~0ULL;
    unsigned    random_seed = 12345;
    uint32_t    fmt_s       = TCU_FP16_ID; // source format (A, B)
    RoundingMode frm        = RoundingMode::RNE;
    uint32_t    num_tests   = 1000;
    int         ulp         = 1;
#ifdef USE_FEDP
    int window = VX_CFG_TCU_ALIGN_BITS_MAX + 1; // TFR accumulator window (FEDP model)
#else
    int         window      = 25;   // TFR accumulator window (FEDP model)
#endif
    int32_t     test_id     = -1;
    bool        directed_only = false;
    bool        interleave  = false;  // a sparse micro-op ahead of every odd test
    std::vector<std::string> features = {"infinities","nans","subnormals","normals","zeros"};
};

// ---- Test value generation (same helpers as tcu_fedp) ----------------------
static uint32_t pack_fp(uint32_t sign, uint32_t exp, uint32_t frac,
                        uint32_t eb, uint32_t sb) {
    return (sign << (eb + sb)) | (exp << sb) | frac;
}

static uint32_t gen_fp_value(const std::string &feat, uint32_t eb, uint32_t sb,
                              uint32_t test_id, std::mt19937 &rng) {
    uint32_t all_exp = (eb == 32) ? 0xFFFFFFFFu : ((1u << eb) - 1u);
    uint32_t max_frac = (sb == 32) ? 0xFFFFFFFFu : ((1u << sb) - 1u);
    std::uniform_int_distribution<uint32_t> sign_d(0, 1);
    std::uniform_int_distribution<uint32_t> exp_d(1, (all_exp > 0) ? all_exp - 1 : 0);
    std::uniform_int_distribution<uint32_t> frac_d(0, max_frac);
    std::uniform_int_distribution<uint32_t> frac_nz_d(1, std::max(max_frac, 1u));

    if (feat == "zeros") {
        return pack_fp((test_id & 1) ? 1 : 0, 0, 0, eb, sb);
    } else if (feat == "normals") {
        uint32_t s = sign_d(rng);
        uint32_t e = exp_d(rng);
        uint32_t f = frac_d(rng);
        return pack_fp(s, e, f, eb, sb);
    } else if (feat == "subnormals") {
        if (sb == 0) return pack_fp(0, 0, 0, eb, sb);
        return pack_fp(sign_d(rng), 0, frac_nz_d(rng), eb, sb);
    } else if (feat == "infinities") {
        return pack_fp((test_id & 1), all_exp, 0, eb, sb);
    } else if (feat == "nans") {
        if (sb == 0) return pack_fp(sign_d(rng), all_exp, 0, eb, sb);
        uint32_t qbit = 1u << (sb - 1);
        uint32_t payload = frac_d(rng) & (qbit - 1);
        if (!payload) payload = 1;
        return pack_fp(sign_d(rng), all_exp, qbit | payload, eb, sb);
    }
    std::cerr << "Unknown feature: " << feat << "\n";
    std::abort();
}

// ---- Directed vectors -------------------------------------------------------
// Register contents (rs1 = A rows, rs2 = B columns, rs3 = C) on which the native
// datapath's windowed reduction and a discrete fp32 dot product round apart;
// each runs ahead of the random tests for its format and shape.
struct DirectedVec {
    const char *name;
    uint32_t fmt;
    int num_threads;
    uint32_t rs1[4], rs2[4], rs3[4];
};
static const DirectedVec kDirected[] = {
    // fp16 rows of subnormals only: the window aligns on the products'
    // exponent fields, so their few significant bits sit low in it
    {"fp16 subnormal row", TCU_FP16_ID, 4,
     {0x015e005e, 0x024080e2, 0x81fb0228, 0x820c8134},
     {0x41389f40, 0x96d5bc23, 0x285ac58a, 0x7044a57d},
     {0x4feb0a36, 0x4ca6e55a, 0x9a3df577, 0xfa232341}},
    // fp16 products that nearly cancel: the window truncates the residue
    {"fp16 cancellation", TCU_FP16_ID, 4,
     {0x2f13b5fb, 0x1f98ae04, 0xbdc6632b, 0xc171dfc8},
     {0xb03832e2, 0x2f380ce8, 0x609b8940, 0x7507d768},
     {0x387492a6, 0x2b2843b3, 0xad72f4f6, 0x858ca727}},
};

// ---- Testbench class -------------------------------------------------------
class Testbench {
public:
    explicit Testbench(const TestConfig &cfg)
        : cfg_(cfg), cycle_(0), rng_(cfg.random_seed) {
        Verilated::traceEverOn(cfg_.enable_trace);
        dut_ = std::make_unique<VVX_tcu_unit_top>();
#ifdef VCD_OUTPUT
        if (cfg_.enable_trace) {
            trace_ = std::make_unique<VerilatedVcdC>();
            dut_->trace(trace_.get(), 99);
            const char* vcd_file = std::getenv("VCD_FILE");
            trace_->open(vcd_file ? vcd_file : "trace.vcd");
        }
#endif
#ifdef SAIF_OUTPUT
        if (cfg_.enable_trace) {
            saif_ = std::make_unique<VerilatedSaifC>();
            dut_->trace(saif_.get(), 99);
            const char* saif_file = std::getenv("SAIF_FILE");
            saif_->open(saif_file ? saif_file : "trace.saif");
        }
#endif
        dut_->clk = 0;
        dut_->reset = 0;
        idle_dispatch();
        dut_->commit_ready = 1;
    }

    ~Testbench() {
#ifdef VCD_OUTPUT
        if (trace_) trace_->close();
#endif
#ifdef SAIF_OUTPUT
        if (saif_) saif_->close();
#endif
    }

    bool run_tests() {
        reset();

        const FmtInfo fi = get_fmt_info(cfg_.fmt_s);
        std::cout << "Testing WMMA fmt_s=" << fi.id
                  << " (" << fi.exp_bits << "e" << fi.sig_bits << "m)"
                  << " TCU_TC_M=" << TCU_TC_M
                  << " TCU_TC_N=" << TCU_TC_N
                  << " TCU_TC_K=" << TCU_TC_K
                  << " VX_CFG_NUM_THREADS=" << VX_CFG_NUM_THREADS
                  << "\n";

        // directed vectors for this format and tile shape
        uint32_t directed_done = 0;
        for (const auto &v : kDirected) {
            if (v.fmt != cfg_.fmt_s || v.num_threads != VX_CFG_NUM_THREADS)
                continue;
            Operands op;
            op.rs1[0].assign(v.rs1, v.rs1 + VX_CFG_NUM_THREADS);
            op.rs2[0].assign(v.rs2, v.rs2 + VX_CFG_NUM_THREADS);
            op.rs3[0].assign(v.rs3, v.rs3 + VX_CFG_NUM_THREADS);
            op.rs1[1] = op.rs1[0];
            op.rs2[1] = op.rs2[0];
            op.rs3[1] = op.rs3[0];
            if (!this->check(op, fi, std::string("Directed (") + v.name + ")"))
                return false;
            ++directed_done;
        }
        if (directed_done != 0) {
            std::cout << directed_done << " directed test(s) PASSED!\n";
        }
        if (cfg_.directed_only) {
            return true;
        }

        uint32_t tests_done = 0;
        uint32_t interleaved = 0;
        for (uint32_t test_id = 0; test_id < cfg_.num_tests; test_id++) {
            if (cfg_.test_id >= 0 && (int)test_id != cfg_.test_id)
                continue;

            // Select feature to test
            size_t feat_idx = test_id % cfg_.features.size();
            const std::string &feat = cfg_.features[feat_idx];

            // A carries the feature, B and C are normals; each register lane
            // packs per_word() source elements.
            // Packed (XLEN 64), each word of every operand differs, B fills
            // both of its sub-blocks where it has two, and step_k alternates.
            const int epw = fi.per_word();
            Operands op;
            for (int w = 0; w < LANE_WORDS; ++w) {
                const uint32_t wid = test_id * LANE_WORDS + w;
                op.rs1[w].assign(VX_CFG_NUM_THREADS, 0);
                op.rs2[w].assign(VX_CFG_NUM_THREADS, 0);
                op.rs3[w].assign(VX_CFG_NUM_THREADS, 0);
                for (int t = 0; t < TCU_TC_M * TCU_TC_K; t++) {
                    for (int e = 0; e < epw; e++) {
                        uint32_t elem_id = (wid * VX_CFG_NUM_THREADS + t) * epw + e;
                        op.rs1[w][t] |= gen_fp_value(feat, fi.exp_bits, fi.sig_bits, elem_id, rng_) << (e * fi.width_bits);
                    }
                }
                const int b_lanes = PACKED ? (TCU_B_SB * TCU_TC_N * TCU_TC_K) : (TCU_TC_N * TCU_TC_K);
                for (int t = 0; t < b_lanes; t++) {
                    for (int e = 0; e < epw; e++) {
                        uint32_t elem_id = (wid * VX_CFG_NUM_THREADS + t) * epw + e;
                        op.rs2[w][t] |= gen_fp_value("normals", fi.exp_bits, fi.sig_bits, elem_id, rng_) << (e * fi.width_bits);
                    }
                }
                for (int t = 0; t < VX_CFG_NUM_THREADS; t++) {
                    op.rs3[w][t] = gen_fp_value("normals", 8, 23, wid * VX_CFG_NUM_THREADS + t + 1, rng_);
                }
            }
            if (!PACKED) {
                for (int w = 1; w < 2; ++w) {
                    op.rs1[w] = op.rs1[0];
                    op.rs2[w] = op.rs2[0];
                    op.rs3[w] = op.rs3[0];
                }
            }
            op.step_k = PACKED ? (test_id & 1) : 0;

            // An unpacked micro-op between packed ones: it takes one pass, the
            // packed ones two, so the slice and pass state must not depend on
            // how many micro-ops came before. Its result is not checked.
            if (cfg_.interleave && (test_id & 1)) {
#ifdef VX_CFG_TCU_SPARSE_ENABLE
                drive_and_collect(op, fi, INST_TCU_WMMA_SP);
                ++interleaved;
#endif
            }

            std::ostringstream label;
            label << "Test #" << test_id << " (" << feat << ", step_k=" << op.step_k << ")";
            if (!this->check(op, fi, label.str()))
                return false;

            tests_done++;
        }

        if (cfg_.test_id >= 0) {
            std::cout << "Test #" << cfg_.test_id << " PASSED!\n";
        } else {
            std::cout << tests_done << " test(s) PASSED!\n";
        }
        if (interleaved != 0) {
            std::cout << interleaved << " sparse micro-op(s) interleaved\n";
        }
        std::cout << "Simulation completed in " << cycle_ << " cycles\n";
        return true;
    }

private:
    // Drive one packet and compare every thread against the reference.
    // Unpacked, the result is word 0, sign-extended (Zfinx); packed, the two
    // passes' results, word p from pass p.
    bool check(const Operands &op, const FmtInfo &fi, const std::string &label) {
        std::vector<std::vector<uint32_t>> result = drive_and_collect(op, fi);
        bool pass = true;
        for (int w = 0; w < LANE_WORDS; ++w) {
            std::vector<float> expected = wmma_ref(op, w, fi, cfg_.window);
            for (int t = 0; t < VX_CFG_NUM_THREADS; t++) {
                uint32_t act_bits = result[w][t];
                if (!PACKED || w == 0) {
                    int delta = approx_equal(bit_cast<float>(result[0][t]), expected[t]);
                    if (std::abs(delta) <= cfg_.ulp && (PACKED || w == 0))
                        continue;
                } else {
                    int delta = approx_equal(bit_cast<float>(act_bits), expected[t]);
                    if (std::abs(delta) <= cfg_.ulp)
                        continue;
                }
                if (pass) {
                    std::cout << label << " FAILED:\n";
                }
                std::cout << "  word=" << w << " thread=" << t
                          << "  expected="; print_float("", expected[t], false);
                std::cout << "  actual=";  print_float("", bit_cast<float>(act_bits), false);
                std::cout << "\n";
                pass = false;
            }
        }
        if (!PACKED && LANE_WORDS == 2) {
            // unreachable: LANE_WORDS == 2 is packed
        }
        if (!pass) {
            for (int w = 0; w < LANE_WORDS; ++w) {
                std::cout << std::hex << "  rs1[" << w << "]=";
                for (int t = 0; t < VX_CFG_NUM_THREADS; t++) std::cout << " 0x" << op.rs1[w][t];
                std::cout << "\n  rs2[" << w << "]=";
                for (int t = 0; t < VX_CFG_NUM_THREADS; t++) std::cout << " 0x" << op.rs2[w][t];
                std::cout << "\n  rs3[" << w << "]=";
                for (int t = 0; t < VX_CFG_NUM_THREADS; t++) std::cout << " 0x" << op.rs3[w][t];
                std::cout << std::dec << "\n";
            }
        }
        return pass;
    }

    TestConfig cfg_;
    uint64_t cycle_;
    std::mt19937 rng_;
    std::unique_ptr<VVX_tcu_unit_top> dut_;
#ifdef VCD_OUTPUT
    std::unique_ptr<VerilatedVcdC> trace_;
#endif
#ifdef SAIF_OUTPUT
    std::unique_ptr<VerilatedSaifC> saif_;
#endif

    void tick() {
        dut_->clk = 0;
        dut_->eval();
#ifdef VCD_OUTPUT
        if (cfg_.enable_trace && timestamp >= cfg_.trace_start && timestamp < cfg_.trace_end)
            trace_->dump(timestamp);
#endif
#ifdef SAIF_OUTPUT
        if (cfg_.enable_trace && timestamp >= cfg_.trace_start && timestamp < cfg_.trace_end)
            saif_->dump(timestamp);
#endif
        timestamp++;
        dut_->clk = 1;
        dut_->eval();
#ifdef VCD_OUTPUT
        if (cfg_.enable_trace && timestamp >= cfg_.trace_start && timestamp < cfg_.trace_end)
            trace_->dump(timestamp);
#endif
#ifdef SAIF_OUTPUT
        if (cfg_.enable_trace && timestamp >= cfg_.trace_start && timestamp < cfg_.trace_end)
            saif_->dump(timestamp);
#endif
        timestamp++;
        cycle_++;
    }

    void reset(int cycles = 4) {
        dut_->reset = 1;
        for (int i = 0; i < cycles; i++) tick();
        dut_->reset = 0;
    }

    void idle_dispatch() {
        dut_->dispatch_valid     = 0;
        dut_->dispatch_uuid      = 0;
        dut_->dispatch_wis       = 0;
        dut_->dispatch_sid       = 0;
        dut_->dispatch_tmask     = 0;
        dut_->dispatch_PC        = 0;
        dut_->dispatch_wb        = 0;
        dut_->dispatch_wr_xregs  = 0;
        dut_->dispatch_rd        = 0;
        dut_->dispatch_bytesel   = 0;
        dut_->dispatch_op_type   = 0;
        dut_->dispatch_fmt_s     = 0;
        dut_->dispatch_fmt_d     = 0;
        dut_->dispatch_step_m    = 0;
        dut_->dispatch_step_n    = 0;
        dut_->dispatch_step_k    = 0;
        dut_->dispatch_sop       = 0;
        dut_->dispatch_eop       = 0;
        std::memset(&dut_->dispatch_rs1_data, 0, sizeof(dut_->dispatch_rs1_data));
        std::memset(&dut_->dispatch_rs2_data, 0, sizeof(dut_->dispatch_rs2_data));
        std::memset(&dut_->dispatch_rs3_data, 0, sizeof(dut_->dispatch_rs3_data));
    }

    // Drive one WMMA dispatch packet and wait for commit result.
    std::vector<std::vector<uint32_t>> drive_and_collect(const Operands &op, const FmtInfo &fi,
                                                         uint32_t op_type = INST_TCU_WMMA)
    {
        // Set dispatch fields
        dut_->dispatch_valid    = 1;
        dut_->dispatch_uuid     = 0;
        dut_->dispatch_wis      = 0;
        dut_->dispatch_sid      = 0;
        dut_->dispatch_tmask    = uint32_t((1ull << VX_CFG_NUM_THREADS) - 1);  // all threads active
        dut_->dispatch_PC       = 0;
        dut_->dispatch_wb       = 1;
        dut_->dispatch_wr_xregs = 0;
        dut_->dispatch_rd       = 1;  // arbitrary destination register
        dut_->dispatch_bytesel  = 0;
        dut_->dispatch_op_type  = op_type;
        dut_->dispatch_fmt_s    = fi.id;
        dut_->dispatch_fmt_d    = TCU_FP32_ID;  // output always fp32
        dut_->dispatch_step_m   = 0;
        dut_->dispatch_step_n   = 0;
        dut_->dispatch_step_k   = op.step_k;
        dut_->dispatch_sop      = 1;
        dut_->dispatch_eop      = 1;

        for (int t = 0; t < VX_CFG_NUM_THREADS; t++) {
            write_lane(&dut_->dispatch_rs1_data, t, op.rs1[0][t], op.rs1[1][t]);
            write_lane(&dut_->dispatch_rs2_data, t, op.rs2[0][t], op.rs2[1][t]);
            write_lane(&dut_->dispatch_rs3_data, t, op.rs3[0][t], op.rs3[1][t]);
        }

        // The packet fires on the edge that samples valid with ready: test
        // ready ahead of each edge, so it is sent exactly once.
        dut_->commit_ready = 1;
        uint64_t start_cycle = cycle_;
        while (true) {
            if (cycle_ - start_cycle > cfg_.max_cycles) {
                std::cerr << "TIMEOUT waiting for dispatch_ready\n";
                std::abort();
            }
            dut_->clk = 0;
            dut_->eval();
            bool fire = dut_->dispatch_ready;
            tick();
            if (fire) break;
        }
        idle_dispatch();

        // Wait for commit result
        start_cycle = cycle_;
        while (!dut_->commit_valid) {
            if (cycle_ - start_cycle > cfg_.max_cycles) {
                std::cerr << "TIMEOUT waiting for commit_valid\n";
                std::abort();
            }
            tick();
        }

        // Collect result from commit data (one cycle with commit_ready=1)
        std::vector<std::vector<uint32_t>> result(LANE_WORDS, std::vector<uint32_t>(VX_CFG_NUM_THREADS));
        for (int w = 0; w < LANE_WORDS; ++w) {
            for (int t = 0; t < VX_CFG_NUM_THREADS; t++) {
                result[w][t] = read_lane(&dut_->commit_data, t, w);
            }
        }
        tick();  // consume the commit beat

        return result;
    }
};

// ---- Command-line parsing --------------------------------------------------
static TestConfig parse_args(int argc, char **argv) {
    TestConfig cfg;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--no-trace") {
            cfg.enable_trace = false;
        } else if (arg.substr(0, 6) == "--fmt=") {
            cfg.fmt_s = std::stoi(arg.substr(6));
        } else if (arg.substr(0, 6) == "--frm=") {
            cfg.frm = frm_from_string(arg.substr(6));
        } else if (arg.substr(0, 8) == "--tests=") {
            cfg.num_tests = std::stoi(arg.substr(8));
        } else if (arg.substr(0, 7) == "--test=") {
            cfg.test_id = std::stoi(arg.substr(7));
        } else if (arg.substr(0, 7) == "--seed=") {
            cfg.random_seed = std::stoi(arg.substr(7));
        } else if (arg.substr(0, 6) == "--ulp=") {
            cfg.ulp = std::stoi(arg.substr(6));
        } else if (arg == "--directed") {
            cfg.directed_only = true;
        } else if (arg == "--interleave") {
#ifndef VX_CFG_TCU_SPARSE_ENABLE
            std::cerr << "--interleave needs VX_CFG_TCU_SPARSE_ENABLE\n";
            std::exit(1);
#endif
            cfg.interleave = true;
        } else if (arg.substr(0, 4) == "--W=") {
            cfg.window = std::stoi(arg.substr(4));
        } else if (arg.substr(0, 14) == "--trace-start=") {
            cfg.trace_start = std::stoull(arg.substr(14));
        } else if (arg.substr(0, 12) == "--trace-end=") {
            cfg.trace_end = std::stoull(arg.substr(12));
        } else if (arg.substr(0, 11) == "--features=") {
            cfg.features.clear();
            std::stringstream ss(arg.substr(11));
            std::string item;
            while (std::getline(ss, item, ',')) cfg.features.push_back(item);
        } else {
            std::cout << "Usage: " << argv[0] << " [options]\n"
                      << "  --fmt=<id>        Source format (1=tf32,2=fp16,3=bf16)\n"
                      << "  --frm=<mode>      Rounding mode (RNE,RTZ,RDN,RUP,RMM)\n"
                      << "  --tests=<N>       Number of test cases (default 1000)\n"
                      << "  --test=<id>       Run a single test by id\n"
                      << "  --seed=<N>        Random seed\n"
                      << "  --ulp=<N>         ULP tolerance (default 1)\n"
                      << "  --W=<N>           TFR accumulator window of the FEDP model (default 25)\n"
                      << "  --directed        Run only the directed vectors\n"
                      << "  --interleave      A sparse micro-op ahead of every odd test (SPARSE_ENABLE)\n"
                      << "  --no-trace        Disable VCD output\n"
                      << "  --features=LIST   Comma-separated list of features to test\n"
                      << "  --trace-start=N   Start VCD trace at timestamp N\n"
                      << "  --trace-end=N     Stop VCD trace at timestamp N\n";
            std::exit(0);
        }
    }
    return cfg;
}

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    TestConfig cfg = parse_args(argc, argv);

    Testbench tb(cfg);
    if (!tb.run_tests()) {
        return 1;
    }
    return 0;
}
