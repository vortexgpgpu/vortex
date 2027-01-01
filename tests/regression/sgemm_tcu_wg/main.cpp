#include "common.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <dxa.h>
#include <iostream>
#include <lmem_slot.h>
#include <rvfloats.h>
#include <string.h>
#include <tensor_cfg.h>
#include <type_traits>
#include <unistd.h>
#include <util.h>
#include <vector>
#include <vortex2.h>

#include "mx.h"
#include "sparse.h"

// fp32 output from fp16, bf16 or tf32 inputs: the error against the reference
// (a double sum, rounded once) grows with K, because the TFR datapath truncates.
// A FEDP uop adds n = fedpK * i_ratio products to the running C in a window of
// ALIGN_BITS (>= 24) fraction bits below the largest term. Each product drops
// its bits under the window, on average a quarter of an ULP of the running C,
// and RTZ truncates the sum, on average another quarter (RNE rounds it, which
// only lowers the error). The inputs are non-negative, so every loss points the
// same way and they add up: K / n uops lose (n + 1) / 4 ULP of the running C
// each. The running C grows linearly to the result and its ULP halves with each
// binade below, so in ULP of the result a uop counts at most 2/3 on average:
// the expected error is at most K * (n + 1) / (6 * n) ULP. The bound,
// K * (n + 1) / (5 * n) and never below FLOAT_ULP, is 1.2x the model (the same
// bound as sgemm_tcu). Measured on this kernel (SimX, h100, FEDP2K, n = 16,
// RTZ): 102 ULP at K = 1024 against a bound of 218. The datapath itself is
// checked bit for bit against its reference by hw/unittest/tcu_fedp.
#define FLOAT_ULP 10
static uint32_t g_float_ulp = FLOAT_ULP;
static uint32_t g_max_ulp = 0;
#define MAX_ERRORS 100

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

///////////////////////////////////////////////////////////////////////////////

// Input generators and output comparators.
template <typename Type>
struct Comparator {};

template <>
struct Comparator<vt::fp32> {
  static bool compare(float a, float b, int index, int errors) {
    if constexpr (std::is_same<vt::ITYPE, vt::fp8>::value || std::is_same<vt::ITYPE, vt::bf8>::value) {
      // fp8/bf8 inputs: a relative tolerance, as the other TCU tests use.
      if (a == 0.0f && b == 0.0f) {
        return true;
      }
      if (std::abs((a - b) / b) < 0.01f) {
        return true;
      }
      if (errors < MAX_ERRORS) {
        printf("*** error: [%d] expected=%f, actual=%f\n", index, b, a);
      }
      return false;
    }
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
};

template <>
struct Comparator<vt::int32> {
  static bool compare(int32_t a, int32_t b, int index, int errors) {
    if (a != b) {
      if (errors < MAX_ERRORS) {
        printf("*** error: [%d] expected=%d, actual=%d\n", index, b, a);
      }
      return false;
    }
    return true;
  }
};

template <>
struct Comparator<vt::fp16> {
  static uint16_t generate() {
    auto fvalue = float(rand()) / RAND_MAX;
    return rv_ftoh_s(bit_cast<uint32_t>(fvalue), 0, nullptr);
  }
  static double value(uint16_t a) { return bit_cast<float>(rv_htof_s(a, 0, nullptr)); }
};

template <>
struct Comparator<vt::bf16> {
  static uint16_t generate() {
    auto fvalue = float(rand()) / RAND_MAX;
    return rv_ftob_s(bit_cast<uint32_t>(fvalue), 0, nullptr);
  }
  static double value(uint16_t a) { return bit_cast<float>(rv_btof_s(a, 0, nullptr)); }
};

template <>
struct Comparator<vt::tf32> {
  static uint32_t generate() {
    auto fvalue = float(rand()) / RAND_MAX;
    return rv_ftotf32_s(bit_cast<uint32_t>(fvalue), 0, nullptr);
  }
  static double value(uint32_t a) { return bit_cast<float>(rv_tf32tof_s(a, 0, nullptr)); }
};

template <>
struct Comparator<vt::int8> {
  static int8_t generate() { return static_cast<int8_t>(rand()); }
  static double value(int8_t a) { return a; }
};

template <>
struct Comparator<vt::uint8> {
  static uint8_t generate() { return static_cast<uint8_t>(rand()); }
  static double value(uint8_t a) { return a; }
};

template <>
struct Comparator<vt::fp8> {
  static uint8_t generate() {
    auto fvalue = float(rand()) / RAND_MAX;
    return rv_ftoe4m3_s(bit_cast<uint32_t>(fvalue), 0, nullptr);
  }
  static double value(uint8_t a) { return bit_cast<float>(rv_e4m3tof_s(a, 0, nullptr)); }
};

template <>
struct Comparator<vt::bf8> {
  static uint8_t generate() {
    auto fvalue = float(rand()) / RAND_MAX;
    return rv_ftoe5m2_s(bit_cast<uint32_t>(fvalue), 0, nullptr);
  }
  static double value(uint8_t a) { return bit_cast<float>(rv_e5m2tof_s(a, 0, nullptr)); }
};

///////////////////////////////////////////////////////////////////////////////

using cfg = sgemm_wg_tile::cfg;
using itype_t = typename vt::ITYPE::dtype;
using otype_t = typename vt::OTYPE::dtype;
constexpr bool kMX = vt::mx_scale_format(vt::ITYPE::id);
static_assert(kMX || vt::ITYPE::bits >= 8, "sub-byte integer inputs pack two per byte: sgemm_tcu takes them");
constexpr bool kSwizzleA = (kSwizzle & 1) != 0;
constexpr bool kSwizzleB = (kSwizzle & 2) != 0;
// The DXA's block-major (sparse: flat) B comes from B [K][N]; every other
// path reads B [N][K]. A DXA row copy reads a padded row from padded global
// rows, the pad zero.
constexpr bool kBKN = USE_DXA && kBBlock;
constexpr uint32_t kGPadA = USE_DXA ? A_PAD_K * kTK : 0;
constexpr uint32_t kGPadB = USE_DXA ? B_PAD_K * kTK + B_PAD_E : 0;
// MX operands are uploaded unpadded (generate()), so their DXA rows carry no pad.
static_assert(!kMX || (kGPadA == 0 && kGPadB == 0), "MX inputs take no A_PAD_K, B_PAD_K or B_PAD_E with USE_DXA");

static_assert(vt::tcu_output_valid(vt::ITYPE::id, vt::OTYPE::id),
              "TCU output type must be fp32 (int32 for integer inputs)");
static_assert(!(kMX && kBKN), "an MX B is staged K-major");

// The exact product of A [M][K] and B [K][N]: fp32 output rounded once from a
// double sum, int32 output accumulated exactly.
template <typename IT>
static void matmul_cpu(otype_t *C, const itype_t *A, const itype_t *B, uint32_t M, uint32_t N, uint32_t K) {
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        acc += Comparator<IT>::value(A[m * K + k]) * Comparator<IT>::value(B[k * N + n]);
      }
      C[m * N + n] = static_cast<otype_t>(acc);
    }
  }
}

///////////////////////////////////////////////////////////////////////////////

const char *kernel_file = "kernel.vxbin";

uint32_t xm = 128;
uint32_t xn = 128;
uint32_t xk = 128;

vx_device_h device = nullptr;
vx_buffer_h A_buffer = nullptr;
vx_buffer_h B_buffer = nullptr;
vx_buffer_h C_buffer = nullptr;
vx_buffer_h metaA_buffer = nullptr;
vx_buffer_h metaB_buffer = nullptr;
vx_buffer_h flag_buffer = nullptr;
vx_queue_h queue = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel = nullptr;
kernel_arg_t kernel_arg = {};
uint32_t store_rounds = 0; // -s: bit 0 the barrier round, bit 1 the fence round
[[maybe_unused]] constexpr uint32_t kDescA = 0;
[[maybe_unused]] constexpr uint32_t kDescB = 1;

static void show_usage() {
  std::cout << "Vortex SGEMM WGMMA Test: a warp-specialized ping-pong pipeline." << std::endl;
  std::cout << "Usage: [-m M] [-n N] [-k K] [-s rounds of column stores: 1 handed over by a barrier, 2 by a fence"
               " and a flag, 3 both] [-h help]" << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "m:n:k:s:h")) != -1) {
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
    case 's':
      if (!kColumnFits || (strcmp(optarg, "1") && strcmp(optarg, "2") && strcmp(optarg, "3"))) {
        std::cerr << "Expected -s1, -s2 or -s3, in a build with -DCOLUMN_STORE=1, one LSU producer and one consumer"
                     " warpgroup (WG_CONS=1), shared operands and at least one bank row per lane in the stage."
                  << std::endl;
        exit(-1);
      }
      store_rounds = atoi(optarg);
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
    if (A_buffer)
      vx_buffer_release(A_buffer);
    if (B_buffer)
      vx_buffer_release(B_buffer);
    if (C_buffer)
      vx_buffer_release(C_buffer);
    if (metaA_buffer)
      vx_buffer_release(metaA_buffer);
    if (metaB_buffer)
      vx_buffer_release(metaB_buffer);
    if (flag_buffer)
      vx_buffer_release(flag_buffer);
    if (kernel)
      vx_kernel_release(kernel);
    if (module_)
      vx_module_release(module_);
    if (queue)
      vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

// rows of `cols` elements, copied into rows of `cols + pad`, the pad zero
static std::vector<itype_t> pad_rows(const std::vector<itype_t> &src, uint32_t rows, uint32_t cols, uint32_t pad) {
  std::vector<itype_t> dst((size_t)rows * (cols + pad), itype_t(0));
  for (uint32_t r = 0; r < rows; ++r) {
    std::copy(src.begin() + (size_t)r * cols, src.begin() + (size_t)(r + 1) * cols, dst.begin() + (size_t)r * (cols + pad));
  }
  return dst;
}

static std::vector<itype_t> transpose(const std::vector<itype_t> &src, uint32_t rows, uint32_t cols) {
  std::vector<itype_t> dst(src.size());
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t c = 0; c < cols; ++c) {
      dst[(size_t)c * rows + r] = src[(size_t)r * cols + c];
    }
  }
  return dst;
}

// One launch of the GEMM with the current kernel_arg, its result read back.
static void launch(const uint32_t grid_dim[2], const uint32_t block_dim[2], uint32_t lmem_size,
                   std::vector<otype_t> &h_C) {
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel = kernel;
  li.args_host = &kernel_arg;
  li.args_size = sizeof(kernel_arg);
  li.ndim = 2;
  li.grid_dim[0] = grid_dim[0];
  li.grid_dim[1] = grid_dim[1];
  li.block_dim[0] = block_dim[0];
  li.block_dim[1] = block_dim[1];
  li.lmem_size = lmem_size;
  // MCAST: a cluster of kMcast CTAs, co-resident on one core
  li.cluster_dim[0] = kMcast;
  li.cluster_dim[1] = 1;
  vx_event_h launch_ev = nullptr;
  RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  vx_event_h read_ev = nullptr;
  RT_CHECK(vx_enqueue_read(queue, h_C.data(), C_buffer, 0, h_C.size() * sizeof(otype_t), 1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);
}

// The operands on the host: A [M][K] (sparse: pruned) and B [K][N] for the
// reference, and what the device reads.
struct host_data_t {
  std::vector<itype_t> A, B;         // the reference's operands
  std::vector<itype_t> A_dev, B_dev; // the device's
  std::vector<uint32_t> meta_A, meta_B;
  sgemm_mx::operands_t mx;
};

template <typename IT>
static bool generate(host_data_t &h, uint32_t M, uint32_t N, uint32_t K) {
  if constexpr (kMX) {
    if (!sgemm_mx::prepare<IT>(h.mx, M, N, K)) {
      return false;
    }
    h.A_dev = h.mx.A;
    h.B_dev = h.mx.B; // [N][K] already
    h.meta_A = h.mx.meta_a;
    h.meta_B = h.mx.meta_b;
    kernel_arg.tensor_scale = h.mx.tensor_scale_a * h.mx.tensor_scale_b;
    return true;
  } else {
    h.A.resize((size_t)M * K);
    h.B.resize((size_t)K * N);
    for (auto &v : h.A) {
      v = Comparator<IT>::generate();
    }
    for (auto &v : h.B) {
      v = Comparator<IT>::generate();
    }
    if constexpr (kABAlias) {
      for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t n = 0; n < N; ++n) {
          h.B[k * N + n] = h.A[n * K + k];
        }
      }
    }
    if constexpr (kSparse) {
      if (!sgemm_sp::prepare(h.A, h.A_dev, h.meta_A, M, K)) {
        return false;
      }
    } else {
      h.A_dev = pad_rows(h.A, M, K, kGPadA);
    }
    h.B_dev = kBKN ? h.B : pad_rows(transpose(h.B, K, N), N, K, kGPadB);
    return true;
  }
}

static void upload(const host_data_t &h) {
  RT_CHECK(vx_enqueue_write(queue, A_buffer, 0, h.A_dev.data(), h.A_dev.size() * sizeof(itype_t), 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, B_buffer, 0, h.B_dev.data(), h.B_dev.size() * sizeof(itype_t), 0, nullptr, nullptr));
  if (!h.meta_A.empty()) {
    RT_CHECK(vx_enqueue_write(queue, metaA_buffer, 0, h.meta_A.data(), h.meta_A.size() * sizeof(uint32_t), 0, nullptr, nullptr));
  }
  if (!h.meta_B.empty()) {
    RT_CHECK(vx_enqueue_write(queue, metaB_buffer, 0, h.meta_B.data(), h.meta_B.size() * sizeof(uint32_t), 0, nullptr, nullptr));
  }
}

template <typename IT>
static int verify(const host_data_t &h, const std::vector<otype_t> &h_C, uint32_t M, uint32_t N, uint32_t K) {
  int errors = 0;
  const size_t sizeC = (size_t)M * N;
  if constexpr (kMX) {
    std::vector<float> ref(sizeC), ref_abs(sizeC);
    sgemm_mx::matmul_cpu<IT>(ref.data(), ref_abs.data(), h.mx, M, N, K);
    for (size_t i = 0; i < sizeC; ++i) {
      if (!sgemm_mx::compare<IT>(h_C[i], ref[i], ref_abs[i], (int)i, errors, MAX_ERRORS)) {
        ++errors;
      }
    }
  } else {
    std::vector<otype_t> ref(sizeC);
    matmul_cpu<IT>(ref.data(), h.A.data(), h.B.data(), M, N, K);
    for (size_t i = 0; i < sizeC; ++i) {
      if (!Comparator<vt::OTYPE>::compare(h_C[i], ref[i], (int)i, errors)) {
        ++errors;
      }
    }
  }
  return errors;
}

int main(int argc, char *argv[]) {
  parse_args(argc, argv);

  std::srand(50);

  std::cout << "open device connection" << std::endl;
  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t isa_flags;
  RT_CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa_flags));
  if (!(isa_flags & VX_ISA_EXT_TCU)) {
    std::cout << "TCU extension not supported!" << std::endl;
    cleanup();
    return -1;
  }
#if USE_DXA
  if ((isa_flags & VX_ISA_EXT_DXA) == 0) {
    std::cout << "Error: DXA ISA extension is disabled." << std::endl;
    cleanup();
    return -1;
  }
#endif
#ifdef VX_CFG_EXT_LDST_MATRIX_ENABLE
  if ((isa_flags & VX_ISA_EXT_LDST_MATRIX) == 0) {
    std::cout << "Error: the device lacks LDST_MATRIX: rebuild with -DVX_CFG_EXT_LDST_MATRIX_DISABLE." << std::endl;
    cleanup();
    return -1;
  }
#endif

  uint64_t NT;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &NT));
  if (NT != VX_CFG_NUM_THREADS) {
    std::cout << "Error: device thread count (" << NT
              << ") must match VX_CFG_NUM_THREADS=" << VX_CFG_NUM_THREADS << std::endl;
    return -1;
  }

  // A warpgroup is ISSUE_WIDTH warps, one per TCU block: the producers'
  // (kProdWG of them) and the consumers' (kCons).
  uint64_t num_warps, issue_width;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_ISSUE_WIDTH, &issue_width));
  if (issue_width != VX_CFG_ISSUE_WIDTH) {
    std::cout << "Error: device issue width (" << issue_width
              << ") must match VX_CFG_ISSUE_WIDTH=" << VX_CFG_ISSUE_WIDTH << std::endl;
    return -1;
  }
  const uint32_t warps = kWG * (kCons + kProdWG);
  if (warps > num_warps) {
    std::cout << "Error: CTA warps (" << warps << " = " << (kCons + kProdWG)
              << " x VX_CFG_ISSUE_WIDTH) exceed the device's per-core warp count ("
              << num_warps << ")" << std::endl;
    return -1;
  }

  uint32_t M = xm;
  uint32_t N = xn;
  if constexpr (kABAlias) {
    // B comes out of A's staged tile: one CTA, whose B columns are the first
    // rows of its A tile
    if (M != kCtaM || N != kCtaN) {
      std::cout << "Note: WGMMA_AB_ALIAS runs one CTA: M=" << kCtaM << " N=" << kCtaN << std::endl;
      M = kCtaM;
      N = kCtaN;
    }
  }
  // K counts elements; an MX 4-bit operand stores two per byte
  const uint32_t K_logical = xk;
  const uint32_t K = kMX ? K_logical / sgemm_mx::kElemsPerByte : K_logical;

  {
    constexpr uint32_t n = cfg::fedpK * cfg::i_ratio; // products per FEDP uop
    g_float_ulp = std::max<uint32_t>(FLOAT_ULP, (uint64_t(K) * (n + 1) + 5 * n - 1) / (5 * n));
  }

  if ((M % (kMcast * kCtaM)) != 0) {
    std::cout << "Error: M (" << M << ") must be a multiple of the consumer tile's M=" << kCtaM
              << " times MCAST=" << kMcast << std::endl;
    return -1;
  }
  if ((N % kCtaN) != 0) {
    std::cout << "Error: N (" << N << ") must be a multiple of the consumer tile's N=" << kCtaN << std::endl;
    return -1;
  }
  if ((K % BK) != 0) {
    std::cout << "Error: K (" << K << " stored) must be a multiple of the stage depth BK=" << BK << std::endl;
    return -1;
  }
  if (kMX && (K_logical % sgemm_mx::block_elems<vt::ITYPE>()) != 0) {
    std::cout << "Error: K must be a multiple of the MX block size=" << sgemm_mx::block_elems<vt::ITYPE>() << std::endl;
    return -1;
  }

  const size_t sizeC = (size_t)M * N;

  // Grid: one CTA per output tile, or PERSIST CTAs (MCAST: clusters of
  // kMcast CTAs) per core looping over the tiles. Block: warps * NT threads.
  uint32_t grid_dim[2] = {N / kCtaN, M / kCtaM};
  uint64_t num_cores;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &num_cores));
#if PERSIST
  {
    uint32_t ntiles = grid_dim[0] * grid_dim[1] / kMcast;
    grid_dim[0] = kMcast * std::min<uint32_t>(ntiles, PERSIST * (uint32_t)num_cores);
    grid_dim[1] = 1;
  }
#endif
  uint32_t block_dim[2] = {warps * (uint32_t)NT, 1};

  // SMEM: kSTAGES stages of {A, B} above LMEM_PAD (common.h).
  const uint32_t smem_size = LMEM_PAD + kSTAGES * kStageBytes + SMEM_PAD_BYTES + (store_rounds ? kColumnScratch : 0);

  // The CTA dispatcher puts a CTA's warp ranks on consecutive issue slices,
  // each on its slice's lowest free warp. A CTA launched while another CTA
  // still runs on the core can then take warps of two hardware warpgroups and
  // share one with that CTA, and async WGMMA needs each warpgroup's warps in
  // one CTA. A CTA launches beside a running one when the core has warps and
  // an LMEM slot to spare; then the grid must run in one wave (PERSIST),
  // unless a warpgroup is one warp (ISSUE_WIDTH 1).
  {
    uint64_t lmem_size;
    RT_CHECK(vx_device_query(device, VX_CAPS_LOCAL_MEM_SIZE, &lmem_size));
    const uint32_t slot_bytes = vortex::lmem_slot_pitch(smem_size);
    const uint32_t slots = (uint32_t)(lmem_size / slot_bytes);
    const uint32_t resident = std::min<uint32_t>(slots, (uint32_t)(num_warps / warps));
    const uint32_t wave = resident * (uint32_t)num_cores;
    if (resident < kMcast) {
      std::cout << "Error: a core holds " << resident << " CTAs (" << warps << " warps, " << slot_bytes
                << " bytes of local memory each), fewer than MCAST=" << kMcast << std::endl;
      return -1;
    }
    if (kWG > 1 && slots > 1 && num_warps > warps && grid_dim[0] * grid_dim[1] > wave) {
      std::cout << "Error: async WGMMA grid (" << grid_dim[0] * grid_dim[1]
                << " CTAs) exceeds one wave (" << wave << " CTAs); use PERSIST" << std::endl;
      return -1;
    }
  }

  if (store_rounds != 0 && grid_dim[0] * grid_dim[1] != 1) {
    // the flags count one CTA's k-steps from zero
    std::cout << "Error: -s needs one CTA, not " << grid_dim[0] * grid_dim[1] << "; use one core" << std::endl;
    return -1;
  }

  std::cout << "input type: " << vt::ITYPE::name << ", output type: " << vt::OTYPE::name
            << (kSparse ? ", 2:4 sparse A" : "") << std::endl;
  std::cout << "WGMMA tile: M=" << cfg::xtileM << ", N=" << cfg::xtileN << ", K=" << cfg::tileK << std::endl;
  std::cout << "consumer tile: M=" << kCtaM << ", N=" << kCtaN << " (consumers=" << kCons
            << ", warps=" << warps << ")" << std::endl;
  std::cout << "grid: " << grid_dim[0] << "x" << grid_dim[1] << std::endl;
  std::cout << "block: " << block_dim[0] << "x" << block_dim[1] << std::endl;
  std::cout << "matrix A: " << M << "x" << K_logical << std::endl;
  std::cout << "matrix B: " << K_logical << "x" << N << std::endl;
  std::cout << "smem: " << smem_size << " bytes, stages=" << kSTAGES << ", BK=" << BK << std::endl;
  if (kMcast > 1) {
    std::cout << "multicast: B to clusters of " << kMcast << " CTAs" << std::endl;
  }

  kernel_arg.M = M;
  kernel_arg.N = N;
  kernel_arg.K = K;

  host_data_t h;
  if (!generate<vt::ITYPE>(h, M, N, K_logical)) {
    std::cout << "Error: input preparation failed!" << std::endl;
    cleanup();
    return -1;
  }

  std::cout << "allocate device memory" << std::endl;
  RT_CHECK(vx_buffer_create(device, h.A_dev.size() * sizeof(itype_t), VX_MEM_READ, &A_buffer));
  RT_CHECK(vx_buffer_address(A_buffer, &kernel_arg.A_addr));
  RT_CHECK(vx_buffer_create(device, h.B_dev.size() * sizeof(itype_t), VX_MEM_READ, &B_buffer));
  RT_CHECK(vx_buffer_address(B_buffer, &kernel_arg.B_addr));
  RT_CHECK(vx_buffer_create(device, sizeC * sizeof(otype_t), VX_MEM_WRITE, &C_buffer));
  RT_CHECK(vx_buffer_address(C_buffer, &kernel_arg.C_addr));
  const std::vector<uint32_t> no_flags(16, 0);
  if (store_rounds != 0) {
    RT_CHECK(vx_buffer_create(device, no_flags.size() * sizeof(uint32_t), VX_MEM_READ_WRITE, &flag_buffer));
    RT_CHECK(vx_buffer_address(flag_buffer, &kernel_arg.flag_addr));
  }
  if (!h.meta_A.empty()) {
    RT_CHECK(vx_buffer_create(device, h.meta_A.size() * sizeof(uint32_t), VX_MEM_READ, &metaA_buffer));
    RT_CHECK(vx_buffer_address(metaA_buffer, &kernel_arg.meta_A_addr));
  }
  if (!h.meta_B.empty()) {
    RT_CHECK(vx_buffer_create(device, h.meta_B.size() * sizeof(uint32_t), VX_MEM_READ, &metaB_buffer));
    RT_CHECK(vx_buffer_address(metaB_buffer, &kernel_arg.meta_B_addr));
  }

  std::cout << "upload source data" << std::endl;
  upload(h);

#if USE_DXA
  {
    // A: a stage's box of A [M][K + pad] (sparse: [M][K/2], one warp's rows
    // per transfer).
    const uint32_t a_cols = (kSparse ? K / 2 : K) + kGPadA;
    RT_CHECK(vortex::dxa::program_2d(device, kDescA, kernel_arg.A_addr,
                                     /*size0=*/a_cols, /*size1=*/M,
                                     /*stride0_bytes=*/a_cols * sizeof(itype_t),
                                     /*tile0=*/kSparse ? kAK : kLda, /*tile1=*/kSparse ? cfg::xtileM : kCtaM,
                                     /*elem_bytes=*/sizeof(itype_t)));
    RT_CHECK(vortex::dxa::set_layout(device, kDescA, vortex::dxa::Layout::RowMajor, /*rank=*/2,
                                     /*elem_bytes=*/sizeof(itype_t),
                                     kSwizzleA ? vortex::dxa::Swizzle::Wgmma : vortex::dxa::Swizzle::None));
    if constexpr (kBKN) {
      // B [K][N] into the block-major (sparse: flat) layout, a stage's K.
      RT_CHECK(vortex::dxa::program_2d(device, kDescB, kernel_arg.B_addr,
                                       /*size0=*/N, /*size1=*/K,
                                       /*stride0_bytes=*/N * sizeof(itype_t),
                                       /*tile0=*/kCtaN, /*tile1=*/BK,
                                       /*elem_bytes=*/sizeof(itype_t)));
      RT_CHECK(vortex::dxa::set_layout(device, kDescB,
                                       kSparse ? vortex::dxa::Layout::Flat : vortex::dxa::Layout::BlockMajor,
                                       /*rank=*/2, /*elem_bytes=*/sizeof(itype_t)));
      RT_CHECK(vortex::dxa::set_tile_geometry(device, kDescB, /*tcN=*/cfg::tcN, /*blk_k=*/cfg::b_blk_k));
    } else {
      // B [N][K + pad]: a stage's K-major box.
      RT_CHECK(vortex::dxa::program_2d(device, kDescB, kernel_arg.B_addr,
                                       /*size0=*/K + kGPadB, /*size1=*/N,
                                       /*stride0_bytes=*/(K + kGPadB) * sizeof(itype_t),
                                       /*tile0=*/kLdb, /*tile1=*/kCtaN,
                                       /*elem_bytes=*/sizeof(itype_t)));
      RT_CHECK(vortex::dxa::set_layout(device, kDescB, vortex::dxa::Layout::RowMajor, /*rank=*/2,
                                       /*elem_bytes=*/sizeof(itype_t),
                                       kSwizzleB ? vortex::dxa::Swizzle::Wgmma : vortex::dxa::Swizzle::None));
    }
    if constexpr (kMcast > 1) {
      // a receiver's stage sits one CTA footprint (rounded up to the slot
      // pitch) past the previous one's
      RT_CHECK(vortex::dxa::set_multicast(device, kDescB, smem_size));
    }
  }
#endif

  std::cout << "load kernel module" << std::endl;
  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));
  {
    // The warps of a launch cluster's kMcast co-resident CTAs must fit the
    // register file at the kernel's register count, which the Makefile's
    // launch bounds keep low enough.
    uint32_t max_bx = 0, max_by = 0, max_bz = 0;
    RT_CHECK(vx_kernel_get_max_block_size(kernel, &max_bx, &max_by, &max_bz));
    const uint32_t max_warps = max_bx * max_by * max_bz / NT;
    std::cout << "resident warps: " << max_warps << " at the kernel's register count, CTA " << warps
              << " x " << kMcast << std::endl;
    if (kMcast * block_dim[0] * block_dim[1] > max_bx * max_by * max_bz) {
      std::cout << "Error: the cluster's " << kMcast << " x " << warps << " warps exceed the " << max_warps
                << " the register file holds at the kernel's register count" << std::endl;
      cleanup();
      return -1;
    }
  }

  std::vector<otype_t> h_C(sizeC);

  int errors = 0;
  if (store_rounds != 0) {
    // -s: one launch per round, each checked on its own
    for (uint32_t mode = 1; mode <= 2; ++mode) {
      if (!(store_rounds & mode)) {
        continue;
      }
      kernel_arg.store_mode = mode;
      RT_CHECK(vx_enqueue_write(queue, flag_buffer, 0, no_flags.data(), no_flags.size() * sizeof(uint32_t), 0, nullptr, nullptr));
      std::cout << "start device: " << ((mode == 1) ? "barrier" : "fence") << " round" << std::endl;
      launch(grid_dim, block_dim, smem_size, h_C);
      int round_errors = verify<vt::ITYPE>(h, h_C, M, N, K_logical);
      std::cout << std::dec << ((mode == 1) ? "barrier" : "fence") << " round: " << round_errors << " errors" << std::endl;
      errors += round_errors;
    }
  } else {
    auto time_start = std::chrono::high_resolution_clock::now();
    std::cout << "start device" << std::endl;
    launch(grid_dim, block_dim, smem_size, h_C);
    auto time_end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(time_end - time_start).count();
    printf("Elapsed time: %lg ms\n", elapsed);

    std::cout << "verify result" << std::endl;
    errors = verify<vt::ITYPE>(h, h_C, M, N, K_logical);
  }

#if B_RELAUNCH
  {
    // Second launch, same device session: new data, B one B row short of a B
    // tile further on. A B row is one tcu block of NUM_THREADS words, the unit
    // the B buffer keys its slot on; the shifted tile must still start an LMEM
    // bank row, as every block-major operand does.
    const uint32_t b_row = VX_CFG_NUM_THREADS * 4 / sizeof(itype_t);
    const uint32_t bank_row = vortex::lmem_bank_row_bytes() / sizeof(itype_t);
    if (bank_row != b_row || (kBTile % b_row) != 0 || kBTile < 2 * b_row || grid_dim[0] * grid_dim[1] != 1) {
      std::cout << "Error: B_RELAUNCH needs one CTA, a B row of one LMEM bank row and a B tile of at least"
                << " two whole B rows (B tile " << kBTile << ", B row " << b_row << ", bank row "
                << bank_row << " elements)" << std::endl;
      cleanup();
      return -1;
    }
    generate<vt::ITYPE>(h, M, N, K_logical);
    upload(h);
    kernel_arg.b_shift = kBTile - b_row;
    launch(grid_dim, block_dim, smem_size + kernel_arg.b_shift * sizeof(itype_t), h_C);
    std::cout << "verify relaunch result" << std::endl;
    errors += verify<vt::ITYPE>(h, h_C, M, N, K_logical);
  }
#endif

  // std::dec: an earlier dump leaves the stream in hex.
  if constexpr (std::is_same<vt::OTYPE, vt::fp32>::value && !kMX) {
    std::cout << std::dec << "reference drift: max=" << g_max_ulp << " ULP, bound="
              << g_float_ulp << " ULP (K=" << K << ")" << std::endl;
  }

  cleanup();

  if (errors != 0) {
    std::cout << "Found " << std::dec << errors << " / " << sizeC << " errors!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return errors != 0;
  }

  std::cout << "PASSED!" << std::endl;
  return 0;
}
