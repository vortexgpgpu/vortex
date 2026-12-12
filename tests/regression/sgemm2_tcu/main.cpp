#include "common.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <rvfloats.h>
#include <string.h>
#include <tensor_cfg.h>
#include <unistd.h>
#include <util.h>
#include <vector>
#include <vortex2.h>

#define FLOAT_ULP 10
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
static uint32_t g_float_ulp = FLOAT_ULP;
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

///////////////////////////////////////////////////////////////////////////////

template <typename T>
static void convert_row_to_col_major(T *dst, const T *src, uint32_t rows, uint32_t cols) {
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t c = 0; c < cols; ++c) {
      dst[c * rows + r] = src[r * cols + c];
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

template <typename T>
inline typename T::dtype generate_A_value() {
  return Comparator<T>::generate();
}

template <typename T>
inline typename T::dtype generate_B_value() {
  return Comparator<T>::generate();
}

///////////////////////////////////////////////////////////////////////////////

using cfg = vt::wmma_config_t<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE>;

using itype_t = typename vt::ITYPE::dtype;
using otype_t = typename vt::OTYPE::dtype;

static_assert(vt::tcu_output_valid(vt::ITYPE::id, vt::OTYPE::id),
              "TCU output type must be fp32 (int32 for integer inputs)");

static void matmul_cpu(otype_t *C, const itype_t *A, const itype_t *B, uint32_t M, uint32_t N, uint32_t K) {
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      if constexpr (std::is_same<vt::OTYPE, vt::fp32>::value) {
        // fp32 output: the tensor core accumulates the K products in a wide
        // accumulator and rounds to fp32 once; a per-step-rounded reference
        // drifts by several ULP over K. Each product is exact in fp32, so a
        // double accumulation reproduces the single-rounding dot product.
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
          auto a = data_accessor_t<vt::ITYPE>::read(A, m * K + k);
          auto b = data_accessor_t<vt::ITYPE>::read(B, k * N + n);
          acc += static_cast<double>(muladd_t<vt::ITYPE, vt::OTYPE>::eval(a, b, otype_t(0)));
        }
        data_accessor_t<vt::OTYPE>::write(C, m * N + n, static_cast<otype_t>(acc));
      } else {
        // int32 output (integer inputs): exact accumulation.
        otype_t sum(0);
        for (uint32_t k = 0; k < K; ++k) {
          auto a = data_accessor_t<vt::ITYPE>::read(A, m * K + k);
          auto b = data_accessor_t<vt::ITYPE>::read(B, k * N + n);
          sum = muladd_t<vt::ITYPE, vt::OTYPE>::eval(a, b, sum);
        }
        data_accessor_t<vt::OTYPE>::write(C, m * N + n, sum);
      }
    }
  }
}

///////////////////////////////////////////////////////////////////////////////

const char *kernel_file = "kernel.vxbin";

uint32_t xm = 64;
uint32_t xn = 64;
uint32_t xk = 64;
uint32_t warps = 4;

vx_device_h device = nullptr;
vx_buffer_h A_buffer = nullptr;
vx_buffer_h B_buffer = nullptr;
vx_buffer_h C_buffer = nullptr;
vx_queue_h  queue   = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel  = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex Sgemm2 TCU Test." << std::endl;
  std::cout << "Usage: [-m: M] [-n: N] [-k: K] [-w: warps] [-h: help]" << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "m:n:k:w:h")) != -1) {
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
    case 'w':
      warps = atoi(optarg);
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
    if (kernel)  vx_kernel_release(kernel);
    if (module_) vx_module_release(module_);
    if (queue)   vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

int main(int argc, char *argv[]) {
  parse_args(argc, argv);

  std::srand(50);

  std::cout << "open device connection" << std::endl;
  RT_CHECK(vx_device_open(0, &device));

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

  uint64_t NT;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &NT));
  if (NT != VX_CFG_NUM_THREADS) {
    std::cout << "Error: device warp size (" << NT << ") must match VX_CFG_NUM_THREADS=" << VX_CFG_NUM_THREADS << "!" << std::endl;
    return -1;
  }

  uint64_t num_warps;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps));
  if (warps > num_warps) {
    std::cout << "Error: requested warps (" << warps << ") exceeds device's capacity (" << num_warps << ")" << std::endl;
    return -1;
  }

  uint32_t M = xm;
  uint32_t N = xn;
  uint32_t K = xk;

#ifdef WM
  warps = WM * WN;
  if (warps > num_warps) {
    std::cout << "Error: WM x WN warps (" << warps << ") exceeds device's capacity (" << num_warps << ")" << std::endl;
    return -1;
  }
  uint32_t cta_M = WM * cfg::tileM;
  uint32_t cta_N = WN * cfg::tileN;
  uint32_t bk = KT * cfg::tileK;
  uint32_t a_size = 0;
  uint32_t b_size = 0;
  // the main loop runs K blocks in pairs, one per stage
  if ((N % cta_N) != 0 || (K % (2 * bk)) != 0 || K == 0) {
    std::cout << "Error: N must be a multiple of the CTA tile N=" << cta_N << " and K of two K blocks ("
              << 2 * bk << ")!" << std::endl;
    return -1;
  }
#else
  uint32_t cta_M = warps * cfg::tileM;
  uint32_t cta_N = cfg::tileN;
  uint32_t a_size = cta_M * cfg::tileK;
  uint32_t b_size = cfg::tileK * cfg::tileN;
#endif

  if ((a_size % (warps * NT)) != 0) {
    std::cerr << "Error: A_smem size (" << a_size
              << ") is not a multiple of CTA thread count (" << (warps * NT) << ")!" << std::endl;
    return -1;
  }

  if ((b_size % (warps * NT)) != 0) {
    std::cerr << "Error: B_smem size (" << b_size
              << ") is not a multiple of CTA thread count (" << (warps * NT) << ")!" << std::endl;
    return -1;
  }

  if ((M % cta_M) != 0) {
    std::cout << "Error: M (" << M << ") must be a multiple of cta_M=" << cta_M << "!" << std::endl;
    return -1;
  }

  if ((N % cfg::tileN) != 0) {
    std::cout << "Error: N (" << N << ") must be a multiple of tileN=" << cfg::tileN << "!" << std::endl;
    return -1;
  }

  if ((K % cfg::tileK) != 0) {
    std::cout << "Error: K (" << K << ") must be a multiple of tileK=" << cfg::tileK << "!" << std::endl;
    return -1;
  }

  size_t sizeA = M * K;
  size_t sizeB = K * N;
  size_t sizeC = M * N;
  uint32_t grid_dim[2]  = {N / cta_N, M / cta_M};
  uint32_t block_dim[2] = {warps * (uint32_t)NT, 1};

  std::cout << "input data type: " << vt::ITYPE::name << " (id=" << vt::ITYPE::id << ")" << std::endl;
  std::cout << "output data type: " << vt::OTYPE::name << " (id=" << vt::OTYPE::id << ")" << std::endl;
  std::cout << "WMMA Core Dimension: M=" << cfg::tcM << ", N=" << cfg::tcN << ", K=" << cfg::tcK << std::endl;
  std::cout << "WMMA Per-Warp Tile: M=" << cfg::tileM << ", N=" << cfg::tileN << ", K=" << cfg::tileK << std::endl;
  std::cout << "WMMA CTA Tile: M=" << cta_M << ", N=" << cta_N << ", K=" << cfg::tileK << std::endl;
  std::cout << "Grid dimension: " << grid_dim[0] << "x" << grid_dim[1] << std::endl;
  std::cout << "Block dimension: " << block_dim[0] << "x" << block_dim[1] << std::endl;
  std::cout << "matrix A: " << M << "x" << K << std::endl;
  std::cout << "matrix B: " << K << "x" << N << std::endl;
  std::cout << "matrix C: " << M << "x" << N << std::endl;

  kernel_arg.M = M;
  kernel_arg.N = N;
  kernel_arg.K = K;
  kernel_arg.cta_M = cta_M;

  std::cout << "allocate device memory" << std::endl;
  RT_CHECK(vx_buffer_create(device, sizeA * sizeof(itype_t), VX_MEM_READ, &A_buffer));
  RT_CHECK(vx_buffer_address(A_buffer, &kernel_arg.A_addr));
  RT_CHECK(vx_buffer_create(device, sizeB * sizeof(itype_t), VX_MEM_READ, &B_buffer));
  RT_CHECK(vx_buffer_address(B_buffer, &kernel_arg.B_addr));
  RT_CHECK(vx_buffer_create(device, sizeC * sizeof(otype_t), VX_MEM_WRITE, &C_buffer));
  RT_CHECK(vx_buffer_address(C_buffer, &kernel_arg.C_addr));

  std::cout << "A_addr=0x" << std::hex << kernel_arg.A_addr << std::endl;
  std::cout << "B_addr=0x" << std::hex << kernel_arg.B_addr << std::endl;
  std::cout << "C_addr=0x" << std::hex << kernel_arg.C_addr << std::endl;

  std::vector<itype_t> h_A(sizeA);
  std::vector<itype_t> h_B(sizeB);
  for (uint32_t i = 0; i < sizeA; ++i) {
    h_A[i] = generate_A_value<vt::ITYPE>();
  }
  for (uint32_t i = 0; i < sizeB; ++i) {
    h_B[i] = generate_B_value<vt::ITYPE>();
  }

  {
    std::cout << "upload matrix A buffer" << std::endl;
    RT_CHECK(vx_enqueue_write(queue, A_buffer, 0, h_A.data(), sizeA * sizeof(itype_t), 0, nullptr, nullptr));
  }

  // h_B_col must outlive the async write below.
  std::vector<itype_t> h_B_col(sizeB);
  {
    std::cout << "upload matrix B buffer" << std::endl;
    convert_row_to_col_major(h_B_col.data(), h_B.data(), K, N);
    RT_CHECK(vx_enqueue_write(queue, B_buffer, 0, h_B_col.data(), sizeB * sizeof(itype_t), 0, nullptr, nullptr));
  }

  std::cout << "load kernel module" << std::endl;
  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  // two stages: the kernel copies the next K tile while it computes on the other
#ifdef WM
  uint32_t smem_size = 2 * (cta_M + cta_N) * (bk + PAD) * sizeof(itype_t);
  std::cout << std::dec << "Tiled CTA: warps=" << WM << "x" << WN << ", BK=" << bk << ", pad=" << PAD
            << ", smem=" << smem_size << std::endl;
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
#else
  uint32_t smem_size = 2 * (cta_M * cfg::tileK + cfg::tileK * cfg::tileN) * sizeof(itype_t);
#endif

  // Host result buffer — must outlive the async read enqueued below.
  std::vector<otype_t> h_C(sizeC);

  auto time_start = std::chrono::high_resolution_clock::now();

  std::cout << "start device" << std::endl;
  vx_event_h launch_ev = nullptr;
  {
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
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }

  std::cout << "download destination buffer" << std::endl;
  vx_event_h read_ev = nullptr;
  RT_CHECK(vx_enqueue_read(queue, h_C.data(), C_buffer, 0, sizeC * sizeof(otype_t), 1, &launch_ev, &read_ev));

  std::cout << "wait for completion" << std::endl;
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  auto time_end = std::chrono::high_resolution_clock::now();
  double elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(time_end - time_start).count();
  printf("Elapsed time: %lg ms\n", elapsed);

  std::cout << "verify result" << std::endl;
  {
    constexpr uint32_t n = cfg::tcK * cfg::i_ratio;  // products per FEDP uop
    g_float_ulp = std::max<uint32_t>(FLOAT_ULP, (uint64_t(K) * (n + 1) + 5 * n - 1) / (5 * n));
  }
  int errors = 0;
  {
    std::vector<otype_t> h_ref(sizeC);
    matmul_cpu(h_ref.data(), h_A.data(), h_B.data(), M, N, K);

    for (uint32_t i = 0; i < h_ref.size(); ++i) {
      if (!Comparator<vt::OTYPE>::compare(h_C[i], h_ref[i], i, errors)) {
        ++errors;
      }
    }
  }

  if constexpr (std::is_same<vt::OTYPE, vt::fp32>::value && !std::is_same<vt::ITYPE, vt::fp8>::value &&
                !std::is_same<vt::ITYPE, vt::bf8>::value) {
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
