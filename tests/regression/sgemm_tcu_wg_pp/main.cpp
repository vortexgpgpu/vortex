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

// The TCU chains K/tileK dot-product ops, each rounding its accumulator to fp32
// once, while the CPU reference accumulates in double (no intermediate rounding).
// A wider tile rounds fewer times but sums more elements per rounding, so the two
// effects cancel and the drift tracks K rather than the chain depth: it measures
// ~K/8 ULP across every gated NUM_THREADS (16 ULP at K=128 for both tileK=8 and
// tileK=16). float_ulp() therefore scales with K and carries 2x headroom, since a
// fixed bound silently depends on the tile shape. The RTL datapath itself is
// verified bit-exactly against its windowed reference by hw/unittest/tcu_fedp
// (`make -C hw/unittest run-tcu`), so this bounds a reference idealization, not a
// hardware tolerance.
static uint32_t g_float_ulp = 16;
static uint32_t g_max_ulp = 0;

static uint32_t float_ulp(uint32_t K) {
  return std::max<uint32_t>(8, K / 5);
}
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

template <typename Type>
class Comparator {};

template <>
class Comparator<vt::fp32> {
public:
  static float generate() {
    return static_cast<float>(rand()) / RAND_MAX;
  }
  static bool compare(float a, float b, int index, int errors) {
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

// bf16 inputs (as in sgemm_tcu_x)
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
class Comparator<vt::int8> {
public:
  static int8_t generate() {
    return static_cast<int8_t>(rand());
  }
  static bool compare(int8_t a, int8_t b, int index, int errors) {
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
class Comparator<vt::int32> {
public:
  static int32_t generate() {
    return static_cast<int32_t>(rand());
  }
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
struct muladd_t<vt::tf32, vt::fp32> {
  static float eval(uint32_t a, uint32_t b, float c) {
    auto fa = bit_cast<float>(rv_tf32tof_s(a, 0, nullptr));
    auto fb = bit_cast<float>(rv_tf32tof_s(b, 0, nullptr));
    return fa * fb + c;
  }
};

///////////////////////////////////////////////////////////////////////////////

using cfg = vt::wgmma_config_t<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, WGMMA_NRC>;

using itype_t = typename vt::ITYPE::dtype;
using otype_t = typename vt::OTYPE::dtype;

static_assert(vt::tcu_output_valid(vt::ITYPE::id, vt::OTYPE::id),
              "TCU output type must be fp32 (int32 for integer inputs)");

static void matmul_cpu(otype_t *C, const itype_t *A, const itype_t *B,
                       uint32_t M, uint32_t N, uint32_t K) {
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      if constexpr (std::is_same<vt::OTYPE, vt::fp32>::value) {
        // fp32 output: the tensor core accumulates the K products in a wide
        // accumulator and rounds to fp32 once; a per-step-rounded reference
        // drifts by several ULP over K. Each product is exact in fp32, so a
        // double accumulation reproduces the single-rounding dot product.
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
          acc += static_cast<double>(muladd_t<vt::ITYPE, vt::OTYPE>::eval(A[m * K + k], B[k * N + n], otype_t(0)));
        }
        C[m * N + n] = static_cast<otype_t>(acc);
      } else {
        // int32 output (integer inputs): exact accumulation.
        otype_t sum(0);
        for (uint32_t k = 0; k < K; ++k) {
          sum = muladd_t<vt::ITYPE, vt::OTYPE>::eval(A[m * K + k], B[k * N + n], sum);
        }
        C[m * N + n] = sum;
      }
    }
  }
}

///////////////////////////////////////////////////////////////////////////////

const char *kernel_file = "kernel.vxbin";

uint32_t xm = 64;
uint32_t xn = 64;
uint32_t xk = 128; // K / BK must be a multiple of STAGES with PPK
// `warps` (= warps per CTA = three warpgroups of ISSUE_WIDTH warps) is
// derived at runtime from VX_CAPS_ISSUE_WIDTH after the device opens.
uint32_t warps = 0;

vx_device_h device = nullptr;
vx_buffer_h A_buffer = nullptr;
vx_buffer_h B_buffer = nullptr;
vx_buffer_h C_buffer = nullptr;
vx_queue_h queue = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel = nullptr;
kernel_arg_t kernel_arg = {};
constexpr uint32_t kDescA = 0;
constexpr uint32_t kDescB = 1;
#if S2G
constexpr uint32_t kDescC = 2; // the tensor stores' C
#endif

static void show_usage() {
  std::cout << "Vortex SGEMM TCU warp-specialized ping-pong WGMMA+DXA Test." << std::endl;
  std::cout << "Usage: [-m M] [-n N] [-k K] [-h help]" << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "m:n:k:h")) != -1) {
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

int main(int argc, char *argv[]) {
  parse_args(argc, argv);

  std::srand(50);

  std::cout << "open device connection" << std::endl;
  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  // Check TCU extension
  uint64_t isa_flags;
  RT_CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa_flags));
  if (!(isa_flags & VX_ISA_EXT_TCU)) {
    std::cout << "TCU extension not supported!" << std::endl;
    cleanup();
    return -1;
  }

  // Check DXA extension
  if ((isa_flags & VX_ISA_EXT_DXA) == 0) {
    std::cerr << "Error: DXA ISA extension is disabled." << std::endl;
    cleanup();
    return -1;
  }

  uint64_t NT;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &NT));
  if (NT != VX_CFG_NUM_THREADS) {
    std::cout << "Error: device thread count (" << NT
              << ") must match VX_CFG_NUM_THREADS=" << VX_CFG_NUM_THREADS << std::endl;
    return -1;
  }

  uint64_t num_warps;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps));

  // A warpgroup is ISSUE_WIDTH warps, one per TCU block: the producer's and
  // the two consumers'.
  uint64_t issue_width;
  RT_CHECK(vx_device_query(device, VX_CAPS_ISSUE_WIDTH, &issue_width));
  warps = (uint32_t)issue_width * 3;
  if (warps > num_warps) {
    std::cout << "Error: CTA warps (" << warps
              << " = 3 x VX_CFG_ISSUE_WIDTH) exceed the device's per-core warp count ("
              << num_warps << ")" << std::endl;
    return -1;
  }

  uint32_t M = xm;
  uint32_t N = xn;
  uint32_t K = xk;

  g_float_ulp = float_ulp(K);

  // One consumer warpgroup's tile: the stage and the DXA box.
  uint32_t cta_M = (uint32_t)issue_width * cfg::xtileM;
  const uint32_t cta_N = cfg::xtileN;

  if ((M % cta_M) != 0) {
    std::cout << "Error: M (" << M << ") must be a multiple of cta_M=" << cta_M << std::endl;
    return -1;
  }
  if ((N % cta_N) != 0) {
    std::cout << "Error: N (" << N << ") must be a multiple of cta_N=" << cta_N << std::endl;
    return -1;
  }
  const uint32_t BK = KSUB * cfg::tileK;
  if ((K % BK) != 0) {
    std::cout << "Error: K (" << K << ") must be a multiple of the stage depth BK=" << BK << std::endl;
    return -1;
  }
  if (PPK && ((K / BK) % STAGES) != 0) {
    std::cout << "Error: PPK needs K / BK (" << K / BK << ") to be a multiple of STAGES=" << STAGES << std::endl;
    return -1;
  }

  size_t sizeA = M * K;
  size_t sizeB = K * N;
  size_t sizeC = M * N;

  // Grid: one CTA per output tile, or PERSIST CTAs per core looping over
  // the tiles. Block: warps * NT threads.
  uint32_t grid_dim[2] = {N / cta_N, M / cta_M};
  uint64_t num_cores;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &num_cores));
#if PERSIST
  {
    uint32_t ntiles = grid_dim[0] * grid_dim[1];
    grid_dim[0] = std::min<uint32_t>(ntiles, PERSIST * (uint32_t)num_cores);
    grid_dim[1] = 1;
  }
#endif
  uint32_t block_dim[2] = {warps * (uint32_t)NT, 1};

  // SMEM: STAGES x {A [cta_M x BK], B [BK x cta_N]}.
  uint32_t smem_size = STAGES * (cta_M * BK + BK * cta_N) * sizeof(itype_t);
#if S2G
  // and the two consumers' staging tiles of C
  smem_size += 2 * cta_M * cta_N * sizeof(otype_t);
#endif

  // The CTA dispatcher puts a CTA's warp ranks on consecutive issue slices,
  // each on its slice's lowest free warp. A CTA launched while another CTA
  // still runs on the core can then take warps of two hardware warpgroups and
  // share one with that CTA, and async WGMMA needs each warpgroup's warps in
  // one CTA. A CTA
  // launches beside a running one when the core has warps and an LMEM slot to
  // spare; then the grid must run in one wave (PERSIST).
  {
    uint64_t lmem_size;
    RT_CHECK(vx_device_query(device, VX_CAPS_LOCAL_MEM_SIZE, &lmem_size));
    const uint32_t slot_bytes = vortex::lmem_slot_pitch(smem_size);
    const uint32_t slots = (uint32_t)(lmem_size / slot_bytes);
    const uint32_t resident = std::min<uint32_t>(slots, (uint32_t)(num_warps / warps));
    const uint32_t wave = resident * (uint32_t)num_cores;
    if (slots > 1 && num_warps > warps && grid_dim[0] * grid_dim[1] > wave) {
      std::cout << "Error: async WGMMA grid (" << grid_dim[0] * grid_dim[1]
                << " CTAs) exceeds one wave (" << wave << " CTAs); use PERSIST" << std::endl;
      return -1;
    }
  }

  std::cout << "input type: " << vt::ITYPE::name << ", output type: " << vt::OTYPE::name << std::endl;
  std::cout << "WGMMA tile: M=" << cfg::xtileM << ", N=" << cfg::xtileN << ", K=" << cfg::tileK << std::endl;
  std::cout << "CTA tile: M=" << cta_M << ", N=" << cta_N << " (warps=" << warps << ")" << std::endl;
  std::cout << "grid: " << grid_dim[0] << "x" << grid_dim[1] << std::endl;
  std::cout << "block: " << block_dim[0] << "x" << block_dim[1] << std::endl;
  std::cout << "matrix A: " << M << "x" << K << std::endl;
  std::cout << "matrix B: " << K << "x" << N << std::endl;
  std::cout << "smem: " << smem_size << " bytes, stages=" << STAGES << ", BK=" << BK
            << ", B " << (B_KMAJOR ? "K-major" : "block-major")
            << (SWZ ? ", 128B swizzle" : "") << (PPK ? ", strength-reduced loops" : "") << std::endl;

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

  std::cout << "A_addr=0x" << std::hex << kernel_arg.A_addr << std::dec << std::endl;
  std::cout << "B_addr=0x" << std::hex << kernel_arg.B_addr << std::dec << std::endl;
  std::cout << "C_addr=0x" << std::hex << kernel_arg.C_addr << std::dec << std::endl;

  // Generate source data
  std::vector<itype_t> h_A(sizeA);
  std::vector<itype_t> h_B(sizeB);
  for (uint32_t i = 0; i < sizeA; ++i) {
    h_A[i] = Comparator<vt::ITYPE>::generate();
  }
  for (uint32_t i = 0; i < sizeB; ++i) {
    h_B[i] = Comparator<vt::ITYPE>::generate();
  }

  std::cout << "upload source data" << std::endl;
  RT_CHECK(vx_enqueue_write(queue, A_buffer, 0, h_A.data(), sizeA * sizeof(itype_t), 0, nullptr, nullptr));
#if B_KMAJOR
  std::vector<itype_t> h_Bt(sizeB); // B^T [N][K]
  for (uint32_t k = 0; k < K; ++k) {
    for (uint32_t n = 0; n < N; ++n) {
      h_Bt[n * K + k] = h_B[k * N + n];
    }
  }
  RT_CHECK(vx_enqueue_write(queue, B_buffer, 0, h_Bt.data(), sizeB * sizeof(itype_t), 0, nullptr, nullptr));
#else
  RT_CHECK(vx_enqueue_write(queue, B_buffer, 0, h_B.data(), sizeB * sizeof(itype_t), 0, nullptr, nullptr));
#endif

  // Program DXA descriptors.
  // Descriptor A: fetches BK columns x cta_M rows from A[row, k].
  //   dim0 = K-axis (tile0 = BK), dim1 = M-axis (tile1 = cta_M)
  //   stride0_bytes = row stride of A = K * sizeof(itype_t)
  RT_CHECK(vortex::dxa::program_2d(device, kDescA, kernel_arg.A_addr,
                                   /*size0=*/K, /*size1=*/M,
                                   /*stride0_bytes=*/K * sizeof(itype_t),
                                   /*tile0=*/BK, /*tile1=*/cta_M,
                                   /*elem_bytes=*/sizeof(itype_t)));

#if B_KMAJOR
  // Descriptor B: fetches BK columns x cta_N rows from B^T[col, k], staged
  // as cta_N rows of BK.
  RT_CHECK(vortex::dxa::program_2d(device, kDescB, kernel_arg.B_addr,
                                   /*size0=*/K, /*size1=*/N,
                                   /*stride0_bytes=*/K * sizeof(itype_t),
                                   /*tile0=*/BK, /*tile1=*/cta_N,
                                   /*elem_bytes=*/sizeof(itype_t)));
#if SWZ
  // Both stages are written in the 128-byte swizzle the descriptors name.
  RT_CHECK(vortex::dxa::set_layout(device, kDescA, vortex::dxa::Layout::RowMajor, /*rank=*/2,
                                   /*elem_bytes=*/sizeof(itype_t), /*swizzle=*/vt::smem_swizzle_128B));
  RT_CHECK(vortex::dxa::set_layout(device, kDescB, vortex::dxa::Layout::RowMajor, /*rank=*/2,
                                   /*elem_bytes=*/sizeof(itype_t), /*swizzle=*/vt::smem_swizzle_128B));
#endif
#else
  // Descriptor B: fetches tileN columns x BK rows from B[k, col].
  //   dim0 = N-axis (tile0 = tileN), dim1 = K-axis (tile1 = BK)
  //   stride0_bytes = row stride of B = N * sizeof(itype_t)
  //   layout = BLOCK_MAJOR → DXA reads B[K][N] row-major and scatters each
  //            element to the bbuf-native dense block-major destination
  //            (vx_tensor.h::b_blockmajor_idx); set_tile_geometry conveys tcN
  //            and the dense block K extent.
  RT_CHECK(vortex::dxa::program_2d(device, kDescB, kernel_arg.B_addr,
                                   /*size0=*/N, /*size1=*/K,
                                   /*stride0_bytes=*/N * sizeof(itype_t),
                                   /*tile0=*/cfg::xtileN, /*tile1=*/BK,
                                   /*elem_bytes=*/sizeof(itype_t)));
  RT_CHECK(vortex::dxa::set_layout(device, kDescB,
                                   vortex::dxa::Layout::BlockMajor, /*rank=*/2, /*elem_bytes=*/sizeof(itype_t)));
  RT_CHECK(vortex::dxa::set_tile_geometry(device, kDescB, /*tcN=*/cfg::tcN, /*blk_k=*/cfg::b_blk_k));
#endif

#if S2G
#if S2G_SWZ
  // Descriptor C: each tensor store writes one 128-byte panel (32 fp32
  // columns) x cta_M rows of C, from 128-byte swizzled shared memory.
  RT_CHECK(vortex::dxa::program_2d(device, kDescC, kernel_arg.C_addr,
                                   /*size0=*/N, /*size1=*/M,
                                   /*stride0_bytes=*/N * sizeof(otype_t),
                                   /*tile0=*/128 / sizeof(otype_t), /*tile1=*/cta_M,
                                   /*elem_bytes=*/sizeof(otype_t)));
  RT_CHECK(vortex::dxa::set_layout(device, kDescC, vortex::dxa::Layout::RowMajor, /*rank=*/2,
                                   sizeof(otype_t), /*swizzle=*/3));
#else
  // Descriptor C: the tensor stores write cta_N columns x cta_M rows of C.
  RT_CHECK(vortex::dxa::program_2d(device, kDescC, kernel_arg.C_addr,
                                   /*size0=*/N, /*size1=*/M,
                                   /*stride0_bytes=*/N * sizeof(otype_t),
                                   /*tile0=*/cta_N, /*tile1=*/cta_M,
                                   /*elem_bytes=*/sizeof(otype_t)));
#endif
#endif

  std::cout << "load kernel module" << std::endl;
  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  // Host result buffer — must outlive the async read enqueued below.
  std::vector<otype_t> h_C(sizeC);

  auto time_start = std::chrono::high_resolution_clock::now();

  std::cout << "start device" << std::endl;
  vx_event_h launch_ev = nullptr;
  {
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
    li.lmem_size = smem_size;
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }

  // Download result — chained after the launch on the same queue
  std::cout << "download result" << std::endl;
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

  // std::dec: an earlier dump leaves the stream in hex.
  std::cout << std::dec << "reference drift: max=" << g_max_ulp << " ULP, bound="
            << g_float_ulp << " ULP (K=" << K << ")" << std::endl;

  cleanup();

  if (errors != 0) {
    std::cout << "Found " << std::dec << errors << " / " << sizeC << " errors!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return errors != 0;
  }

  std::cout << "PASSED!" << std::endl;
  return 0;
}
