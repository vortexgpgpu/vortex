#include "common.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string.h>
#include <unistd.h>
#include <vector>
#include <vortex2.h>

#define FLOAT_ULP 6

#define RT_CHECK(_expr)                                         \
   do {                                                         \
     int _ret = _expr;                                          \
     if (0 == _ret)                                             \
       break;                                                   \
     printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);  \
     cleanup();                                                 \
     exit(-1);                                                  \
   } while (false)

///////////////////////////////////////////////////////////////////////////////

template <typename Type>
class Comparator {};

template <>
class Comparator<float> {
public:
  static const char* type_str() {
    return "float";
  }
  static float generate() {
    return static_cast<float>(rand()) / RAND_MAX;
  }
  static bool compare(float a, float b, int index, int errors) {
    union fi_t { float f; int32_t i; };
    fi_t fa, fb;
    fa.f = a;
    fb.f = b;
    auto d = std::abs(fa.i - fb.i);
    if (d > FLOAT_ULP) {
      if (errors < 100) {
        printf("*** error: [%d] expected=%f, actual=%f\n", index, b, a);
      }
      return false;
    }
    return true;
  }
};

template <>
class Comparator<double> {
public:
  static const char *type_str() {
    return "double";
  }
  static double generate() {
    return static_cast<double>(rand()) / RAND_MAX;
  }
  static bool compare(double a, double b, int index, int errors) {
    int64_t ia, ib;
    memcpy(&ia, &a, sizeof(ia));
    memcpy(&ib, &b, sizeof(ib));
    if (std::abs(ia - ib) > FLOAT_ULP) {
      if (errors < 100) {
        printf("*** error: [%d] expected=%f, actual=%f\n", index, b, a);
      }
      return false;
    }
    return true;
  }
};

static void matmul_cpu(TYPE* out,
                       const TYPE* A, const TYPE* B,
                       uint32_t M, uint32_t N, uint32_t K,
                       TYPE alpha, TYPE beta) {
  for (uint32_t row = 0; row < M; ++row) {
    for (uint32_t col = 0; col < N; ++col) {
      TYPE sum(0);
      for (uint32_t e = 0; e < K; ++e) {
        sum += A[row * K + e] * B[e * N + col];
      }
      out[row * N + col] = alpha * sum + beta * out[row * N + col];
    }
  }
}

const char* kernel_file = "kernel.vxbin";
uint32_t size  = 64;
uint32_t xM = 0;
uint32_t xN = 0;
uint32_t xK = 0;
float    alpha = 1.0f;
float    beta  = 0.0f;

vx_device_h device      = nullptr;
vx_buffer_h A_buffer    = nullptr;
vx_buffer_h B_buffer    = nullptr;
vx_buffer_h C_buffer    = nullptr;
vx_queue_h  queue       = nullptr;
vx_module_h module_     = nullptr;
vx_kernel_h kernel      = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex sgemmx Test." << std::endl;
  std::cout << "Usage: [-k: kernel] [-n size] [-M rows] [-N columns] [-K depth] [-a alpha] [-b beta] [-h: help]"
            << std::endl;
  std::cout << "  -n sets M, N and K; -M, -N and -K override one of them" << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "n:k:M:N:K:a:b:h")) != -1) {
    switch (c) {
    case 'n':
      size = atoi(optarg);
      break;
    case 'M':
      xM = atoi(optarg);
      break;
    case 'N':
      xN = atoi(optarg);
      break;
    case 'K':
      xK = atoi(optarg);
      break;
    case 'a':
      alpha = atof(optarg);
      break;
    case 'b':
      beta = atof(optarg);
      break;
    case 'k':
      kernel_file = optarg;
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

  uint32_t M = xM ? xM : size;
  uint32_t N = xN ? xN : size;
  uint32_t K = xK ? xK : size;

  std::cout << "data type: " << Comparator<TYPE>::type_str() << std::endl;
  std::cout << "matrix: M=" << M << " N=" << N << " K=" << K << std::endl;
  std::cout << "alpha=" << alpha << " beta=" << beta << std::endl;

  // The kernel's tiling, generated for this build's configuration
  uint64_t dev_threads, dev_warps;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &dev_threads));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &dev_warps));
  const uint32_t warps = SGX_WARPS_M * SGX_WARPS_N;
  if (dev_threads != SGX_LM * SGX_LN || dev_warps < warps) {
    printf("Error: the kernel was built for %d-thread warps and %d warps per CTA (device: %d threads, %d warps)\n",
           SGX_LM * SGX_LN, warps, (int)dev_threads, (int)dev_warps);
    cleanup();
    return -1;
  }
  std::cout << "CTA " << SGX_BM << "x" << SGX_BN << "x" << SGX_BK << ", warps " << SGX_WARPS_M << "x" << SGX_WARPS_N
            << " of " << SGX_LM * 4 << "x" << SGX_LN * 4 << ", main loop " << (SGX_GEN ? "generated" : "C++")
            << ", lmem " << SGX_LMEM_SIZE << " B" << std::endl;

  // The kernel has no boundary guards and takes K tiles in pairs: the device
  // matrices are zero-padded to whole CTA tiles
  auto round_up = [](uint32_t x, uint32_t m) { return std::max((x + m - 1) / m * m, m); };
  const uint32_t Mp = round_up(M, SGX_BM), Np = round_up(N, SGX_BN), Kp = round_up(K, 2 * SGX_BK);
  uint32_t buf_size_A = Mp * Kp * sizeof(TYPE);
  uint32_t buf_size_B = Kp * Np * sizeof(TYPE);
  uint32_t buf_size_C = Mp * Np * sizeof(TYPE);

  uint32_t block_dim[2] = {SGX_THREADS, 1};
  uint32_t grid_dim[2] = {Np / SGX_BN, Mp / SGX_BM};

  kernel_arg.M = Mp;
  kernel_arg.N = Np;
  kernel_arg.K = Kp;
  kernel_arg.alpha = alpha;
  kernel_arg.beta  = beta;

  // allocate device memory
  std::cout << "allocate device memory" << std::endl;
  RT_CHECK(vx_buffer_create(device, buf_size_A, VX_MEM_READ, &A_buffer));
  RT_CHECK(vx_buffer_address(A_buffer, &kernel_arg.A_addr));
  RT_CHECK(vx_buffer_create(device, buf_size_B, VX_MEM_READ, &B_buffer));
  RT_CHECK(vx_buffer_address(B_buffer, &kernel_arg.B_addr));
  RT_CHECK(vx_buffer_create(device, buf_size_C, VX_MEM_READ_WRITE, &C_buffer));
  RT_CHECK(vx_buffer_address(C_buffer, &kernel_arg.C_addr));

  std::cout << "A_addr=0x" << std::hex << kernel_arg.A_addr << std::endl;
  std::cout << "B_addr=0x" << std::hex << kernel_arg.B_addr << std::endl;
  std::cout << "C_addr=0x" << std::hex << kernel_arg.C_addr << std::endl;

  // generate source data
  std::vector<TYPE> h_A(M * K);
  std::vector<TYPE> h_B(K * N);
  std::vector<TYPE> h_C(M * N, TYPE(0));
  // C's initial values count only through beta
  if (beta != 0.0f) {
    for (uint32_t i = 0; i < M * N; ++i) {
      h_C[i] = Comparator<TYPE>::generate();
    }
  }
  std::vector<TYPE> h_C0(h_C);
  for (uint32_t i = 0; i < M * K; ++i) h_A[i] = Comparator<TYPE>::generate();
  for (uint32_t i = 0; i < K * N; ++i) h_B[i] = Comparator<TYPE>::generate();

  std::vector<TYPE> d_A(Mp * Kp, TYPE(0)), d_B(Kp * Np, TYPE(0)), d_C(Mp * Np, TYPE(0));
  for (uint32_t r = 0; r < M; ++r) {
    std::copy_n(&h_A[r * K], K, &d_A[r * Kp]);
  }
  for (uint32_t r = 0; r < K; ++r) {
    std::copy_n(&h_B[r * N], N, &d_B[r * Np]);
  }
  for (uint32_t r = 0; r < M; ++r) {
    std::copy_n(&h_C[r * N], N, &d_C[r * Np]);
  }

  std::cout << "upload matrix A buffer" << std::endl;
  RT_CHECK(vx_enqueue_write(queue, A_buffer, 0, d_A.data(), buf_size_A, 0, nullptr, nullptr));

  // B is row-major (no pre-transposition)
  std::cout << "upload matrix B buffer" << std::endl;
  RT_CHECK(vx_enqueue_write(queue, B_buffer, 0, d_B.data(), buf_size_B, 0, nullptr, nullptr));

  std::cout << "upload matrix C buffer" << std::endl;
  RT_CHECK(vx_enqueue_write(queue, C_buffer, 0, d_C.data(), buf_size_C, 0, nullptr, nullptr));

  std::cout << "load kernel module" << std::endl;
  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  auto time_start = std::chrono::high_resolution_clock::now();

  std::cout << "launch kernel" << std::endl;
  uint32_t lmem_size = SGX_LMEM_SIZE;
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
    li.lmem_size    = lmem_size;
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }

  std::cout << "download destination buffer" << std::endl;
  vx_event_h read_ev = nullptr;
  RT_CHECK(vx_enqueue_read(queue, d_C.data(), C_buffer, 0, buf_size_C, 1, &launch_ev, &read_ev));

  std::cout << "wait for completion" << std::endl;
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  auto time_end = std::chrono::high_resolution_clock::now();
  double elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(time_end - time_start).count();
  printf("Elapsed time: %lg ms\n", elapsed);

  std::cout << "verify result" << std::endl;
  for (uint32_t r = 0; r < M; ++r) {
    std::copy_n(&d_C[r * Np], N, &h_C[r * N]);
  }
  int errors = 0;
  {
    std::vector<TYPE> h_ref(h_C0);
    matmul_cpu(h_ref.data(), h_A.data(), h_B.data(), M, N, K, alpha, beta);

    for (uint32_t i = 0; i < h_ref.size(); ++i) {
      if (!Comparator<TYPE>::compare(h_C[i], h_ref[i], i, errors)) {
        ++errors;
      }
    }
  }

  std::cout << "cleanup" << std::endl;
  cleanup();

  if (errors != 0) {
    std::cout << "Found " << std::dec << errors << " errors!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return errors != 0;
  }

  std::cout << "PASSED!" << std::endl;
  return 0;
}
