#include "common.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <unistd.h>
#include <vector>
#include <vortex2.h>

#define RT_CHECK(_expr)                                      \
  do {                                                       \
    int _ret = _expr;                                        \
    if (0 == _ret)                                           \
      break;                                                 \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret); \
    cleanup();                                               \
    exit(-1);                                                \
  } while (false)

const char* kernel_file = "kernel.vxbin";

uint32_t xm = 128;
uint32_t xn = 128;
uint32_t xk = 64;

vx_device_h device = nullptr;
vx_buffer_h A_buffer = nullptr;
vx_buffer_h B_buffer = nullptr;
vx_buffer_h C_buffer = nullptr;
vx_queue_h  queue    = nullptr;
vx_module_h module_  = nullptr;
vx_kernel_h kernel   = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex FP32 SIMT GEMM (CUTLASS MmaPipelined port)." << std::endl;
  std::cout << "Usage: [-m: M] [-n: N] [-k: K] [-h: help]" << std::endl;
}

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "m:n:k:h")) != -1) {
    switch (c) {
    case 'm': xm = atoi(optarg); break;
    case 'n': xn = atoi(optarg); break;
    case 'k': xk = atoi(optarg); break;
    case 'h': show_usage(); exit(0);
    default:  show_usage(); exit(-1);
    }
  }
}

void cleanup() {
  if (device) {
    if (A_buffer) vx_buffer_release(A_buffer);
    if (B_buffer) vx_buffer_release(B_buffer);
    if (C_buffer) vx_buffer_release(C_buffer);
    if (kernel)   vx_kernel_release(kernel);
    if (module_)  vx_module_release(module_);
    if (queue)    vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

int main(int argc, char* argv[]) {
  parse_args(argc, argv);
  std::srand(50);

  RT_CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t NT, num_warps;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &NT));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps));
  if (NT != 32) {
    std::cout << "Error: the port models 32-thread warps (device has " << NT << ")" << std::endl;
    return -1;
  }
  uint32_t warps = (BM / WTM) * (BN / WTN);
  if (warps > num_warps || (BM % WTM) != 0 || (BN % WTN) != 0) {
    std::cout << "Error: " << warps << " warps of " << WTM << "x" << WTN << " for a " << BM << "x" << BN
              << " CTA (device: " << num_warps << " warps)" << std::endl;
    return -1;
  }
  uint32_t M = xm, N = xn, K = xk;
  if ((M % BM) != 0 || (N % BN) != 0 || (K % (2 * BK)) != 0 || K == 0) {
    std::cout << "Error: M, N must be multiples of the CTA tile " << BM << "x" << BN << " and K of two K tiles ("
              << 2 * BK << ")" << std::endl;
    return -1;
  }

  uint32_t smem_main = 2 * BK * (BM + BN + 2 * PAD) * sizeof(float);
  uint32_t smem_epi  = GEN ? BM * (BN + PAD) * sizeof(float) : (EPI ? (BM / (IM * 4)) * BN * sizeof(float) : 0);
  uint32_t smem_size = std::max(smem_main, smem_epi);
  std::cout << "CTA " << BM << "x" << BN << "x" << BK << ", warp " << WTM << "x" << WTN << " (lanes " << LM << "x"
            << LN << " ilv " << ILV << "), thread " << IM * 4 << "x" << IN * 4 << ", warps/CTA " << warps
            << ", grid " << N / BN << "x" << M / BM << ", smem " << smem_size << " B" << std::endl;

  // OCC > 0: the CTA's local-memory request is raised to floor(LMEM / OCC), 1 KB aligned, so that the
  // dispatcher's slot count (LMEM / request) and with it the resident CTAs per SM is exactly OCC.
  uint32_t lmem_req = smem_size;
#if OCC > 0
  {
    uint64_t lmem_cap;
    RT_CHECK(vx_device_query(device, VX_CAPS_LOCAL_MEM_SIZE, &lmem_cap));
    lmem_req = std::max(smem_size, uint32_t(lmem_cap / OCC) & ~1023u);
    uint32_t lmem_slots = uint32_t(lmem_cap / lmem_req);
    uint32_t warp_slots = uint32_t(num_warps / warps);
    uint32_t resident = std::min(lmem_slots, warp_slots);
    std::cout << "OCC " << OCC << ": lmem request " << lmem_req << " of " << lmem_cap << " B -> resident CTAs/SM "
              << resident << " (lmem slots " << lmem_slots << ", warp slots " << warp_slots << "), resident warps "
              << resident * warps << std::endl;
    if (resident != uint32_t(OCC)) {
      std::cout << "Error: OCC=" << OCC << " gives " << resident << " resident CTAs" << std::endl;
      cleanup();
      return -1;
    }
  }
#endif

  kernel_arg.M = M;
  kernel_arg.N = N;
  kernel_arg.K = K;
  kernel_arg.alpha = 1.0f;
  // GEN loads one K tile past the end instead of predicating the last: padded
  const size_t pad = 4096;
  RT_CHECK(vx_buffer_create(device, (size_t(M) * K + pad) * 4, VX_MEM_READ, &A_buffer));
  RT_CHECK(vx_buffer_address(A_buffer, &kernel_arg.A_addr));
  RT_CHECK(vx_buffer_create(device, (size_t(N) * K + pad) * 4, VX_MEM_READ, &B_buffer));
  RT_CHECK(vx_buffer_address(B_buffer, &kernel_arg.B_addr));
  RT_CHECK(vx_buffer_create(device, size_t(M) * N * 4, VX_MEM_WRITE, &C_buffer));
  RT_CHECK(vx_buffer_address(C_buffer, &kernel_arg.C_addr));

  std::vector<float> h_A(size_t(M) * K), h_B(size_t(N) * K), h_C(size_t(M) * N);
  for (auto& v : h_A) v = float(rand()) / RAND_MAX;
  for (auto& v : h_B) v = float(rand()) / RAND_MAX;
  RT_CHECK(vx_enqueue_write(queue, A_buffer, 0, h_A.data(), h_A.size() * 4, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, B_buffer, 0, h_B.data(), h_B.size() * 4, 0, nullptr, nullptr));

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  auto t0 = std::chrono::high_resolution_clock::now();
  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  {
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &kernel_arg;
    li.args_size    = sizeof(kernel_arg);
    li.ndim         = 2;
    li.grid_dim[0]  = N / BN;
    li.grid_dim[1]  = M / BM;
    li.block_dim[0] = warps * 32;
    li.block_dim[1] = 1;
    li.lmem_size    = lmem_req;
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }
  RT_CHECK(vx_enqueue_read(queue, h_C.data(), C_buffer, 0, h_C.size() * 4, 1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);
  auto t1 = std::chrono::high_resolution_clock::now();
  printf("Elapsed time: %lg ms\n", double(std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count()));

  // Each output is one fused multiply-add chain in K order on the device, so
  // the same chain on the host matches it bit for bit.
  int errors = 0;
  uint32_t max_ulp = 0;
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (uint32_t k = 0; k < K; ++k) {
        acc = std::fma(h_A[size_t(m) * K + k], h_B[size_t(n) * K + k], acc);
      }
      acc *= kernel_arg.alpha;
      float got = h_C[size_t(m) * N + n];
      int32_t ia, ib;
      std::memcpy(&ia, &acc, 4);
      std::memcpy(&ib, &got, 4);
      uint32_t d = std::abs(ia - ib);
      max_ulp = std::max(max_ulp, d);
      if (d > 0) {
        if (errors < 20) {
          printf("*** error: [%u,%u] expected=%f, actual=%f\n", m, n, acc, got);
        }
        ++errors;
      }
    }
  }
  std::cout << "max error: " << max_ulp << " ULP" << std::endl;
  cleanup();
  if (errors != 0) {
    std::cout << "Found " << errors << " / " << M * N << " errors!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return 1;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
