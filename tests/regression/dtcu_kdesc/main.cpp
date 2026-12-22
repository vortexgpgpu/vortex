// dtcu_kdesc: a kernel that builds its DTCU descriptors itself (see kernel.cpp).
//
// The host uploads the operands and, for every round, a template descriptor. The kernel
// copies each template into a descriptor slot that holds a filler pattern, orders the
// copy the supported way (-o1, the default: AMO read-back) or not at all (-o0), starts
// the engine on the slot and waits for the completion flag. The host then checks, per
// round: the flag is DTENSOR_DONE_OK, the 60 bytes before it are the template's, and D
// equals the CPU reference. An engine that read the slot before the kernel's stores had
// reached the last-level cache sees the filler, refuses it (the flag becomes an error
// code) and leaves that round's D untouched, so the round fails here.

#include "common.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <unistd.h>
#include <vector>

#include <dtcu_cfg.h>
#include <rvfloats.h>
#include <tensor_cfg.h>
#include <util.h>
#include <vortex.h>
#include <vortex2.h>

#define FLOAT_ULP 6
#define MAX_ERRORS 20

#define RT_CHECK(_expr)                                      \
  do {                                                       \
    int _ret = _expr;                                        \
    if (0 != _ret) {                                         \
      std::cerr << "Runtime Error: " << #_expr               \
                << " returned " << _ret << std::endl;        \
      return _ret;                                           \
    }                                                        \
  } while (false)

using namespace vortex;

namespace vt = vortex::tensor;
using itype_t = typename vt::ITYPE::dtype;

static inline uint16_t to_half(float f) { return rv_ftoh_s(bit_cast<uint32_t>(f), 0, nullptr); }
static inline float from_half(uint16_t h) { return bit_cast<float>(rv_htof_s(h, 0, nullptr)); }

static inline int ulp_diff(float a, float b) {
  if (std::isnan(a) && std::isnan(b))
    return 0;
  if (std::isinf(a) || std::isinf(b))
    return (a == b) ? 0 : 0x7fffffff;
  int ia, ib;
  std::memcpy(&ia, &a, sizeof(int));
  std::memcpy(&ib, &b, sizeof(int));
  if (ia < 0) ia = 0x80000000 - ia;
  if (ib < 0) ib = 0x80000000 - ib;
  return std::abs(ia - ib);
}

static uint32_t g_rounds = 4;
static uint32_t g_order  = KDESC_ORDER_READBACK;
static uint32_t g_engines = 3; // bit 0 socket, bit 1 cluster

static int run_engine(int engine, const char* tag, bool* skipped, int* errors_out) {
  *skipped = false;
  *errors_out = 0;

  // One native tile and one K tile per descriptor, as in dtcu_basic. The sources are
  // fp16 and the destination fp32: the only formats the RTL array runs.
  const uint32_t M = dtcu_tile_m_of(engine);
  const uint32_t K = dtcu_tile_k(sizeof(uint16_t));
  const uint32_t N = (engine == DTCU_ENGINE_CLUSTER) ? 32u : dtcu_tile_n_max_of(engine);
  if (!dtcu_tile_n_valid_of(engine, N)) {
    std::cerr << tag << ": tile_n=" << N << " is not legal for this engine" << std::endl;
    return -1;
  }
  const uint32_t R = g_rounds;

  // Round r uses its own A (a different pattern) and its own D, so a descriptor that was
  // read stale or mixed up with another round's cannot produce the right output.
  std::vector<uint16_t> hA(size_t(R) * M * K), hB(size_t(K) * N);
  std::vector<float> hRef(size_t(R) * M * N);
  std::vector<uint32_t> hD(size_t(R) * M * N, 0x5a5a5a5au);
  for (uint32_t r = 0; r < R; ++r)
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t k = 0; k < K; ++k)
        hA[(size_t(r) * M + i) * K + k] = to_half(float((i * 13 + k * 7 + r * 3) % 11) - 5.0f);
  for (uint32_t k = 0; k < K; ++k)
    for (uint32_t j = 0; j < N; ++j)
      hB[size_t(j) * K + k] = to_half(float((k * 5 + j * 17) % 9) - 4.0f);
  for (uint32_t r = 0; r < R; ++r)
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < K; ++k)
          acc += from_half(hA[(size_t(r) * M + i) * K + k]) * from_half(hB[size_t(j) * K + k]);
        hRef[(size_t(r) * M + i) * N + j] = acc;
      }

  vx_device_h device = nullptr;
  RT_CHECK(vx_device_open(0, &device));
  {
    const uint64_t need = (engine == DTCU_ENGINE_CLUSTER) ? VX_ISA_EXT_DTCU_CLUSTER : VX_ISA_EXT_DTCU_SOCKET;
    uint64_t isa_flags = 0;
    RT_CHECK(vx_dev_caps(device, VX_CAPS_ISA_FLAGS, &isa_flags));
    if ((isa_flags & need) == 0) {
      std::cout << tag << ": skipped (engine not present in this build)" << std::endl;
      *skipped = true;
      vx_device_release(device);
      return 0;
    }
  }

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  vx_queue_h queue = nullptr;
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  kernel_arg_t karg{};
  karg.M = M; karg.N = N; karg.K = K;
  karg.engine = (uint32_t)engine;
  karg.rounds = R;
  karg.order  = g_order;

  vx_buffer_h A_buf = nullptr, B_buf = nullptr, D_buf = nullptr, tmpl_buf = nullptr, slot_buf = nullptr, shape_buf = nullptr;
  uint64_t A_addr = 0, B_addr = 0, D_addr = 0;
  RT_CHECK(vx_buffer_create(device, hA.size() * sizeof(uint16_t), VX_MEM_READ, &A_buf));
  RT_CHECK(vx_buffer_address(A_buf, &A_addr));
  RT_CHECK(vx_buffer_create(device, hB.size() * sizeof(uint16_t), VX_MEM_READ, &B_buf));
  RT_CHECK(vx_buffer_address(B_buf, &B_addr));
  RT_CHECK(vx_buffer_create(device, hD.size() * sizeof(uint32_t), VX_MEM_READ_WRITE, &D_buf));
  RT_CHECK(vx_buffer_address(D_buf, &D_addr));
  RT_CHECK(vx_buffer_create(device, size_t(R) * sizeof(dtensor_desc_t), VX_MEM_READ, &tmpl_buf));
  RT_CHECK(vx_buffer_address(tmpl_buf, &karg.tmpl_addr));
  RT_CHECK(vx_buffer_create(device, size_t(R) * sizeof(dtensor_desc_t), VX_MEM_READ_WRITE, &slot_buf));
  RT_CHECK(vx_buffer_address(slot_buf, &karg.desc_addr));
  RT_CHECK(vx_buffer_create(device, size_t(R) * 64, VX_MEM_READ, &shape_buf));
  RT_CHECK(vx_buffer_address(shape_buf, &karg.shape_addr));
  if ((karg.desc_addr % sizeof(dtensor_desc_t)) != 0) {
    std::cerr << tag << ": the descriptor slots are not 64-byte aligned" << std::endl;
    return -1;
  }

  std::vector<dtensor_desc_t> hTmpl(R);
  for (uint32_t r = 0; r < R; ++r) {
    dtensor_desc_t& d = hTmpl[r];
    std::memset(&d, 0, sizeof(d));
    d.ptrA  = A_addr + uint64_t(r) * M * K * sizeof(uint16_t);
    d.ptrB  = B_addr;
    d.ptrC  = 0;
    d.ptrD  = D_addr + uint64_t(r) * M * N * sizeof(uint32_t);
    d.ldmA  = K;
    d.ldmB  = K;
    d.ldmC  = 0;
    d.ldmD  = N;
    d.M = M; d.N = N; d.K = K;
    d.fmt_s = vt::fp16::id;
    d.fmt_d = vt::fp32::id;
    d.flags = DTENSOR_FLAG_ZERO_ACC;
    d.shape_n_size = dtcu_shape_n_size(N);
    d.shape_policy = 0;
    d.done = 0;
  }
  // The filler is no legal descriptor (odd pointers, unknown flag bits), so an engine
  // that reads a slot too early refuses it instead of running some other GEMM.
  std::vector<uint8_t> hSlot(size_t(R) * sizeof(dtensor_desc_t), 0xa5);
  std::vector<uint32_t> hShape(size_t(R) * 16, 0);
  for (uint32_t r = 0; r < R; ++r)
    hShape[size_t(r) * 16] = M | (N << 16);

  RT_CHECK(vx_enqueue_write(queue, A_buf, 0, hA.data(), hA.size() * sizeof(uint16_t), 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, B_buf, 0, hB.data(), hB.size() * sizeof(uint16_t), 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, D_buf, 0, hD.data(), hD.size() * sizeof(uint32_t), 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, tmpl_buf, 0, hTmpl.data(), hTmpl.size() * sizeof(dtensor_desc_t), 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, slot_buf, 0, hSlot.data(), hSlot.size(), 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, shape_buf, 0, hShape.data(), hShape.size() * 4, 0, nullptr, nullptr));

  vx_module_h module_ = nullptr;
  vx_kernel_h kernel = nullptr;
  RT_CHECK(vx_module_load_file(device, "kernel.vxbin", &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  std::cout << tag << ": launch (M=" << M << " N=" << N << " K=" << K << ", " << R << " rounds, order="
            << g_order << ")" << std::endl;
  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = kernel;
  li.args_host    = &karg;
  li.args_size    = sizeof(karg);
  li.ndim         = 1;
  li.grid_dim[0]  = 1;
  li.block_dim[0] = 1;
  vx_event_h launch_ev = nullptr;
  RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));

  std::vector<uint8_t> gotSlot(hSlot.size(), 0);
  vx_event_h rd1 = nullptr, rd2 = nullptr;
  RT_CHECK(vx_enqueue_read(queue, hD.data(), D_buf, 0, hD.size() * sizeof(uint32_t), 1, &launch_ev, &rd1));
  RT_CHECK(vx_enqueue_read(queue, gotSlot.data(), slot_buf, 0, gotSlot.size(), 1, &rd1, &rd2));
  RT_CHECK(vx_event_wait_value(rd2, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(rd2);
  vx_event_release(rd1);
  vx_event_release(launch_ev);

  int errors = 0;
  for (uint32_t r = 0; r < R; ++r) {
    const uint8_t* got = gotSlot.data() + size_t(r) * sizeof(dtensor_desc_t);
    uint32_t done = 0;
    std::memcpy(&done, got + DTENSOR_DONE_OFFSET, sizeof(done));
    if (done != DTENSOR_DONE_OK) {
      std::cerr << tag << ": round " << r << ": completion flag is 0x" << std::hex << done << std::dec
                << ", expected 1 (0x8000000N = the engine refused what it read, code N)" << std::endl;
      ++errors;
    }
    if (0 != std::memcmp(got, &hTmpl[r], DTENSOR_DONE_OFFSET)) {
      std::cerr << tag << ": round " << r << ": the descriptor in memory is not the one the kernel wrote" << std::endl;
      ++errors;
    }
    int bad = 0;
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j) {
        const size_t at = (size_t(r) * M + i) * N + j;
        float got_f = bit_cast<float>(hD[at]);
        if (ulp_diff(got_f, hRef[at]) > FLOAT_ULP) {
          if (bad < MAX_ERRORS && errors < MAX_ERRORS)
            std::cerr << tag << ": round " << r << ": D[" << i << "][" << j << "] = " << got_f
                      << ", expected " << hRef[at] << std::endl;
          ++bad;
        }
      }
    if (bad != 0) {
      std::cerr << tag << ": round " << r << ": " << bad << " of " << (M * N) << " elements of D are wrong" << std::endl;
      errors += bad;
    }
  }
  *errors_out = errors;

  vx_buffer_release(A_buf);
  vx_buffer_release(B_buf);
  vx_buffer_release(D_buf);
  vx_buffer_release(tmpl_buf);
  vx_buffer_release(slot_buf);
  vx_buffer_release(shape_buf);
  vx_kernel_release(kernel);
  vx_module_release(module_);
  vx_queue_release(queue);
  vx_device_dump_perf(device, stdout);
  vx_device_release(device);
  return 0;
}

static void show_usage() {
  std::cout << "Usage: [-r rounds (1..64, default 4)] [-o order: 1 AMO read-back (default), 0 none]"
               " [-g engines: 1 socket, 2 cluster, 3 both (default)] [-h]" << std::endl;
}

int main(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "r:o:g:h")) != -1) {
    switch (c) {
    case 'r': g_rounds = (uint32_t)atoi(optarg); break;
    case 'o': g_order = (uint32_t)atoi(optarg); break;
    case 'g': g_engines = (uint32_t)atoi(optarg); break;
    case 'h': show_usage(); return 0;
    default:  show_usage(); return -1;
    }
  }
  if (g_rounds < 1 || g_rounds > 64 || g_order > 1 || g_engines < 1 || g_engines > 3) {
    show_usage();
    return -1;
  }

  struct { int engine; uint32_t bit; const char* tag; } kEngines[] = {
    { DTCU_ENGINE_CLUSTER, 2u, "dtcu_kdesc[cluster]" },
    { DTCU_ENGINE_SOCKET,  1u, "dtcu_kdesc[socket]"  },
  };

  int total_errors = 0, ran = 0;
  for (auto& e : kEngines) {
    if ((g_engines & e.bit) == 0)
      continue;
    bool skipped = false;
    int errors = 0;
    int rc = run_engine(e.engine, e.tag, &skipped, &errors);
    if (rc != 0)
      return rc;
    total_errors += errors;
    if (!skipped)
      ++ran;
  }

  if (ran == 0) {
    std::cout << "dtcu_kdesc: no selected DTCU engine is present in this build" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return 1;
  }
  if (total_errors != 0) {
    std::cout << "Found " << total_errors << " errors across " << ran << " engine(s)!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return 1;
  }
  std::cout << "dtcu_kdesc: " << ran << " engine(s) verified, " << g_rounds << " kernel-built descriptors each" << std::endl;
  std::cout << "PASSED!" << std::endl;
  return 0;
}
