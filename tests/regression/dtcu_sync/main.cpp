// dtcu_sync: the completion flag as a synchronisation point between cores.
//   -m 1 (storm, the default): every thread of every CTA polls the flag without a pause.
//        The engine has to get its memory requests through all the same. A thread gives
//        up after a bounded number of polls, so an engine that never finishes fails the
//        test instead of hanging it.
//   -m 0 (order): a core of the second socket submits, core 0 polls the flag and reads the
//        last rows of D as soon as it sees it, and the other cores keep L2 busy with stores
//        to cold lines. The flag promises that D is visible to every core; a word that
//        still holds the fill pattern breaks the promise. Needs two sockets; only with more
//        cores than the two is there store pressure, and only then does an RTL whose flag
//        overtakes the D stores on the way to L2 fail.
//   -m 2 (mix): the engines run back to back while all threads load and store cold lines.
//        Every memory path between the cores, the dcache and L2 is full in both
//        directions; a circular wait anywhere stops the run.
#include "common.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

#include <dtcu_cfg.h>
#include <rvfloats.h>
#include <tensor_cfg.h>
#include <util.h>
#include <vortex.h>
#include <vortex2.h>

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

#define D_FILL 0x5a5a5a5au

static uint32_t g_mode = SYNC_MODE_STORM, g_rounds = 2, g_engines = 3, g_noise = 3, g_limit = 0, g_tiles = 1, g_k = 2, g_submit = ~0u, g_nlines = 64, g_own = 0;

static inline uint16_t to_half(float f) { return rv_ftoh_s(bit_cast<uint32_t>(f), 0, nullptr); }

static int run_engine(int engine, const char* tag, bool* skipped, int* errors_out) {
  *skipped = false; *errors_out = 0;

  vx_device_h device = nullptr;
  RT_CHECK(vx_device_open(0, &device));
  uint64_t isa_flags = 0, num_cores = 0, num_warps = 0, num_threads = 0, socket_size = 1;
  RT_CHECK(vx_dev_caps(device, VX_CAPS_ISA_FLAGS, &isa_flags));
  RT_CHECK(vx_dev_caps(device, VX_CAPS_NUM_CORES, &num_cores));
  RT_CHECK(vx_dev_caps(device, VX_CAPS_NUM_WARPS, &num_warps));
  RT_CHECK(vx_dev_caps(device, VX_CAPS_NUM_THREADS, &num_threads));
  RT_CHECK(vx_dev_caps(device, VX_CAPS_SOCKET_SIZE, &socket_size));
  if (socket_size == 0) socket_size = 1;
  const uint64_t need = (engine == DTCU_ENGINE_CLUSTER) ? VX_ISA_EXT_DTCU_CLUSTER : VX_ISA_EXT_DTCU_SOCKET;
  if ((isa_flags & need) == 0) {
    std::cout << tag << ": skipped (engine not present)" << std::endl;
    *skipped = true; vx_device_release(device); return 0;
  }
  const uint32_t ctas = uint32_t(num_cores * num_warps);
  if (ctas > SYNC_MAX_CTAS) { std::cerr << "too many CTAs" << std::endl; return -1; }
  // Cores of one socket share the dcache the socket engine stores D into: an observer
  // there sees D whatever the flag does, and the test would prove nothing.
  const uint32_t submit_core = (g_submit == ~0u) ? (uint32_t)socket_size : g_submit;
  if (g_mode == SYNC_MODE_ORDER && (submit_core >= num_cores || submit_core / socket_size == 0)) {
    std::cout << tag << ": the order mode needs a submitting core outside the socket of core 0, which observes ("
              << num_cores << " cores, " << socket_size << " per socket)" << std::endl;
    return -1;
  }

  const uint32_t tile_m = dtcu_tile_m_of(engine);
  const bool both = (g_mode == SYNC_MODE_MIX) && (isa_flags & VX_ISA_EXT_DTCU_CLUSTER) && (isa_flags & VX_ISA_EXT_DTCU_SOCKET);
  // in the mix mode a shape both engines accept
  const uint32_t N = (engine == DTCU_ENGINE_CLUSTER && g_mode != SYNC_MODE_MIX) ? 32u : dtcu_tile_n_max_of(DTCU_ENGINE_SOCKET);
  const uint32_t M = (g_mode == SYNC_MODE_MIX ? dtcu_tile_m_of(DTCU_ENGINE_CLUSTER) : tile_m) * g_tiles, K = g_k, R = g_rounds;

  std::vector<uint16_t> hA(size_t(M) * K), hB(size_t(K) * N);
  std::vector<uint32_t> hRef(size_t(R) * M * N), hD(size_t(R) * M * N, D_FILL);
  for (uint32_t i = 0; i < M; ++i)
    for (uint32_t k = 0; k < K; ++k)
      hA[size_t(i) * K + k] = to_half(float((i * 5 + k) % 7 + 1));
  for (uint32_t j = 0; j < N; ++j)
    for (uint32_t k = 0; k < K; ++k)
      hB[size_t(j) * K + k] = to_half(float((j * 3 + k) % 5 + 1));
  for (uint32_t r = 0; r < R; ++r)
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j) {
        float acc = 0;
        for (uint32_t k = 0; k < K; ++k)
          acc += float((i * 5 + k) % 7 + 1) * float((j * 3 + k) % 5 + 1);
        hRef[(size_t(r) * M + i) * N + j] = bit_cast<uint32_t>(acc);
      }

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  vx_queue_h queue = nullptr;
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  kernel_arg_t karg{};
  karg.mode = g_mode; karg.engine = engine; karg.both = both; karg.rounds = R; karg.M = M; karg.N = N;
  karg.submit_core = submit_core; karg.noise = g_noise; karg.own_noise = g_own;
  karg.spin_limit = g_limit ? g_limit : (g_mode == SYNC_MODE_STORM ? 300u : 20000u);
  karg.num_cores = (uint32_t)num_cores; karg.noise_lines = g_nlines;

  vx_buffer_h A_buf, B_buf, D_buf, desc_buf, ctl_buf, wit_buf, noise_buf;
  uint64_t A_addr = 0, B_addr = 0;
  const size_t wit_words = size_t(R) * SYNC_WITNESS;
  const size_t noise_bytes = size_t(ctas) * g_nlines * num_threads * 64;
  RT_CHECK(vx_buffer_create(device, hA.size() * 2, VX_MEM_READ, &A_buf));
  RT_CHECK(vx_buffer_address(A_buf, &A_addr));
  RT_CHECK(vx_buffer_create(device, hB.size() * 2, VX_MEM_READ, &B_buf));
  RT_CHECK(vx_buffer_address(B_buf, &B_addr));
  RT_CHECK(vx_buffer_create(device, hD.size() * 4, VX_MEM_READ_WRITE, &D_buf));
  RT_CHECK(vx_buffer_address(D_buf, &karg.D_addr));
  RT_CHECK(vx_buffer_create(device, size_t(R) * sizeof(dtensor_desc_t), VX_MEM_READ_WRITE, &desc_buf));
  RT_CHECK(vx_buffer_address(desc_buf, &karg.desc_addr));
  RT_CHECK(vx_buffer_create(device, sizeof(sync_ctl_t), VX_MEM_READ_WRITE, &ctl_buf));
  RT_CHECK(vx_buffer_address(ctl_buf, &karg.ctl_addr));
  RT_CHECK(vx_buffer_create(device, wit_words * 4, VX_MEM_READ_WRITE, &wit_buf));
  RT_CHECK(vx_buffer_address(wit_buf, &karg.wit_addr));
  RT_CHECK(vx_buffer_create(device, noise_bytes, VX_MEM_READ_WRITE, &noise_buf));
  RT_CHECK(vx_buffer_address(noise_buf, &karg.noise_addr));

  std::vector<dtensor_desc_t> hDesc(R);
  for (uint32_t r = 0; r < R; ++r) {
    dtensor_desc_t& d = hDesc[r];
    std::memset(&d, 0, sizeof(d));
    d.ptrA = A_addr; d.ptrB = B_addr; d.ptrD = karg.D_addr + uint64_t(r) * M * N * 4;
    d.ldmA = K; d.ldmB = K; d.ldmD = N;
    d.M = M; d.N = N; d.K = K;
    d.fmt_s = vt::fp16::id; d.fmt_d = vt::fp32::id;
    d.flags = DTENSOR_FLAG_ZERO_ACC;
    d.shape_n_size = dtcu_shape_n_size(N);
  }
  sync_ctl_t hCtl; std::memset(&hCtl, 0, sizeof(hCtl));
  std::vector<uint32_t> hWit(wit_words, 0xdeadbeefu);

  RT_CHECK(vx_enqueue_write(queue, A_buf, 0, hA.data(), hA.size() * 2, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, B_buf, 0, hB.data(), hB.size() * 2, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, D_buf, 0, hD.data(), hD.size() * 4, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, desc_buf, 0, hDesc.data(), hDesc.size() * sizeof(dtensor_desc_t), 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, ctl_buf, 0, &hCtl, sizeof(hCtl), 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, wit_buf, 0, hWit.data(), wit_words * 4, 0, nullptr, nullptr));
  std::vector<uint32_t> hNoise;
  if (g_mode == SYNC_MODE_MIX) {
    hNoise.resize(noise_bytes / 4);
    for (size_t i = 0; i < hNoise.size(); ++i) hNoise[i] = uint32_t(i * 2654435761u);
    RT_CHECK(vx_enqueue_write(queue, noise_buf, 0, hNoise.data(), noise_bytes, 0, nullptr, nullptr));
  }

  vx_module_h module_ = nullptr; vx_kernel_h kernel = nullptr;
  RT_CHECK(vx_module_load_file(device, "kernel.vxbin", &module_));
  static const char* const kKernels[] = { "order_k", "storm_k", "mix_k" }; // by mode
  RT_CHECK(vx_module_get_kernel(module_, kKernels[g_mode], &kernel));
  std::cout << tag << ": mode=" << g_mode << " M=" << M << " N=" << N << " K=" << K << " rounds=" << R
            << " cores=" << num_cores << " submit_core=" << karg.submit_core << " noise=" << g_noise << "+" << g_own
            << " limit=" << karg.spin_limit << std::endl;
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li); li.kernel = kernel; li.args_host = &karg; li.args_size = sizeof(karg);
  li.ndim = 1; li.grid_dim[0] = ctas; li.block_dim[0] = (uint32_t)num_threads;
  vx_event_h launch_ev = nullptr;
  RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  vx_event_h e1, e2, e3, e4;
  RT_CHECK(vx_enqueue_read(queue, hD.data(), D_buf, 0, hD.size() * 4, 1, &launch_ev, &e1));
  RT_CHECK(vx_enqueue_read(queue, &hCtl, ctl_buf, 0, sizeof(hCtl), 1, &e1, &e2));
  RT_CHECK(vx_enqueue_read(queue, hWit.data(), wit_buf, 0, wit_words * 4, 1, &e2, &e3));
  RT_CHECK(vx_enqueue_read(queue, hDesc.data(), desc_buf, 0, hDesc.size() * sizeof(dtensor_desc_t), 1, &e3, &e4));
  RT_CHECK(vx_event_wait_value(e4, 1, VX_TIMEOUT_INFINITE));
  if (g_mode == SYNC_MODE_MIX) {
    vx_event_h e5;
    RT_CHECK(vx_enqueue_read(queue, hNoise.data(), noise_buf, 0, noise_bytes, 1, &e4, &e5));
    RT_CHECK(vx_event_wait_value(e5, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(e5);
  }
  vx_event_release(e4);
  vx_event_release(e3);
  vx_event_release(e2);
  vx_event_release(e1);
  vx_event_release(launch_ev);

  int errors = 0;
  // D itself, as the host reads it after the launch
  size_t badD = 0;
  for (size_t i = 0; i < hD.size(); ++i) badD += (hD[i] != hRef[i]);
  if (badD) { std::cerr << tag << ": " << badD << " elements of D are wrong after the launch" << std::endl; ++errors; }
  for (uint32_t r = 0; r < R; ++r)
    if (hDesc[r].done != DTENSOR_DONE_OK) { std::cerr << tag << ": round " << r << ": done=0x" << std::hex << hDesc[r].done << std::dec << std::endl; ++errors; }
  if (hCtl.gave_up) { std::cerr << tag << ": " << hCtl.gave_up << " threads gave up waiting for a flag" << std::endl; ++errors; }

  if (g_mode == SYNC_MODE_ORDER) {
    uint32_t stale = 0, wrong = 0;
    if (hCtl.where[0] != 1 || hCtl.seen[0] != R) {
      std::cerr << tag << ": observer missing or incomplete (where=" << hCtl.where[0] << " seen=" << hCtl.seen[0] << ")" << std::endl;
      ++errors;
    }
    for (uint32_t r = 0; r < R; ++r) {
      uint32_t rs = 0; std::string rows;
      for (uint32_t i = 0; i < SYNC_WITNESS; ++i) {
        const uint32_t got = hWit[size_t(r) * SYNC_WITNESS + i];
        const uint32_t exp = hRef[(size_t(r) * M + (M - 1 - i)) * N];
        if (got == exp) continue;
        if (got == D_FILL) { ++stale; ++rs; rows += " " + std::to_string(M - 1 - i); } else ++wrong;
      }
      if (rs) std::cerr << tag << ": round " << r << ": core 0 saw done and then read " << rs << " of " << SYNC_WITNESS << " rows from before the GEMM (rows" << rows << ")" << std::endl;
    }
    std::cout << tag << ": stale=" << stale << " wrong=" << wrong << " of " << R * SYNC_WITNESS << " words" << std::endl;
    if (stale || wrong) ++errors;
  } else if (g_mode == SYNC_MODE_MIX) {
    // one word per thread and line was incremented, except by thread 0 of CTA 0
    uint64_t bad = 0;
    for (size_t i = 0; i < hNoise.size(); ++i) {
      const size_t line = i / 16;
      const bool touched = (i % 16) == 0 && !((line % num_threads) == 0 && line / num_threads < g_nlines);
      bad += hNoise[i] != uint32_t(i * 2654435761u) + (touched ? 1u : 0u);
    }
    std::cout << tag << ": " << bad << " of " << hNoise.size() << " words of the cores' lines are wrong" << std::endl;
    if (bad) ++errors;
  } else {
    uint64_t seen = 0;
    for (uint32_t c = 0; c < ctas; ++c) seen += hCtl.seen[c];
    std::cout << tag << ": polls that ended with the flag: " << seen << " of " << uint64_t(ctas) * num_threads * R << std::endl;
    if (seen != uint64_t(ctas) * num_threads * R) ++errors;
  }
  *errors_out = errors;
  // Every handle keeps the device open. With one left over the device outlives this
  // function, and on the simulated XRT shell, whose clock runs in a thread of its own,
  // the next engine's vx_device_open then fails.
  vx_buffer_release(A_buf);
  vx_buffer_release(B_buf);
  vx_buffer_release(D_buf);
  vx_buffer_release(desc_buf);
  vx_buffer_release(ctl_buf);
  vx_buffer_release(wit_buf);
  vx_buffer_release(noise_buf);
  vx_kernel_release(kernel);
  vx_module_release(module_);
  vx_queue_release(queue);
  vx_device_dump_perf(device, stdout);
  vx_device_release(device);
  return 0;
}

int main(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "m:r:g:n:l:t:k:s:w:N:")) != -1) {
    uint32_t v = (uint32_t)atoi(optarg ? optarg : "0");
    switch (c) {
    case 'm': g_mode = v; break;
    case 'r': g_rounds = v; break;
    case 'g': g_engines = v; break;
    case 'n': g_noise = v; break;
    case 'l': g_limit = v; break;
    case 't': g_tiles = v; break;
    case 'k': g_k = v; break;
    case 's': g_submit = v; break;
    case 'w': g_nlines = v; break;
    case 'N': g_own = v; break;
    default:
      std::cout << "Usage: [-m mode: 1 storm (default), 0 order, 2 mix] [-r rounds] [-g engines: 1 socket, 2 cluster, 3 both]\n"
                   "       [-k K] [-t tiles in M] [-l polls before a thread gives up] [-w lines per thread and warp]\n"
                   "       order mode: [-s submitting core] [-n warps per pressure core] [-N pressure warps on the\n"
                   "       submitting core]" << std::endl;
      return -1;
    }
  }
  if (g_rounds < 1 || g_rounds > SYNC_MAX_CTAS || g_mode > 2 || g_tiles < 1 || g_k < 1 || g_engines < 1 || g_engines > 3) {
    std::cout << "option out of range" << std::endl;
    return -1;
  }
  struct { int engine; uint32_t bit; const char* tag; } kEngines[] = {
    { DTCU_ENGINE_CLUSTER, 2u, "dtcu_sync[cluster]" }, { DTCU_ENGINE_SOCKET, 1u, "dtcu_sync[socket]" } };
  int total = 0, ran = 0;
  for (auto& e : kEngines) {
    if (!(g_engines & e.bit)) continue;
    bool skipped = false; int errors = 0;
    int rc = run_engine(e.engine, e.tag, &skipped, &errors);
    if (rc != 0) return rc;
    total += errors; ran += !skipped;
  }
  if (ran == 0 || total != 0) { std::cout << "FAILED!" << std::endl; return 1; }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
