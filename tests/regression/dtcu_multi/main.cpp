// dtcu_multi: many GEMM descriptors on both DTCU engines at once.
//
// The other DTCU tests run one descriptor at a time on an otherwise idle
// machine. This one launches one CTA per core; the CTAs take jobs from a shared
// dispenser, submit them to the engine each job names and repeat a start that
// is answered with ticket 0 (queue full). While a CTA waits it keeps loading
// and storing its own scratch lines, so the engines' memory requests meet the
// cores' requests in the dcache and at the L2.
//
// The jobs cover ragged shapes (M, N and K that are no multiples of the tile),
// D = C + A*B and D = A*B, the NO_TMA flag, leading dimensions larger than the
// matrix, and operands and outputs that do not start on a cache line.
//
// Checked on the host:
//  - every element of every D against a CPU reference;
//  - every other byte of the test's memory is unchanged: the engines write
//    nothing outside the M x N elements of D (not between the rows either)
//    and never touch A, B, C or the descriptor fields;
//  - every completion flag is 1, as the kernel read it and as it is in memory;
//  - every job got a ticket, and the tickets of one engine are the numbers
//    1..n without a gap or a repeat: each descriptor was accepted exactly once;
//  - the scratch lines hold what the recorded number of rounds produces: the
//    engines' traffic did not disturb the cores' own loads and stores.
//
// -w is the warp mode: one CTA of up to 32 threads, and every thread executes
// the start instruction of each job. The instruction must submit once per warp
// and give every thread the same ticket: the tickets of an engine are 1, 2, ...
// in the order of the jobs, in every thread.
//
// -e adds one invalid descriptor per error code. The RTL engines report the
// code in the completion flag (0x80000000 | code) and leave D alone. SimX
// aborts on an invalid descriptor, so -e is for the RTL drivers only.

#include "common.h"

#include <algorithm>
#include <cmath>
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

#define FLOAT_ULP 6
#define MAX_ERRORS 40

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

static int g_errors = 0;

#define FAIL(_msg)                                           \
  do {                                                       \
    if (g_errors < MAX_ERRORS)                               \
      std::cerr << "dtcu_multi: " << _msg << std::endl;      \
    ++g_errors;                                              \
  } while (false)

static inline uint16_t to_fp16(float f) {
  return rv_ftoh_s(bit_cast<uint32_t>(f), 0, nullptr);
}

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

///////////////////////////////////////////////////////////////////////////////

#define FZ DTENSOR_FLAG_ZERO_ACC
#define FN DTENSOR_FLAG_NO_TMA

struct Shape {
  uint16_t M, N, K;
  uint16_t tile_n;                   // output tile width asked for (cluster engine: 16..128)
  uint8_t  flags;
  uint8_t  padA, padB, padC, padD;   // elements added to the leading dimension
  uint8_t  offA, offB, offC, offD;   // bytes from a cache line start to the first element
};

// The socket engine's tile is 32 x 16.
static const Shape kSocketShapes[] = {
  // M   N   K  tile flags    padA B  C  D   offA  B   C   D
  { 32, 16, 16, 16, FZ,       0, 0, 0, 0,    0,  0,  0,  0 },  // one tile, one K tile
  { 40, 24, 20, 16, 0,        2, 0, 3, 0,    0,  0,  0,  0 },  // ragged M, N, K; D = C + A*B
  { 64, 32, 32, 16, FZ | FN,  0, 0, 0, 0,    0,  0,  0,  0 },  // 2 x 2 tiles, 2 K tiles, NO_TMA
  { 17,  5,  7, 16, 0,        0, 2, 0, 3,    4,  8, 12,  4 },  // smaller than a tile, odd K, nothing aligned
  { 33, 17, 33, 16, FZ,       3, 1, 0, 1,    0,  0,  0, 20 },  // one row and one column over the tile
  {  1,  1,  1, 16, 0,        0, 0, 0, 0,    0,  0,  0, 60 },  // one element in the last word of a line
};

// The cluster engine's tile is 64 x tile_n.
static const Shape kClusterShapes[] = {
  { 64, 32, 16, 32,  FZ,      0, 0, 0, 0,    0,  0,  0,  0 },
  { 70, 50, 24, 16,  0,       2, 0, 1, 0,    0,  0,  0,  0 },
  { 64, 128, 16, 128, FZ | FN, 0, 0, 0, 0,   0,  0,  0,  0 },
  { 30, 70,  9, 64,  0,       0, 2, 0, 5,    4,  8, 12,  8 },
  { 65, 33, 17, 32,  FZ,      1, 3, 0, 2,    0,  0,  0, 36 },
  {  3,  2, 40, 16,  0,       0, 0, 0, 0,    0,  0,  0,  0 },
};

// the error codes of the RTL engines are DTENSOR_ERR_* in dtcu_cfg.h: 1..ERR_LAST
#define ERR_LAST DTENSOR_ERR_LDM

struct Region {
  uint64_t off, len;
  std::string name;
};

// The test's memory: one device buffer. `img` is what the host uploads; `kind`
// says per byte what may happen to it.
enum : uint8_t { KEEP = 0, D_ELEM = 1, KERNEL = 2 };

struct Arena {
  std::vector<uint8_t> img;
  std::vector<uint8_t> kind;
  std::vector<Region>  regions;

  Arena() { alloc(64, "leading guard"); }

  uint64_t alloc(size_t bytes, const std::string& name) {
    const uint64_t off = (img.size() + 63) & ~uint64_t(63);
    const uint64_t end = (off + bytes + 63) & ~uint64_t(63);
    img.resize(end + 64);             // one guard line after every region
    kind.resize(end + 64, KEEP);
    for (uint64_t i = off; i < img.size(); ++i)
      img[i] = uint8_t(0x5A ^ (i * 131u) ^ (i >> 7));
    regions.push_back({off, bytes, name});
    return off;
  }

  std::string where(uint64_t off) const {
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) {
      if (off >= it->off)
        return it->name + " + " + std::to_string(off - it->off) + ((off < it->off + it->len) ? "" : " (guard)");
    }
    return "?";
  }

  template <typename T> void put(uint64_t off, const T& v) { std::memcpy(&img[off], &v, sizeof(T)); }
};

struct Job {
  int      engine = 0;
  Shape    s{};
  uint32_t ldmA = 0, ldmB = 0, ldmC = 0, ldmD = 0;
  uint64_t oDesc = 0, oA = 0, oB = 0, oC = 0, oD = 0;  // arena offsets of the first elements
  bool     use_c = false;
  uint32_t err = 0;                                     // 0: valid descriptor
  std::vector<float> ref;
  std::string name;
};

static Job make_job(Arena& ar, int engine, const Shape& s, uint32_t index, uint32_t err) {
  Job j;
  j.engine = engine;
  j.s = s;
  j.err = err;
  j.use_c = !(s.flags & FZ);
  j.name = "job " + std::to_string(index) + ((engine == DTCU_ENGINE_CLUSTER) ? " (cluster " : " (socket ")
         + std::to_string(s.M) + "x" + std::to_string(s.N) + "x" + std::to_string(s.K)
         + (err ? ", error " + std::to_string(err) : std::string()) + ")";
  const uint32_t M = s.M, N = s.N, K = s.K;
  // the byte stride of an A row and of a B column must be a multiple of 4
  j.ldmA = (K + s.padA + 1) & ~1u;
  j.ldmB = (K + s.padB + 1) & ~1u;
  j.ldmC = N + s.padC;
  j.ldmD = N + s.padD;

  // a descriptor that sits 32 bytes into its line is the first error case
  const uint64_t desc_region = ar.alloc(128, j.name + " descriptor");
  j.oDesc = desc_region + ((err == DTENSOR_ERR_DESC_ALIGN) ? 32 : 0);
  j.oA = ar.alloc(s.offA + size_t(M) * j.ldmA * 2, j.name + " A") + s.offA;
  j.oB = ar.alloc(s.offB + size_t(N) * j.ldmB * 2, j.name + " B") + s.offB;
  if (j.use_c)
    j.oC = ar.alloc(s.offC + size_t(M) * j.ldmC * 4, j.name + " C") + s.offC;
  j.oD = ar.alloc(s.offD + size_t(M) * j.ldmD * 4, j.name + " D") + s.offD;

  // Small integers: every product and every sum is exact in fp16 and fp32, so
  // the reference does not depend on the order of the additions.
  std::vector<float> A(size_t(M) * K), B(size_t(K) * N), C(size_t(M) * N, 0.0f);
  for (uint32_t i = 0; i < M; ++i)
    for (uint32_t k = 0; k < K; ++k) {
      A[i * K + k] = float((i * 13 + k * 7 + index * 3) % 9) - 4.0f;
      ar.put<uint16_t>(j.oA + (size_t(i) * j.ldmA + k) * 2, to_fp16(A[i * K + k]));
    }
  for (uint32_t n = 0; n < N; ++n)
    for (uint32_t k = 0; k < K; ++k) {
      B[k * N + n] = float((k * 5 + n * 17 + index) % 9) - 4.0f;
      ar.put<uint16_t>(j.oB + (size_t(n) * j.ldmB + k) * 2, to_fp16(B[k * N + n]));  // column-major
    }
  if (j.use_c) {
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t n = 0; n < N; ++n) {
        C[i * N + n] = float((i * 31 + n * 11 + index * 7) % 101) - 50.0f;
        ar.put<float>(j.oC + (size_t(i) * j.ldmC + n) * 4, C[i * N + n]);
      }
  }
  j.ref.resize(size_t(M) * N);
  for (uint32_t i = 0; i < M; ++i)
    for (uint32_t n = 0; n < N; ++n) {
      float acc = C[i * N + n];
      for (uint32_t k = 0; k < K; ++k)
        acc += A[i * K + k] * B[k * N + n];
      j.ref[i * N + n] = acc;
      if (err == 0)
        std::fill_n(&ar.kind[j.oD + (size_t(i) * j.ldmD + n) * 4], 4, uint8_t(D_ELEM));
    }
  std::fill_n(&ar.kind[j.oDesc + DTENSOR_DONE_OFFSET], 4, uint8_t(KERNEL));
  return j;
}

// descriptor of a job, once the device address of the arena is known
static dtensor_desc_t make_desc(const Job& j, uint64_t base) {
  dtensor_desc_t d{};
  d.ptrA = base + j.oA;
  d.ptrB = base + j.oB;
  d.ptrC = j.use_c ? (base + j.oC) : 0;
  d.ptrD = base + j.oD;
  d.ldmA = j.ldmA;
  d.ldmB = j.ldmB;
  d.ldmC = j.use_c ? j.ldmC : 0;
  d.ldmD = j.ldmD;
  d.M = j.s.M;
  d.N = j.s.N;
  d.K = j.s.K;
  d.fmt_s = vt::ITYPE::id;
  d.fmt_d = vt::OTYPE::id;
  d.flags = j.s.flags;
  d.shape_n_size = dtcu_shape_n_size(j.s.tile_n);
  d.shape_policy = 0;
  d.done = 0;
  switch (j.err) {
  case DTENSOR_ERR_DIM_ZERO:   d.M = 0; break;
  case DTENSOR_ERR_FLAGS:      d.flags |= uint8_t(~DTENSOR_FLAG_ALL & 0x4); break;
  case DTENSOR_ERR_SHAPE_N:    d.shape_n_size = 0; break;
  case DTENSOR_ERR_SHAPE_POL:  d.shape_policy = 1; break;
  case DTENSOR_ERR_FORMAT:     d.fmt_s = vt::OTYPE::id; break;
  case DTENSOR_ERR_WORD_ALIGN: d.ptrA += 2; break;
  case DTENSOR_ERR_LDM:        d.ldmD = uint32_t(j.s.N) - 1; break;
  default: break;
  }
  return d;
}

static void usage() {
  std::cout << "usage: dtcu_multi [-r repeats] [-c ctas] [-g engines] [-e] [-w]\n"
               "  -r n  submit the job list n times (default 1; at most " << MULTI_MAX_JOBS << " jobs)\n"
               "  -c n  CTAs to launch (default: one per core)\n"
               "  -g m  engines to use: 1 socket, 2 cluster, 3 both (default: all the build has)\n"
               "  -e    add one invalid descriptor per error code (RTL drivers only)\n"
               "  -w    warp mode: one CTA, all its threads execute every start instruction" << std::endl;
}

int main(int argc, char** argv) {
  uint32_t repeats = 1, ctas_arg = 0, engines = 3;
  bool with_errors = false, warp_mode = false;
  int c;
  while ((c = getopt(argc, argv, "r:c:g:ewh")) != -1) {
    switch (c) {
    case 'r': repeats = std::atoi(optarg); break;
    case 'c': ctas_arg = std::atoi(optarg); break;
    case 'g': engines = std::atoi(optarg) & 3; break;
    case 'e': with_errors = true; break;
    case 'w': warp_mode = true; break;
    default:  usage(); return (c == 'h') ? 0 : -1;
    }
  }

  vx_device_h device = nullptr;
  RT_CHECK(vx_device_open(0, &device));

  uint64_t num_cores = 0, socket_size = 0, isa_flags = 0, num_threads = 0;
  RT_CHECK(vx_dev_caps(device, VX_CAPS_NUM_THREADS, &num_threads));
  RT_CHECK(vx_dev_caps(device, VX_CAPS_NUM_CORES, &num_cores));
  RT_CHECK(vx_dev_caps(device, VX_CAPS_SOCKET_SIZE, &socket_size));
  RT_CHECK(vx_dev_caps(device, VX_CAPS_ISA_FLAGS, &isa_flags));
  if (socket_size == 0) socket_size = 1;
  const bool has_cluster = (isa_flags & VX_ISA_EXT_DTCU_CLUSTER) != 0 && (engines & 2);
  const bool has_socket  = (isa_flags & VX_ISA_EXT_DTCU_SOCKET) != 0 && (engines & 1);
  if (!has_cluster && !has_socket) {
    std::cout << "dtcu_multi: no DTCU engine to use in this build" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return 1;
  }
  const uint32_t warp_threads = uint32_t(std::min<uint64_t>(num_threads, MULTI_WARP_THREADS));
  const uint32_t num_ctas = warp_mode ? 1 : (ctas_arg ? ctas_arg : uint32_t(num_cores));
  if (num_ctas == 0 || num_ctas > MULTI_MAX_CTAS) {
    std::cerr << "dtcu_multi: 1.." << MULTI_MAX_CTAS << " CTAs" << std::endl;
    return -1;
  }

  // ---- the jobs: socket and cluster shapes in turn ----
  Arena ar;
  std::vector<Job> jobs;
  const size_t ns = sizeof(kSocketShapes) / sizeof(Shape), nc = sizeof(kClusterShapes) / sizeof(Shape);
  if (warp_mode) {
    // two small jobs per engine, run one after the other by the whole warp
    static const size_t pick[MULTI_WARP_JOBS / 2] = {0, 3};
    for (size_t i : pick) {
      if (has_socket)
        jobs.push_back(make_job(ar, DTCU_ENGINE_SOCKET, kSocketShapes[i], uint32_t(jobs.size()), 0));
      if (has_cluster)
        jobs.push_back(make_job(ar, DTCU_ENGINE_CLUSTER, kClusterShapes[i], uint32_t(jobs.size()), 0));
    }
    repeats = 0;
    with_errors = false;
  }
  for (uint32_t r = 0; r < repeats; ++r) {
    for (size_t i = 0; i < std::max(ns, nc); ++i) {
      if (has_socket && i < ns)
        jobs.push_back(make_job(ar, DTCU_ENGINE_SOCKET, kSocketShapes[i], uint32_t(jobs.size()), 0));
      if (has_cluster && i < nc)
        jobs.push_back(make_job(ar, DTCU_ENGINE_CLUSTER, kClusterShapes[i], uint32_t(jobs.size()), 0));
    }
  }
  if (with_errors) {
    for (uint32_t e = 1; e <= ERR_LAST; ++e) {
      // alternate the engines; the shape is a small valid one before the change
      const bool on_cluster = has_cluster && (!has_socket || (e & 1));
      jobs.push_back(make_job(ar, on_cluster ? DTCU_ENGINE_CLUSTER : DTCU_ENGINE_SOCKET,
                              on_cluster ? kClusterShapes[0] : kSocketShapes[0], uint32_t(jobs.size()), e));
    }
  }
  const uint32_t num_jobs = uint32_t(jobs.size());
  if (num_jobs > MULTI_MAX_JOBS) {
    std::cerr << "dtcu_multi: " << num_jobs << " jobs, at most " << MULTI_MAX_JOBS << std::endl;
    return -1;
  }

  const uint64_t oJobs = ar.alloc(num_jobs * sizeof(job_t), "job table");
  const uint64_t oCtl = ar.alloc(sizeof(ctl_t), "control block");
  std::fill_n(&ar.img[oCtl], sizeof(ctl_t), uint8_t(0));
  std::fill_n(&ar.kind[oCtl], sizeof(ctl_t), uint8_t(KERNEL));
  const uint64_t oScratch = ar.alloc(size_t(num_ctas) * SCRATCH_BYTES, "scratch");
  for (uint32_t t = 0; t < num_ctas; ++t)
    for (uint32_t i = 0; i < SCRATCH_LINES; ++i)
      std::fill_n(&ar.kind[oScratch + size_t(t) * SCRATCH_BYTES + i * 64], 4, uint8_t(KERNEL));

  // ---- device memory ----
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  vx_queue_h queue = nullptr;
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  vx_buffer_h buf = nullptr;
  uint64_t base = 0;
  RT_CHECK(vx_buffer_create(device, ar.img.size(), VX_MEM_READ_WRITE, &buf));
  RT_CHECK(vx_buffer_address(buf, &base));
  if (base & 63) {
    std::cerr << "dtcu_multi: the device buffer does not start on a cache line (0x" << std::hex << base << std::dec << ")" << std::endl;
    return -1;
  }

  uint32_t n_sock = 0, n_clus = 0;
  for (uint32_t j = 0; j < num_jobs; ++j) {
    ar.put(jobs[j].oDesc, make_desc(jobs[j], base));
    job_t jt{};
    jt.engine = uint32_t(jobs[j].engine);
    jt.desc_addr = base + jobs[j].oDesc;
    ar.put(oJobs + j * sizeof(job_t), jt);
    (jobs[j].engine == DTCU_ENGINE_CLUSTER ? n_clus : n_sock) += 1;
  }

  kernel_arg_t karg{};
  karg.num_jobs = num_jobs;
  karg.warp_mode = warp_mode ? 1 : 0;
  karg.jobs_addr = base + oJobs;
  karg.ctl_addr = base + oCtl;
  karg.scratch_addr = base + oScratch;

  std::cout << "dtcu_multi: " << num_jobs << " jobs (" << n_sock << " socket, " << n_clus << " cluster"
            << (with_errors ? ", the last " + std::to_string(ERR_LAST) + " invalid" : std::string()) << "), " << num_ctas << " CTA(s)"
            << (warp_mode ? " of " + std::to_string(warp_threads) + " threads (warp mode)" : std::string()) << " on " << num_cores
            << " core(s), " << ar.img.size() << " bytes of device memory" << std::endl;

  RT_CHECK(vx_enqueue_write(queue, buf, 0, ar.img.data(), ar.img.size(), 0, nullptr, nullptr));

  vx_module_h module_ = nullptr;
  vx_kernel_h kernel = nullptr;
  RT_CHECK(vx_module_load_file(device, "kernel.vxbin", &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = kernel;
  li.args_host    = &karg;
  li.args_size    = sizeof(karg);
  li.ndim         = 1;
  li.grid_dim[0]  = num_ctas;
  li.block_dim[0] = warp_mode ? warp_threads : 1;
  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));

  std::vector<uint8_t> out(ar.img.size());
  RT_CHECK(vx_enqueue_read(queue, out.data(), buf, 0, out.size(), 1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  // ---- checks ----
  ctl_t ctl;
  std::memcpy(&ctl, &out[oCtl], sizeof(ctl));

  // (1) nothing changed that must not change
  for (uint64_t i = 0; i < out.size(); ++i) {
    if (ar.kind[i] == KEEP && out[i] != ar.img[i])
      FAIL("byte changed outside the outputs: " << ar.where(i) << ": 0x" << std::hex << int(out[i])
           << ", was 0x" << int(ar.img[i]) << std::dec);
  }

  // warp mode: every thread holds the ticket of its warp's one submission
  if (warp_mode) {
    uint32_t nth[2] = {0, 0};  // submissions so far, per engine
    for (uint32_t j = 0; j < num_jobs; ++j) {
      const uint32_t expect = ++nth[jobs[j].engine == DTCU_ENGINE_CLUSTER];
      for (uint32_t t = 0; t < warp_threads; ++t) {
        if (ctl.warp_ticket[j][t] != expect) {
          FAIL(jobs[j].name << ": thread " << t << " received ticket " << ctl.warp_ticket[j][t] << ", expected " << expect
               << " (one submission per warp instruction, the same ticket in every thread)");
          break;
        }
        if (ctl.warp_done[j][t] != DTENSOR_DONE_OK) {
          FAIL(jobs[j].name << ": thread " << t << " read completion flag 0x" << std::hex << ctl.warp_done[j][t] << std::dec);
          break;
        }
      }
      // the checks below read the per-job records of the normal mode
      ctl.ticket[j] = ctl.warp_ticket[j][0];
      ctl.done_val[j] = ctl.warp_done[j][0];
      ctl.taker[j] = 1;
    }
    ctl.arrive = num_ctas;
    ctl.next_job = num_jobs + num_ctas;
    ctl.core_of_cta[0] = 1;
  }

  // (2) the CTAs and the dispenser
  if (ctl.arrive != num_ctas)
    FAIL(ctl.arrive << " CTAs ran, launched " << num_ctas);
  if (ctl.next_job != num_jobs + num_ctas)
    FAIL("job dispenser ended at " << ctl.next_job << ", expected " << (num_jobs + num_ctas));

  // (3) every job: ticket, completion flag, D
  uint32_t total_retries = 0;
  std::vector<std::vector<uint32_t>> tickets(1 + num_cores);  // [0]: cluster engine, [1 + socket]: socket engines
  for (uint32_t j = 0; j < num_jobs; ++j) {
    const Job& job = jobs[j];
    const uint32_t expect_done = job.err ? (DTENSOR_DONE_ERROR | job.err) : DTENSOR_DONE_OK;
    uint32_t done_mem;
    std::memcpy(&done_mem, &out[job.oDesc + DTENSOR_DONE_OFFSET], 4);
    if (ctl.taker[j] == 0 || ctl.taker[j] > num_cores) {
      FAIL(job.name << ": no CTA recorded it (taker=" << ctl.taker[j] << ")");
      continue;
    }
    if (ctl.ticket[j] == 0)
      FAIL(job.name << ": no ticket");
    if (ctl.done_val[j] != expect_done)
      FAIL(job.name << ": the kernel read completion flag 0x" << std::hex << ctl.done_val[j]
           << ", expected 0x" << expect_done << std::dec << (ctl.done_val[j] ? "" : " (gave up waiting)"));
    if (done_mem != expect_done)
      FAIL(job.name << ": completion flag in memory is 0x" << std::hex << done_mem
           << ", expected 0x" << expect_done << std::dec);
    total_retries += ctl.retries[j];
    const uint32_t core = ctl.taker[j] - 1;
    tickets[(job.engine == DTCU_ENGINE_CLUSTER) ? 0 : (1 + core / socket_size)].push_back(ctl.ticket[j]);

    if (job.err)
      continue;
    uint32_t bad = 0;
    for (uint32_t i = 0; i < job.s.M; ++i)
      for (uint32_t n = 0; n < job.s.N; ++n) {
        float got;
        std::memcpy(&got, &out[job.oD + (size_t(i) * job.ldmD + n) * 4], 4);
        const float exp = job.ref[i * job.s.N + n];
        if (ulp_diff(got, exp) > FLOAT_ULP) {
          if (bad < 4)
            FAIL(job.name << ": D[" << i << "][" << n << "] = " << got << ", expected " << exp);
          ++bad;
        }
      }
    if (bad > 4)
      FAIL(job.name << ": " << bad << " of " << (job.s.M * job.s.N) << " elements of D wrong");
  }

  // (4) the tickets of one engine are 1..n: every descriptor accepted exactly once
  for (size_t e = 0; e < tickets.size(); ++e) {
    auto& t = tickets[e];
    std::sort(t.begin(), t.end());
    for (size_t i = 0; i < t.size(); ++i) {
      if (t[i] != i + 1) {
        FAIL(((e == 0) ? std::string("cluster engine") : "socket engine " + std::to_string(e - 1))
             << ": tickets are not 1.." << t.size() << " (position " << i << " holds " << t[i] << ")");
        break;
      }
    }
  }

  // (5) the cores' own memory traffic
  uint32_t total_rounds = 0;
  for (uint32_t t = 0; t < num_ctas; ++t) {
    if (ctl.core_of_cta[t] == 0) {
      FAIL("CTA " << t << " did not record its core");
      continue;
    }
    total_rounds += ctl.rounds[t];
    for (uint32_t i = 0; i < SCRATCH_LINES; ++i) {
      const uint64_t off = oScratch + size_t(t) * SCRATCH_BYTES + i * 64;
      uint32_t v, got;
      std::memcpy(&v, &ar.img[off], 4);
      for (uint32_t r = 0; r < ctl.rounds[t]; ++r)
        v = scratch_next(v, i, r);
      std::memcpy(&got, &out[off], 4);
      if (got != v) {
        FAIL("CTA " << t << " (core " << (ctl.core_of_cta[t] - 1) << "): scratch line " << i << " holds 0x" << std::hex
             << got << ", expected 0x" << v << std::dec << " after " << ctl.rounds[t] << " rounds");
        break;
      }
    }
  }

  std::cout << "dtcu_multi: " << total_retries << " start(s) answered with ticket 0, "
            << total_rounds << " scratch round(s); jobs per core:";
  for (uint32_t cidx = 0; cidx < num_cores; ++cidx) {
    uint32_t n = 0;
    for (uint32_t j = 0; j < num_jobs; ++j) n += (ctl.taker[j] == cidx + 1);
    std::cout << " " << n;
  }
  std::cout << std::endl;

  vx_buffer_release(buf);
  vx_kernel_release(kernel);
  vx_module_release(module_);
  vx_queue_release(queue);
  vx_device_dump_perf(device, stdout);
  vx_device_release(device);

  if (g_errors != 0) {
    std::cout << "Found " << g_errors << " error(s)!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return 1; // not the count: an exit status of 256 would read as 0
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
