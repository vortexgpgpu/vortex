#include "common.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>
#include <vortex2.h>

// Host side of the cp.async test. "data" (the default) checks the copy
// semantics and prints PASSED or FAILED. "check" also measures the A100 timing
// properties on a 32-thread warp and fails if a later access or a barrier
// waits for outstanding copies (S3, S5). The other tests launch one CTA each
// and print CSV lines in the A100 probe's format (cpa.csv); their sizes are
// scaled down from the A100 run (simulation time), every rate measured in
// steady state all the same.

#define CK(_expr)                                                    \
  do {                                                               \
    int _ret = _expr;                                                \
    if (_ret != 0) {                                                 \
      printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);       \
      exit(-1);                                                      \
    }                                                                \
  } while (false)

static vx_device_h dev;
static vx_queue_h  q;
static vx_kernel_h kern;
static uint64_t a_out, a_l1, a_l2c, a_cold, a_l2buf, a_dram;
static uint64_t dram_cursor = 0;
static vx_buffer_h b_out;
static uint32_t g_ring = RING_MAX;

static const uint64_t L2BUF = 4u << 20;     // L2-resident copy source (uploaded)
static const uint64_t DRAM  = 160u << 20;   // never written: every read misses to DRAM
static const uint32_t L2N   = 16384;        // warm L2 chain: 16384 lines = 2 MB, past the 192 KB L1
static const uint32_t COLDN = 1024;         // cold chain: 1024 elements 4 KB apart

static uint64_t fresh(uint64_t bytes) {     // a DRAM region no earlier test touched
  uint64_t a = a_dram + dram_cursor;
  dram_cursor += (bytes + 4095) & ~uint64_t(4095);
  if (dram_cursor > DRAM) { printf("Error: DRAM region exhausted\n"); exit(-1); }
  return a;
}

static std::vector<uint64_t> launch(kernel_arg_t a, uint32_t warps, uint32_t nout) {
  a.out = a_out;
  a.ring = g_ring;
  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = kern;
  li.args_host    = &a;
  li.args_size    = sizeof(a);
  li.ndim         = 1;
  li.grid_dim[0]  = 1;
  li.block_dim[0] = warps * 32;
  li.lmem_size    = g_ring;
  vx_event_h ev = nullptr, rev = nullptr;
  CK(vx_enqueue_launch(q, &li, 0, nullptr, &ev));
  std::vector<uint64_t> o(nout);
  CK(vx_enqueue_read(q, o.data(), b_out, 0, nout * 8, 1, &ev, &rev));
  CK(vx_event_wait_value(rev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(rev);
  vx_event_release(ev);
  return o;
}

static bool want(const std::string& sel, const char* t) { return sel.empty() || sel == t; }
// -v / -w: run only the bw variant of that name / that warp count
static std::string g_variant;
static uint32_t g_warps = 0;
static bool pick(const char* name, uint32_t warps) {
  return (g_variant.empty() || g_variant == name) && (g_warps == 0 || g_warps == warps);
}

int main(int argc, char** argv) {
  std::string sel;
  int c;
  while ((c = getopt(argc, argv, "t:v:w:h")) != -1) {
    if (c == 't') sel = optarg;
    else if (c == 'v') g_variant = optarg;
    else if (c == 'w') g_warps = atoi(optarg);
    else { printf("usage: [-t data|check|lat|bw|issue|mix|bank|block|sync|stage|fe|bwu|burst]\n"); return 0; }
  }
  if (sel.empty()) sel = "data";
  CK(vx_device_open(0, &dev));
  uint64_t isa_flags = 0, lmem_size = 0, num_threads = 0, num_warps = 0;
  CK(vx_device_query(dev, VX_CAPS_ISA_FLAGS, &isa_flags));
  CK(vx_device_query(dev, VX_CAPS_LOCAL_MEM_SIZE, &lmem_size));
  CK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &num_threads));
  CK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &num_warps));
  if ((isa_flags & VX_ISA_EXT_CPA) == 0) {
    printf("Error: cp.async (VX_CFG_EXT_CPA_ENABLE) is not supported!\n");
    vx_device_release(dev);
    return -1;
  }
  while (g_ring > lmem_size) g_ring /= 2;
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  CK(vx_queue_create(dev, &qi, &q));
  const bool check = (sel == "check");
  if (check) sel = "data";

  // the probe's sources: the data test needs none, the check an L1 chain
  const bool probe = (sel != "data");
  vx_buffer_h b_l1 = nullptr, b_l2c = nullptr, b_cold = nullptr, b_l2buf = nullptr, b_dram = nullptr;
  CK(vx_buffer_create(dev, 8 * 2048, VX_MEM_READ_WRITE, &b_out));
  CK(vx_buffer_address(b_out, &a_out));
  // warm chains: element i holds the next index at its line's start
  auto upload_chain = [&](vx_buffer_h b, uint32_t n, uint32_t seed) {
    std::vector<uint32_t> perm(n);
    for (uint32_t i = 0; i < n; ++i) perm[i] = i;
    std::mt19937 rng(seed);
    for (uint32_t i = n - 1; i > 0; --i) { std::uniform_int_distribution<uint32_t> u(0, i - 1); std::swap(perm[i], perm[u(rng)]); }
    auto h = new std::vector<uint32_t>(size_t(n) * (LINE / 4), 0);  // outlives the async write
    for (uint32_t i = 0; i < n; ++i) (*h)[size_t(i) * (LINE / 4)] = perm[i];
    CK(vx_enqueue_write(q, b, 0, h->data(), h->size() * 4, 0, nullptr, nullptr));
  };
  if (probe || check) {
    CK(vx_buffer_create(dev, 64 * LINE, VX_MEM_READ, &b_l1));
    CK(vx_buffer_address(b_l1, &a_l1));
    upload_chain(b_l1, 64, 1);
  }
  if (probe) {
    CK(vx_buffer_create(dev, uint64_t(L2N) * LINE, VX_MEM_READ, &b_l2c));
    CK(vx_buffer_create(dev, uint64_t(COLDN) * 4096, VX_MEM_READ, &b_cold));
    CK(vx_buffer_create(dev, L2BUF, VX_MEM_READ, &b_l2buf));
    CK(vx_buffer_create(dev, DRAM, VX_MEM_READ_WRITE, &b_dram));
    CK(vx_buffer_address(b_l2c, &a_l2c));
    CK(vx_buffer_address(b_cold, &a_cold));
    CK(vx_buffer_address(b_l2buf, &a_l2buf));
    CK(vx_buffer_address(b_dram, &a_dram));
    upload_chain(b_l2c, L2N, 2);
    auto l2data = new std::vector<uint8_t>(L2BUF, 3);
    CK(vx_enqueue_write(q, b_l2buf, 0, l2data->data(), L2BUF, 0, nullptr, nullptr));
  }

  vx_module_h mod;
  CK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  CK(vx_module_get_kernel(mod, "main", &kern));

  const std::vector<uint32_t> sizes = {4, 8, 16};

  int errors = 0;
  if (sel == "data") {
    // NT threads, at most a core's (any warp width); src holds 13 * NT pattern words
    const uint32_t NT = uint32_t(std::min<uint64_t>(64, num_warps * num_threads));
    std::vector<uint32_t> src(13 * NT), scratch(NT, 0);
    for (uint32_t i = 0; i < src.size(); ++i) src[i] = i * 2654435761u + 0x1234567u;
    vx_buffer_h b_src, b_scr;
    uint64_t a_src, a_scr;
    CK(vx_buffer_create(dev, src.size() * 4, VX_MEM_READ, &b_src));
    CK(vx_buffer_create(dev, NT * 4, VX_MEM_READ_WRITE, &b_scr));
    CK(vx_buffer_address(b_src, &a_src));
    CK(vx_buffer_address(b_scr, &a_scr));
    CK(vx_enqueue_write(q, b_src, 0, src.data(), src.size() * 4, 0, nullptr, nullptr));
    CK(vx_enqueue_write(q, b_scr, 0, scratch.data(), NT * 4, 0, nullptr, nullptr));
    kernel_arg_t a = {};
    a.test = T_DATA; a.K = NT; a.src = a_src; a.chase = a_scr;
    a.out = a_out; a.ring = g_ring;
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kern;
    li.args_host    = &a;
    li.args_size    = sizeof(a);
    li.ndim         = 1;
    li.grid_dim[0]  = 1;
    li.block_dim[0] = NT;
    li.lmem_size    = 15 * NT * 4;
    vx_event_h ev = nullptr, rev = nullptr;
    std::vector<uint32_t> o(NT * DATA_WORDS);
    CK(vx_enqueue_launch(q, &li, 0, nullptr, &ev));
    CK(vx_enqueue_read(q, o.data(), b_out, 0, o.size() * 4, 1, &ev, &rev));
    CK(vx_event_wait_value(rev, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(rev);
    vx_event_release(ev);
    static const char* what[DATA_WORDS] = {
      "read before the copy", "4 B .ca", "8 B .ca (even threads)", "8 B .ca (odd threads: masked)",
      "16 B .ca", "16 B .ca", "16 B .ca", "16 B .ca", "16 B .cg", "16 B .cg", "16 B .cg", "16 B .cg",
      "group 1 after wait 1", "group 2 after wait 0", "copy of an earlier global store",
      "misaligned source fault", "non-shared destination fault", "waits without a fault",
      "slot of a faulting copy", "global word under a faulting copy"};
    for (uint32_t t = 0; t < NT; ++t) {
      uint32_t exp[DATA_WORDS];
      exp[0] = DATA_MARK;
      exp[1] = src[t];
      exp[2] = (t & 1) ? DATA_MARK : src[NT + 2 * t];
      exp[3] = (t & 1) ? DATA_MARK : src[NT + 2 * t + 1];
      for (uint32_t i = 0; i < 4; ++i) {
        exp[4 + i] = src[3 * NT + 4 * t + i];
        exp[8 + i] = src[7 * NT + 4 * t + i];
      }
      exp[12] = src[11 * NT + t];
      exp[13] = src[12 * NT + t];
      exp[14] = DATA_RAW | t;
      exp[15] = DATA_FAULT_SRC;
      exp[16] = DATA_FAULT_DST;
      exp[17] = 0;
      exp[18] = DATA_MARK;
      exp[19] = DATA_RAW | t;
      for (uint32_t i = 0; i < DATA_WORDS; ++i) {
        uint32_t got = o[t * DATA_WORDS + i];
        if (got != exp[i]) {
          if (errors < 20) {
            printf("*** error: thread %u, %s: 0x%08x, expected 0x%08x\n", t, what[i], got, exp[i]);
          }
          ++errors;
        }
      }
    }
    vx_buffer_release(b_src);
    vx_buffer_release(b_scr);
    printf("data: %d errors\n", errors);
    if (check) {
      if (num_threads != 32) {
        printf("check: the timing properties need 32-thread warps; skipped\n");
      } else {
        sel = "check";
      }
    }
  }

  if (sel == "check") {
    // S3: an LDS or L1-hit load chase after 16 outstanding copies per lane runs
    // as fast as with none; S5: so does a chain of barriers
    a_dram = 0;
    vx_buffer_h b_chk;
    CK(vx_buffer_create(dev, 32u << 20, VX_MEM_READ, &b_chk));
    CK(vx_buffer_address(b_chk, &a_dram));
    auto blk = [&](uint32_t mode, uint32_t k) {
      kernel_arg_t a = {};
      a.test = T_BLOCK; a.mode = mode | (1 << 2); a.K = k;
      a.l1line = a_l1;
      std::vector<uint64_t> o;
      for (int rep = 0; rep < 2; ++rep) {  // the second, with the code cached
        a.src = fresh(uint64_t(k + 1) * 32 * 4096);
        o = launch(a, 1, 2);
      }
      printf("check,block,mode%u,K%u,%.1f,%lu\n", mode, k, o[0] / 32.0, (unsigned long)o[1]);
      fflush(stdout);
      return o[0] / 32.0;
    };
    const char* names[3] = {"S3 lds_after_cpa", "S3 ldgL1_after_cpa", "S5 bar_after_cpa"};
    for (uint32_t m = 0; m < 3; ++m) {
      double c0 = blk(m, 0), c16 = blk(m, 16);
      bool ok = c16 <= 1.25 * c0 + 2.0;
      printf("check,%s,K0=%.1f,K16=%.1f,%s\n", names[m], c0, c16, ok ? "pass" : "FAIL");
      if (!ok) ++errors;
    }
    vx_buffer_release(b_chk);
    sel = "done";
  }

  if (want(sel, "lat")) {
    printf("# lat,variant,steps,cycles_per_step\n");
    auto lat = [&](const char* name, uint32_t mode, uint32_t sz, uint64_t chase, uint32_t warm, bool cold) {
      kernel_arg_t a = {};
      a.test = T_LAT; a.mode = mode; a.size = sz; a.iters = 512; a.warm = warm;
      a.chase = chase; a.elements = cold ? COLDN : 0;
      if (cold) a.chase = fresh(uint64_t(COLDN) * 4096);
      auto o = launch(a, 1, 2);
      printf("lat,%s,%u,%.1f\n", name, a.iters, double(o[0]) / a.iters);
      fflush(stdout);
    };
    lat("lds_chase", 5, 4, a_l1, 0, false);
    lat("ldg_L1hit", 0, 4, a_l1, 64, false);
    lat("ldg_L2hit", 0, 4, a_l2c, 0, false);
    lat("ldg_DRAM", 0, 4, 0, 0, true);
    for (auto sz : sizes) {
      char n[64];
      snprintf(n, sizeof n, "cpa_ca%u_L1hit", sz); lat(n, 2, sz, a_l1, 64, false);
      snprintf(n, sizeof n, "cpa_ca%u_L2hit", sz); lat(n, 2, sz, a_l2c, 0, false);
      snprintf(n, sizeof n, "cpa_ca%u_DRAM", sz);  lat(n, 2, sz, 0, 0, true);
    }
    lat("cpa_cg16_L2hit", 3, 16, a_l2c, 0, false);
    lat("cpa_cg16_DRAM", 3, 16, 0, 0, true);
    lat("ldg_sts_lds_L2hit", 4, 4, a_l2c, 0, false);
  }

  if (want(sel, "bw")) {
    printf("# bw,variant,src,warps,cycles,bytes_per_clk\n");
    auto bw = [&](const char* name, uint32_t mode, uint32_t sz, bool l2, uint32_t warps) {
      if (!pick(name, warps)) return;
      const uint64_t bytes = 256u << 10;
      uint32_t nt = warps * 32;
      uint32_t iters = uint32_t(bytes / (uint64_t(nt) * sz));
      iters -= iters % 4;
      kernel_arg_t a = {};
      a.test = T_BW; a.mode = mode; a.size = sz; a.iters = iters;
      a.src  = l2 ? a_l2buf : fresh(bytes);
      a.span = l2 ? L2BUF : bytes;
      auto o = launch(a, warps, 1);
      printf("bw,%s,%s,%u,%lu,%.2f\n", name, l2 ? "L2" : "DRAM", warps, (unsigned long)o[0], double(iters) * nt * sz / o[0]);
      fflush(stdout);
    };
    for (uint32_t w : {1, 2, 4, 8, 16, 32}) {
      for (auto sz : sizes) {
        char n[64];
        snprintf(n, sizeof n, "cpa_ca%u", sz);
        bw(n, 0, sz, true, w);
      }
      bw("cpa_cg16", 2, 16, true, w);
      bw("ldg128_sts128", 1, 16, true, w);
    }
    for (uint32_t w : {4, 8, 16, 32}) {
      bw("cpa_cg16", 2, 16, false, w);
      bw("ldg128_sts128", 1, 16, false, w);
    }
  }

  if (want(sel, "issue")) {
    printf("# issue,variant,warps,issue_cycles_per_instr,total_cycles\n");
    const char* names[] = {"cpa_cg16", "cpa_ca4", "ldg128", "ldg32"};
    for (int l2 = 0; l2 < 2; ++l2) {
      for (uint32_t w : {1, 4, 8}) {
        for (uint32_t k = 0; k < 4; ++k) {
          if (!pick(names[k], w) || (l2 && !g_variant.empty())) continue;
          kernel_arg_t a = {};
          a.test = T_ISSUE; a.mode = k;
          // DRAM: a fresh region (its first line touched beforehand, so the
          // translation is warm, as after the A100's memset); L2: the uploaded buffer
          // launched twice, the second timed: the first fills the instruction cache
          // (a cold fetch per line costs more than a copy)
          std::vector<uint64_t> o;
          for (int rep = 0; rep < 2; ++rep) {
            a.src = l2 ? a_l2buf + 65536 * (w + 8 * k) + 32768 * rep : fresh(16ull * w * 32 * 16 + 4096) + 4096;
            o = launch(a, w, 2);
          }
          printf("issue,%s%s,%u,%.2f,%lu\n", names[k], l2 ? "_L2" : "", w, o[0] / 16.0, (unsigned long)o[1]);
          fflush(stdout);
        }
      }
    }
  }

  if (want(sel, "mix")) {
    printf("# mix,variant,reader_warps,copy_warps,reader_cycles,reader_B_per_clk,copy_cycles,copy_B_per_clk\n");
    auto mix = [&](const char* name, uint32_t copy, uint32_t nr, uint32_t nc) {
      kernel_arg_t a = {};
      a.test = T_MIX; a.mode = copy; a.nr = nr; a.riters = 4000; a.iters = 2000;
      a.src = a_l2buf; a.span = L2BUF;
      auto o = launch(a, nr + nc, nr + nc);
      uint64_t rmax = 0, cmax = 0;
      for (uint32_t i = 0; i < nr; ++i) rmax = std::max(rmax, o[i]);
      for (uint32_t i = nr; i < nr + nc; ++i) cmax = std::max(cmax, o[i]);
      double rB = nr ? double(a.riters) * nr * 512 / rmax : 0;
      double cB = copy ? double(a.iters) * nc * 512 / cmax : 0;
      printf("mix,%s,%u,%u,%lu,%.2f,%lu,%.2f\n", name, nr, nc, (unsigned long)rmax, rB, (unsigned long)cmax, cB);
      fflush(stdout);
    };
    mix("lds128_alone", 0, 4, 0);
    mix("lds128+cpa_cg16", 1, 4, 4);
    mix("lds128+ldg_sts", 2, 4, 4);
    mix("cpa_cg16_alone", 1, 0, 4);
    mix("ldg_sts_alone", 2, 0, 4);
    mix("lds128_8+cpa_cg16", 1, 8, 8);
    // enough readers to saturate the local memory (Vortex's per-warp load latency is longer)
    mix("lds128_16_alone", 0, 16, 0);
    mix("lds128_16+cpa_cg16", 1, 16, 8);
    mix("lds128_32_alone", 0, 32, 0);
    mix("lds128_32+cpa_cg16", 1, 32, 8);
  }

  if (want(sel, "bank")) {
    printf("# bank,stride,warps,cycles,bytes_per_clk\n");
    for (uint32_t w : {1, 8}) {
      for (uint32_t s : {1, 2, 4, 8, 32}) {
        kernel_arg_t a = {};
        a.test = T_BANK; a.K = s; a.iters = 1024; a.src = a_l2buf;
        auto o = launch(a, w, 1);
        printf("bank,stride%u,%u,%lu,%.2f\n", s, w, (unsigned long)o[0], double(a.iters) * w * 128 / o[0]);
        fflush(stdout);
      }
    }
  }

  if (want(sel, "block")) {
    printf("# block,variant,K_copies_per_lane,probe_cycles_per_step(32-step chase),chase_plus_wait_cycles\n");
    for (uint32_t K : {0, 1, 4, 16}) {
      auto blk = [&](const char* name, uint32_t mode, uint32_t k) {
        kernel_arg_t a = {};
        a.test = T_BLOCK; a.mode = mode; a.K = k;
        a.l1line = a_l1;
        std::vector<uint64_t> o;
        for (int rep = 0; rep < 2; ++rep) {  // the second, with the code cached
          a.src = fresh(uint64_t(k + 1) * 32 * 4096);
          o = launch(a, 1, 2);
        }
        printf("block,%s,%u,%.1f,%lu\n", name, k, o[0] / 32.0, (unsigned long)o[1]);
        fflush(stdout);
      };
      blk("lds_after_cpa", 0 | (1 << 2), K);
      blk("bar_after_cpa", 2 | (1 << 2), K);
      blk("ldgL1_after_cpa", 1 | (1 << 2), K);
      blk("lds_after_ldg", 0 | (2 << 2), K < 8 ? K : 8);
    }
  }

  if (want(sel, "sync")) {
    printf("# sync,commit+wait0_per_iter,wait0_per_iter,syncthreads_per_iter\n");
    kernel_arg_t a = {};
    a.test = T_SYNC; a.iters = 200;
    auto o = launch(a, 4, 4);
    printf("sync,128thr,%.2f,%.2f,%.2f\n", o[0] / 200.0, o[1] / 200.0, o[2] / 200.0);
  }

  if (want(sel, "stage")) {
    printf("# stage,S,src,cycles,bytes_per_clk\n");
    auto stage = [&](uint32_t S, bool l2) {
      kernel_arg_t a = {};
      a.test = T_STAGE; a.K = S; a.iters = 256;
      uint64_t bytes = uint64_t(a.iters) * 8192;
      a.src = l2 ? a_l2buf : fresh(bytes);
      a.span = l2 ? L2BUF : bytes;
      auto o = launch(a, 4, 1);
      printf("stage,S%u,%s,%lu,%.2f\n", S, l2 ? "L2" : "DRAM", (unsigned long)o[0], double(bytes) / o[0]);
      fflush(stdout);
    };
    for (uint32_t S : {1, 2, 3, 4, 6}) stage(S, true);
    for (uint32_t S : {1, 2, 4, 6}) stage(S, false);
  }
  if (want(sel, "bwu")) {
    printf("# bwu,U_S,src,warps,cycles,bytes_per_clk\n");
    auto bwu = [&](uint32_t U, uint32_t S, bool l2, uint32_t w) {
      const uint64_t bytes = 256u << 10;
      uint32_t nt = w * 32;
      kernel_arg_t a = {};
      a.test = T_BWU; a.mode = U * 10 + S;
      a.iters = uint32_t(bytes / (uint64_t(nt) * 16 * U));
      a.src = l2 ? a_l2buf : fresh(bytes);
      a.span = l2 ? L2BUF : bytes;
      auto o = launch(a, w, 1);
      printf("bwu,U%u_S%u,%s,%u,%lu,%.2f\n", U, S, l2 ? "L2" : "DRAM", w, (unsigned long)o[0], double(a.iters) * nt * 16 * U / o[0]);
      fflush(stdout);
    };
    for (uint32_t w : {1, 4, 8, 16, 32}) { bwu(1, 2, true, w); bwu(4, 2, true, w); bwu(4, 4, true, w); bwu(8, 4, true, w); bwu(4, 8, true, w); }
    for (uint32_t w : {4, 8, 16, 32}) { bwu(4, 4, false, w); bwu(8, 4, false, w); }
  }

  if (want(sel, "burst")) {
    printf("# burst,N,src,warps,issue_cycles,landed_cycles,bytes_per_clk\n");
    auto burst = [&](uint32_t N, uint32_t w, bool l2) {
      kernel_arg_t a = {};
      a.test = T_BURST; a.mode = N;
      std::vector<uint64_t> o;
      for (int rep = 0; rep < 2; ++rep) {  // the second, with the code cached
        a.src = l2 ? a_l2buf + rep * (2u << 20) : fresh(uint64_t(N) * w * 512 + 4096);
        o = launch(a, w, 2);
      }
      printf("burst,N%u,%s,%u,%lu,%lu,%.2f\n", N, l2 ? "L2" : "DRAM", w, (unsigned long)o[0], (unsigned long)o[1], double(N) * w * 512 / o[1]);
      fflush(stdout);
    };
    for (uint32_t w : {1, 4, 8, 16, 32}) for (uint32_t N : {16, 32, 64, 128}) burst(N, w, true);
    for (uint32_t w : {1, 8, 32}) burst(64, w, false);
  }

  if (want(sel, "fe")) {
    printf("# fe,kind,warps,cycles,instr_per_cycle_per_core,cycles_per_instr_per_warp\n");
    for (uint32_t k = 0; k < 2; ++k) {
      for (uint32_t w : {1, 2, 4, 8, 16, 32, 64}) {
        if (!pick(k ? "fmadd" : "add", w)) continue;
        kernel_arg_t a = {};
        a.test = T_FE; a.mode = k; a.iters = 64;
        std::vector<uint64_t> o;
        for (int rep = 0; rep < 2; ++rep) o = launch(a, w, 1);
        double n = 64.0 * a.iters * w;
        printf("fe,%s,%u,%lu,%.3f,%.2f\n", k ? "fmadd" : "add", w, (unsigned long)o[0], n / o[0], o[0] / (64.0 * a.iters));
        fflush(stdout);
      }
    }
  }
  vx_device_dump_perf(dev, stdout);
  for (auto b : {b_l1, b_l2c, b_cold, b_l2buf, b_dram}) {
    if (b) vx_buffer_release(b);
  }
  vx_buffer_release(b_out);
  vx_kernel_release(kern);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_release(dev);
  if (errors != 0) {
    printf("FAILED (%d errors)\n", errors);
    return -1;
  }
  printf("PASSED!\n");
  return 0;
}
