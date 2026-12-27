#include <algorithm>
#include <iostream>
#include <set>
#include <unistd.h>
#include <vector>
#include <vortex2.h>
#include "common.h"

#define RT_CHECK(_expr)                                         \
  do {                                                          \
    int _ret = _expr;                                           \
    if (0 == _ret)                                              \
      break;                                                    \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);   \
    cleanup();                                                  \
    exit(-1);                                                   \
  } while (false)

const char* kernel_file  = "kernel.vxbin";
uint32_t ctas_per_core   = 4;  // CTAs per core; > max_concurrent to force stalls
uint32_t max_concurrent  = 2;  // max CTAs that share local memory simultaneously

vx_device_h device      = nullptr;
vx_buffer_h out_buffer  = nullptr;
vx_queue_h  queue   = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel  = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Usage: [-k kernel] [-c ctas_per_core] [-h]\n";
}

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "k:c:h")) != -1) {
    switch (c) {
    case 'k': kernel_file = optarg; break;
    case 'c': ctas_per_core = atoi(optarg); break;
    case 'h': show_usage(); exit(0); break;
    default:  show_usage(); exit(-1);
    }
  }
}

void cleanup() {
  if (device) {
    if (out_buffer) vx_buffer_release(out_buffer);
    if (kernel)  vx_kernel_release(kernel);
    if (module_) vx_module_release(module_);
    if (queue)   vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

int main(int argc, char** argv) {
  parse_args(argc, argv);

  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t num_cores, num_warps, num_threads, local_mem_size;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES,       &num_cores));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS,       &num_warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS,     &num_threads));
  RT_CHECK(vx_device_query(device, VX_CAPS_LOCAL_MEM_SIZE,  &local_mem_size));

  // Reserve half of local memory per CTA so only max_concurrent CTAs fit per core.
  uint32_t lmem_size  = (uint32_t)(local_mem_size / max_concurrent);
  uint32_t lmem_words = lmem_size / sizeof(uint32_t);
  uint32_t num_ctas   = (uint32_t)num_cores * ctas_per_core;

  std::cout << "num_cores=" << num_cores
            << " num_warps=" << num_warps
            << " num_threads=" << num_threads << "\n";
  std::cout << "local_mem_size=" << local_mem_size
            << " lmem_size=" << lmem_size
            << " lmem_words=" << lmem_words << "\n";
  std::cout << "num_ctas=" << num_ctas
            << " ctas_per_core=" << ctas_per_core
            << " max_concurrent=" << max_concurrent << "\n";

  // 1 warp per CTA: block_dim = {num_threads}
  uint32_t block_dim[1] = {(uint32_t)num_threads};
  uint32_t grid_dim[1]  = {num_ctas};

  kernel_arg.lmem_words = lmem_words;

  RT_CHECK(vx_buffer_create(device, num_ctas * sizeof(uint32_t), VX_MEM_WRITE, &out_buffer));
  RT_CHECK(vx_buffer_address(out_buffer, &kernel_arg.out_addr));

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  // The warps whose registers fit at once bound a CTA: the occupancy query
  // reports them, and a CTA one warp larger is rejected at launch.
  {
    uint32_t bx, fit, bz, ctas;
    RT_CHECK(vx_kernel_get_max_block_size(kernel, &bx, &fit, &bz));
    RT_CHECK(vx_kernel_max_active_ctas(kernel, (uint32_t)num_threads, lmem_size, &ctas));
    std::cout << "register fit=" << fit << " warps, active CTAs=" << ctas << "\n";
    uint32_t expected = std::min<uint32_t>(fit, max_concurrent);
    if (fit == 0 || fit > num_warps || ctas != expected) {
      std::cout << "*** error: active CTAs " << ctas << ", expected " << expected << "\n";
      cleanup();
      std::cout << "FAILED\n";
      return 1;
    }
    if (fit < num_warps) {
      vx_launch_info_t li = {};
      li.struct_size  = sizeof(li);
      li.kernel       = kernel;
      li.args_host    = &kernel_arg;
      li.args_size    = sizeof(kernel_arg);
      li.ndim         = 1;
      li.grid_dim[0]  = 1;
      li.block_dim[0] = (fit + 1) * (uint32_t)num_threads;
      vx_event_h ev = nullptr;
      if (vx_enqueue_launch(queue, &li, 0, nullptr, &ev) != VX_ERR_OUT_OF_RESOURCES) {
        std::cout << "*** error: a CTA of " << fit + 1 << " warps was not rejected\n";
        cleanup();
        std::cout << "FAILED\n";
        return 1;
      }
    }
  }

  std::cout << "start device\n";
  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  {
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &kernel_arg;
    li.args_size    = sizeof(kernel_arg);
    li.ndim         = 1;
    li.grid_dim[0]  = grid_dim[0];
    li.block_dim[0] = block_dim[0];
    li.lmem_size    = lmem_size;
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }

  std::vector<uint32_t> h_out(num_ctas);
  RT_CHECK(vx_enqueue_read(queue, h_out.data(), out_buffer, 0, num_ctas * sizeof(uint32_t), 1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  // The active CTAs the runtime reports for a footprint are the local-memory
  // slots the dispatcher uses: each CTA reports its slot's base, and a slot
  // above the lowest is taken only while the ones below are busy, so the
  // distinct bases are the CTAs that were resident at once. The footprints are
  // a share of local memory less one word, so a slot pitch wider than a
  // memory block (a DXA or WGMMA build's bank rows) rounds some of them past
  // the share. This holds only while local memory is the limit: when the
  // warps or the register file are, the dispatcher also gives a slot to the
  // CTA it has accepted and is waiting to place, so a footprint whose count is
  // not below the count without local memory is skipped.
  int errors = 0;
  {
    uint32_t cap_ctas = 0;
    RT_CHECK(vx_kernel_max_active_ctas(kernel, (uint32_t)num_threads, 0, &cap_ctas));
    uint32_t base_ctas = (uint32_t)num_cores * 16;
    vx_buffer_h base_buffer = nullptr;
    RT_CHECK(vx_buffer_create(device, base_ctas * sizeof(uint32_t), VX_MEM_WRITE, &base_buffer));
    kernel_arg_t base_arg = kernel_arg;
    RT_CHECK(vx_buffer_address(base_buffer, &base_arg.out_addr));
    base_arg.report_base = 1;
    for (uint32_t share = 2; share <= 6; ++share) {
      uint32_t footprint = (((uint32_t)local_mem_size / share) & ~63u) - 4;
      base_arg.lmem_words = footprint / sizeof(uint32_t);
      uint32_t api_ctas = 0;
      RT_CHECK(vx_kernel_max_active_ctas(kernel, (uint32_t)num_threads, footprint, &api_ctas));
      if (api_ctas >= cap_ctas) {
        std::cout << "footprint=" << footprint << " active CTAs: runtime " << api_ctas
                  << ", not limited by local memory: skipped\n";
        continue;
      }
      vx_launch_info_t li = {};
      li.struct_size  = sizeof(li);
      li.kernel       = kernel;
      li.args_host    = &base_arg;
      li.args_size    = sizeof(base_arg);
      li.ndim         = 1;
      li.grid_dim[0]  = base_ctas;
      li.block_dim[0] = (uint32_t)num_threads;
      li.lmem_size    = footprint;
      vx_event_h lev = nullptr, rev = nullptr;
      RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &lev));
      std::vector<uint32_t> bases(base_ctas);
      RT_CHECK(vx_enqueue_read(queue, bases.data(), base_buffer, 0, base_ctas * sizeof(uint32_t), 1, &lev, &rev));
      RT_CHECK(vx_event_wait_value(rev, 1, VX_TIMEOUT_INFINITE));
      vx_event_release(rev);
      vx_event_release(lev);
      uint32_t measured = (uint32_t)std::set<uint32_t>(bases.begin(), bases.end()).size();
      std::cout << "footprint=" << footprint << " active CTAs: runtime " << api_ctas
                << ", resident " << measured << "\n";
      if (measured != api_ctas) {
        std::cout << "*** error: footprint " << footprint << ": the runtime reports " << api_ctas
                  << " active CTAs, " << measured << " were resident\n";
        ++errors;
      }
    }
    vx_buffer_release(base_buffer);
  }

  for (uint32_t cta_id = 0; cta_id < num_ctas; cta_id++) {
    uint32_t expected = cta_id * lmem_words + lmem_words * (lmem_words - 1) / 2;
    if (h_out[cta_id] != expected) {
      if (errors < 10)
        printf("*** error: cta[%u] expected=0x%08x actual=0x%08x\n", cta_id, expected, h_out[cta_id]);
      ++errors;
    }
  }

  cleanup();

  if (errors != 0) {
    std::cout << "Found " << errors << " errors\n";
    std::cout << "FAILED\n";
    return 1;
  }

  std::cout << "PASSED\n";
  return 0;
}
