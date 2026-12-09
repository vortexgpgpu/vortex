// A barrier on one core completes while another core's warps keep their own
// memory traffic going: block 0 waits until the other blocks, one per core,
// have spun on a flag for a while, passes a barrier and then raises the flag.
// Beside each spinning warp, the block's other warps store across pages without
// pause until the flag is seen, so the socket's data MMU never drains. A barrier
// that also waited for the other cores' traffic would only complete once they
// gave up spinning.
#include "common.h"
#include <iostream>
#include <string.h>
#include <unistd.h>
#include <vector>
#include <vortex2.h>

#define RT_CHECK(_expr)                                      \
  do {                                                       \
    int _ret = _expr;                                        \
    if (0 == _ret) {                                         \
      break;                                                 \
    }                                                        \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret); \
    cleanup();                                               \
    exit(-1);                                                \
  } while (false)

const char *kernel_file = "kernel.vxbin";
uint32_t spin_limit = 2000;

vx_device_h device = nullptr;
vx_buffer_h flag_buffer = nullptr;
vx_buffer_h progress_buffer = nullptr;
vx_buffer_h spins_buffer = nullptr;
vx_buffer_h sink_buffer = nullptr;
vx_queue_h queue = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex Test." << std::endl;
  std::cout << "Usage: [-k: kernel] [-l spin limit] [-h: help]" << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "l:k:h")) != -1) {
    switch (c) {
    case 'l':
      spin_limit = atoi(optarg);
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
    if (flag_buffer) {
      vx_buffer_release(flag_buffer);
    }
    if (progress_buffer) {
      vx_buffer_release(progress_buffer);
    }
    if (spins_buffer) {
      vx_buffer_release(spins_buffer);
    }
    if (sink_buffer) {
      vx_buffer_release(sink_buffer);
    }
    if (kernel) {
      vx_kernel_release(kernel);
    }
    if (module_) {
      vx_module_release(module_);
    }
    if (queue) {
      vx_queue_release(queue);
    }
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

int main(int argc, char *argv[]) {
  parse_args(argc, argv);

  RT_CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t num_cores, num_warps, num_threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &num_cores));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));
  if (num_cores < 2) {
    std::cout << "needs two cores or more" << std::endl;
    cleanup();
    return -1;
  }

  if (num_warps < 2) {
    std::cout << "needs two warps or more per core" << std::endl;
    cleanup();
    return -1;
  }

  // One block per core: each block fills its core, so block 0 is alone on its own.
  uint32_t num_blocks = num_cores;
  // per block, its flag or progress reads, then its last warp's store rounds
  uint32_t spins_size = 2 * num_blocks * sizeof(uint32_t);
  RT_CHECK(vx_buffer_create(device, sizeof(uint32_t), VX_MEM_READ_WRITE, &flag_buffer));
  RT_CHECK(vx_buffer_address(flag_buffer, &kernel_arg.flag_addr));
  RT_CHECK(vx_buffer_create(device, num_blocks * sizeof(uint32_t), VX_MEM_READ_WRITE, &progress_buffer));
  RT_CHECK(vx_buffer_address(progress_buffer, &kernel_arg.progress_addr));
  RT_CHECK(vx_buffer_create(device, spins_size, VX_MEM_READ_WRITE, &spins_buffer));
  RT_CHECK(vx_buffer_address(spins_buffer, &kernel_arg.spins_addr));
  // one store window per block (4 KiB pages)
  RT_CHECK(vx_buffer_create(device, uint64_t(num_blocks) * SINK_PAGES * 4096, VX_MEM_WRITE, &sink_buffer));
  RT_CHECK(vx_buffer_address(sink_buffer, &kernel_arg.sink_addr));
  kernel_arg.spin_limit = spin_limit;
  kernel_arg.num_blocks = num_blocks;

  uint32_t zero = 0;
  std::vector<uint32_t> h_spins(2 * num_blocks, 0);
  RT_CHECK(vx_enqueue_write(queue, flag_buffer, 0, &zero, sizeof(zero), 0, nullptr, nullptr));
  std::vector<uint32_t> h_progress(num_blocks, 0);
  RT_CHECK(vx_enqueue_write(queue, progress_buffer, 0, h_progress.data(), num_blocks * sizeof(uint32_t), 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, spins_buffer, 0, h_spins.data(), spins_size, 0, nullptr, nullptr));

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel = kernel;
  li.args_host = &kernel_arg;
  li.args_size = sizeof(kernel_arg);
  li.ndim = 1;
  li.grid_dim[0] = num_blocks;
  li.block_dim[0] = num_warps * num_threads;
  li.lmem_size = sizeof(uint32_t); // the spinning blocks' stop word
  RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  RT_CHECK(vx_enqueue_read(queue, h_spins.data(), spins_buffer, 0, spins_size, 1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  int errors = 0;
  std::cout << "block 0: " << h_spins[0] << " progress reads" << std::endl;
  if (h_spins[0] >= spin_limit) {
    std::cout << "error: no other block ran beside block 0; the case checks nothing" << std::endl;
    ++errors;
  }
  for (uint32_t b = 1; b < num_blocks; ++b) {
    std::cout << "block " << b << ": " << h_spins[b] << " flag reads" << std::endl;
    if (h_spins[b] == 0) {
      std::cout << "error: block " << b << " found the flag raised at its first read: it never spun beside the barrier" << std::endl;
      ++errors;
    }
    if (h_spins[b] >= spin_limit) {
      std::cout << "error: block " << b << " gave up after " << spin_limit
                << " reads: block 0's barrier waited on the other cores' traffic" << std::endl;
      ++errors;
    }
    uint32_t rounds = h_spins[num_blocks + b];
    std::cout << "block " << b << ": " << rounds << " store rounds" << std::endl;
    if (rounds == 0) {
      std::cout << "error: block " << b << "'s storing warps never stored beside the barrier" << std::endl;
      ++errors;
    }
  }

  cleanup();

  if (errors != 0) {
    std::cout << "FAILED!" << std::endl;
    return 1;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
