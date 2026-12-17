#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>
#include <vortex2.h>
#include "common.h"

#define RT_CHECK(_expr)                                         \
   do {                                                         \
     int _ret = _expr;                                          \
     if (0 == _ret)                                             \
       break;                                                   \
     printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);   \
     cleanup();                                                 \
     exit(-1);                                                  \
   } while (false)

const char* kernel_file = "kernel.vxbin";

vx_device_h device = nullptr;
vx_buffer_h open_buffer = nullptr;
vx_buffer_h early_buffer = nullptr;
vx_buffer_h done_buffer = nullptr;
vx_queue_h  queue   = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel  = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex Test." << std::endl;
  std::cout << "Usage: [-k: kernel] [-h: help]" << std::endl;
}

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "k:h")) != -1) {
    switch (c) {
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
    if (open_buffer) vx_buffer_release(open_buffer);
    if (early_buffer) vx_buffer_release(early_buffer);
    if (done_buffer) vx_buffer_release(done_buffer);
    if (kernel)  vx_kernel_release(kernel);
    if (module_) vx_module_release(module_);
    if (queue)   vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

// one CTA per core, holding all of its warps
static int launch(uint64_t num_warps, uint64_t num_threads, vx_event_h wait_ev, vx_event_h* ev) {
  uint32_t grid_dim[1]  = {kernel_arg.num_cores};
  uint32_t block_dim[1] = {static_cast<uint32_t>(num_warps * num_threads)};
  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = kernel;
  li.args_host    = &kernel_arg;
  li.args_size    = sizeof(kernel_arg);
  li.ndim         = 1;
  li.grid_dim[0]  = grid_dim[0];
  li.block_dim[0] = block_dim[0];
  return vx_enqueue_launch(queue, &li, wait_ev ? 1 : 0, wait_ev ? &wait_ev : nullptr, ev);
}

int main(int argc, char* argv[]) {
  parse_args(argc, argv);

  std::cout << "open device connection" << std::endl;
  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t num_cores, num_warps, num_threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &num_cores));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));
  std::cout << "num_cores=" << num_cores
            << ", num_warps=" << num_warps
            << ", num_threads=" << num_threads << std::endl;
  if (num_warps < 3) {
    std::cout << "the test needs 3 warps" << std::endl;
    cleanup();
    return -1;
  }

  kernel_arg.num_cores = static_cast<uint32_t>(num_cores);

  uint32_t buf_size = kernel_arg.num_cores * sizeof(uint32_t);
  RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_READ_WRITE, &open_buffer));
  RT_CHECK(vx_buffer_address(open_buffer, &kernel_arg.open_addr));
  RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_READ_WRITE, &early_buffer));
  RT_CHECK(vx_buffer_address(early_buffer, &kernel_arg.early_addr));
  RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_READ_WRITE, &done_buffer));
  RT_CHECK(vx_buffer_address(done_buffer, &kernel_arg.done_addr));

  // 0xff is not a phase: a slot the kernel never wrote stands out
  std::vector<uint32_t> h_open(num_cores, 0xff), h_early(num_cores, 0xff), h_done(num_cores, 0xff);
  RT_CHECK(vx_enqueue_write(queue, open_buffer, 0, h_open.data(), buf_size, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, early_buffer, 0, h_early.data(), buf_size, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, done_buffer, 0, h_done.data(), buf_size, 0, nullptr, nullptr));

  std::cout << "load kernel module" << std::endl;
  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  std::cout << "start device" << std::endl;
  vx_event_h launch_ev = nullptr, read_ev0 = nullptr, read_ev1 = nullptr, read_ev2 = nullptr;
  RT_CHECK(launch(num_warps, num_threads, nullptr, &launch_ev));
  RT_CHECK(vx_enqueue_read(queue, h_open.data(), open_buffer, 0, buf_size, 1, &launch_ev, &read_ev0));
  RT_CHECK(vx_enqueue_read(queue, h_early.data(), early_buffer, 0, buf_size, 1, &read_ev0, &read_ev1));
  RT_CHECK(vx_enqueue_read(queue, h_done.data(), done_buffer, 0, buf_size, 1, &read_ev1, &read_ev2));
  RT_CHECK(vx_event_wait_value(read_ev2, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev2);
  vx_event_release(read_ev1);
  vx_event_release(read_ev0);
  vx_event_release(launch_ev);

  int errors = 0;
  for (uint32_t i = 0; i < num_cores; ++i) {
    std::cout << "core " << i << ": phase open=" << h_open[i] << ", one warp missing=" << h_early[i]
              << ", all arrived=" << h_done[i] << std::endl;
    if (h_open[i] > 1 || h_early[i] > 1 || h_done[i] > 1) {
      std::cout << "  no phase reported" << std::endl;
      ++errors;
      continue;
    }
    if (h_early[i] != h_open[i]) {
      std::cout << "  released before the last active warp arrived" << std::endl;
      ++errors;
    }
    if (h_done[i] == h_open[i]) {
      std::cout << "  not released after every active warp arrived" << std::endl;
      ++errors;
    }
  }

  std::cout << "cleanup" << std::endl;
  cleanup();

  if (errors != 0) {
    std::cout << "Found " << errors << " errors!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return 1;
  }

  std::cout << "PASSED!" << std::endl;
  return 0;
}
