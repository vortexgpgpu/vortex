#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
#include <vector>
#include <vortex2.h>
#include "common.h"

// Times a barrier's release in each core's one warp (see kernel.cpp) and
// prints the cycles. Given the expected cycles (-s, -w, -g, as the RTL takes
// them on the configuration under test), it checks them: the count-1 barrier
// and the wait on a passed phase on every core, the global barrier on the
// last core to arrive (the fewest cycles).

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
int expect[LAT_COUNT] = {-1, -1, -1, -1};

vx_device_h device = nullptr;
vx_buffer_h lat_buffer = nullptr;
vx_queue_h  queue   = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel  = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex Test." << std::endl;
  std::cout << "Usage: [-k: kernel] [-s: count-1 barrier cycles] [-w: passed-phase wait cycles]"
               " [-g: global barrier cycles] [-h: help]" << std::endl;
}

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "k:s:w:g:h")) != -1) {
    switch (c) {
    case 'k': kernel_file = optarg; break;
    case 's': expect[LAT_SYNC] = atoi(optarg); break;
    case 'w': expect[LAT_WAIT] = atoi(optarg); break;
    case 'g': expect[LAT_GBAR] = atoi(optarg); break;
    case 'h': show_usage(); exit(0); break;
    default:  show_usage(); exit(-1);
    }
  }
}

void cleanup() {
  if (device) {
    if (lat_buffer) vx_buffer_release(lat_buffer);
    if (kernel)  vx_kernel_release(kernel);
    if (module_) vx_module_release(module_);
    if (queue)   vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

int main(int argc, char* argv[]) {
  parse_args(argc, argv);

  std::cout << "open device connection" << std::endl;
  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t num_cores, num_threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &num_cores));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));

  kernel_arg.num_cores = static_cast<uint32_t>(num_cores);
  kernel_arg.rounds    = 4;
  const uint32_t buf_size = kernel_arg.num_cores * LAT_COUNT * sizeof(uint32_t);

  RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_READ_WRITE, &lat_buffer));
  RT_CHECK(vx_buffer_address(lat_buffer, &kernel_arg.lat_addr));
  std::vector<uint32_t> h_lat(kernel_arg.num_cores * LAT_COUNT, 0xffffffff);
  RT_CHECK(vx_enqueue_write(queue, lat_buffer, 0, h_lat.data(), buf_size, 0, nullptr, nullptr));

  std::cout << "load kernel module" << std::endl;
  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  // one CTA of one warp per core
  std::cout << "start device" << std::endl;
  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  {
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &kernel_arg;
    li.args_size    = sizeof(kernel_arg);
    li.ndim         = 1;
    li.grid_dim[0]  = kernel_arg.num_cores;
    li.block_dim[0] = static_cast<uint32_t>(num_threads);
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }
  RT_CHECK(vx_enqueue_read(queue, h_lat.data(), lat_buffer, 0, buf_size, 1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  const char* names[LAT_COUNT] = {"csr", "sync", "wait", "gbar"};
  int errors = 0;
  uint32_t gbar_min = 0xffffffff;
  for (uint32_t c = 0; c < kernel_arg.num_cores; ++c) {
    const uint32_t* lat = &h_lat[c * LAT_COUNT];
    std::cout << "core " << c << ":";
    for (int i = 0; i < LAT_COUNT; ++i) {
      std::cout << " " << names[i] << "=" << lat[i];
    }
    std::cout << std::endl;
    if (lat[LAT_CSR] == 0xffffffff) {
      std::cout << "  core " << c << " wrote no result" << std::endl;
      ++errors;
      continue;
    }
    for (int i : {LAT_SYNC, LAT_WAIT}) {
      if (expect[i] >= 0 && lat[i] != static_cast<uint32_t>(expect[i])) {
        std::cout << "  core " << c << ": " << names[i] << " took " << lat[i] << " cycles, expected "
                  << expect[i] << std::endl;
        ++errors;
      }
    }
    if (lat[LAT_GBAR] < gbar_min) {
      gbar_min = lat[LAT_GBAR];
    }
  }
  std::cout << "global barrier, last core to arrive: " << gbar_min << " cycles" << std::endl;
  if (expect[LAT_GBAR] >= 0 && gbar_min != static_cast<uint32_t>(expect[LAT_GBAR])) {
    std::cout << "  global barrier took " << gbar_min << " cycles, expected " << expect[LAT_GBAR] << std::endl;
    ++errors;
  }

  cleanup();
  if (errors != 0) {
    std::cout << "Found " << errors << " errors!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return 1;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
