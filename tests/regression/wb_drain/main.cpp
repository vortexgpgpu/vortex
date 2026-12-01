#include <iostream>
#include <unistd.h>
#include <vector>
#include <vortex2.h>
#include "common.h"

// A write-back cache must take every fill while memory holds back its new
// requests: a fill that waited for room in the request queue would wait behind
// requests that memory takes only once its responses are taken. Streaming read
// misses and dirty evictions from every warp drive both at once.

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
uint32_t rounds = 16;

vx_device_h device = nullptr;
vx_buffer_h src_buffer = nullptr;
vx_buffer_h dst_buffer = nullptr;
vx_queue_h  queue = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel = nullptr;

static void show_usage() {
  std::cout << "Vortex Test." << std::endl;
  std::cout << "Usage: [-k: kernel] [-n rounds] [-h: help]" << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "n:k:h")) != -1) {
    switch (c) {
    case 'n':
      rounds = atoi(optarg);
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
    if (src_buffer) vx_buffer_release(src_buffer);
    if (dst_buffer) vx_buffer_release(dst_buffer);
    if (kernel)  vx_kernel_release(kernel);
    if (module_) vx_module_release(module_);
    if (queue)   vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

int main(int argc, char *argv[]) {
  parse_args(argc, argv);

  std::cout << "open device connection" << std::endl;
  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t num_cores, num_warps, num_threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &num_cores));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));

  // One block per core, holding all of its warps.
  uint32_t block = num_warps * num_threads;
  uint32_t grid  = num_cores;
  uint32_t total_threads = grid * block;
  uint32_t num_blocks = rounds * total_threads;
  uint32_t words = num_blocks * BLOCK_WORDS;
  uint32_t size = words * sizeof(uint32_t);

  kernel_arg_t arg = {};
  arg.rounds      = rounds;
  arg.num_threads = total_threads;

  std::cout << "threads: " << total_threads << ", rounds: " << rounds << ", buffer size: " << size
            << " bytes" << std::endl;

  RT_CHECK(vx_buffer_create(device, size, VX_MEM_READ_WRITE, &src_buffer));
  RT_CHECK(vx_buffer_address(src_buffer, &arg.src_addr));
  RT_CHECK(vx_buffer_create(device, size, VX_MEM_READ_WRITE, &dst_buffer));
  RT_CHECK(vx_buffer_address(dst_buffer, &arg.dst_addr));

  std::vector<uint32_t> h_src(words), h_dst(words);
  for (uint32_t i = 0; i < words; ++i) {
    h_src[i] = (i % BLOCK_WORDS) ? ~i : src_value(i / BLOCK_WORDS);
    h_dst[i] = i;
  }
  std::cout << "upload buffers" << std::endl;
  RT_CHECK(vx_enqueue_write(queue, src_buffer, 0, h_src.data(), size, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, dst_buffer, 0, h_dst.data(), size, 0, nullptr, nullptr));

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  std::cout << "launch kernel" << std::endl;
  vx_event_h ev = nullptr;
  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = kernel;
  li.args_host    = &arg;
  li.args_size    = sizeof(arg);
  li.ndim         = 1;
  li.grid_dim[0]  = grid;
  li.block_dim[0] = block;
  RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &ev));
  RT_CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(ev);

  std::cout << "download destination buffer" << std::endl;
  vx_event_h read_ev = nullptr;
  RT_CHECK(vx_enqueue_read(queue, h_dst.data(), dst_buffer, 0, size, 0, nullptr, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);

  int errors = 0;
  for (uint32_t i = 0; i < words; ++i) {
    uint32_t ref = (i % BLOCK_WORDS) ? i : dst_value(i / BLOCK_WORDS);
    if (h_dst[i] != ref) {
      if (errors < 16) {
        std::cout << "error: word " << i << std::hex << ": actual 0x" << h_dst[i] << ", expected 0x"
                  << ref << std::dec << std::endl;
      }
      ++errors;
    }
  }

  cleanup();
  if (errors != 0) {
    std::cout << "Found " << std::dec << errors << " errors!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return 1;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
