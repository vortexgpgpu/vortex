#include <cstdlib>
#include <cstring>
#include <iostream>
#include <unistd.h>
#include <vector>

#include <VX_types.h>
#include <vortex.h>
#include <dxa.h>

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

// 8x8x8 floats; the copy under test reads the tile at (2, 4, 6).
static const uint32_t kSize[3]  = {8, 8, 8};
static const uint32_t kCoord[3] = {2, 4, 6};

const char* kernel_file = "kernel.vxbin";
uint32_t issue_lane = 1;

vx_device_h device = nullptr;
vx_buffer_h src_buffer = nullptr;
vx_buffer_h dst_buffer = nullptr;
vx_queue_h  queue = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex DXA issue-lane test." << std::endl;
  std::cout << "Usage: [-k kernel] [-l issue_lane] [-h help]" << std::endl;
}

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "k:l:h")) != -1) {
    switch (c) {
    case 'k': kernel_file = optarg; break;
    case 'l': issue_lane = atoi(optarg); break;
    case 'h': show_usage(); exit(0);
    default: show_usage(); exit(-1);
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
    vx_device_release(device);
  }
}

int main(int argc, char* argv[]) {
  parse_args(argc, argv);

  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t isa_flags = 0, num_threads = 0;
  RT_CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa_flags));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));
  if ((isa_flags & VX_ISA_EXT_DXA) == 0) {
    std::cerr << "Error: DXA ISA extension is disabled." << std::endl;
    cleanup();
    return -1;
  }
  if (issue_lane >= num_threads) {
    std::cerr << "Error: issue lane " << issue_lane << " >= " << num_threads << " threads" << std::endl;
    cleanup();
    return -1;
  }
  std::cout << "threads=" << num_threads << " issue_lane=" << issue_lane << std::endl;

  const uint32_t total = kSize[0] * kSize[1] * kSize[2];
  const uint32_t src_bytes = total * sizeof(float);
  const uint32_t dst_elems = 2 * BUF_STRIDE;
  const uint32_t dst_bytes = dst_elems * sizeof(float);

  RT_CHECK(vx_buffer_create(device, src_bytes, VX_MEM_READ, &src_buffer));
  uint64_t src_addr = 0;
  RT_CHECK(vx_buffer_address(src_buffer, &src_addr));
  RT_CHECK(vx_buffer_create(device, dst_bytes, VX_MEM_WRITE, &dst_buffer));
  RT_CHECK(vx_buffer_address(dst_buffer, &kernel_arg.dst_addr));

  std::vector<float> h_src(total);
  for (uint32_t i = 0; i < total; ++i) {
    h_src[i] = static_cast<float>(i + 1);
  }
  RT_CHECK(vx_enqueue_write(queue, src_buffer, 0, h_src.data(), src_bytes, 0, nullptr, nullptr));

  RT_CHECK(vortex::dxa::program_3d(device, 0, src_addr,
    kSize[0], kSize[1], kSize[2],
    kSize[0] * sizeof(float), kSize[0] * kSize[1] * sizeof(float),
    TILE0, TILE1, TILE2, sizeof(float)));

  kernel_arg.issue_lane = issue_lane;
  for (int d = 0; d < 3; ++d) {
    kernel_arg.coord[d] = kCoord[d];
  }

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  // One CTA of one warp.
  vx_event_h launch_ev = nullptr;
  {
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &kernel_arg;
    li.args_size    = sizeof(kernel_arg);
    li.ndim         = 1;
    li.grid_dim[0]  = 1;
    li.block_dim[0] = (uint32_t)num_threads;
    li.lmem_size    = dst_bytes;
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }

  std::vector<float> h_dst(dst_elems);
  vx_event_h read_ev = nullptr;
  RT_CHECK(vx_enqueue_read(queue, h_dst.data(), dst_buffer, 0, dst_bytes, 1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  // buf0 holds tile (0,0,0), buf1 tile kCoord, both row-major in the tile;
  // the rest of each buffer keeps the -1 fill.
  int errors = 0;
  for (uint32_t b = 0; b < 2; ++b) {
    const uint32_t c0 = b ? kCoord[0] : 0;
    const uint32_t c1 = b ? kCoord[1] : 0;
    const uint32_t c2 = b ? kCoord[2] : 0;
    for (uint32_t i = 0; i < BUF_STRIDE; ++i) {
      float expected = -1.0f;
      if (i < TILE_ELEMS) {
        uint32_t x = i % TILE0, y = (i / TILE0) % TILE1, z = i / (TILE0 * TILE1);
        expected = h_src[(c0 + x) + (c1 + y) * kSize[0] + (c2 + z) * kSize[0] * kSize[1]];
      }
      float actual = h_dst[b * BUF_STRIDE + i];
      if (actual != expected) {
        if (errors < 16) {
          std::cout << "*** error: buf" << b << "[" << i << "] expected=" << expected
                    << " actual=" << actual << std::endl;
        }
        ++errors;
      }
    }
  }

  cleanup();

  if (errors != 0) {
    std::cout << "Found " << errors << " errors!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return errors;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
