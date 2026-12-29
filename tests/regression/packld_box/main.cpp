#include <iostream>
#include <unistd.h>
#include <string.h>
#include <cstdlib>
#include <vector>
#include <cstdint>
#include <cmath>
#include <vortex2.h>
#include "common.h"

#define RT_CHECK(_expr)                                                   \
  do {                                                                    \
    int _ret = (_expr);                                                   \
    if (0 == _ret) break;                                                 \
    printf("Error: '%s' returned %d!\n", #_expr, _ret);                  \
    cleanup();                                                            \
    exit(-1);                                                             \
  } while (false)

static const char* kernel_file = "kernel.vxbin";

static vx_device_h device      = nullptr;
static vx_buffer_h src_buffer  = nullptr;
static vx_buffer_h dst_lb_buf  = nullptr;
static vx_buffer_h dst_lh_buf  = nullptr;
static vx_queue_h  queue   = nullptr;
static vx_module_h module_ = nullptr;
static vx_kernel_h kernel  = nullptr;
static kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex packld test.\n"
            << "Usage: [-k kernel] [-h help]\n";
}

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "k:h")) != -1) {
    switch (c) {
    case 'k': kernel_file = optarg; break;
    case 'h': show_usage(); exit(0);
    default:  show_usage(); exit(-1);
    }
  }
}

static void cleanup() {
  if (device) {
    if (src_buffer) vx_buffer_release(src_buffer);
    if (dst_lb_buf) vx_buffer_release(dst_lb_buf);
    if (dst_lh_buf) vx_buffer_release(dst_lh_buf);
    if (kernel)  vx_kernel_release(kernel);
    if (module_) vx_module_release(module_);
    if (queue)   vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

int main(int argc, char* argv[]) {
  parse_args(argc, argv);
  std::srand(42);

  std::cout << "open device connection\n";
  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t num_cores, num_warps, num_threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES,   &num_cores));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS,   &num_warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));
  uint64_t isa;
  RT_CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa));
  // an RV32 register has no upper word: it reads back zero
  bool xlen64 = (VX_ISA_ARCH(isa) == 64);

  uint32_t num_tasks = (uint32_t)(num_cores * num_warps * num_threads);

  // src layout: num_tasks * NUM_POINTS * 4 bytes
  uint32_t src_bytes  = num_tasks * NUM_POINTS * 4;
  uint32_t dst_bytes  = num_tasks * NUM_POINTS * sizeof(uint64_t);

  std::cout << "num_tasks=" << num_tasks
            << "  src=" << src_bytes << "B"
            << "  dst_lb=" << dst_bytes << "B"
            << "  dst_lh=" << dst_bytes << "B\n";

  kernel_arg.num_tasks  = num_tasks;

  // allocate device memory
  RT_CHECK(vx_buffer_create(device, src_bytes,  VX_MEM_READ,  &src_buffer));
  RT_CHECK(vx_buffer_create(device, dst_bytes,  VX_MEM_WRITE, &dst_lb_buf));
  RT_CHECK(vx_buffer_create(device, dst_bytes,  VX_MEM_WRITE, &dst_lh_buf));
  RT_CHECK(vx_buffer_address(src_buffer,  &kernel_arg.src_addr));
  RT_CHECK(vx_buffer_address(dst_lb_buf,  &kernel_arg.dst_lb_addr));
  RT_CHECK(vx_buffer_address(dst_lh_buf,  &kernel_arg.dst_lh_addr));

  // generate random byte source data
  std::vector<uint8_t> h_src(src_bytes);
  for (auto& b : h_src) b = (uint8_t)(std::rand() & 0xFF);

  RT_CHECK(vx_enqueue_write(queue, src_buffer, 0, h_src.data(), src_bytes, 0, nullptr, nullptr));

  // load kernel module
  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  std::cout << "start device\n";
  vx_event_h launch_ev = nullptr, read_ev_lb = nullptr, read_ev_lh = nullptr;
  uint32_t grid_dim[1], block_dim[1];
  RT_CHECK(vx_kernel_max_occupancy_grid(kernel, 1, &num_tasks, 0, grid_dim, block_dim));
  {
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &kernel_arg;
    li.args_size    = sizeof(kernel_arg);
    li.ndim         = 1;
    li.grid_dim[0]  = grid_dim[0];
    li.block_dim[0] = block_dim[0];
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }

  // download results
  std::vector<uint64_t> h_dst_lb(num_tasks * NUM_POINTS);
  std::vector<uint64_t> h_dst_lh(num_tasks * NUM_POINTS);
  RT_CHECK(vx_enqueue_read(queue, h_dst_lb.data(), dst_lb_buf, 0, dst_bytes, 1, &launch_ev, &read_ev_lb));
  RT_CHECK(vx_enqueue_read(queue, h_dst_lh.data(), dst_lh_buf, 0, dst_bytes, 1, &launch_ev, &read_ev_lh));
  RT_CHECK(vx_event_wait_value(read_ev_lh, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev_lh);
  vx_event_release(read_ev_lb);
  vx_event_release(launch_ev);

  // verify. The packed VALUE (low 32 bits) and the sign extension (upper 32
  // bits on RV64, Zfinx) are counted as separate error classes, so an extension-only
  // failure is unambiguous and cannot be confused with a mis-packed value.
  int value_errors = 0;
  int box_errors = 0;
  for (uint32_t t = 0; t < num_tasks; ++t) {
    for (uint32_t p = 0; p < NUM_POINTS; ++p) {
      uint32_t base_off = (t * NUM_POINTS + p) * 4;
      uint32_t idx = t * NUM_POINTS + p;

      // PACKLB: pack 4 bytes with stride 1
      uint32_t ref_lb = (uint32_t)h_src[base_off + 0]
                      | ((uint32_t)h_src[base_off + 1] << 8)
                      | ((uint32_t)h_src[base_off + 2] << 16)
                      | ((uint32_t)h_src[base_off + 3] << 24);
      uint64_t got_lb = h_dst_lb[idx];
      if ((uint32_t)got_lb != ref_lb) {
        if (value_errors < 4)
          printf("PACKLB VALUE  error t=%u p=%u: expected=0x%08x got=0x%08x\n",
                 t, p, ref_lb, (uint32_t)got_lb);
        ++value_errors;
      }
      uint32_t ext_lb = (xlen64 && (ref_lb >> 31)) ? 0xffffffffu : 0u;
      if ((uint32_t)(got_lb >> 32) != ext_lb) {
        if (box_errors < 4)
          printf("PACKLB SEXT error t=%u p=%u: upper32 expected=0x%08x got=0x%08x (full=0x%016llx)\n",
                 t, p, ext_lb, (uint32_t)(got_lb >> 32), (unsigned long long)got_lb);
        ++box_errors;
      }

      // PACKLH: pack 2 halfwords with stride 2
      uint16_t h0, h1;
      memcpy(&h0, &h_src[base_off + 0], 2);
      memcpy(&h1, &h_src[base_off + 2], 2);
      uint32_t ref_lh = (uint32_t)h0 | ((uint32_t)h1 << 16);
      uint64_t got_lh = h_dst_lh[idx];
      if ((uint32_t)got_lh != ref_lh) {
        if (value_errors < 4)
          printf("PACKLH VALUE  error t=%u p=%u: expected=0x%08x got=0x%08x\n",
                 t, p, ref_lh, (uint32_t)got_lh);
        ++value_errors;
      }
      uint32_t ext_lh = (xlen64 && (ref_lh >> 31)) ? 0xffffffffu : 0u;
      if ((uint32_t)(got_lh >> 32) != ext_lh) {
        if (box_errors < 4)
          printf("PACKLH SEXT error t=%u p=%u: upper32 expected=0x%08x got=0x%08x (full=0x%016llx)\n",
                 t, p, ext_lh, (uint32_t)(got_lh >> 32), (unsigned long long)got_lh);
        ++box_errors;
      }
    }
  }

  cleanup();

  printf("value errors = %d, sign-extension errors = %d\n", value_errors, box_errors);
  int errors = value_errors + box_errors;
  if (errors != 0) {
    std::cout << "Found " << errors << " errors!\nFAILED!\n";
    return 1;
  }
  std::cout << "PASSED!\n";
  return 0;
}
