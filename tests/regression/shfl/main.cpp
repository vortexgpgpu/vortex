#include "common.h"
#include <iostream>
#include <string.h>
#include <unistd.h>
#include <vector>
#include <vortex2.h>

#define RT_CHECK(_expr)                                      \
  do {                                                       \
    int _ret = _expr;                                        \
    if (0 == _ret)                                           \
      break;                                                 \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret); \
    cleanup();                                               \
    exit(-1);                                                \
  } while (false)

const char *kernel_file = "kernel.vxbin";
uint32_t num_warps = 4;
uint32_t num_scans = 1;

vx_device_h device = nullptr;
vx_buffer_h dst_buffer = nullptr;
vx_queue_h queue = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex warp shuffle test." << std::endl;
  std::cout << "Usage: [-k kernel] [-n num_warps] [-s num_scans] [-h help]" << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "n:s:k:h")) != -1) {
    switch (c) {
    case 'n':
      num_warps = atoi(optarg);
      break;
    case 's':
      num_scans = atoi(optarg);
      break;
    case 'k':
      kernel_file = optarg;
      break;
    case 'h':
      show_usage();
      exit(0);
    default:
      show_usage();
      exit(-1);
    }
  }
}

void cleanup() {
  if (device) {
    if (dst_buffer)
      vx_buffer_release(dst_buffer);
    if (kernel)
      vx_kernel_release(kernel);
    if (module_)
      vx_module_release(module_);
    if (queue)
      vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

// What thread tid reads with only the threads in active_mask active: the value
// of the lane the shuffle names, or its own when that lane is out of the
// segment's bounds or inactive.
static uint64_t expect_shfl(uint32_t wid, uint32_t tid, uint32_t nt, uint64_t active_mask, const shfl_op_t &op) {
  int lanes = nt - 1;
  int first = tid & op.mask & lanes;
  int last = first | (op.cval & ~op.mask & lanes);
  int src = 0;
  bool in_bounds = false;
  switch (op.mode) {
  case SHFL_UP:
    src = (int)tid - op.bval;
    in_bounds = (src >= first);
    break;
  case SHFL_DOWN:
    src = (int)tid + op.bval;
    in_bounds = (src <= last);
    break;
  case SHFL_BFLY:
    src = (int)tid ^ op.bval;
    in_bounds = (src <= last);
    break;
  default:
    src = first | (op.bval & ~op.mask & lanes);
    in_bounds = (src <= last);
    break;
  }
  bool take = in_bounds && ((active_mask >> src) & 1);
  return shfl_value(wid, take ? src : tid);
}

int main(int argc, char *argv[]) {
  parse_args(argc, argv);

  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t num_threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));
  uint32_t nt = (uint32_t)num_threads;
  uint64_t isa_flags;
  RT_CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa_flags));
  const uint32_t xlen = VX_ISA_ARCH(isa_flags);
  const uint64_t xlen_mask = (xlen == 64) ? ~uint64_t(0) : 0xffffffffull;
  if (nt < 4 || nt > xlen) {
    std::cout << "SKIPPED (num_threads=" << nt << ", the test needs 4 to " << xlen << ")" << std::endl;
    cleanup();
    return 0;
  }
  std::cout << "num_warps=" << num_warps << " threads_per_warp=" << nt << std::endl;

  uint32_t words = num_warps * nt * SHFL_WORDS;
  uint32_t buf_size = words * sizeof(uint64_t);
  RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_WRITE, &dst_buffer));
  RT_CHECK(vx_buffer_address(dst_buffer, &kernel_arg.dst_addr));
  kernel_arg.scans = num_scans;

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  // One warp per block.
  vx_event_h launch_ev = nullptr;
  {
    vx_launch_info_t li = {};
    li.struct_size = sizeof(li);
    li.kernel = kernel;
    li.args_host = &kernel_arg;
    li.args_size = sizeof(kernel_arg);
    li.ndim = 1;
    li.grid_dim[0] = num_warps;
    li.block_dim[0] = nt;
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }

  std::vector<uint64_t> h_dst(words);
  vx_event_h read_ev = nullptr;
  RT_CHECK(vx_enqueue_read(queue, h_dst.data(), dst_buffer, 0, buf_size, 1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  int errors = 0;
  auto check = [&](uint32_t w, uint32_t tid, const char *what, uint32_t m, uint32_t c, uint64_t actual, uint64_t expected) {
    if (actual == (expected & xlen_mask)) {
      return;
    }
    if (errors < 20) {
      printf("*** %s error: warp=%u tid=%u mask=%u case=%u expected=0x%llx actual=0x%llx\n", what, w, tid, m, c,
             (unsigned long long)(expected & xlen_mask), (unsigned long long)actual);
    }
    ++errors;
  };
  static const uint32_t kBurst[4] = {1, 3, 6, 9};
  const uint64_t full = shfl_mask(0, nt);
  for (uint32_t w = 0; w < num_warps; ++w) {
    // bit 0 of a thread's value is bit 0 of its index
    uint64_t ballot = full & 0xaaaaaaaaaaaaaaaaull;
    for (uint32_t tid = 0; tid < nt; ++tid) {
      const uint64_t *out = h_dst.data() + (w * nt + tid) * SHFL_WORDS;
      for (uint32_t m = 0; m < SHFL_MASKS; ++m) {
        uint64_t active = shfl_mask(m, nt);
        for (uint32_t c = 0; c < SHFL_CASES; ++c) {
          uint64_t actual = *out++;
          // an inactive thread keeps its register
          uint64_t expected = ((active >> tid) & 1) ? expect_shfl(w, tid, nt, active, shfl_op(c, tid, nt)) : 0;
          check(w, tid, "shuffle", m, c, actual, expected);
        }
      }
      for (uint32_t c = 0; c < 4; ++c) {
        check(w, tid, "burst", 0, kBurst[c], *out++, expect_shfl(w, tid, nt, full, shfl_op(kBurst[c], tid, nt)));
      }
      check(w, tid, "burst ballot", 0, 0, *out++, ballot);
      check(w, tid, "scan", 0, 0, *out++, uint64_t(tid + 1) * (tid + 2) / 2);
    }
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
