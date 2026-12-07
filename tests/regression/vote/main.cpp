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

vx_device_h device = nullptr;
vx_buffer_h dst_buffer = nullptr;
vx_queue_h queue = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex warp vote test." << std::endl;
  std::cout << "Usage: [-k kernel] [-n num_warps] [-h help]" << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "n:k:h")) != -1) {
    switch (c) {
    case 'n':
      num_warps = atoi(optarg);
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

// The expected vote over the threads in active_mask with predicate pred(tid).
template <typename P>
static void expect_vote(uint32_t nt, uint64_t active_mask, P pred, uint32_t exp[VOTE_WORDS]) {
  bool any_true = false, any_false = false;
  uint32_t ballot = 0;
  for (uint32_t t = 0; t < nt; ++t) {
    if (!((active_mask >> t) & 1))
      continue;
    if (pred(t)) {
      any_true = true;
      if (t < 32)
        ballot |= 1u << t;
    } else {
      any_false = true;
    }
  }
  exp[0] = !any_false;
  exp[1] = any_true;
  exp[2] = !any_true || !any_false;
  exp[3] = ballot;
}

int main(int argc, char *argv[]) {
  parse_args(argc, argv);

  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t num_threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));
  uint32_t nt = (uint32_t)num_threads;
  if (nt < 4 || nt > 32) {
    std::cout << "SKIPPED (num_threads=" << nt << ", the test needs 4 to 32)" << std::endl;
    cleanup();
    return 0;
  }
  std::cout << "num_warps=" << num_warps << " threads_per_warp=" << nt << std::endl;

  uint32_t words = num_warps * nt * VOTE_CASES * VOTE_WORDS;
  uint32_t buf_size = words * sizeof(uint32_t);
  RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_WRITE, &dst_buffer));
  RT_CHECK(vx_buffer_address(dst_buffer, &kernel_arg.dst_addr));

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

  std::vector<uint32_t> h_dst(words);
  vx_event_h read_ev = nullptr;
  RT_CHECK(vx_enqueue_read(queue, h_dst.data(), dst_buffer, 0, buf_size, 1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  uint64_t full = (uint64_t(1) << nt) - 1;
  uint64_t odd = 0;
  for (uint32_t l = 1; l < nt; l += 2)
    odd |= uint64_t(1) << l;
  uint32_t exp[VOTE_CASES][VOTE_WORDS];
  expect_vote(nt, full, [&](uint32_t t) { return t < nt / 2; }, exp[0]);
  expect_vote(nt, full, [&](uint32_t t) { return t >= nt / 2; }, exp[1]);
  expect_vote(nt, full, [&](uint32_t t) { return t == 0 || t == nt - 4; }, exp[2]);
  expect_vote(nt, odd, [&](uint32_t t) { return (t & 3) == 1; }, exp[3]);
  uint64_t low = (uint64_t(1) << (nt / 2)) - 1;
  expect_vote(nt, low, [&](uint32_t t) { return (t & 1) == 0; }, exp[4]);

  static const char *const kNames[VOTE_WORDS] = {"all", "any", "uni", "ballot"};
  int errors = 0;
  for (uint32_t w = 0; w < num_warps; ++w) {
    for (uint32_t tid = 0; tid < nt; ++tid) {
      for (uint32_t c = 0; c < VOTE_CASES; ++c) {
        if ((c == 3 && !((odd >> tid) & 1)) || (c == 4 && !((low >> tid) & 1)))
          continue; // inactive in a masked vote
        for (uint32_t k = 0; k < VOTE_WORDS; ++k) {
          uint32_t actual = h_dst[((w * nt + tid) * VOTE_CASES + c) * VOTE_WORDS + k];
          if (actual != exp[c][k]) {
            if (errors < 20) {
              printf("*** vote error: warp=%u tid=%u case=%u %s expected=0x%x actual=0x%x\n",
                     w, tid, c, kNames[k], exp[c][k], actual);
            }
            ++errors;
          }
        }
      }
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
