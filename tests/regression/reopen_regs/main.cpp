// Registers across device opens: a session must not find the register values of
// the session before it.
//
// The first session's fill_k leaves a tag in each caller-saved register of every
// lane. read_k stores these registers before it uses them. In the first session it
// must find tags: this shows that the two kernels write and read the registers.
// The second session opens the device again, and there no stored word may be a
// tag. The device stays powered between the two only on the warm-open simulators
// (XRTSIM_WARM_OPEN=1, OPAESIM_WARM_OPEN=1) and on a card.

#include <vortex2.h>
#include "common.h"

#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>

// Bounded waits, so a wedged device fails the run instead of hanging it.
#define WAIT_TIMEOUT_NS (60ull * 1000 * 1000 * 1000)

#define CHECK(expr) do {                                              \
    vx_result_t _r = (expr);                                          \
    if (_r != VX_SUCCESS) {                                           \
      std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n",          \
                   __FILE__, __LINE__, #expr, vx_result_string(_r));  \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

namespace {
const char* kernel_file = "kernel.vxbin";

// Launches `name` on every lane and returns the words that the kernel stored.
std::vector<uint32_t> launch(vx_device_h dev, const char* name) {
  // one CTA of one warp per warp slot
  uint64_t num_cores = 0, num_warps = 0, num_threads = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &num_cores));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &num_warps));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &num_threads));
  std::vector<uint32_t> h_dst(num_cores * num_warps * num_threads * NUM_WORDS, 0);
  const uint64_t bytes = h_dst.size() * sizeof(uint32_t);

  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  qi.priority    = VX_QUEUE_PRIORITY_NORMAL;
  vx_queue_h q = nullptr;
  CHECK(vx_queue_create(dev, &qi, &q));

  vx_buffer_h dst_buf = nullptr;
  CHECK(vx_buffer_create(dev, bytes, VX_MEM_READ_WRITE, &dst_buf));
  kernel_arg_t arg = {};
  CHECK(vx_buffer_address(dst_buf, &arg.dst_addr));
  CHECK(vx_enqueue_write(q, dst_buf, 0, h_dst.data(), bytes, 0, nullptr, nullptr));

  vx_module_h mod = nullptr;
  vx_kernel_h kernel = nullptr;
  CHECK(vx_module_load_file(dev, kernel_file, &mod));
  CHECK(vx_module_get_kernel(mod, name, &kernel));

  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = kernel;
  li.args_host    = &arg;
  li.args_size    = sizeof(arg);
  li.ndim         = 1;
  li.grid_dim[0]  = num_cores * num_warps;
  li.block_dim[0] = num_threads;
  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));
  CHECK(vx_enqueue_read(q, h_dst.data(), dst_buf, 0, bytes, 1, &launch_ev, &read_ev));
  CHECK(vx_event_wait_value(read_ev, 1, WAIT_TIMEOUT_NS));

  vx_event_release(read_ev);
  vx_event_release(launch_ev);
  vx_kernel_release(kernel);
  vx_module_release(mod);
  vx_buffer_release(dst_buf);
  vx_queue_release(q);
  return h_dst;
}

int count_tags(const std::vector<uint32_t>& regs) {
  int n = 0;
  for (uint32_t w : regs) {
    n += IS_TAG(w);
  }
  return n;
}
} // namespace

int main(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "k:h")) != -1) {
    if (c == 'k') {
      kernel_file = optarg;
    } else {
      std::printf("Usage: [-k kernel] [-h]\n");
      return (c == 'h') ? 0 : -1;
    }
  }

  vx_device_h dev = nullptr;
  CHECK(vx_device_open(0, &dev));
  launch(dev, "fill_k");
  const int found = count_tags(launch(dev, "read_k"));
  vx_device_release(dev);
  if (found == 0) {
    std::printf("read_k found no tag in the session of fill_k\nFAILED!\n");
    return 1;
  }

  CHECK(vx_device_open(0, &dev));
  std::vector<uint32_t> regs = launch(dev, "read_k");
  vx_device_release(dev);

  int errors = 0;
  for (uint32_t i = 0; i < regs.size(); ++i) {
    if (IS_TAG(regs[i]) && ++errors <= 8) {
      std::printf("*** lane %u, register word %u: 0x%08x from the session before\n",
                  i / NUM_WORDS, i % NUM_WORDS, regs[i]);
    }
  }
  std::printf("%d of %zu register words are from the session before\n", errors, regs.size());
  if (errors) {
    std::printf("Found %d errors!\nFAILED!\n", errors);
    return 1;
  }
  std::printf("PASSED!\n");
  return 0;
}
