// Software output-merger built for known attachment formats: the device runs
// random merges per format through the general merge, the merge built for the
// format and the attachment-level merges built for it, and counts every result
// that differs from the merge as written before the per-format and
// per-attachment decisions were hoisted (kernel.cpp). Any count is a failure.
//
// With -b the device reference is deliberately wrong (kernel.cpp), and the run
// passes only when every kind of check catches it.
//
// Usage: [-n merges per thread per format] [-s seed] [-t threads] [-b]

#include <iostream>
#include <unistd.h>
#include <vector>
#include <vortex2.h>
#include "common.h"

#define RT_CHECK(_expr)                                         \
  do {                                                          \
    int _ret = _expr;                                           \
    if (0 == _ret)                                              \
      break;                                                    \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);    \
    cleanup();                                                  \
    exit(-1);                                                   \
  } while (false)

const char* kernel_file = "kernel.vxbin";
uint32_t cases = 16;
uint32_t seed = 1;
uint32_t threads = 0;
bool bad_ref = false;

vx_device_h device = nullptr;
vx_buffer_h out_buffer = nullptr;
vx_buffer_h scratch_buffer = nullptr;
vx_buffer_h report_buffer = nullptr;
vx_queue_h queue = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel = nullptr;

static void cleanup() {
  if (device) {
    if (out_buffer) vx_buffer_release(out_buffer);
    if (scratch_buffer) vx_buffer_release(scratch_buffer);
    if (report_buffer) vx_buffer_release(report_buffer);
    if (kernel) vx_kernel_release(kernel);
    if (module_) vx_module_release(module_);
    if (queue) vx_queue_release(queue);
    vx_device_release(device);
  }
}

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "n:s:t:k:bh")) != -1) {
    switch (c) {
    case 'n': cases = atoi(optarg); break;
    case 's': seed = atoi(optarg); break;
    case 't': threads = atoi(optarg); break;
    case 'k': kernel_file = optarg; break;
    case 'b': bad_ref = true; break;
    default:
      std::cout << "Usage: [-n merges per thread per format] [-s seed] [-t threads] [-b]"
                << std::endl;
      exit(c == 'h' ? 0 : -1);
    }
  }
}

int main(int argc, char* argv[]) {
  parse_args(argc, argv);

  RT_CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t num_threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));
  const uint32_t n = threads ? threads : (uint32_t)num_threads;

  kernel_arg_t arg = {};
  arg.cases = cases;
  arg.seed = seed;
  arg.num_tasks = n;
  arg.bad_ref = bad_ref ? 1u : 0u;
  const uint32_t out_size = n * 4 * sizeof(uint32_t);
  RT_CHECK(vx_buffer_create(device, out_size, VX_MEM_WRITE, &out_buffer));
  RT_CHECK(vx_buffer_address(out_buffer, &arg.out_addr));
  RT_CHECK(vx_buffer_create(device, n * SCRATCH_WORDS * sizeof(uint32_t), VX_MEM_READ_WRITE,
                            &scratch_buffer));
  RT_CHECK(vx_buffer_address(scratch_buffer, &arg.scratch_addr));
  const uint32_t report_size = n * REPORT_WORDS * sizeof(uint32_t);
  RT_CHECK(vx_buffer_create(device, report_size, VX_MEM_READ_WRITE, &report_buffer));
  RT_CHECK(vx_buffer_address(report_buffer, &arg.report_addr));

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel = kernel;
  li.args_host = &arg;
  li.args_size = sizeof(arg);
  li.ndim = 1;
  li.grid_dim[0] = (n + (uint32_t)num_threads - 1) / (uint32_t)num_threads;
  li.block_dim[0] = (uint32_t)num_threads;
  RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));

  std::vector<uint32_t> out(n * 4, ~0u);
  RT_CHECK(vx_enqueue_read(queue, out.data(), out_buffer, 0, out_size, 1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  std::vector<uint32_t> report(n * REPORT_WORDS, 0);
  RT_CHECK(vx_enqueue_read(queue, report.data(), report_buffer, 0, report_size, 1, &launch_ev,
                           &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);
  // Each thread's first mismatch (under -b, a few of them).
  for (uint32_t i = 0, shown = 0; i < n && shown < 4; ++i) {
    const uint32_t* r = &report[i * REPORT_WORDS];
    if (r[0] == 0) {
      continue;
    }
    ++shown;
    printf("  thread %u: %s merge, format %u, modes %u/%u, factors src %u/%u dst %u/%u, "
           "mask|blend|logic 0x%x, dual %u\n",
           i, r[0] == 1 ? "general" : (r[0] == 2 ? "built-for-format" : "attachment-level"),
           r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9]);
    printf("    lanes %08x %08x %08x %08x / %08x %08x %08x %08x, const %08x..%08x\n", r[10],
           r[11], r[12], r[13], r[14], r[15], r[16], r[17], r[30], r[31]);
    printf("    dst %08x %08x %08x %08x ref %08x %08x %08x %08x got %08x %08x %08x %08x\n",
           r[18], r[19], r[20], r[21], r[22], r[23], r[24], r[25], r[26], r[27], r[28], r[29]);
  }

  uint32_t general = 0, fixed = 0, wrapper = 0, conv = 0;
  for (uint32_t i = 0; i < n; ++i) {
    general += out[4 * i + 0];
    fixed += out[4 * i + 1];
    wrapper += out[4 * i + 2];
    conv += out[4 * i + 3];
  }
  cleanup();

  std::cout << "threads=" << n << " merges/thread/format=" << cases
            << " mismatches: general=" << general << " fixed=" << fixed
            << " attachment-level=" << wrapper << " half-conversions=" << conv << std::endl;
  if (bad_ref) {
    if (!general || !fixed || !wrapper || !conv) {
      std::cout << "FAILED! (a check missed the deliberately wrong reference)" << std::endl;
      return 1;
    }
  } else if (general || fixed || wrapper || conv) {
    std::cout << "FAILED!" << std::endl;
    return 1;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
