#include <iostream>
#include <vector>
#include <unordered_set>
#include <unistd.h>
#include <string.h>
#include <vortex2.h>
#include "testcases.h"
#include "common.h"

TestSuite* testSuite = nullptr;
const char* kernel_file = "kernel.vxbin";
uint32_t iters = 64;
std::unordered_set<std::string> selected;
std::unordered_set<std::string> excluded;
int testid_s = 0;
int testid_e = 0;
bool stop_on_error = true;

vx_device_h device = nullptr;
vx_buffer_h shared_buffer = nullptr;
vx_buffer_h per_hart_buffer = nullptr;
vx_queue_h  queue   = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel  = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex AMO regression test." << std::endl;
  std::cout << "Usage: [-t<name>: select test [-x<name>: exclude]] "
            << "[-s<id>: start id] [-e<id>: end id] [-k<kernel>] "
            << "[-n<iters>: per-hart iters] [-c: continue on error] [-h]"
            << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "n:t:x:s:e:k:ch")) != -1) {
    switch (c) {
    case 'n': iters = (uint32_t)atoi(optarg); break;
    case 't': selected.insert(optarg); break;
    case 'x': excluded.insert(optarg); break;
    case 's': testid_s = atoi(optarg); break;
    case 'e': testid_e = atoi(optarg); break;
    case 'k': kernel_file = optarg; break;
    case 'c': stop_on_error = false; break;
    case 'h': show_usage(); exit(0);
    default:  show_usage(); exit(-1);
    }
  }
}

// Every -t and -x name must be a test this build runs in the -s/-e range: a
// name that matches nothing would otherwise be dropped without a word.
static bool check_test_names() {
  std::unordered_set<std::string> in_range;
  for (int t = testid_s; t <= testid_e; ++t) {
    in_range.insert(testSuite->get_test(t)->name());
  }
  bool ok = true;
  for (auto* names : {&selected, &excluded}) {
    for (auto& name : *names) {
      if (in_range.count(name) == 0) {
        std::cerr << "Error: no test '" << name << "' in this build (it is compiled"
                  << " out at this XLEN and extension set, or outside -s/-e)" << std::endl;
        ok = false;
      }
    }
  }
  if (!ok) {
    std::cerr << "Available tests:";
    for (int t = testid_s; t <= testid_e; ++t) {
      std::cerr << " " << testSuite->get_test(t)->name();
    }
    std::cerr << std::endl;
  }
  return ok;
}

void cleanup() {
  if (testSuite) delete testSuite;
  if (device) {
    if (shared_buffer)   vx_buffer_release(shared_buffer);
    if (per_hart_buffer) vx_buffer_release(per_hart_buffer);
    if (kernel)  vx_kernel_release(kernel);
    if (module_) vx_module_release(module_);
    if (queue)   vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

int main(int argc, char *argv[]) {
  parse_args(argc, argv);
  if (iters == 0) iters = 1;

  std::cout << "iters per hart: " << iters << std::endl;
  std::cout << "kernel: " << kernel_file << std::endl;

  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t num_cores, num_warps, num_threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &num_cores));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));

  uint32_t num_harts = (uint32_t)(num_cores * num_warps * num_threads);
  std::cout << "num_harts: " << num_harts << std::endl;

  kernel_arg.num_harts = num_harts;
  kernel_arg.iters = iters;

  // Shared region: contended tests use the first word (a full line so
  // AMOs stay on one bank). self_consistency uses one private 64B line
  // per hart (shared + hart_id*64) to test issuer self-consistency
  // WITHOUT false sharing. Size to the larger of the two needs.
  // plus room for one word per thread a dcache bank stride apart (store_amo)
  // and the scattered and bursting atomics' lines, which also hold
  // lrsc_own_line's 2 KB past the per-hart lines
  const size_t shared_bytes  = (size_t)num_harts * 64
                             + std::max((size_t)num_threads * 2048, (size_t)AMO_SCATTER_LINES * 64);
  const size_t per_hart_bytes = num_harts * sizeof(uint32_t);

  RT_CHECK(vx_buffer_create(device, shared_bytes,   VX_MEM_READ_WRITE, &shared_buffer));
  RT_CHECK(vx_buffer_address(shared_buffer, &kernel_arg.shared_addr));
  RT_CHECK(vx_buffer_create(device, per_hart_bytes, VX_MEM_READ_WRITE, &per_hart_buffer));
  RT_CHECK(vx_buffer_address(per_hart_buffer, &kernel_arg.per_hart_addr));

  std::cout << "shared_addr=0x"   << std::hex << kernel_arg.shared_addr
            << ", per_hart_addr=0x" << kernel_arg.per_hart_addr
            << std::dec << std::endl;

  std::vector<uint32_t> shared_host(shared_bytes / sizeof(uint32_t));
  std::vector<uint32_t> per_hart_host(num_harts);

  testSuite = new TestSuite(device);
  if (testid_e == 0) testid_e = (int)testSuite->size() - 1;
  if (!check_test_names()) {
    cleanup();
    return 1;
  }

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  int errors = 0;
  for (int t = testid_s; t <= testid_e; ++t) {
    auto test = testSuite->get_test(t);
    auto name = test->name();

    if (!selected.empty() && selected.count(name) == 0) continue;
    if (!excluded.empty() && excluded.count(name) != 0) continue;

    // atomic_critical uses non-atomic load/store inside a lock-protected
    // critical section. That pattern requires L1↔L1 cache coherence,
    // which Vortex does not implement (each core's L1 is private; AMOs
    // commit at the LLC and only invalidate the issuing core's L1).
    // The lock itself works correctly across cores, but the unprotected
    // counter read/write inside the CS observes stale L1 copies on
    // other cores. Skip on multi-core configs.
    if (name == std::string("atomic_critical") && num_cores > 1) {
      std::cout << "Test" << t << "-" << name << " SKIPPED (multi-core)" << std::endl;
      continue;
    }
    // lrsc_word_lmem needs a second hart in the block to write the word.
    if (name == std::string("lrsc_word_lmem") && num_warps * num_threads < 2) {
      std::cout << "Test" << t << "-" << name << " SKIPPED (one hart per core)" << std::endl;
      continue;
    }

    // The lmem tests use at most 8 words plus one per hart of a block.
    const uint32_t lmem_size = (8 + (uint32_t)(num_warps * num_threads)) * sizeof(uint32_t);
    uint32_t grid_dim[1], block_dim[1];
    {
      uint32_t n = num_harts;
      RT_CHECK(vx_kernel_max_occupancy_grid(kernel, 1, &n, lmem_size, grid_dim, block_dim));
    }

    const uint32_t test_iters = test->iters(num_harts, block_dim[0], iters);
    std::cout << "Test" << t << ": " << name;
    if (test_iters != iters) {
      const uint32_t contenders = test->contenders(num_harts, block_dim[0]);
      std::cout << " (" << test_iters << " iters per hart: " << contenders << " harts contend, "
                << (uint64_t)contenders * test_iters << " updates per word)";
    }
    std::cout << std::endl;

    // Initialize buffers per the test's setup.
    std::memset(shared_host.data(), 0, shared_bytes);
    std::memset(per_hart_host.data(), 0, per_hart_bytes);
    test->setup(num_harts, shared_host.data(), per_hart_host.data());

    RT_CHECK(vx_enqueue_write(queue, shared_buffer,   0, shared_host.data(),   shared_bytes, 0, nullptr, nullptr));
    RT_CHECK(vx_enqueue_write(queue, per_hart_buffer, 0, per_hart_host.data(), per_hart_bytes, 0, nullptr, nullptr));

    kernel_arg.testid = (uint32_t)t;
    kernel_arg.iters  = test_iters;

    vx_event_h launch_ev = nullptr, read_ev0 = nullptr, read_ev1 = nullptr;
    {
      vx_launch_info_t li = {};
      li.struct_size  = sizeof(li);
      li.kernel       = kernel;
      li.args_host    = &kernel_arg;
      li.args_size    = sizeof(kernel_arg);
      li.ndim         = 1;
      li.grid_dim[0]  = grid_dim[0];
      li.block_dim[0] = block_dim[0];
      li.lmem_size    = lmem_size;
      RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
    }

    RT_CHECK(vx_enqueue_read(queue, shared_host.data(),   shared_buffer,   0, shared_bytes, 1, &launch_ev, &read_ev0));
    RT_CHECK(vx_enqueue_read(queue, per_hart_host.data(), per_hart_buffer, 0, per_hart_bytes, 1, &launch_ev, &read_ev1));
    RT_CHECK(vx_event_wait_value(read_ev1, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(read_ev1);
    vx_event_release(read_ev0);
    vx_event_release(launch_ev);

    int err = test->verify(num_harts, test_iters, shared_host.data(), per_hart_host.data());
    if (err != 0) {
      std::cout << "Test" << t << "-" << name << " FAILED (" << err << " errors)" << std::endl;
      errors += err;
      if (stop_on_error) break;
    } else {
      std::cout << "Test" << t << "-" << name << " PASSED" << std::endl;
    }
  }

  cleanup();
  return errors != 0;
}
