#include "common.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <unistd.h>
#include <vector>
#include <vortex2.h>

#define CK(_expr)                                              \
  do {                                                         \
    int _ret = _expr;                                          \
    if (_ret != 0) {                                           \
      printf("Error: '%s' returned %d!\n", #_expr, (int)_ret); \
      exit(-1);                                                \
    }                                                          \
  } while (false)

// -k kind (-1: all), -w warps per issue slot (0: 1, 2 and 4), -i iterations.
// Prints per run the warp-instructions per cycle per issue slot and the cycles
// per instruction of one warp. Each run launches twice and times the second,
// except K_COLD, which reports both launches.
int main(int argc, char** argv) {
  int kind = -1;
  uint32_t wps = 0, iters = 64;
  int c;
  while ((c = getopt(argc, argv, "k:w:i:h")) != -1) {
    if (c == 'k') {
      kind = atoi(optarg);
    } else if (c == 'w') {
      wps = atoi(optarg);
    } else if (c == 'i') {
      iters = atoi(optarg);
    } else {
      printf("usage: [-k kind] [-w warps per slot] [-i iterations]\n");
      return 0;
    }
  }
  vx_device_h dev;
  vx_queue_h q;
  CK(vx_device_open(0, &dev));
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  CK(vx_queue_create(dev, &qi, &q));
  uint64_t issue_width = 1, num_threads = 1, num_warps = 1;
  CK(vx_device_query(dev, VX_CAPS_ISSUE_WIDTH, &issue_width));
  CK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &num_threads));
  CK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &num_warps));
  vx_buffer_h b_out, b_line;
  uint64_t a_out, a_line;
  CK(vx_buffer_create(dev, 16 * num_warps, VX_MEM_READ_WRITE, &b_out));
  CK(vx_buffer_create(dev, 128, VX_MEM_READ, &b_line));
  CK(vx_buffer_address(b_out, &a_out));
  CK(vx_buffer_address(b_line, &a_line));
  vx_module_h mod;
  vx_kernel_h kern;
  CK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  CK(vx_module_get_kernel(mod, "main", &kern));
  static const char* names[] = {"alu", "ffma", "dep", "loop", "ldalu", "ctrl", "cold"};
  // instructions per iteration (K_LOOP: 16 bodies of 4; K_COLD: one block of 512)
  static const double per_iter[] = {66, 66, 66, 4 * 16, 66, 66, 512};
  int errors = 0;
  printf("# issue,kind,warps_per_slot,cycles,ipc_per_slot,cycles_per_instr_per_warp\n");
  for (int k = 0; k < K_COUNT; ++k) {
    if (kind >= 0 && k != kind) {
      continue;
    }
    for (uint32_t w : {1u, 2u, 4u}) {
      if (wps && w != wps) {
        continue;
      }
      uint32_t warps = w * issue_width;
      if (warps > num_warps) {
        continue;
      }
      kernel_arg_t a = {uint32_t(k), iters, a_line, a_out};
      std::vector<uint64_t> o(2 * warps);
      uint64_t cyc[2] = {0, 0};
      for (int rep = 0; rep < 2; ++rep) {
        std::fill(o.begin(), o.end(), 0);
        vx_launch_info_t li = {};
        li.struct_size = sizeof(li); li.kernel = kern; li.args_host = &a; li.args_size = sizeof(a);
        li.ndim = 1; li.grid_dim[0] = 1; li.block_dim[0] = warps * num_threads;
        vx_event_h wev = nullptr, ev = nullptr, rev = nullptr;
        CK(vx_enqueue_write(q, b_out, 0, o.data(), o.size() * 8, 0, nullptr, &wev));
        CK(vx_enqueue_launch(q, &li, 1, &wev, &ev));
        CK(vx_enqueue_read(q, o.data(), b_out, 0, o.size() * 8, 1, &ev, &rev));
        CK(vx_event_wait_value(rev, 1, VX_TIMEOUT_INFINITE));
        vx_event_release(rev);
        vx_event_release(ev);
        vx_event_release(wev);
        for (uint32_t i = 0; i < warps; ++i) {
          if (o[2 * i] == 0 || o[2 * i + 1] < o[2 * i]) {
            printf("Error: kind=%s warps=%u warp %u timing %lu/%lu\n", names[k], warps, i,
                   (unsigned long)o[2 * i], (unsigned long)o[2 * i + 1]);
            ++errors;
          }
          cyc[rep] = std::max(cyc[rep], o[2 * i]);
        }
      }
      double n = per_iter[k] * ((k == K_COLD) ? 1 : iters);
      printf("issue,%s,%u,%lu,%.3f,%.2f\n", names[k], w, (unsigned long)cyc[1], n * w / cyc[1], cyc[1] / n);
      if (k == K_COLD) {
        printf("issue,%s_first,%u,%lu,%.3f,%.2f\n", names[k], w, (unsigned long)cyc[0], n * w / cyc[0], cyc[0] / n);
      }
      fflush(stdout);
    }
  }
  vx_device_dump_perf(dev, stdout);
  vx_kernel_release(kern);
  vx_module_release(mod);
  vx_buffer_release(b_out);
  vx_buffer_release(b_line);
  vx_queue_release(q);
  vx_device_release(dev);
  if (errors) {
    printf("FAILED!\n");
    return 1;
  }
  printf("PASSED!\n");
  return 0;
}
