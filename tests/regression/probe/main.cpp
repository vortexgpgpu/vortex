// Post-mortem device-memory probe. Reads the device addresses a prior (failing)
// demo run used through the CP DMA path, and prints what device memory actually
// holds — discriminating "the upload write never landed" (buffer holds stale
// bytes) from "the upload landed but the kernel read it stale" (buffer holds
// the source data).
//
// Usage: probe [-a addr] [-s bytes] [-n count]
//   -a, -s  reserve and read one device range (a run's printed address)
//   -n      demo's -n (default 64, as demo's): with no -a, read demo's three
//           buffers. The probe allocates them as demo does, in its order and at
//           its sizes on this device, so the runtime hands it the addresses a
//           demo run got, and reads them without writing.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <vortex2.h>
#include "common.h"

#define RT_CHECK(_expr)                                       \
  do {                                                        \
    int _ret = _expr;                                         \
    if (0 == _ret) break;                                     \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);  \
    exit(-1);                                                 \
  } while (false)

static void dump(vx_buffer_h buf, uint64_t size) {
  uint64_t addr = 0;
  RT_CHECK(vx_buffer_address(buf, &addr));
  void* p = nullptr;
  RT_CHECK(vx_buffer_map(buf, 0, size, VX_MEM_READ, &p));
  const int32_t* w = static_cast<const int32_t*>(p);
  printf("[probe] 0x%lx:", (unsigned long)addr);
  for (uint64_t i = 0; i < 8 && i < size / sizeof(int32_t); ++i) printf(" %d", w[i]);
  printf("\n");
  vx_buffer_unmap(buf, p);
}

int main(int argc, char** argv) {
  uint64_t addr = 0, size = 1024;
  uint32_t count = 64;
  int c;
  while ((c = getopt(argc, argv, "a:s:n:")) != -1) {
    switch (c) {
    case 'a': addr  = strtoull(optarg, nullptr, 0); break;
    case 's': size  = strtoull(optarg, nullptr, 0); break;
    case 'n': count = atoi(optarg); break;
    default:
      printf("Usage: probe [-a addr] [-s bytes] [-n demo count]\n");
      return -1;
    }
  }
  vx_device_h dev = nullptr;
  RT_CHECK(vx_device_open(0, &dev));
  if (addr) {
    vx_buffer_h buf = nullptr;
    RT_CHECK(vx_buffer_reserve(dev, addr, size, VX_MEM_READ, &buf));
    dump(buf, size);
    vx_buffer_release(buf);
  } else {
    // demo's buffers: src0, src1, dst, after its queue, at its default launch
    // shape (one thread per task over every core, warp and thread)
    vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
    vx_queue_h queue = nullptr;
    RT_CHECK(vx_queue_create(dev, &qi, &queue));
    uint64_t num_cores, num_warps, num_threads;
    RT_CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &num_cores));
    RT_CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &num_warps));
    RT_CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &num_threads));
    uint32_t total_threads = num_cores * num_warps * num_threads;
    uint32_t num_tasks = (total_threads + num_threads - 1) / num_threads * num_threads;
    uint64_t buf_size = uint64_t(count) * num_tasks * sizeof(TYPE);
    const uint32_t flags[3] = { VX_MEM_READ, VX_MEM_READ, VX_MEM_WRITE };
    vx_buffer_h bufs[3] = {};
    for (int i = 0; i < 3; ++i) {
      RT_CHECK(vx_buffer_create(dev, buf_size, flags[i], &bufs[i]));
    }
    for (int i = 0; i < 3; ++i) {
      dump(bufs[i], buf_size);
      vx_buffer_release(bufs[i]);
    }
    vx_queue_release(queue);
  }
  vx_device_release(dev);
  printf("PASSED!\n");
  return 0;
}
