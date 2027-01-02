#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <unistd.h>
#include <vector>

#include <VX_types.h>
#include <vortex.h>

#ifdef VX_CFG_EXT_DXA_ENABLE
#include <dxa.h>
#endif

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

const char* kernel_file = "kernel.vxbin";
uint32_t ndim = 2;

// Default sizes/tiles per dimension (overridable via CLI).
uint32_t sizes[DXA_MAX_DIMS] = {32, 32, 1, 1, 1};
uint32_t tiles[DXA_MAX_DIMS] = {4, 4, 1, 1, 1};

// The benchmark (the default) or one tile per CTA (-1, -m).
bool single = false;
uint32_t buffers = 0;      // -b: 0 = 4, or as many as fit
uint64_t total_bytes = 0;  // -n: 0 = the array once (16 times with -r)
uint32_t num_ctas = 0;     // -c: 0 = as many per core as shared memory holds
uint64_t resident = 0;     // -r: the array's bytes, small enough to stay in the L2
bool full_check = false;   // -V: check every word, not a few per tile
bool tiles_set = false;    // -t given: the tile is the user's

vx_device_h device = nullptr;
vx_buffer_h src_buffer = nullptr;
vx_buffer_h dst_buffer = nullptr;
vx_buffer_h stats_buffer = nullptr;
bool masked = false;
vx_queue_h  queue = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Usage: [-k kernel] [-d1|-d2|-d3|-d4|-d5] [-s<d> size] [-t<d> tile] [-b buffers] [-n bytes] [-c ctas] [-r bytes] [-V] [-1] [-m] [-h]\n";
  std::cout << "  The default run is the DXA bandwidth benchmark: persistent one-warp CTAs\n";
  std::cout << "  stream tiles through shared-memory buffers, one barrier each, and check a\n";
  std::cout << "  few words of each tile, so the DXA, not the warp, sets the rate.\n";
  std::cout << "  -d2 (the default) moves row-major 2-D tiles of whole 64-byte lines: 1 KB\n";
  std::cout << "  rows of a 2 KB-pitch array, 16 KB tiles (4 KB when 4 do not fit).\n";
  std::cout << "  -d1..-d5: set number of dimensions (default: -d2)\n";
  std::cout << "  -s0 N:    set size of dimension 0 (innermost)\n";
  std::cout << "  -t0 N:    set tile size of dimension 0\n";
  std::cout << "  -b N:     shared-memory buffers per CTA, the transfers it keeps in flight (default: 4)\n";
  std::cout << "  -n N:     bytes to move (default: the array once, 16 times with -r); tiles repeat past the array's end\n";
  std::cout << "  -c N:     CTAs (default: per core, as many as shared memory holds, at most one per warp)\n";
  std::cout << "  -r N:     shrink the array's outermost dimension to at most N bytes, so it stays in the L2\n";
  std::cout << "  -V:       check every copied word (default: one word per thread and tile, at slots that rotate)\n";
  std::cout << "  -1:       one tile per CTA, one thread per element\n";
  std::cout << "  -m:       -1, and also issue the copy from one thread, and check both tiles\n";
}

static void set_defaults() {
  if (!single) {
    // Benchmark tiles: rows of whole 64-byte lines; 2-D: 16 KB, 1 KB rows;
    // otherwise 4 KB, 128-byte rows.
    switch (ndim) {
    case 1: sizes[0] = 16384; tiles[0] = 1024; break;
    case 2: sizes[0] = 512; sizes[1] = 1024; tiles[0] = 256; tiles[1] = 16; break;
    case 3: sizes[0] = 64; sizes[1] = 16; sizes[2] = 16; tiles[0] = 32; tiles[1] = 8; tiles[2] = 4; break;
    case 4: sizes[0] = 64; sizes[1] = 8; sizes[2] = 8; sizes[3] = 8;
            tiles[0] = 32; tiles[1] = 4; tiles[2] = 4; tiles[3] = 2; break;
    case 5: sizes[0] = 64; sizes[1] = 4; sizes[2] = 4; sizes[3] = 4; sizes[4] = 8;
            tiles[0] = 32; tiles[1] = 4; tiles[2] = 2; tiles[3] = 2; tiles[4] = 2; break;
    }
    for (uint32_t d = ndim; d < DXA_MAX_DIMS; ++d) {
      sizes[d] = 1;
      tiles[d] = 1;
    }
    return;
  }
  // One tile per CTA: one thread per element.
  switch (ndim) {
  case 1: sizes[0] = 128; tiles[0] = 16; break;
  case 2: sizes[0] = 32; sizes[1] = 32; tiles[0] = 4; tiles[1] = 4; break;
  case 3: sizes[0] = 8; sizes[1] = 8; sizes[2] = 8; tiles[0] = 2; tiles[1] = 2; tiles[2] = 2; break;
  case 4: sizes[0] = 4; sizes[1] = 4; sizes[2] = 4; sizes[3] = 4;
          tiles[0] = 2; tiles[1] = 2; tiles[2] = 2; tiles[3] = 2; break;
  case 5: sizes[0] = 4; sizes[1] = 4; sizes[2] = 4; sizes[3] = 2; sizes[4] = 2;
          tiles[0] = 2; tiles[1] = 2; tiles[2] = 2; tiles[3] = 2; tiles[4] = 1; break;
  }
  // Unused dims = 1.
  for (uint32_t d = ndim; d < DXA_MAX_DIMS; ++d) {
    sizes[d] = 1;
    tiles[d] = 1;
  }
}

static void parse_args(int argc, char** argv) {
  // First pass: find the -d flag and the mode, which set the defaults.
  for (int i = 1; i < argc; ++i) {
    if (strlen(argv[i]) == 3 && argv[i][0] == '-' && argv[i][1] == 'd'
        && argv[i][2] >= '1' && argv[i][2] <= '5') {
      ndim = argv[i][2] - '0';
    }
    if (strcmp(argv[i], "-1") == 0 || strcmp(argv[i], "-m") == 0) {
      single = true;
    }
  }
  set_defaults();

  // Second pass: manual parse for all flags (getopt doesn't handle -d1, -s0 N, -t0 N well).
  for (int i = 1; i < argc; ++i) {
    if (argv[i][0] != '-') continue;
    if (strcmp(argv[i], "-k") == 0 && i + 1 < argc) { kernel_file = argv[++i]; continue; }
    if (strcmp(argv[i], "-h") == 0) { show_usage(); exit(0); }
    if (strcmp(argv[i], "-m") == 0) {
      masked = true;
      continue;
    }
    if (strcmp(argv[i], "-1") == 0) { continue; }
    if (strcmp(argv[i], "-V") == 0) { full_check = true; continue; }
    if (strcmp(argv[i], "-b") == 0 && i + 1 < argc) { buffers = atoi(argv[++i]); continue; }
    if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) { total_bytes = strtoull(argv[++i], nullptr, 0); continue; }
    if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) { num_ctas = atoi(argv[++i]); continue; }
    if (strcmp(argv[i], "-r") == 0 && i + 1 < argc) { resident = strtoull(argv[++i], nullptr, 0); continue; }
    // -s<d> N and -t<d> N
    if (strlen(argv[i]) == 3 && i + 1 < argc) {
      int d = argv[i][2] - '0';
      if (d >= 0 && d < (int)DXA_MAX_DIMS) {
        if (argv[i][1] == 's') { sizes[d] = atoi(argv[++i]); continue; }
        if (argv[i][1] == 't') { tiles[d] = atoi(argv[++i]); tiles_set = true; continue; }
      }
    }
  }
}

void cleanup() {
  if (device) {
    if (src_buffer) vx_buffer_release(src_buffer);
    if (dst_buffer)
      vx_buffer_release(dst_buffer);
    if (stats_buffer) {
      vx_buffer_release(stats_buffer);
    }
    if (kernel)  vx_kernel_release(kernel);
    if (module_) vx_module_release(module_);
    if (queue)   vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

uint32_t grids[DXA_MAX_DIMS] = {};

// Row-major index in the array of element e of tile `tile` (as the kernel).
static uint32_t global_index(uint32_t tile, uint32_t e) {
  uint32_t coords[DXA_MAX_DIMS] = {};
  uint32_t rem = tile;
  for (uint32_t d = 0; d < ndim; ++d) {
    coords[d] = (rem % grids[d]) * tiles[d];
    rem /= grids[d];
  }
  uint32_t gidx = 0, stride = 1;
  rem = e;
  for (uint32_t d = 0; d < ndim; ++d) {
    gidx += (coords[d] + rem % tiles[d]) * stride;
    rem /= tiles[d];
    stride *= sizes[d];
  }
  return gidx;
}

static void read_buffer(void *host, vx_buffer_h buffer, uint64_t size) {
  vx_event_h read_ev = nullptr;
  RT_CHECK(vx_enqueue_read(queue, host, buffer, 0, size, 0, nullptr, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
}

int main(int argc, char* argv[]) {
  parse_args(argc, argv);
#ifndef VX_CFG_EXT_DXA_ENABLE
  if (!single || masked) {
    std::cout << "Error: the benchmark and -m need the DXA; -1 runs without it\n";
    return -1;
  }
#endif

  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

#ifdef VX_CFG_EXT_DXA_ENABLE
  uint64_t isa_flags = 0;
  RT_CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa_flags));
  if ((isa_flags & VX_ISA_EXT_DXA) == 0) {
    std::cerr << "Error: DXA ISA extension is disabled.\n";
    cleanup();
    return -1;
  }
#endif

  uint64_t num_cores = 0, num_warps = 0, num_threads = 0, socket_size = 0, line_size = 0, lmem_size = 0;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &num_cores));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));
  RT_CHECK(vx_device_query(device, VX_CAPS_SOCKET_SIZE, &socket_size));
  RT_CHECK(vx_device_query(device, VX_CAPS_CACHE_LINE_SIZE, &line_size));
  RT_CHECK(vx_device_query(device, VX_CAPS_LOCAL_MEM_SIZE, &lmem_size));

  // The benchmark's 2-D default tile: four buffers of it fit in shared memory.
  if (!single && ndim == 2 && !tiles_set) {
    while (tiles[1] > 4 && 4ull * tiles[0] * tiles[1] * sizeof(TYPE) > lmem_size) {
      tiles[1] /= 2;
    }
  }
  // -r: the outermost dimension shrinks, whole tiles, until the array fits.
  if (resident) {
    const uint32_t od = ndim - 1;
    uint64_t slice = sizeof(TYPE);
    for (uint32_t d = 0; d < od; ++d) {
      slice *= sizes[d];
    }
    uint32_t outer = uint32_t(std::min<uint64_t>(sizes[od], resident / slice));
    outer -= outer % tiles[od];
    sizes[od] = std::max(outer, tiles[od]);
  }

  // Validate sizes are divisible by tiles.
  uint32_t total_elems = 1;
  uint32_t group_size = 1;
  uint32_t total_groups = 1;
  for (uint32_t d = 0; d < ndim; ++d) {
    if (tiles[d] == 0 || sizes[d] == 0) {
      std::cout << "Error: size and tile must be > 0 for dim " << d << "\n";
      cleanup();
      return -1;
    }
    if ((sizes[d] % tiles[d]) != 0) {
      std::cout << "Error: size[" << d << "]=" << sizes[d]
                << " must be divisible by tile[" << d << "]=" << tiles[d] << "\n";
      cleanup();
      return -1;
    }
    total_elems *= sizes[d];
    group_size *= tiles[d];
    total_groups *= sizes[d] / tiles[d];
  }
  for (uint32_t d = 0; d < DXA_MAX_DIMS; ++d) {
    grids[d] = (d < ndim) ? sizes[d] / tiles[d] : 1;
  }

  std::srand(42);

#ifdef VX_CFG_EXT_DXA_ENABLE
  std::cout << "mode: DXA " << (single ? "one tile per CTA" : "benchmark") << "\n";
#else
  std::cout << "mode: LSU one tile per CTA\n";
#endif
  std::cout << "ndim: " << ndim << "\n";
  std::cout << "sizes:";
  for (uint32_t d = 0; d < ndim; ++d) std::cout << " " << sizes[d];
  std::cout << "\ntiles:";
  for (uint32_t d = 0; d < ndim; ++d) std::cout << " " << tiles[d];
  std::cout << "\ntotal_elems: " << total_elems << ", groups: " << total_groups << "\n";

  const uint32_t buf_size = total_elems * sizeof(TYPE);
  const uint32_t tile_bytes = group_size * sizeof(TYPE);


  // Launch shape and the words dst receives.
  uint32_t grid_size = total_groups;
  uint32_t block_size = group_size;
  uint32_t local_mem = (masked ? 2 : 1) * tile_bytes;
  uint32_t transfers = 0, stride = 1, nsamp = 0;
  uint64_t dst_size = (masked ? 2 : 1) * uint64_t(buf_size);
  if (!single) {
    // A warp's instructions per tile take latency-bound cycles, so every
    // warp that fits gets a CTA of its own: as many CTAs per core as warps
    // and tiles fit, then as many buffers each, up to 4, as the rest of the
    // shared memory holds. Transfers then wait queued at the DXA.
    const uint64_t array_bytes = uint64_t(total_elems) * sizeof(TYPE);
    if (total_bytes == 0) {
      total_bytes = (resident ? 16 : 1) * array_bytes;
    }
    transfers = uint32_t((total_bytes + tile_bytes - 1) / tile_bytes);
    const uint64_t tiles_per_core = lmem_size / tile_bytes;
    if (num_ctas == 0) {
      const uint64_t per_core = std::max<uint64_t>(1, tiles_per_core / std::max<uint32_t>(1, buffers));
      num_ctas = uint32_t(num_cores * std::min<uint64_t>(per_core, num_warps));
    }
    if (buffers == 0) {
      const uint64_t per_core = (num_ctas + num_cores - 1) / num_cores;
      buffers = uint32_t(std::max<uint64_t>(1, std::min<uint64_t>(4, tiles_per_core / per_core)));
    }
    num_ctas = std::min(num_ctas, transfers);
    const uint64_t ctas_per_core = (num_ctas + num_cores - 1) / num_cores;
    // one barrier per buffer, ids 0 .. buffers - 1
    if (buffers > 8 || ctas_per_core * buffers * tile_bytes > lmem_size) {
      std::cout << "Error: " << buffers << " buffers of " << tile_bytes << " bytes: each of a core's "
                << ctas_per_core << " CTAs holds 1 to 8 buffers in " << lmem_size << " bytes of shared memory\n";
      cleanup();
      return -1;
    }
    grid_size = num_ctas;
    block_size = num_threads;
    local_mem = buffers * tile_bytes;
    // One word per thread and tile, at a slot that rotates over the tile's
    // lines and the transfers; -V checks every word.
    stride = 1;
    if (!full_check) {
      stride = BENCH_LINE_ELEMS;
      while (uint64_t(stride) * num_threads < group_size) {
        stride *= 2;
      }
    }
    nsamp = (group_size + stride - 1) / stride;
    dst_size = uint64_t(num_ctas) * num_threads * sizeof(uint32_t);
    std::cout << "transfers: " << transfers << ", buffers: " << buffers << ", ctas: " << num_ctas
              << ", tile bytes: " << tile_bytes << ", array bytes: " << array_bytes
              << ", checked words per tile: " << nsamp << "\n";
  }

  RT_CHECK(vx_check_occupancy(device, block_size, local_mem));

  // Set up kernel args.
  kernel_arg.ndim = ndim;
  for (uint32_t d = 0; d < DXA_MAX_DIMS; ++d) {
    kernel_arg.sizes[d] = sizes[d];
    kernel_arg.tiles[d] = tiles[d];
    kernel_arg.grids[d] = grids[d];
  }
  kernel_arg.num_tiles = total_groups;
  kernel_arg.transfers = transfers;
  kernel_arg.buffers = buffers;
  kernel_arg.sample_stride = stride;

  // Allocate and fill source array.
  RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_READ, &src_buffer));
  RT_CHECK(vx_buffer_address(src_buffer, &kernel_arg.src_addr));

  std::vector<TYPE> h_src(total_elems);
  for (uint32_t i = 0; i < total_elems; ++i)
    h_src[i] = static_cast<TYPE>(i + 1);
  RT_CHECK(vx_enqueue_write(queue, src_buffer, 0, h_src.data(), buf_size, 0, nullptr, nullptr));

  RT_CHECK(vx_buffer_create(device, dst_size, VX_MEM_WRITE, &dst_buffer));
  RT_CHECK(vx_buffer_address(dst_buffer, &kernel_arg.dst_addr));
  const uint32_t stats_words = BENCH_HDR_WORDS + num_ctas * BENCH_CTA_WORDS;
  if (!single) {
    RT_CHECK(vx_buffer_create(device, stats_words * sizeof(uint32_t), VX_MEM_WRITE, &stats_buffer));
    RT_CHECK(vx_buffer_address(stats_buffer, &kernel_arg.stats_addr));
  }

#ifdef VX_CFG_EXT_DXA_ENABLE
  // Program DXA descriptor for N-D source tile.
  constexpr uint32_t kDescSrc = 0;

  // Compute byte strides for row-major layout.
  // stride[d] = product(sizes[0..d]) * sizeof(TYPE)
  uint32_t byte_strides[4] = {};
  uint32_t stride_acc = sizes[0] * sizeof(TYPE);
  for (uint32_t d = 0; d < 4 && d + 1 < ndim; ++d) {
    byte_strides[d] = stride_acc;
    stride_acc *= sizes[d + 1];
  }

  switch (ndim) {
  case 1:
    RT_CHECK(vortex::dxa::program_1d(device, kDescSrc, kernel_arg.src_addr,
      sizes[0], tiles[0], sizeof(TYPE)));
    break;
  case 2:
    RT_CHECK(vortex::dxa::program_2d(device, kDescSrc, kernel_arg.src_addr,
      sizes[0], sizes[1], byte_strides[0], tiles[0], tiles[1], sizeof(TYPE)));
    break;
  case 3:
    RT_CHECK(vortex::dxa::program_3d(device, kDescSrc, kernel_arg.src_addr,
      sizes[0], sizes[1], sizes[2],
      byte_strides[0], byte_strides[1],
      tiles[0], tiles[1], tiles[2], sizeof(TYPE)));
    break;
  case 4:
    RT_CHECK(vortex::dxa::program_4d(device, kDescSrc, kernel_arg.src_addr,
      sizes[0], sizes[1], sizes[2], sizes[3],
      byte_strides[0], byte_strides[1], byte_strides[2],
      tiles[0], tiles[1], tiles[2], tiles[3], sizeof(TYPE)));
    break;
  case 5:
    RT_CHECK(vortex::dxa::program_5d(device, kDescSrc, kernel_arg.src_addr,
      sizes[0], sizes[1], sizes[2], sizes[3], sizes[4],
      byte_strides[0], byte_strides[1], byte_strides[2], byte_strides[3],
      tiles[0], tiles[1], tiles[2], tiles[3], tiles[4], sizeof(TYPE)));
    break;
  }
#endif

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, masked ? "masked_k" : (single ? "main" : "bench_k"), &kernel));

  // Launch with flattened 1D grid; kernel decomposes flat group ID.
  std::cout << "start\n";
  vx_event_h launch_ev = nullptr;
  {
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &kernel_arg;
    li.args_size    = sizeof(kernel_arg);
    li.ndim         = 1;
    li.grid_dim[0]  = grid_size;
    li.block_dim[0] = block_size;
    li.lmem_size    = local_mem;
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }
  RT_CHECK(vx_event_wait_value(launch_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(launch_ev);

  int errors = 0;
  if (single) {
    // Every copied tile must equal the source.
    std::vector<TYPE> h_dst(dst_size / sizeof(TYPE));
    read_buffer(h_dst.data(), dst_buffer, dst_size);
    for (uint32_t s = 0; s < (masked ? 2u : 1u); ++s) {
      for (uint32_t i = 0; i < total_elems; ++i) {
        TYPE v = h_dst[s * total_elems + i];
        if (v != h_src[i]) {
          if (errors < 10) {
            std::cout << "error: " << (s ? "masked" : "full") << " issue, element " << i
                      << ": expected=" << h_src[i] << " actual=" << v << "\n";
          }
          ++errors;
        }
      }
    }
  } else {
    // Every thread's position-weighted sum of its checked words must equal
    // the source's.
    std::vector<uint32_t> h_sums(dst_size / sizeof(uint32_t));
    read_buffer(h_sums.data(), dst_buffer, dst_size);
    const uint32_t per = (transfers + num_ctas - 1) / num_ctas;
    for (uint32_t c = 0; c < num_ctas; ++c) {
      std::vector<uint32_t> expected(num_threads, 0);
      const uint32_t x0 = c * per;
      const uint32_t x1 = std::min(x0 + per, transfers);
      for (uint32_t x = x0; x < x1; ++x) {
        for (uint32_t k = 0; k < nsamp; ++k) {
          uint32_t e = k * stride + ((x + k) & (stride - 1));
          if (e >= group_size) {
            e = k * stride;
          }
          uint32_t word;
          memcpy(&word, &h_src[global_index(x % total_groups, e)], sizeof(word));
          expected[k % num_threads] += word * (2 * ((x - x0) * nsamp + k) + 1);
        }
      }
      for (uint32_t t = 0; t < num_threads; ++t) {
        const uint32_t actual = h_sums[c * num_threads + t];
        if (actual != expected[t]) {
          if (errors < 10) {
            std::cout << "error: CTA " << c << ", thread " << t << ": expected sum=0x" << std::hex
                      << expected[t] << " actual=0x" << actual << std::dec << "\n";
          }
          ++errors;
        }
      }
    }
    if (errors == 0) {
      std::vector<uint32_t> h_stats(stats_words);
      read_buffer(h_stats.data(), stats_buffer, stats_words * sizeof(uint32_t));
      uint64_t cycles = 0;
      for (uint32_t c = 0; c < num_ctas; ++c) {
        cycles = std::max<uint64_t>(cycles, h_stats[BENCH_HDR_WORDS + c * BENCH_CTA_WORDS]);
      }
      // CTAs spread over the cores; a socket's DXA has one memory port
      const uint64_t bytes = uint64_t(transfers) * tile_bytes;
      const uint64_t cores = std::min<uint64_t>(num_ctas, num_cores);
      const uint64_t sockets = (cores + socket_size - 1) / socket_size;
      const uint64_t workers = sockets * h_stats[0];
      const double bpc = cycles ? double(bytes) / double(cycles) : 0.0;
      // The DXA and L2 counters, one read per cluster (they are cluster-wide).
      uint64_t num_clusters = 1;
      RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CLUSTERS, &num_clusters));
      const uint64_t cores_per_cluster = (num_cores + num_clusters - 1) / num_clusters;
      // with no L2 the hit rate is 0: the RTL counts the bypassed reads
      uint64_t isa_flags = 0;
      RT_CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa_flags));
      const bool l2_en = (isa_flags & VX_ISA_EXT_L2CACHE) != 0;
      uint64_t dxa_active = 0, l2_reads = 0, l2_misses = 0;
      for (uint64_t c = 0; c < num_clusters; ++c) {
        const uint32_t rep = uint32_t(c * cores_per_cluster);
        uint64_t v = 0;
        RT_CHECK(vx_device_mpm_query(device, VX_DCR_MPM_CLASS_DXA, VX_CSR_MPM_DXA_ACTIVE, rep, &v));
        dxa_active += v;
        if (l2_en) {
          RT_CHECK(vx_device_mpm_query(device, VX_DCR_MPM_CLASS_L2CACHE, VX_CSR_MPM_L2CACHE_READS, rep, &v));
          l2_reads += v;
          RT_CHECK(vx_device_mpm_query(device, VX_DCR_MPM_CLASS_L2CACHE, VX_CSR_MPM_L2CACHE_MISS_R, rep, &v));
          l2_misses += v;
        }
      }
      const double active = (cycles && workers) ? double(dxa_active) / double(cycles * workers) : 0.0;
      const double l2_hit = l2_reads ? 1.0 - double(l2_misses) / double(l2_reads) : 0.0;
      printf("DXA-BENCH: bytes=%" PRIu64 " cycles=%" PRIu64 " ctas=%u cores=%" PRIu64 " sockets=%" PRIu64
             " workers=%" PRIu64 " contexts=%u buffers=%u tile_bytes=%u bytes_per_cycle=%.3f"
             " per_core=%.3f per_worker=%.3f peak_frac=%.3f dxa_active=%.3f l2_hit=%.3f\n",
             bytes, cycles, num_ctas, cores, sockets, workers, h_stats[1], buffers, tile_bytes, bpc,
             bpc / double(cores), bpc / double(workers), bpc / double(line_size * sockets), active, l2_hit);
    }
  }
  if (errors != 0) {
    std::cout << "FAILED (" << errors << " errors)\n";
    cleanup();
    return 1;
  }

  std::cout << "PASSED\n";

  cleanup();
  return 0;
}
