// Host driver for dxa_copy_mcast — intra-core multicast.
//
// num_recv = min(VX_CFG_NUM_WARPS, 32) single-warp CTAs
// co-resident on one core, each receiving the same tile via DXA multicast.

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <unistd.h>
#include <vector>

#include <VX_types.h>
#include <vortex.h>
#include <dxa.h>

#include "common.h"

// A DXA multicast group spans at most 32 CTAs (its receiver mask is 32 bits).
constexpr uint32_t kDxaMcastMaxCtas = 32;

#define RT_CHECK(_expr)                                         \
  do {                                                          \
    int _ret = _expr;                                           \
    if (0 == _ret) break;                                       \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);   \
    cleanup();                                                  \
    exit(-1);                                                   \
  } while (false)

static const char* kernel_file = "kernel.vxbin";
static uint32_t    tile_rows   = 16;
static uint32_t    tile_cols   = 4;
static uint32_t    src_rows    = 16;
static uint32_t    src_cols    = 16;
static uint32_t    mode        = 0;

static vx_device_h device     = nullptr;
static vx_buffer_h src_buffer = nullptr;
static vx_buffer_h dst_buffer = nullptr;
static vx_queue_h  queue      = nullptr;
static vx_module_h module_    = nullptr;
static vx_kernel_h kernel     = nullptr;
static kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Usage: [-k kernel] [-r src_rows] [-c src_cols] "
               "[-R tile_rows] [-C tile_cols] [-m mode 0..3] [-h]\n";
}

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "r:c:R:C:k:m:h")) != -1) {
    switch (c) {
      case 'r': src_rows  = atoi(optarg); break;
      case 'c': src_cols  = atoi(optarg); break;
      case 'R': tile_rows = atoi(optarg); break;
      case 'C': tile_cols = atoi(optarg); break;
      case 'k': kernel_file = optarg; break;
      case 'm': mode = atoi(optarg); break;
      case 'h': show_usage(); exit(0);
      default:  show_usage(); exit(-1);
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
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

int main(int argc, char* argv[]) {
  parse_args(argc, argv);
  std::srand(42);

  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t isa_flags = 0;
  RT_CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa_flags));
  if ((isa_flags & VX_ISA_EXT_DXA) == 0) {
    std::cerr << "Error: DXA ISA extension is disabled in runtime CONFIGS.\n";
    cleanup();
    return -1;
  }

  // Single-warp CTAs: block = (tile_cols, 1) so each CTA uses exactly one
  // warp. num_recv = NUM_WARPS, capped at one multicast group, so all receivers
  // fit co-resident on one core.
  uint64_t num_warps = 0, num_threads = 0;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));

  if (tile_cols != (uint32_t)num_threads) {
    std::cout << "Error: tile_cols (" << tile_cols
              << ") must equal VX_CFG_NUM_THREADS (" << num_threads
              << ") for single-warp CTAs\n";
    cleanup();
    return -1;
  }

  const uint32_t num_recv   = std::min<uint32_t>((uint32_t)num_warps, kDxaMcastMaxCtas);
  const uint32_t tile_elems = tile_rows * tile_cols;
  const uint32_t local_mem  = tile_elems * sizeof(TYPE);
  const uint32_t src_elems  = src_rows * src_cols;
  const uint32_t src_bytes  = src_elems * sizeof(TYPE);
  const uint32_t dst_bytes  = num_recv * tile_elems * sizeof(TYPE);

  std::cout << "dxa_copy_mcast (intra-core multicast)\n";
  std::cout << "  source: " << src_rows << " x " << src_cols
            << ", tile: " << tile_rows << " x " << tile_cols << "\n";
  if (mode > 3 || (mode != 0 && num_recv < 3)) {
    std::cout << "Error: mode " << mode << " needs mode<=3 and >=3 receivers\n";
    return -1;
  }
  std::cout << "  mode=" << mode << ", issuer=" << mc_issuer(mode, num_recv)
            << ", mask=0x" << std::hex << mc_mask(mode, num_recv) << std::dec << "\n";
  std::cout << "  block=" << tile_cols << "x1 (single warp), grid="
            << num_recv << "x1, num_recv=" << num_recv << "\n";
  std::cout << "  local_mem=" << local_mem << " bytes\n";

  RT_CHECK(vx_check_occupancy(device, tile_cols, local_mem));

  RT_CHECK(vx_buffer_create(device, src_bytes, VX_MEM_READ,  &src_buffer));
  RT_CHECK(vx_buffer_address(src_buffer, &kernel_arg.src_addr));
  RT_CHECK(vx_buffer_create(device, dst_bytes, VX_MEM_WRITE, &dst_buffer));
  RT_CHECK(vx_buffer_address(dst_buffer, &kernel_arg.dst_addr));

  // Distinctive source pattern (linear index + 1).
  std::vector<TYPE> h_src(src_elems);
  for (uint32_t i = 0; i < src_elems; ++i)
    h_src[i] = static_cast<TYPE>(i + 1);
  RT_CHECK(vx_enqueue_write(queue, src_buffer, 0, h_src.data(), src_bytes, 0, nullptr, nullptr));

  // Program DXA descriptor for the tile.
  constexpr uint32_t kDescSrc = 0;
  RT_CHECK(vortex::dxa::program_2d(device, kDescSrc, kernel_arg.src_addr,
    /*size0=*/src_cols, /*size1=*/src_rows,
    /*stride0_bytes=*/src_cols * sizeof(TYPE),
    /*tile0=*/tile_cols, /*tile1=*/tile_rows,
    /*elem_bytes=*/sizeof(TYPE)));
  // Multicast stride = local_mem (per-CTA SMEM size). Dispatcher allocates
  // sequential LMEM regions so receiver k's region starts at k*local_mem.
  RT_CHECK(vortex::dxa::set_multicast(device, kDescSrc, local_mem));

  kernel_arg.tile_rows      = tile_rows;
  kernel_arg.tile_cols      = tile_cols;
  kernel_arg.src_row_stride = src_cols;
  kernel_arg.num_recv       = num_recv;
  kernel_arg.mode           = mode;

  uint32_t grid_dim[2]  = { num_recv, 1 };
  uint32_t block_dim[2] = { tile_cols, 1 };

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  // Host result buffer — must outlive the async read enqueued below.
  std::vector<TYPE> h_dst(num_recv * tile_elems, 0);

  std::cout << "start\n";
  vx_event_h launch_ev = nullptr;
  {
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &kernel_arg;
    li.args_size    = sizeof(kernel_arg);
    li.ndim         = 2;
    li.grid_dim[0]  = grid_dim[0];
    li.grid_dim[1]  = grid_dim[1];
    li.block_dim[0] = block_dim[0];
    li.block_dim[1] = block_dim[1];
    li.lmem_size    = local_mem;
    // Multicast group: all num_recv receiver CTAs share one B tile and must be
    // co-resident on one core in contiguous CTA slots. The grid is num_recv×1,
    // so the group spans the X axis. Without this, cluster_size defaults to 1,
    // get_cluster_rank() is 0 for every CTA, and every CTA (not just rank-0)
    // fires the multicast — over-releasing receivers' event barriers and
    // walking the barrier-id space past its bounds.
    li.cluster_dim[0] = num_recv;
    li.cluster_dim[1] = 1;
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }

  // Verify each receiver got the same tile.
  vx_event_h read_ev = nullptr;
  RT_CHECK(vx_enqueue_read(queue, h_dst.data(), dst_buffer, 0, dst_bytes, 1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  int errors = 0;
  for (uint32_t rcv = 0; rcv < num_recv; ++rcv) {
    for (uint32_t r = 0; r < tile_rows; ++r) {
      for (uint32_t c = 0; c < tile_cols; ++c) {
        bool receives = (mc_mask(mode, num_recv) >> rcv) & 1u;
        TYPE expected = receives ? h_src[r * src_cols + c] : MC_SENTINEL;
        TYPE actual   = h_dst[rcv * tile_elems + r * tile_cols + c];
        if (expected != actual) {
          if (errors < 20)
            printf("*** error: recv=%u [r=%u,c=%u] expected=%f actual=%f\n",
                   rcv, r, c, (float)expected, (float)actual);
          ++errors;
        }
      }
    }
  }

  cleanup();
  if (errors) {
    std::cout << "FAILED (" << errors << " errors)\n";
    return errors != 0;
  }
  std::cout << "PASSED\n";
  return 0;
}
