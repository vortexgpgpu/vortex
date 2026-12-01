// Primitive-order merge test: the fragment-ordering skip (VX_frag_order).
//
// L layers, each ONE triangle covering the whole target, drawn in one RASTER
// pass, so every pixel gets L fragments -- one per layer, in L different warps,
// launched in layer order. The kernel merges each fragment with an
// order-sensitive read-modify-write of its pixel's word, bracketed by
// vx_frag_order_wait/release (kernel.cpp), and the host checks every word
// against the fold of the layers in order: one pair of fragments merged out of
// order anywhere changes a word.
//
// The target holds two warps' worth of quads per layer (unless -w/-h say
// otherwise), so a core has several layers in flight at once -- the case
// ordering exists for -- while the two warps of one layer share no pixel: their
// waits are legal to skip, and -S requires that the hardware skipped some
// (the core MPM counter VX_CSR_MPM_FRAG_SKIPS, summed over cores; an rtlsim
// build needs PERF_ENABLE, i.e. blackbox --perf=1).
//
// Known-bad controls (both must FAIL): a build with VX_CFG_FRAG_ORDER_MODE=2
// (no ordering) gives wrong words; MODE=0 (strict launch order, never skips)
// fails -S.

#include <iostream>
#include <vector>
#include <unistd.h>
#include <cstring>
#include <unordered_map>
#include <vortex2.h>
#include <graphics.h>
#include "common.h"

using namespace vortex;

#define RT_CHECK(_expr)                                         \
   do {                                                         \
     int _ret = _expr;                                          \
     if (0 == _ret)                                             \
       break;                                                   \
     printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);   \
     cleanup();                                                 \
     exit(-1);                                                  \
   } while (false)

static constexpr bool ff_raster = (VX_CFG_EXT_RASTER_ENABLED != 0);
static constexpr bool ff_om     = (VX_CFG_EXT_OM_ENABLED != 0);

const char* kernel_file = "kernel.vxbin";
uint32_t dst_width   = 0;     // 0: two warps' worth of quads per layer
uint32_t dst_height  = 0;
uint32_t num_layers  = 8;
uint32_t spin        = 256;
bool     expect_skip = false;

vx_device_h device      = nullptr;
vx_queue_h  queue       = nullptr;
vx_module_h module_     = nullptr;
vx_kernel_h kernel      = nullptr;
vx_buffer_h chain_buffer= nullptr;
vx_buffer_h tile_buffer = nullptr;
vx_buffer_h prim_buffer = nullptr;
vx_buffer_h arg_buffer  = nullptr;

static void show_usage() {
  std::cout << "Vortex primitive-order merge test." << std::endl;
  std::cout << "Usage: [-w width] [-h height] [-L layers] [-n spin] [-S]" << std::endl;
  std::cout << "  -S: require that some FRAG_WAIT skipped an older non-overlapping warp" << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "w:h:L:n:S?")) != -1) {
    switch (c) {
    case 'w': dst_width = std::atoi(optarg); break;
    case 'h': dst_height = std::atoi(optarg); break;
    case 'L': num_layers = std::atoi(optarg); break;
    case 'n': spin = std::atoi(optarg); break;
    case 'S': expect_skip = true; break;
    case '?': show_usage(); exit(0);
    default:  show_usage(); exit(-1);
    }
  }
}

void cleanup() {
  if (chain_buffer) vx_buffer_release(chain_buffer);
  if (tile_buffer)  vx_buffer_release(tile_buffer);
  if (prim_buffer)  vx_buffer_release(prim_buffer);
  if (arg_buffer)   vx_buffer_release(arg_buffer);
  if (kernel)  vx_kernel_release(kernel);
  if (module_) vx_module_release(module_);
  if (queue)   vx_queue_release(queue);
  if (device) {
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

static void dcr_write(uint32_t addr, uint32_t value) {
  RT_CHECK(vx_enqueue_dcr_write(queue, addr, value, 0, nullptr, nullptr));
}

int main(int argc, char *argv[]) {
  parse_args(argc, argv);
  if (!ff_raster) {
    std::cout << "Error: this test orders rasterizer-launched fragments; the build has no RASTER unit!" << std::endl;
    return 1;
  }

  std::cout << "open device connection" << std::endl;
  RT_CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t isa_flags, num_cores, num_warps, num_threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa_flags));
  if (0 == (isa_flags & VX_ISA_EXT_RASTER)) {
    std::cout << "RASTER ISA extension is needed!" << std::endl;
    cleanup();
    return 1;
  }
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &num_cores));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));

  // Two full warps of quads per layer: a warp packs num_threads/4 quads and
  // flushes when a quad repeats a position, so each layer is exactly two
  // disjoint warps and the next layer's warps overlap them one for one.
  if (dst_width == 0 || dst_height == 0) {
    uint32_t quads = 2 * std::max<uint32_t>(1, (uint32_t)num_threads / 4);
    uint32_t qw = std::min<uint32_t>(4, quads);
    dst_width  = 2 * qw;
    dst_height = 2 * (quads / qw);
  }
  std::cout << "device: " << num_cores << " cores, " << num_warps << " warps, "
            << num_threads << " threads; target " << dst_width << "x" << dst_height
            << ", " << num_layers << " layers, spin " << spin << std::endl;

  // One triangle per layer whose interior holds the whole viewport: (-1,-1),
  // (3,-1), (-1,3) in clip space. pid == layer: Binning keeps input order and
  // drops nothing here.
  std::unordered_map<uint32_t, graphics::vertex_t> verts;
  std::vector<graphics::primitive_t> prims;
  const float corner[3][2] = { {-1.0f, -1.0f}, {3.0f, -1.0f}, {-1.0f, 3.0f} };
  for (uint32_t l = 0; l < num_layers; ++l) {
    for (uint32_t k = 0; k < 3; ++k) {
      graphics::vertex_t v{};
      v.pos[0] = corner[k][0]; v.pos[1] = corner[k][1];
      v.pos[2] = 0.5f;         v.pos[3] = 1.0f;
      v.color[0] = v.color[1] = v.color[2] = v.color[3] = 1.0f;
      verts[3 * l + k] = v;
    }
    prims.push_back({3 * l, 3 * l + 1, 3 * l + 2});
  }
  std::vector<uint8_t> tilebuf, primbuf;
  uint32_t num_tiles = graphics::Binning(tilebuf, primbuf, verts, prims, dst_width, dst_height,
                                         0.0f, 1.0f, VX_CFG_RASTER_BIN_LOG_SIZE);
  uint32_t num_prims = primbuf.size() / sizeof(graphics::rast_prim_t);
  if (num_tiles == 0 || num_prims != num_layers) {
    std::cout << "Error: binning produced " << num_tiles << " bins and " << num_prims
              << " primitives for " << num_layers << " layers" << std::endl;
    cleanup();
    return 1;
  }

  uint64_t tile_addr, prim_addr, chain_addr, arg_addr;
  RT_CHECK(vx_buffer_create(device, tilebuf.size(), VX_MEM_READ, &tile_buffer));
  RT_CHECK(vx_buffer_address(tile_buffer, &tile_addr));
  RT_CHECK(vx_buffer_create(device, primbuf.size(), VX_MEM_READ, &prim_buffer));
  RT_CHECK(vx_buffer_address(prim_buffer, &prim_addr));
  RT_CHECK(vx_enqueue_write(queue, tile_buffer, 0, tilebuf.data(), tilebuf.size(), 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, prim_buffer, 0, primbuf.data(), primbuf.size(), 0, nullptr, nullptr));

  const uint32_t num_pixels = dst_width * dst_height;
  std::vector<uint32_t> chain(num_pixels);
  for (uint32_t y = 0; y < dst_height; ++y)
    for (uint32_t x = 0; x < dst_width; ++x)
      chain[y * dst_width + x] = chain_seed(x, y);
  RT_CHECK(vx_buffer_create(device, num_pixels * 4, VX_MEM_READ_WRITE, &chain_buffer));
  RT_CHECK(vx_buffer_address(chain_buffer, &chain_addr));
  {
    vx_event_h ev = nullptr;
    RT_CHECK(vx_enqueue_write(queue, chain_buffer, 0, chain.data(), num_pixels * 4, 0, nullptr, &ev));
    RT_CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(ev);
  }

  kernel_arg_t karg = {};
  karg.chain_addr = chain_addr;
  karg.width      = dst_width;
  karg.spin       = spin;
  RT_CHECK(vx_buffer_create(device, sizeof(karg), VX_MEM_READ, &arg_buffer));
  RT_CHECK(vx_buffer_address(arg_buffer, &arg_addr));
  RT_CHECK(vx_enqueue_write(queue, arg_buffer, 0, &karg, sizeof(karg), 0, nullptr, nullptr));

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  dcr_write(VX_DCR_RASTER_TBUF_ADDR,   tile_addr / 64);
  dcr_write(VX_DCR_RASTER_TILE_COUNT,  num_tiles);
  dcr_write(VX_DCR_RASTER_PBUF_ADDR,   prim_addr / 64);
  dcr_write(VX_DCR_RASTER_PBUF_STRIDE, sizeof(graphics::rast_prim_t));
  dcr_write(VX_DCR_RASTER_SCISSOR_X, (dst_width << 16) | 0);
  dcr_write(VX_DCR_RASTER_SCISSOR_Y, (dst_height << 16) | 0);
  if (ff_om) {
    dcr_write(VX_DCR_OM_EARLYZ_SAFE, 0);   // no depth: early-Z must not cull
  }
  uint64_t frag_entry = 0;
  RT_CHECK(vx_kernel_address(kernel, &frag_entry));
  dcr_write(VX_DCR_RASTER_FRAG_ENTRY_LO, (uint32_t)(frag_entry & 0xffffffff));
  dcr_write(VX_DCR_RASTER_FRAG_ENTRY_HI, (uint32_t)(frag_entry >> 32));
  dcr_write(VX_DCR_RASTER_FRAG_PARAM_LO, (uint32_t)(arg_addr & 0xffffffff));
  dcr_write(VX_DCR_RASTER_FRAG_PARAM_HI, (uint32_t)(arg_addr >> 32));

  // Grid-less kick: the armed raster work distributor launches the fragment
  // warps and keeps the run alive until it drains.
  std::cout << "start device" << std::endl;
  {
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &karg;
    li.args_size    = sizeof(karg);
    li.ndim         = 1;
    li.grid_dim[0]  = 0;
    li.block_dim[0] = (uint32_t)(num_threads * num_warps);
    vx_event_h ev = nullptr;
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &ev));
    RT_CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(ev);
  }

  std::vector<uint32_t> result(num_pixels);
  {
    vx_event_h ev = nullptr;
    RT_CHECK(vx_enqueue_read(queue, result.data(), chain_buffer, 0, num_pixels * 4, 0, nullptr, &ev));
    RT_CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(ev);
  }

  uint32_t errors = 0;
  for (uint32_t y = 0; y < dst_height; ++y) {
    for (uint32_t x = 0; x < dst_width; ++x) {
      uint32_t want = chain_seed(x, y);
      for (uint32_t l = 0; l < num_layers; ++l)
        want = chain_step(want, l);
      uint32_t got = result[y * dst_width + x];
      if (got != want) {
        if (errors < 8)
          printf("*** pixel (%u,%u): 0x%08x, expected 0x%08x\n", x, y, got, want);
        ++errors;
      }
    }
  }

  uint64_t waits = 0, skips = 0;
  for (uint32_t c = 0; c < num_cores; ++c) {
    uint64_t w = 0, s = 0;
    RT_CHECK(vx_device_mpm_query(device, VX_DCR_MPM_CLASS_CORE, VX_CSR_MPM_FRAG_WAITS, c, &w));
    RT_CHECK(vx_device_mpm_query(device, VX_DCR_MPM_CLASS_CORE, VX_CSR_MPM_FRAG_SKIPS, c, &s));
    waits += w;
    skips += s;
  }
  printf("frag_order: waits=%lu skips=%lu, %u/%u pixels exact\n",
         (unsigned long)waits, (unsigned long)skips, num_pixels - errors, num_pixels);

  cleanup();

  if (errors != 0) {
    std::cout << "FAILED! " << errors << " pixels merged out of primitive order." << std::endl;
    return 1;
  }
  if (expect_skip && skips == 0) {
    std::cout << "FAILED! no FRAG_WAIT skipped a non-overlapping older warp (waits="
              << waits << "); on rtlsim the counters need --perf." << std::endl;
    return 1;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
