// Descriptor-mode TEX latch test (host): HANDLES 1x1 A8R8G8B8 textures of
// distinct colours, each named by a texstate (gfx_sw_texstate_t, canonical
// layout index 3) packed 312 bytes apart so handle[3] alternates; one warp per
// block over every warp of every core. Pass: every (thread, trip) returns the
// colour of handles[(wid * 5 + trip) % HANDLES], bit-exact.
#include <iostream>
#include <cstring>
#include <vector>
#include <vortex2.h>
#include <VX_types.h>
#include "gfx_sw_abi.h"
#include "common.h"

#define RT_CHECK(_expr)                                         \
  do {                                                          \
    int _ret = _expr;                                           \
    if (0 == _ret) break;                                       \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);    \
    cleanup();                                                  \
    exit(-1);                                                   \
  } while (false)

static const char* kernel_file = "kernel.vxbin";
static vx_device_h device = nullptr;
static vx_queue_h queue = nullptr;
static vx_buffer_h tex_buf = nullptr, ts_buf = nullptr, h_buf = nullptr, dst_buf = nullptr, wid_buf = nullptr;
static vx_module_h module_ = nullptr;
static vx_kernel_h kernel = nullptr;

static void cleanup() {
  for (auto b : {tex_buf, ts_buf, h_buf, dst_buf, wid_buf}) if (b) vx_buffer_release(b);
  if (kernel) vx_kernel_release(kernel);
  if (module_) vx_module_release(module_);
  if (queue) vx_queue_release(queue);
  if (device) vx_device_release(device);
}

int main() {
  RT_CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));
  uint64_t isa = 0, num_cores, num_warps, num_threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa));
  if (!((isa >> (32 + 22)) & 1)) { std::cout << "descriptor-mode TEX absent (misa bit 54): FAILED" << std::endl; cleanup(); return 1; }
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &num_cores));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));
  const uint32_t nthreads = (uint32_t)(num_cores * num_warps * num_threads);

  // the textures: one 64-byte-aligned 1x1 texel each
  std::vector<uint32_t> texels(HANDLES * 16, 0), colour(HANDLES);
  for (uint32_t i = 0; i < HANDLES; ++i) {
    colour[i] = 0xff000000u | (i * 0x0f0d0bu + 0x102030u);
    texels[i * 16] = colour[i];
  }
  RT_CHECK(vx_buffer_create(device, texels.size() * 4, VX_MEM_READ, &tex_buf));
  uint64_t tex_addr; RT_CHECK(vx_buffer_address(tex_buf, &tex_addr));

  const uint32_t stride = (uint32_t)sizeof(gfx_sw_texstate_t);
  std::vector<uint8_t> ts(HANDLES * stride + 16, 0);
  RT_CHECK(vx_buffer_create(device, ts.size(), VX_MEM_READ, &ts_buf));
  uint64_t ts_addr; RT_CHECK(vx_buffer_address(ts_buf, &ts_addr));
  std::vector<uint32_t> handles(HANDLES);
  for (uint32_t i = 0; i < HANDLES; ++i) {
    gfx_sw_texstate_t t;
    std::memset(&t, 0, sizeof t);
    t.base = tex_addr + i * 64;
    t.format = VX_TEX_FORMAT_A8R8G8B8;
    t.filter = GFX_SW_TEX_FILTER_HW_DESC | (3u << GFX_SW_TEX_FILTER_HW_LAYOUT_SHIFT);
    t.width = 1; t.height = 1; t.levels = 1;
    std::memcpy(ts.data() + i * stride, &t, sizeof t);
    handles[i] = (uint32_t)(ts_addr + i * stride);
  }
  RT_CHECK(vx_buffer_create(device, HANDLES * 4, VX_MEM_READ, &h_buf));
  RT_CHECK(vx_buffer_create(device, nthreads * TRIPS * 4, VX_MEM_WRITE, &dst_buf));
  RT_CHECK(vx_buffer_create(device, nthreads * 4, VX_MEM_WRITE, &wid_buf));
  kernel_arg_t arg = {};
  RT_CHECK(vx_buffer_address(h_buf, &arg.handles_addr));
  RT_CHECK(vx_buffer_address(dst_buf, &arg.dst_addr));
  RT_CHECK(vx_buffer_address(wid_buf, &arg.wid_addr));
  RT_CHECK(vx_enqueue_write(queue, tex_buf, 0, texels.data(), texels.size() * 4, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, ts_buf, 0, ts.data(), ts.size(), 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, h_buf, 0, handles.data(), HANDLES * 4, 0, nullptr, nullptr));
  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  vx_event_h launch_ev = nullptr, read_ev = nullptr, read2_ev = nullptr;
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel = kernel;
  li.args_host = &arg;
  li.args_size = sizeof(arg);
  li.ndim = 1;
  li.grid_dim[0] = (uint32_t)(num_cores * num_warps);
  li.block_dim[0] = (uint32_t)num_threads;
  RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  std::vector<uint32_t> dst(nthreads * TRIPS), wid(nthreads);
  RT_CHECK(vx_enqueue_read(queue, dst.data(), dst_buf, 0, dst.size() * 4, 1, &launch_ev, &read_ev));
  RT_CHECK(vx_enqueue_read(queue, wid.data(), wid_buf, 0, wid.size() * 4, 1, &read_ev, &read2_ev));
  RT_CHECK(vx_event_wait_value(read2_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read2_ev); vx_event_release(read_ev); vx_event_release(launch_ev);

  int errors = 0;
  std::vector<bool> seen(num_warps, false);
  for (uint32_t g = 0; g < nthreads; ++g) {
    if (wid[g] < num_warps) seen[wid[g]] = true;
    for (uint32_t t = 0; t < TRIPS; ++t) {
      const uint32_t want = colour[(wid[g] * 5 + t) % HANDLES];
      if (dst[g * TRIPS + t] != want) {
        if (errors < 10) printf("*** thread %u (warp %u) trip %u: 0x%08x, want 0x%08x\n", g, wid[g], t, dst[g * TRIPS + t], want);
        ++errors;
      }
    }
  }
  uint32_t nseen = 0;
  for (bool s : seen) nseen += s;
  std::cout << "tex_desc_csr: " << nthreads << " threads, " << nseen << "/" << num_warps << " warps, " << TRIPS << " trips" << std::endl;
  vx_device_dump_perf(device, stdout);
  cleanup();
  if (errors) { std::cout << "FAILED " << errors << " texels" << std::endl; return 1; }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
