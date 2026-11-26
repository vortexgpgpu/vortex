#include <iostream>
#include <unistd.h>
#include <string.h>
#include <vector>
#include <vortex2.h>
#include <VX_types.h>
#include "common.h"

#define RT_CHECK(_expr)                                         \
   do {                                                         \
     int _ret = _expr;                                          \
     if (0 == _ret)                                             \
       break;                                                   \
     printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);   \
     cleanup();                                                 \
     exit(-1);                                                  \
   } while (false)

///////////////////////////////////////////////////////////////////////////////

// Status polls allowed while waiting for a flip or for frames to pass.
static const int MAX_POLLS = 200000;

static const uint32_t BORDER_RGB = 0x203040;

const char* kernel_file = "kernel.vxbin";
uint32_t width  = 64;
uint32_t height = 32;

vx_device_h device = nullptr;
vx_queue_h  queue = nullptr;
vx_buffer_h fb_a = nullptr;
vx_buffer_h fb_b = nullptr;
vx_buffer_h fb_c = nullptr;
vx_buffer_h vblank_buffer = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel = nullptr;
vx_swapchain_h swapchain = nullptr;
bool display_on = false;

static void show_usage() {
   std::cout << "Vortex Display Test." << std::endl;
   std::cout << "Usage: [-k: kernel] [-w width] [-h height]" << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "k:w:h:")) != -1) {
    switch (c) {
    case 'k':
      kernel_file = optarg;
      break;
    case 'w':
      width = atoi(optarg);
      break;
    case 'h':
      height = atoi(optarg);
      break;
    default:
      show_usage();
      exit(-1);
    }
  }
  if (width == 0 || height == 0) {
    show_usage();
    exit(-1);
  }
}

void cleanup() {
  if (device) {
    if (swapchain) {
      vx_swapchain_release(swapchain);
    }
    if (display_on) {
      // Stop the scanout and its vblank writes before freeing their buffers.
      vx_display_set_mode(queue, nullptr, VX_DISPLAY_FORMAT_XRGB8888, 0, nullptr, nullptr);
      vx_enqueue_dcr_write(queue, VX_DCR_DISP_VBLANK_ADDR0, 0, 0, nullptr, nullptr);
      vx_enqueue_dcr_write(queue, VX_DCR_DISP_VBLANK_ADDR1, 0, 0, nullptr, nullptr);
      vx_queue_finish(queue, VX_TIMEOUT_INFINITE);
    }
    if (fb_a) {
      vx_buffer_release(fb_a);
    }
    if (fb_b) {
      vx_buffer_release(fb_b);
    }
    if (fb_c) {
      vx_buffer_release(fb_c);
    }
    if (vblank_buffer) {
      vx_buffer_release(vblank_buffer);
    }
    if (kernel) {
      vx_kernel_release(kernel);
    }
    if (module_) {
      vx_module_release(module_);
    }
    if (queue) {
      vx_queue_release(queue);
    }
    vx_device_release(device);
  }
}

static uint32_t round_up(uint32_t value, uint32_t align) {
  return (value + align - 1) / align * align;
}

static int check_status(const vx_display_status_t& st) {
  if (st.underflow != 0) {
    printf("*** error: underflow=%u\n", st.underflow);
    return 1;
  }
  return 0;
}

// Poll the status until the frame at `addr` (0 = none) has been scanned
// whole at least twice, then compare the reported CRC with `expected`.
static int wait_and_check(const char* name, uint64_t addr, uint32_t expected,
                          vx_display_status_t* out) {
  vx_display_status_t st = {};
  int polls = 0;
  for (; polls < MAX_POLLS; ++polls) {
    RT_CHECK(vx_display_get_status(queue, &st));
    if (st.active_addr == addr) {
      break;
    }
  }
  if (polls == MAX_POLLS) {
    printf("*** error: %s: scanout stuck at 0x%lx (frame %u)\n",
           name, (unsigned long)st.active_addr, st.frame_count);
    return 1;
  }
  const uint32_t first = st.frame_count;
  for (polls = 0; polls < MAX_POLLS; ++polls) {
    RT_CHECK(vx_display_get_status(queue, &st));
    if (st.frame_count >= first + 2) {
      break;
    }
  }
  if (polls == MAX_POLLS) {
    printf("*** error: %s: frame count stuck at %u\n", name, st.frame_count);
    return 1;
  }
  int errors = check_status(st);
  if (st.active_addr != addr) {
    printf("*** error: %s: active=0x%lx, expected=0x%lx\n",
           name, (unsigned long)st.active_addr, (unsigned long)addr);
    ++errors;
  }
  if (st.crc != expected) {
    printf("*** error: %s: crc=0x%08x, expected=0x%08x\n", name, st.crc, expected);
    ++errors;
  }
  printf("%s: frame=%u crc=0x%08x\n", name, st.frame_count, st.crc);
  *out = st;
  return errors;
}

static uint32_t read_dcr(uint32_t addr) {
  uint32_t value = 0;
  vx_event_h ev = nullptr;
  RT_CHECK(vx_enqueue_dcr_read(queue, addr, &value, 0, nullptr, &ev));
  RT_CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(ev);
  return value;
}

// IRQ_STATUS[0] is set at every vblank, read back through the DCRs and
// cleared by writing 1; IRQ_MASK reads back what was written.
static int check_irq(const vx_display_mode_t& mode) {
  int errors = 0;
  if ((read_dcr(VX_DCR_DISP_IRQ_STATUS) & 1) == 0) {
    printf("*** error: no vblank pending after frames were shown\n");
    ++errors;
  }
  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_DISP_IRQ_MASK, 1, 0, nullptr, nullptr));
  if (read_dcr(VX_DCR_DISP_IRQ_MASK) != 1) {
    printf("*** error: IRQ_MASK does not read back\n");
    ++errors;
  }
  // With the output off no vblank can set the bit again behind the clear.
  RT_CHECK(vx_display_set_mode(queue, nullptr, VX_DISPLAY_FORMAT_XRGB8888, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_DISP_IRQ_STATUS, 0, 0, nullptr, nullptr));
  if ((read_dcr(VX_DCR_DISP_IRQ_STATUS) & 1) == 0) {
    printf("*** error: writing 0 cleared IRQ_STATUS\n");
    ++errors;
  }
  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_DISP_IRQ_STATUS, 1, 0, nullptr, nullptr));
  if ((read_dcr(VX_DCR_DISP_IRQ_STATUS) & 1) != 0) {
    printf("*** error: writing 1 did not clear IRQ_STATUS\n");
    ++errors;
  }
  // Enabling the output is itself a vblank.
  RT_CHECK(vx_display_set_mode(queue, &mode, VX_DISPLAY_FORMAT_XRGB8888, 0, nullptr, nullptr));
  if ((read_dcr(VX_DCR_DISP_IRQ_STATUS) & 1) == 0) {
    printf("*** error: no vblank pending after the output was enabled\n");
    ++errors;
  }
  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_DISP_IRQ_STATUS, 1, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_DISP_IRQ_MASK, 0, 0, nullptr, nullptr));
  printf("irq: status set at vblank, cleared by writing 1\n");
  return errors;
}

// A frame's pattern, distinct for every frame number.
static std::vector<uint8_t> frame_pattern(uint32_t frame, uint32_t pitch) {
  std::vector<uint8_t> img(size_t(pitch) * height, 0);
  for (uint32_t y = 0; y < height; ++y) {
    for (uint32_t x = 0; x < width; ++x) {
      const uint32_t p = ((frame * 53 + 17) << 16) | (((x * 5 + frame * 29) & 0xFF) << 8)
                       | ((y * 7 + frame * 3) & 0xFF);
      memcpy(&img[size_t(y) * pitch + 4 * x], &p, 4);
    }
  }
  return img;
}

// Report a presented frame's CRC in the form of the checks' lines, so a
// checker of the video output knows every frame that may appear, in present
// order.
static void report_present(const char* name, uint32_t n, uint32_t frame_count,
                           const std::vector<uint8_t>& image, uint32_t pitch) {
  printf("%s %u: frame=%u crc=0x%08x\n", name, n, frame_count,
         vx_display_crc(image.data(), width, height, pitch, VX_DISPLAY_FORMAT_XRGB8888));
}

struct Chain {
  std::vector<vx_buffer_h> images;
  std::vector<uint64_t>    addrs;
  uint32_t                 pitch = 0;
};

static Chain create_chain(const vx_display_mode_t& mode, vx_present_mode_e present_mode,
                          uint32_t image_count) {
  vx_swapchain_info_t info = {};
  info.image_count  = image_count;
  info.format       = VX_DISPLAY_FORMAT_XRGB8888;
  info.present_mode = present_mode;
  info.mode         = &mode;
  RT_CHECK(vx_swapchain_create(queue, &info, &swapchain));
  Chain chain;
  uint32_t count = 0;
  RT_CHECK(vx_swapchain_get_images(swapchain, &count, nullptr, nullptr));
  chain.images.resize(count);
  RT_CHECK(vx_swapchain_get_images(swapchain, &count, chain.images.data(), &chain.pitch));
  for (auto image : chain.images) {
    uint64_t addr = 0;
    RT_CHECK(vx_buffer_address(image, &addr));
    chain.addrs.push_back(addr);
  }
  return chain;
}

// Acquire the next image and check it is not on screen once the acquire
// event has signalled; it cannot return there before it is presented.
static int acquire_checked(const Chain& chain, uint32_t* index) {
  vx_event_h ev = nullptr;
  RT_CHECK(vx_swapchain_acquire(swapchain, index, 0, nullptr, &ev));
  RT_CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(ev);
  vx_display_status_t st = {};
  RT_CHECK(vx_display_get_status(queue, &st));
  if (st.active_addr == chain.addrs[*index]) {
    printf("*** error: acquired image %u is on screen\n", *index);
    return 1;
  }
  return 0;
}

static int release_chain() {
  const auto r = vx_swapchain_release(swapchain);
  swapchain = nullptr;
  if (r != VX_SUCCESS) {
    printf("*** error: vx_swapchain_release returned %d\n", int(r));
    return 1;
  }
  return 0;
}

// FIFO: every presented image is shown, in order. A present waits for the
// previous image to reach the screen, so the status read right after it
// shows that image or, if a vblank came between, this one.
static int check_fifo(const vx_display_mode_t& mode) {
  const uint32_t NUM_IMAGES = 3;
  const uint32_t NUM_FRAMES = 7;
  int errors = 0;
  Chain chain = create_chain(mode, VX_PRESENT_MODE_FIFO, NUM_IMAGES);
  if (chain.images.size() != NUM_IMAGES || chain.pitch != round_up(width * 4, 64)) {
    printf("*** error: swap chain has %zu images of pitch %u\n", chain.images.size(), chain.pitch);
    return errors + 1 + release_chain();
  }
  std::vector<std::vector<uint8_t>> frames;
  std::vector<uint32_t> shown;
  uint64_t last_count = 0;
  for (uint32_t f = 0; f < NUM_FRAMES; ++f) {
    uint32_t index = 0;
    errors += acquire_checked(chain, &index);
    if (index != f % NUM_IMAGES) {
      printf("*** error: frame %u acquired image %u\n", f, index);
      ++errors;
    }
    frames.push_back(frame_pattern(f, chain.pitch));
    RT_CHECK(vx_enqueue_write(queue, chain.images[index], 0, frames.back().data(),
                              frames.back().size(), 0, nullptr, nullptr));
    RT_CHECK(vx_swapchain_present(swapchain, index, 0, nullptr, nullptr));
    vx_display_status_t st = {};
    RT_CHECK(vx_display_get_status(queue, &st));
    const uint64_t prev = chain.addrs[(f + NUM_IMAGES - 1) % NUM_IMAGES];
    if (f > 0 && st.active_addr != prev && st.active_addr != chain.addrs[index]) {
      printf("*** error: frame %u presented while 0x%lx is on screen\n",
             f, (unsigned long)st.active_addr);
      ++errors;
    }
    if (st.frame_count < last_count) {
      printf("*** error: frame count went back to %u\n", st.frame_count);
      ++errors;
    }
    last_count = st.frame_count;
    report_present("fifo", f, st.frame_count, frames.back(), chain.pitch);
  }
  // Holding every image but the one on screen is fine; the image last
  // presented cannot be acquired, since only a later present takes it off.
  uint32_t a = 0, b = 0, c = 0;
  errors += acquire_checked(chain, &a);
  errors += acquire_checked(chain, &b);
  if (vx_swapchain_acquire(swapchain, &c, 0, nullptr, nullptr) != VX_ERR_TIMEOUT) {
    printf("*** error: the image last presented was acquired\n");
    ++errors;
  }
  frames.push_back(frame_pattern(NUM_FRAMES, chain.pitch));
  RT_CHECK(vx_enqueue_write(queue, chain.images[a], 0, frames.back().data(),
                            frames.back().size(), 0, nullptr, nullptr));
  frames.push_back(frame_pattern(NUM_FRAMES + 1, chain.pitch));
  RT_CHECK(vx_enqueue_write(queue, chain.images[b], 0, frames.back().data(),
                            frames.back().size(), 0, nullptr, nullptr));
  RT_CHECK(vx_swapchain_present(swapchain, a, 0, nullptr, nullptr));
  RT_CHECK(vx_swapchain_present(swapchain, b, 0, nullptr, nullptr));
  report_present("fifo", NUM_FRAMES, last_count, frames[NUM_FRAMES], chain.pitch);
  report_present("fifo", NUM_FRAMES + 1, last_count, frames[NUM_FRAMES + 1], chain.pitch);

  vx_display_status_t st = {};
  const uint32_t crc = vx_display_crc(frames.back().data(), width, height, chain.pitch,
                                      VX_DISPLAY_FORMAT_XRGB8888);
  errors += wait_and_check("fifo last", chain.addrs[b], crc, &st);
  return errors + release_chain();
}

// MAILBOX: a present never waits for a vblank, and a newer present replaces
// one not yet shown; the newest image ends on screen.
static int check_mailbox(const vx_display_mode_t& mode) {
  const uint32_t NUM_IMAGES = 3;
  int errors = 0;
  Chain chain = create_chain(mode, VX_PRESENT_MODE_MAILBOX, NUM_IMAGES);
  std::vector<std::vector<uint8_t>> frames;
  uint32_t index = 0;
  for (uint32_t f = 0; f < NUM_IMAGES; ++f) {
    errors += acquire_checked(chain, &index);
    frames.push_back(frame_pattern(100 + f, chain.pitch));
    RT_CHECK(vx_enqueue_write(queue, chain.images[index], 0, frames.back().data(),
                              frames.back().size(), 0, nullptr, nullptr));
  }
  vx_display_status_t before = {};
  RT_CHECK(vx_display_get_status(queue, &before));
  vx_event_h ev = nullptr;
  for (uint32_t i = 0; i < NUM_IMAGES; ++i) {
    if (ev) {
      vx_event_release(ev);
    }
    RT_CHECK(vx_swapchain_present(swapchain, i, 0, nullptr, &ev));
  }
  RT_CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(ev);
  vx_display_status_t after = {};
  RT_CHECK(vx_display_get_status(queue, &after));
  printf("mailbox: %u presents across %u vblanks\n", NUM_IMAGES,
         after.frame_count - before.frame_count);
  for (uint32_t i = 0; i < NUM_IMAGES; ++i) {
    report_present("mailbox", i, after.frame_count, frames[i], chain.pitch);
  }
  if (after.frame_count > before.frame_count + 1) {
    printf("*** error: mailbox presents waited for vblanks\n");
    ++errors;
  }
  const uint32_t crc = vx_display_crc(frames.back().data(), width, height, chain.pitch,
                                      VX_DISPLAY_FORMAT_XRGB8888);
  vx_display_status_t st = {};
  errors += wait_and_check("mailbox last", chain.addrs[NUM_IMAGES - 1], crc, &st);
  return errors + release_chain();
}

int main(int argc, char *argv[]) {
  parse_args(argc, argv);

  std::cout << "open device connection" << std::endl;
  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t has_display = 0;
  RT_CHECK(vx_device_query(device, VX_CAPS_DISPLAY, &has_display));
  if (!has_display) {
  #if VX_CFG_DISPLAY_ENABLED
    std::cout << "*** error: the device reports no display engine" << std::endl;
    cleanup();
    std::cout << "FAILED!" << std::endl;
    return 1;
  #else
    std::cout << "display not supported: skipped" << std::endl;
    cleanup();
    std::cout << "PASSED!" << std::endl;
    return 0;
  #endif
  }

  uint64_t num_threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));

  const uint32_t pitch32 = round_up(width * 4, 64);
  const uint32_t pitch16 = round_up(width * 2, 64);
  const uint32_t size32  = pitch32 * height;
  const uint32_t size16  = pitch16 * height;
  std::cout << "mode " << width << "x" << height
            << ", pitch " << pitch32 << " / " << pitch16 << std::endl;

  RT_CHECK(vx_buffer_create(device, size32, VX_MEM_READ_WRITE, &fb_a));
  RT_CHECK(vx_buffer_create(device, size32, VX_MEM_READ_WRITE, &fb_b));
  RT_CHECK(vx_buffer_create(device, size16, VX_MEM_READ_WRITE, &fb_c));
  RT_CHECK(vx_buffer_create(device, 64, VX_MEM_READ_WRITE, &vblank_buffer));
  uint64_t addr_a, addr_b, addr_c, vblank_addr;
  RT_CHECK(vx_buffer_address(fb_a, &addr_a));
  RT_CHECK(vx_buffer_address(fb_b, &addr_b));
  RT_CHECK(vx_buffer_address(fb_c, &addr_c));
  RT_CHECK(vx_buffer_address(vblank_buffer, &vblank_addr));

  // Reference frames. The pad bytes past each line are filled with a value
  // that must not reach the CRC.
  std::vector<uint8_t> h_a(size32, 0xEE), h_b(size32, 0xEE), h_c(size16, 0xEE);
  for (uint32_t y = 0; y < height; ++y) {
    for (uint32_t x = 0; x < width; ++x) {
      const uint32_t pa = gradient_pixel(x, y);
      const uint32_t pb = ((x * 37 + y * 11) * 0x010101u) ^ 0x00FF00FFu ^ (y << 16);
      const uint16_t pc = uint16_t(((x & 0x1F) << 11) | (((x + y) & 0x3F) << 5) | (y & 0x1F));
      memcpy(&h_a[y * pitch32 + 4 * x], &pa, 4);
      memcpy(&h_b[y * pitch32 + 4 * x], &pb, 4);
      memcpy(&h_c[y * pitch16 + 2 * x], &pc, 2);
    }
  }

  // Frame A is rendered on the device; B and C are uploaded.
  std::cout << "render frame A" << std::endl;
  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));
  kernel_arg_t kernel_arg = {};
  kernel_arg.width    = width;
  kernel_arg.height   = height;
  kernel_arg.pitch    = pitch32;
  kernel_arg.dst_addr = addr_a;
  {
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &kernel_arg;
    li.args_size    = sizeof(kernel_arg);
    li.ndim         = 2;
    li.grid_dim[0]  = (width + uint32_t(num_threads) - 1) / uint32_t(num_threads);
    li.grid_dim[1]  = height;
    li.block_dim[0] = uint32_t(num_threads);
    li.block_dim[1] = 1;
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, nullptr));
  }
  std::cout << "upload frames B and C" << std::endl;
  RT_CHECK(vx_enqueue_write(queue, fb_b, 0, h_b.data(), size32, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, fb_c, 0, h_c.data(), size16, 0, nullptr, nullptr));
  const uint64_t zero = 0;
  RT_CHECK(vx_enqueue_write(queue, vblank_buffer, 0, &zero, sizeof(zero), 0, nullptr, nullptr));

  int errors = 0;

  // The device-rendered frame must match the reference before its CRC can.
  {
    std::vector<uint8_t> h_rd(size32);
    RT_CHECK(vx_enqueue_read(queue, h_rd.data(), fb_a, 0, size32, 0, nullptr, nullptr));
    RT_CHECK(vx_queue_finish(queue, VX_TIMEOUT_INFINITE));
    for (uint32_t y = 0; y < height; ++y) {
      if (memcmp(&h_rd[y * pitch32], &h_a[y * pitch32], width * 4) != 0) {
        if (errors < 10) {
          printf("*** error: frame A line %u differs\n", y);
        }
        ++errors;
      }
    }
  }

  // Monitor resolutions use their CEA/VESA timing, which a real display link
  // needs; other sizes a short-blanking mode that keeps simulation quick.
  vx_display_mode_t mode = {};
  if (vx_display_standard_mode(width, height, &mode) != VX_SUCCESS) {
    mode.hdisplay    = width;
    mode.hsync_start = width + 4;
    mode.hsync_end   = width + 8;
    mode.htotal      = width + 16;
    mode.vdisplay    = height;
    mode.vsync_start = height + 2;
    mode.vsync_end   = height + 4;
    mode.vtotal      = height + 8;
    mode.flags       = VX_DISPLAY_FLAG_HSYNC_HIGH;
  }

  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_DISP_BORDER, BORDER_RGB, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_DISP_VBLANK_ADDR1, uint32_t(vblank_addr >> 32), 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_DISP_VBLANK_ADDR0, uint32_t(vblank_addr), 0, nullptr, nullptr));
  RT_CHECK(vx_display_set_mode(queue, &mode, VX_DISPLAY_FORMAT_XRGB8888, 0, nullptr, nullptr));
  display_on = true;

  vx_display_status_t st = {};

  // Until the first present the engine shows the border.
  {
    std::vector<uint32_t> border(size_t(width) * height, BORDER_RGB);
    const uint32_t crc = vx_display_crc(border.data(), width, height, width * 4,
                                        VX_DISPLAY_FORMAT_XRGB8888);
    errors += wait_and_check("border", 0, crc, &st);
  }

  RT_CHECK(vx_enqueue_present(queue, fb_a, 0, pitch32, 0, nullptr, nullptr));
  errors += wait_and_check("frame A", addr_a,
                           vx_display_crc(h_a.data(), width, height, pitch32, VX_DISPLAY_FORMAT_XRGB8888), &st);

  RT_CHECK(vx_enqueue_present(queue, fb_b, 0, pitch32, 0, nullptr, nullptr));
  errors += wait_and_check("frame B", addr_b,
                           vx_display_crc(h_b.data(), width, height, pitch32, VX_DISPLAY_FORMAT_XRGB8888), &st);

  // The record holds the state after a vblank that has already happened.
  {
    uint64_t record[2] = {};
    RT_CHECK(vx_enqueue_read(queue, record, vblank_buffer, 0, sizeof(record), 0, nullptr, nullptr));
    RT_CHECK(vx_queue_finish(queue, VX_TIMEOUT_INFINITE));
    vx_display_status_t now = {};
    RT_CHECK(vx_display_get_status(queue, &now));
    printf("vblank record: frame=%lu active=0x%lx, status frame=%u\n",
           (unsigned long)record[0], (unsigned long)record[1], now.frame_count);
    if (record[0] == 0 || record[0] < st.frame_count || record[0] > now.frame_count) {
      printf("*** error: vblank record frame=%lu outside [%u, %u]\n",
             (unsigned long)record[0], st.frame_count, now.frame_count);
      ++errors;
    }
    if (record[1] != addr_b) {
      printf("*** error: vblank record active=0x%lx, expected=0x%lx\n",
             (unsigned long)record[1], (unsigned long)addr_b);
      ++errors;
    }
  }

  // A modeset to RGB565 restarts the engine, showing the border until C.
  RT_CHECK(vx_display_set_mode(queue, &mode, VX_DISPLAY_FORMAT_RGB565, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_present(queue, fb_c, 0, pitch16, 0, nullptr, nullptr));
  errors += wait_and_check("frame C (RGB565)", addr_c,
                           vx_display_crc(h_c.data(), width, height, pitch16, VX_DISPLAY_FORMAT_RGB565), &st);

  errors += check_irq(mode);

  // The swap chains own the engine and its vblank record from here on.
  RT_CHECK(vx_display_set_mode(queue, nullptr, VX_DISPLAY_FORMAT_XRGB8888, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_DISP_VBLANK_ADDR0, 0, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_DISP_VBLANK_ADDR1, 0, 0, nullptr, nullptr));
  display_on = false;

  errors += check_fifo(mode);
  errors += check_mailbox(mode);

  std::cout << "cleanup" << std::endl;
  cleanup();

  if (errors != 0) {
    std::cout << "Found " << std::dec << errors << " errors!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return 1;
  }

  std::cout << "PASSED!" << std::endl;
  return 0;
}
