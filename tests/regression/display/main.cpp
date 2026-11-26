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
  if (width == 640 && height == 480) {
    mode = {640, 656, 752, 800, 480, 490, 492, 525, 0};
  } else if (width == 1280 && height == 720) {
    mode = {1280, 1390, 1430, 1650, 720, 725, 730, 750,
            VX_DISPLAY_FLAG_HSYNC_HIGH | VX_DISPLAY_FLAG_VSYNC_HIGH};
  } else if (width == 1920 && height == 1080) {
    mode = {1920, 2008, 2052, 2200, 1080, 1084, 1089, 1125,
            VX_DISPLAY_FLAG_HSYNC_HIGH | VX_DISPLAY_FLAG_VSYNC_HIGH};
  } else {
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

  // The counter holds the FRAME_COUNT of a vblank that has already happened.
  {
    uint64_t counter = 0;
    RT_CHECK(vx_enqueue_read(queue, &counter, vblank_buffer, 0, sizeof(counter), 0, nullptr, nullptr));
    RT_CHECK(vx_queue_finish(queue, VX_TIMEOUT_INFINITE));
    vx_display_status_t now = {};
    RT_CHECK(vx_display_get_status(queue, &now));
    printf("vblank counter=%lu, frame=%u\n", (unsigned long)counter, now.frame_count);
    if (counter == 0 || counter < st.frame_count || counter > now.frame_count) {
      printf("*** error: vblank counter=%lu outside [%u, %u]\n",
             (unsigned long)counter, st.frame_count, now.frame_count);
      ++errors;
    }
  }

  // A modeset to RGB565 restarts the engine, showing the border until C.
  RT_CHECK(vx_display_set_mode(queue, &mode, VX_DISPLAY_FORMAT_RGB565, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_present(queue, fb_c, 0, pitch16, 0, nullptr, nullptr));
  errors += wait_and_check("frame C (RGB565)", addr_c,
                           vx_display_crc(h_c.data(), width, height, pitch16, VX_DISPLAY_FORMAT_RGB565), &st);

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
