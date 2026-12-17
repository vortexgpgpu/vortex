#include <cstdlib>
#include <cstring>
#include <iostream>
#include <unistd.h>
#include <vector>

#include <VX_types.h>
#include <dxa.h>
#include <vortex.h>

#include "common.h"

#define RT_CHECK(_expr)                                      \
  do {                                                       \
    int _ret = _expr;                                        \
    if (0 == _ret)                                           \
      break;                                                 \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret); \
    cleanup();                                               \
    exit(-1);                                                \
  } while (false)

const char *kernel_file = "kernel.vxbin";
uint32_t num_rounds = 2;

vx_device_h device = nullptr;
vx_buffer_h src_buffer = nullptr;
vx_buffer_h dst_buffer = nullptr;
vx_queue_h queue = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex DXA overlapping-transfers test." << std::endl;
  std::cout << "Usage: [-k kernel] [-r rounds] [-h help]" << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "k:r:h")) != -1) {
    switch (c) {
    case 'k':
      kernel_file = optarg;
      break;
    case 'r':
      num_rounds = atoi(optarg);
      break;
    case 'h':
      show_usage();
      exit(0);
    default:
      show_usage();
      exit(-1);
    }
  }
}

void cleanup() {
  if (device) {
    if (src_buffer) {
      vx_buffer_release(src_buffer);
    }
    if (dst_buffer) {
      vx_buffer_release(dst_buffer);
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

// A fill value of its own per descriptor: a line filled for another copy shows.
static float fill_value(uint32_t desc) {
  return -100.0f - desc;
}

static int program_descriptors(uint64_t src_addr, uint32_t smem_stride) {
  for (uint32_t d = 0; d < NUM_BUFFERS; ++d) {
    const auto &t = kTileDescs[d];
    const uint32_t row = t.size[0] * sizeof(float);
    int ret = 0;
    switch (t.rank) {
    case 1:
      ret = vortex::dxa::program_1d(device, d, src_addr, t.size[0], t.tile[0], sizeof(float));
      break;
    case 2:
      ret = vortex::dxa::program_2d(device, d, src_addr, t.size[0], t.size[1], row,
                                    t.tile[0], t.tile[1], sizeof(float));
      break;
    default:
      ret = vortex::dxa::program_3d(device, d, src_addr, t.size[0], t.size[1], t.size[2],
                                    row, row * t.size[1], t.tile[0], t.tile[1], t.tile[2], sizeof(float));
      break;
    }
    if (ret != 0) {
      return ret;
    }
    if (t.kmajor) {
      ret = vortex::dxa::set_layout(device, d, vortex::dxa::Layout::KMajor, t.rank, sizeof(float));
      if (ret != 0) {
        return ret;
      }
    }
    const float fill = fill_value(d);
    uint32_t fill_bits;
    std::memcpy(&fill_bits, &fill, sizeof(fill_bits));
    ret = vx_dcr_write(device, VX_DCR_DXA_DESC_BASE + d * VX_DCR_DXA_DESC_STRIDE + VX_DCR_DXA_DESC_CFILL_OFF, fill_bits);
    if (ret != 0) {
      return ret;
    }
  }
  return vortex::dxa::set_multicast(device, MCAST_INDEX, smem_stride);
}

// The buffer a copy leaves: the tile, then the fill the kernel wrote.
static std::vector<float> expected_buffer(const std::vector<float> &src, uint32_t cta, uint32_t round, uint32_t copy) {
  const uint32_t desc = copy_desc(cta, round, copy);
  const auto &t = kTileDescs[desc];
  uint32_t c[3];
  copy_coord(cta, round, copy, c);
  std::vector<float> buf(BUF_ELEMS, BUF_FILL);
  for (uint32_t z = 0; z < t.tile[2]; ++z) {
    for (uint32_t y = 0; y < t.tile[1]; ++y) {
      for (uint32_t x = 0; x < t.tile[0]; ++x) {
        const uint32_t sx = c[0] + x, sy = c[1] + y, sz = c[2] + z;
        const bool inside = (sx < t.size[0]) && (sy < t.size[1]) && (sz < t.size[2]);
        const uint32_t at = t.kmajor ? (x * t.tile[1] + y) : ((z * t.tile[1] + y) * t.tile[0] + x);
        buf.at(at) = inside ? src.at((sz * t.size[1] + sy) * t.size[0] + sx) : fill_value(desc);
      }
    }
  }
  return buf;
}

int main(int argc, char *argv[]) {
  parse_args(argc, argv);

  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t isa_flags = 0, num_cores = 0, num_warps = 0, num_threads = 0, lmem_size = 0;
  RT_CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa_flags));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &num_cores));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));
  RT_CHECK(vx_device_query(device, VX_CAPS_LOCAL_MEM_SIZE, &lmem_size));
  if ((isa_flags & VX_ISA_EXT_DXA) == 0) {
    std::cerr << "Error: DXA ISA extension is disabled." << std::endl;
    cleanup();
    return -1;
  }
  const uint32_t cta_lmem = NUM_BUFFERS * BUF_ELEMS * sizeof(float);
  if (num_warps > 32 || num_warps * cta_lmem > lmem_size) {
    std::cerr << "Error: a multicast group of " << num_warps << " warps does not fit the core." << std::endl;
    cleanup();
    return -1;
  }
  const uint32_t num_ctas = num_cores * num_warps;
  std::cout << "cores=" << num_cores << " warps=" << num_warps << " threads=" << num_threads
            << " rounds=" << num_rounds << " copies=" << num_ctas * num_rounds * NUM_BUFFERS << std::endl;

  const uint32_t src_bytes = SRC_ELEMS * sizeof(float);
  const uint32_t dst_elems = num_ctas * num_rounds * NUM_BUFFERS * BUF_ELEMS;
  const uint32_t dst_bytes = dst_elems * sizeof(float);

  RT_CHECK(vx_buffer_create(device, src_bytes, VX_MEM_READ, &src_buffer));
  uint64_t src_addr = 0;
  RT_CHECK(vx_buffer_address(src_buffer, &src_addr));
  RT_CHECK(vx_buffer_create(device, dst_bytes, VX_MEM_WRITE, &dst_buffer));
  RT_CHECK(vx_buffer_address(dst_buffer, &kernel_arg.dst_addr));

  std::vector<float> h_src(SRC_ELEMS);
  for (uint32_t i = 0; i < SRC_ELEMS; ++i) {
    h_src[i] = static_cast<float>(i + 1);
  }
  RT_CHECK(vx_enqueue_write(queue, src_buffer, 0, h_src.data(), src_bytes, 0, nullptr, nullptr));
  RT_CHECK(program_descriptors(src_addr, cta_lmem));

  kernel_arg.num_rounds = num_rounds;
  kernel_arg.num_ctas = num_warps;

  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  // One single-warp CTA per warp; a core's CTAs are one multicast group.
  vx_event_h launch_ev = nullptr;
  {
    vx_launch_info_t li = {};
    li.struct_size = sizeof(li);
    li.kernel = kernel;
    li.args_host = &kernel_arg;
    li.args_size = sizeof(kernel_arg);
    li.ndim = 1;
    li.grid_dim[0] = num_ctas;
    li.block_dim[0] = (uint32_t)num_threads;
    li.cluster_dim[0] = (uint32_t)num_warps;
    li.lmem_size = cta_lmem;
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }

  std::vector<float> h_dst(dst_elems);
  vx_event_h read_ev = nullptr;
  RT_CHECK(vx_enqueue_read(queue, h_dst.data(), dst_buffer, 0, dst_bytes, 1, &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  vx_device_dump_perf(device, stdout);

  int errors = 0;
  const float *actual = h_dst.data();
  for (uint32_t cta = 0; cta < num_ctas; ++cta) {
    for (uint32_t round = 0; round < num_rounds; ++round) {
      for (uint32_t b = 0; b < NUM_BUFFERS; ++b) {
        const auto expected = expected_buffer(h_src, cta, round, b);
        for (uint32_t i = 0; i < BUF_ELEMS; ++i, ++actual) {
          if (*actual != expected[i]) {
            if (errors < 16) {
              std::cout << "*** error: cta=" << cta << " round=" << round << " copy=" << b
                        << " desc=" << copy_desc(cta, round, b) << " [" << i << "] expected="
                        << expected[i] << " actual=" << *actual << std::endl;
            }
            ++errors;
          }
        }
      }
    }
  }

  cleanup();

  if (errors != 0) {
    std::cout << "Found " << errors << " errors!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return 1;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
