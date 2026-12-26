#include <cstdint>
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
// Bytes per array element: the copies move the same element counts, so a
// narrower element moves the array bound into the middle of a cache line.
uint32_t elem_bytes = 4;
// Destination layout of descriptor 1 (RowMajor, or a tiled Flat/BlockMajor).
vortex::dxa::Layout tiled_layout = vortex::dxa::Layout::RowMajor;

// The tiled geometry of descriptor 1: N micro-tiles of 4 and a block K of 4.
// Its array is narrower than four tiles, so its last tile is clipped.
#define TILED_DESC 1
#define TILED_TCN 4
#define TILED_BLK_K 4
#define TILED_SIZE0 60

vx_device_h device = nullptr;
vx_buffer_h src_buffer = nullptr;
vx_buffer_h dst_buffer = nullptr;
vx_queue_h queue = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex DXA overlapping-transfers test." << std::endl;
  std::cout << "Usage: [-k kernel] [-r rounds] [-e element bytes: 1, 2 or 4] [-l flat|blockmajor] [-h help]" << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "k:r:e:l:h")) != -1) {
    switch (c) {
    case 'k':
      kernel_file = optarg;
      break;
    case 'r':
      num_rounds = atoi(optarg);
      break;
    case 'e':
      elem_bytes = atoi(optarg);
      if (elem_bytes != 1 && elem_bytes != 2 && elem_bytes != 4) {
        show_usage();
        exit(-1);
      }
      break;
    case 'l':
      if (std::strcmp(optarg, "flat") == 0) {
        tiled_layout = vortex::dxa::Layout::Flat;
      } else if (std::strcmp(optarg, "blockmajor") == 0) {
        tiled_layout = vortex::dxa::Layout::BlockMajor;
      } else {
        show_usage();
        exit(-1);
      }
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

// A fill byte of its own per descriptor, in every byte of the fill word, so a
// fill starting at any byte of a line reads the same value: a line filled for
// another copy shows.
static uint8_t fill_byte(uint32_t desc) {
  return uint8_t(0xE0 + desc);
}

// The descriptors this run programs: the shared table, with descriptor 1 made
// narrower when it scatters to a tiled layout.
static tile_desc_t run_desc(uint32_t desc) {
  tile_desc_t t = kTileDescs[desc];
  if (desc == TILED_DESC && tiled_layout != vortex::dxa::Layout::RowMajor) {
    t.size[0] = TILED_SIZE0;
  }
  return t;
}

static int program_descriptors(uint64_t src_addr, uint32_t smem_stride) {
  for (uint32_t d = 0; d < NUM_BUFFERS; ++d) {
    const auto t = run_desc(d);
    const uint32_t row = t.size[0] * elem_bytes;
    int ret = 0;
    switch (t.rank) {
    case 1:
      ret = vortex::dxa::program_1d(device, d, src_addr, t.size[0], t.tile[0], elem_bytes);
      break;
    case 2:
      ret = vortex::dxa::program_2d(device, d, src_addr, t.size[0], t.size[1], row,
                                    t.tile[0], t.tile[1], elem_bytes);
      break;
    default:
      ret = vortex::dxa::program_3d(device, d, src_addr, t.size[0], t.size[1], t.size[2],
                                    row, row * t.size[1], t.tile[0], t.tile[1], t.tile[2], elem_bytes);
      break;
    }
    if (ret != 0) {
      return ret;
    }
    if (t.kmajor) {
      ret = vortex::dxa::set_layout(device, d, vortex::dxa::Layout::KMajor, t.rank, elem_bytes);
      if (ret != 0) {
        return ret;
      }
    }
    if (d == TILED_DESC && tiled_layout != vortex::dxa::Layout::RowMajor) {
      ret = vortex::dxa::set_layout(device, d, tiled_layout, t.rank, elem_bytes);
      if (ret == 0) {
        ret = vortex::dxa::set_tile_geometry(device, d, TILED_TCN, TILED_BLK_K);
      }
      if (ret != 0) {
        return ret;
      }
    }
    const uint32_t fill_bits = 0x01010101u * fill_byte(d);
    ret = vx_dcr_write(device, VX_DCR_DXA_DESC_BASE + d * VX_DCR_DXA_DESC_STRIDE + VX_DCR_DXA_DESC_CFILL_OFF, fill_bits);
    if (ret != 0) {
      return ret;
    }
  }
  return vortex::dxa::set_multicast(device, MCAST_INDEX, smem_stride);
}

// Where element (x, y) of a tile lands in a tiled layout (the engine's Flat and
// BlockMajor destinations, at this test's geometry).
static uint32_t tiled_index(const tile_desc_t &t, uint32_t x, uint32_t y) {
  const uint32_t n_steps = t.tile[0] / TILED_TCN;
  if (tiled_layout == vortex::dxa::Layout::BlockMajor) {
    return ((y / TILED_BLK_K) * n_steps + x / TILED_TCN) * (TILED_BLK_K * TILED_TCN)
         + (x % TILED_TCN) * TILED_BLK_K + y % TILED_BLK_K;
  }
  const uint32_t ratio = 4 / elem_bytes, tck_words = 2 * TILED_TCN;
  const uint32_t k_word = y / ratio;
  const uint32_t word = ((k_word / tck_words) * n_steps + x / TILED_TCN) * (TILED_TCN * tck_words)
                      + (k_word % tck_words) * TILED_TCN + x % TILED_TCN;
  return word * ratio + y % ratio;
}

// The buffer a copy leaves, in bytes: the tile, then the fill the kernel wrote.
static std::vector<uint8_t> expected_buffer(const std::vector<uint8_t> &src, uint32_t cta, uint32_t round, uint32_t copy) {
  const uint32_t desc = copy_desc(cta, round, copy);
  const auto t = run_desc(desc);
  const bool tiled = (desc == TILED_DESC && tiled_layout != vortex::dxa::Layout::RowMajor);
  uint32_t c[3];
  copy_coord(cta, round, copy, c);
  std::vector<uint8_t> buf(BUF_ELEMS * sizeof(float));
  const float kernel_fill = BUF_FILL;
  for (uint32_t i = 0; i < BUF_ELEMS; ++i) {
    std::memcpy(&buf[i * sizeof(float)], &kernel_fill, sizeof(float));
  }
  for (uint32_t z = 0; z < t.tile[2]; ++z) {
    for (uint32_t y = 0; y < t.tile[1]; ++y) {
      for (uint32_t x = 0; x < t.tile[0]; ++x) {
        const uint32_t sx = c[0] + x, sy = c[1] + y, sz = c[2] + z;
        const bool inside = (sx < t.size[0]) && (sy < t.size[1]) && (sz < t.size[2]);
        const uint32_t at = tiled ? tiled_index(t, x, y)
                          : (t.kmajor ? (x * t.tile[1] + y) : ((z * t.tile[1] + y) * t.tile[0] + x));
        const uint64_t from = ((uint64_t(sz) * t.size[1] + sy) * t.size[0] + sx) * elem_bytes;
        for (uint32_t b = 0; b < elem_bytes; ++b) {
          buf.at(at * elem_bytes + b) = inside ? src.at(from + b) : fill_byte(desc);
        }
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

  // Bytes that differ from their neighbours, so a misplaced element shows at any size.
  std::vector<uint8_t> h_src(src_bytes);
  for (uint32_t i = 0; i < src_bytes; ++i) {
    h_src[i] = uint8_t((i * 131 + 7) % 251 + 1);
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
  const uint8_t *actual = reinterpret_cast<const uint8_t *>(h_dst.data());
  for (uint32_t cta = 0; cta < num_ctas; ++cta) {
    for (uint32_t round = 0; round < num_rounds; ++round) {
      for (uint32_t b = 0; b < NUM_BUFFERS; ++b, actual += BUF_ELEMS * sizeof(float)) {
        const auto expected = expected_buffer(h_src, cta, round, b);
        for (uint32_t i = 0; i < expected.size(); i += elem_bytes) {
          if (std::memcmp(actual + i, &expected[i], elem_bytes) != 0) {
            if (errors < 16) {
              uint64_t want = 0, got = 0;
              std::memcpy(&want, &expected[i], elem_bytes);
              std::memcpy(&got, actual + i, elem_bytes);
              std::cout << "*** error: cta=" << cta << " round=" << round << " copy=" << b
                        << " desc=" << copy_desc(cta, round, b) << " [" << i / elem_bytes << "] expected=0x"
                        << std::hex << want << " actual=0x" << got << std::dec << std::endl;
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
