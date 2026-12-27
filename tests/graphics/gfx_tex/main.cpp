// Texture regression test using the KMU launch API.
//
// Buffers:
//   src_buffer  → TEX HW (VX_DCR_TEX_ADDR)
//   dst_buffer  → kernel-only (LSU stores)
// Both get a regular minted VA under VM: the TEX unit's tcache misses
// translate through the socket unit MMU like the kernel's loads and stores.
//
// Host loads a PNG, generates a mipmap chain, configures TEX stage 0
// DCRs, then launches a 2D grid where each thread samples one output
// pixel via vx_tex(stage, u, v, lod). Output is saved to a PNG and
// optionally diffed against a reference image.
// Per-pixel delta is precomputed on host and passed in kernel_arg.

// The host checks against the true golden model: a known-bad control
// (VX_DBG_TEX_FMT_BAD, passed in CONFIGS to the device model and the RTL)
// must not reach the reference it is checked against.
#undef VX_DBG_TEX_FMT_BAD
#include <iostream>
#include <vector>
#include <unistd.h>
#include <string.h>
#include <chrono>
#include <cmath>
#include <assert.h>
#include <vortex2.h>
#include <VX_types.h>
#include <vx_gfx_abi.h>
#include "common.h"
#include <bitmanip.h>
#include <fstream>
#include <sstream>
#include <cocogfx/include/blitter.hpp>
#include <cocogfx/include/imageutil.hpp>
#include <gfx_sw.h>

using namespace cocogfx;
using namespace vortex;

#ifndef ASSETS_PATHS
#define ASSETS_PATHS ""
#endif

static std::string resolve_path(const std::string& filename, const std::string& searchPaths) {
  std::ifstream ifs(filename);
  if (!ifs) {
    std::stringstream ss(searchPaths);
    std::string path;
    while (std::getline(ss, path, ',')) {
      if (!path.empty()) {
        std::string filePath = path + "/" + filename;
        std::ifstream ifs(filePath);
        if (ifs)
          return filePath;
      }
    }
  }
  return filename;
}

#ifndef VX_DCR_TEX_MIPOFF
#define VX_DCR_TEX_MIPOFF(lod) (VX_DCR_TEX_MIPOFF_BASE + (lod))
#endif

#define RT_CHECK(_expr)                                         \
   do {                                                         \
     int _ret = _expr;                                          \
     if (0 == _ret) break;                                      \
     printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);   \
     cleanup();                                                 \
     exit(-1);                                                  \
   } while (false)

const char* kernel_file    = "kernel.vxbin";
const char* input_file     = "palette64.png";
const char* output_file    = "output.png";
const char* reference_file = nullptr;
int         wrap           = VX_TEX_WRAP_CLAMP;
int         filter         = VX_TEX_FILTER_POINT;
bool        filter_set     = false;   // -g given (the -X bench honours it)
float       scale          = 1.0f;
// Sampled level, as a fixed-point lambda, overriding the one the source/dest
// ratio implies. A sampler's lod clamp is independent of that ratio, so a level
// past the end of the mip chain is reachable in a real draw and unreachable
// from the ratio alone -- there is no destination size that asks a texture for
// a level it does not have. Negative means "use the ratio".
float       lod_override   = -1.0f;
int         format         = VX_TEX_FORMAT_A8R8G8B8;
ePixelFormat eformat       = FORMAT_A8R8G8B8;
// -B: sample a span wider than the texture with a CLAMP_TO_BORDER wrap, so the
// outer margin lands where a border and a clamp disagree. The colour is one no
// texel of the source image carries, so finding it anywhere is proof the unit
// produced it rather than fetched it.
bool        border_mode    = false;
// -a: two array layers (the second the first inverted), and a per-pixel layer,
// tap and level blend in the lod operand, checked against the software model.
bool        lanes_mode     = false;
// -G comp: textureGather of channel comp, checked against the software gather.
int         gather_comp    = -1;
// -m mode: the stage's reduction (VX_TEX_REDUCTION_*), checked under -a.
uint32_t    reduction      = VX_TEX_REDUCTION_AVG;
// -z func: a depth-compare sample (vx_tex_cmp) with compare function func
// (VX_OM_DEPTH_FUNC_*) of a two-layer depth texture of format -f (D16, D24 or
// D32F) built in place of the image, each pixel taking its own layer, tap filter
// and reference, checked against the software shadow sampler.
int         cmp_func       = -1;
// -Z: with -z, the compare is issued with funct2 = 2 (stage 0, bit 1 set). On a
// device with descriptor-mode compare (VX_ISA_EXT_TEX_DESC_CMP) it names the
// warp's descriptor: the depth texture's gfx_sw_texstate_t, canonical layout,
// carrying the compare function, while stage 0 holds the complementary function
// (7 - func), so a compare that samples the stage fails every pixel but an exact
// half. Without it bit 1 is not read and the compare samples stage 0.
bool        cmp_f2         = false;
// -c WxH: sample the top-left WxH texels of the image, any size.
// -X fmt: the TEX-bound benchmark (kernel_main_bench) on a synthetic 64x64,
// two-level texture of VX format fmt (random bytes, the canonical layout for an
// extended format), trilinear, sixteen samples per thread, plus the B,A op for a
// four-channel wide format. Timing only: the texels are not checked (tex_fmt
// checks the formats). With -g, the bench takes that filter instead: 0 point,
// 1 bilinear (level 0), 3 point taps and 5 bilinear taps blending levels 0 and 1.
int         bench_format   = -1;
// -F fmt: a texture of VX format fmt in the canonical layout (VX_DCR_TEX_LAYOUT,
// -L sets the register; default the llvmpipe 2D rule, ALIGN_X|ALIGN_Y|64-byte
// rows), 45x27 (NPOT, odd), four levels, three layers of random texels; each
// pixel takes its own layer, tap filter, level and level blend (fmt_tex_op),
// checked bit for bit against the TEX unit's golden model (the format's decode,
// gfx_tex::TexFmtDecodeNarrow, then the 8-bit filter; a wide format both
// channel pairs, TexFmtDecodeWide then the wide filter, tex_wide_apply). Needs
// the TEX format extension; uncompressed or a block format (its 4x4 blocks in
// unpadded rows of ROW_ALIGN).
int         fmt_format     = -1;
// -M (with -F): neighbouring pixels -- the lanes of a quad -- take different
// layers and levels, so a unit that shares a quad's layer offset runs its
// fallback.
bool        fmt_mix        = false;
// -T (with -X): every sample of a thread at the same coordinates, so the shader
// issues little besides the tex ops and the TEX unit, not the core, bounds it.
bool        bench_tight    = false;
uint32_t    fmt_layout     = VX_TEX_LAYOUT_CANONICAL | VX_TEX_LAYOUT_ALIGN_X | VX_TEX_LAYOUT_ALIGN_Y | 6u;
const uint32_t kFmtW = 45, kFmtH = 27, kFmtLevels = 4, kFmtLayers = 3;
uint32_t    crop_width     = 0;
uint32_t    crop_height    = 0;
const uint32_t kBorderColor = 0xff7f00ff;
// -z with -B: the border tap's depth, an f32 the border register holds for a
// depth-compare stage. At 1.0 a reference above 1, which a unorm format clamps
// before it compares, takes a different answer than unclamped.
const uint32_t kBorderDepth = 0x3f800000u;   // 1.0

vx_device_h device      = nullptr;
vx_queue_h  queue       = nullptr;
vx_module_h module_     = nullptr;
vx_kernel_h kernel      = nullptr;
vx_buffer_h dst_buffer  = nullptr;
vx_buffer_h src_buffer  = nullptr;
vx_buffer_h desc_buffer = nullptr;

static void show_usage() {
   std::cout << "Vortex Texture Test (v2 KMU)." << std::endl;
   std::cout << "Usage: [-k: kernel] [-i image] [-o image] [-r reference] [-s scale] [-l lod] [-w wrap] [-f format] [-g filter] [-B border] [-a lanes] [-G gather comp] [-z compare func] [-Z compare with funct2 bit 1] [-c WxH crop] [-m reduction] [-X bench fmt] [-F fmt] [-L layout] [-M mixed layers/levels] [-h: help]" << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "i:o:k:w:f:g:s:l:r:BaG:z:Zc:m:X:F:L:MTh?")) != -1) {
    switch (c) {
    case 'i': input_file = optarg; break;
    case 'o': output_file = optarg; break;
    case 'k': kernel_file = optarg; break;
    case 'w': wrap = atoi(optarg); break;
    case 'f': format = atoi(optarg);
      switch (format) {
      case VX_TEX_FORMAT_A8R8G8B8: eformat = FORMAT_A8R8G8B8; break;
      case VX_TEX_FORMAT_R5G6B5:   eformat = FORMAT_R5G6B5;   break;
      case VX_TEX_FORMAT_A1R5G5B5: eformat = FORMAT_A1R5G5B5; break;
      case VX_TEX_FORMAT_A4R4G4B4: eformat = FORMAT_A4R4G4B4; break;
      case VX_TEX_FORMAT_A8L8:     eformat = FORMAT_A8L8;     break;
      case VX_TEX_FORMAT_L8:       eformat = FORMAT_L8;       break;
      case VX_TEX_FORMAT_A8:       eformat = FORMAT_A8;       break;
      }
      break;
    case 'g': filter = atoi(optarg); filter_set = true; break;
    case 's': scale = atof(optarg); break;
    case 'l': lod_override = atof(optarg); break;
    case 'r': reference_file = optarg; break;
    case 'B': border_mode = true; wrap = VX_TEX_WRAP_BORDER; break;
    case 'a': lanes_mode = true; break;
    case 'G': gather_comp = atoi(optarg) & 3; break;
    case 'z': cmp_func = atoi(optarg) & 7; break;
    case 'Z': cmp_f2 = true; break;
    case 'm': reduction = (uint32_t)atoi(optarg) & 3u; break;
    case 'X': bench_format = atoi(optarg); break;
    case 'F': fmt_format = atoi(optarg); break;
    case 'L': fmt_layout = (uint32_t)strtoul(optarg, nullptr, 0); break;
    case 'M': fmt_mix = true; break;
    case 'T': bench_tight = true; break;
    case 'c':
      if (sscanf(optarg, "%ux%u", &crop_width, &crop_height) != 2 || !crop_width || !crop_height) {
        std::cout << "Error: -c takes WxH" << std::endl;
        exit(1);
      }
      break;
    case 'h': case '?': show_usage(); exit(0);
    default:  show_usage(); exit(-1);
    }
  }
  if (fmt_format >= 0 && gfx_tex::TexFmtClass(fmt_format) == gfx_tex::TEX_FMT_CLASS_NONE) {
    std::cout << "Error: -F takes a format of the TEX format extension" << std::endl;
    exit(1);
  }
  if (fmt_format >= 0 && !(fmt_layout & VX_TEX_LAYOUT_CANONICAL)) {
    std::cout << "Error: -L takes a canonical layout (VX_TEX_LAYOUT_CANONICAL set)" << std::endl;
    exit(1);
  }
  if ((lanes_mode || gather_comp >= 0) && format != VX_TEX_FORMAT_A8R8G8B8) {
    std::cout << "Error: -a and -G sample an A8R8G8B8 texture" << std::endl;
    exit(1);
  }
  if (reduction != VX_TEX_REDUCTION_AVG && !lanes_mode) {
    std::cout << "Error: -m is checked against the software sampler; it takes -a" << std::endl;
    exit(1);
  }
  if (cmp_func >= 0 && format != VX_TEX_FORMAT_D16 && format != VX_TEX_FORMAT_D24
      && format != VX_TEX_FORMAT_D32F) {
    std::cout << "Error: -z samples a D16, D24 or D32F texture (-f)" << std::endl;
    exit(1);
  }
  if (cmp_func >= 0 && (lanes_mode || gather_comp >= 0)) {
    std::cout << "Error: -z takes neither -a nor -G" << std::endl;
    exit(1);
  }
  if (crop_width && !(lanes_mode || gather_comp >= 0 || cmp_func >= 0)) {
    std::cout << "Error: -c has no reference image; it takes -a or -G" << std::endl;
    exit(1);
  }
  if (output_file && strcmp(output_file, "null") == 0 && reference_file) {
    std::cout << "Error: output file is missing for reference validation" << std::endl;
    exit(1);
  }
}

void cleanup() {
  if (device) {
    if (src_buffer) vx_buffer_release(src_buffer);
    if (dst_buffer) vx_buffer_release(dst_buffer);
    if (desc_buffer) vx_buffer_release(desc_buffer);
    if (kernel)  vx_kernel_release(kernel);
    if (module_) vx_module_release(module_);
    if (queue)   vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

int main(int argc, char *argv[]) {
  uint64_t src_addr;
  uint64_t dst_addr;
  std::vector<uint8_t> src_pixels;
  std::vector<uint32_t> mip_offsets;
  uint32_t src_width  = 0;
  uint32_t src_height = 0;

  parse_args(argc, argv);

  // ---- load PNG + generate mipmap chain --------------------------------
  // -z builds its depth texture instead: one level, two layers.
  uint32_t bench_layout = 0;
  if (fmt_format >= 0) {
    src_width = kFmtW;
    src_height = kFmtH;
    const bool blk = gfx_tex::TexIsBlockFormat(fmt_format);
    const uint32_t bytes = blk ? gfx_tex::TexBlockBytes(fmt_format) : gfx_tex::FormatStride(fmt_format);
    uint32_t off = 0;
    for (uint32_t l = 0; l < kFmtLevels; ++l) {
      uint32_t pitch, rows;
      gfx_tex::TexLayoutLevelB(fmt_layout, blk, bytes, src_width, src_height, l, &pitch, &rows);
      mip_offsets.push_back(off);
      off += (kFmtLayers * rows * pitch + 63u) & ~63u;
    }
    src_pixels.resize(off + 16);   // + one tcache word past the end for the host reads
    uint32_t h = 0x2545f491u ^ (uint32_t)fmt_format;
    for (auto& b : src_pixels) { h = h * 1664525u + 1013904223u; b = (uint8_t)(h >> 24); }
  } else if (bench_format >= 0) {
    src_width = src_height = 64;
    const bool blk = gfx_tex::TexIsBlockFormat(bench_format);
    const uint32_t bytes = blk ? gfx_tex::TexBlockBytes(bench_format) : gfx_tex::FormatStride(bench_format);
    bench_layout = (bench_format == VX_TEX_FORMAT_A8R8G8B8) ? 0u
                 : blk ? (uint32_t)VX_TEX_LAYOUT_CANONICAL
                       : (uint32_t)(VX_TEX_LAYOUT_CANONICAL | VX_TEX_LAYOUT_ALIGN_X | VX_TEX_LAYOUT_ALIGN_Y | 6u);
    uint32_t off = 0;
    for (uint32_t l = 0; l < 2; ++l) {
      uint32_t pitch = (src_width >> l) * bytes, rows = src_height >> l;
      if (bench_layout)
        gfx_tex::TexLayoutLevelB(bench_layout, blk, bytes, src_width, src_height, l, &pitch, &rows);
      mip_offsets.push_back(off);
      off += (pitch * rows + 63u) & ~63u;
    }
    src_pixels.resize(off);
    uint32_t h = 0x12345678u;
    for (auto& b : src_pixels) { h = h * 1664525u + 1013904223u; b = (uint8_t)(h >> 24); }
  } else if (cmp_func >= 0) {
    src_width  = crop_width ? crop_width : 32u;
    src_height = crop_height ? crop_height : 32u;
    const uint32_t bpp = gfx_tex::FormatStride(format);
    src_pixels.resize((size_t)src_width * src_height * bpp * 2);
    for (uint32_t l = 0; l < 2; ++l) {
      for (uint32_t y = 0; y < src_height; ++y) {
        for (uint32_t x = 0; x < src_width; ++x) {
          const uint32_t t = cmp_texel(format, x, y, l);
          memcpy(&src_pixels[((size_t)(l * src_height + y) * src_width + x) * bpp], &t, bpp);
        }
      }
    }
    mip_offsets.assign(1, 0u);
  } else {
    std::vector<uint8_t> staging;
    auto input_file_s = resolve_path(input_file, ASSETS_PATHS);
    RT_CHECK(LoadImage(input_file_s.c_str(), eformat, staging, &src_width, &src_height));
    uint32_t src_bpp   = Format::GetInfo(eformat).BytePerPixel;
    uint32_t src_pitch = src_width * src_bpp;
    if (crop_width) {
      if (crop_width > src_width || crop_height > src_height) {
        std::cout << "Error: -c " << crop_width << "x" << crop_height << " exceeds the "
                  << src_width << "x" << src_height << " image" << std::endl;
        return -1;
      }
      src_width  = crop_width;
      src_height = crop_height;
    }
    RT_CHECK(GenerateMipmaps(src_pixels, mip_offsets, staging.data(), eformat,
                             src_width, src_height, src_pitch));
  }

  uint32_t src_logwidth  = log2ceil(src_width);
  uint32_t src_logheight = log2ceil(src_height);
  // -a stacks a second layer, the first with its colour inverted, so a sample
  // from the wrong layer cannot match. -z built both of its layers already.
  const uint32_t layer_stride = cmp_func >= 0 ? (uint32_t)(src_pixels.size() / 2)
                                              : (uint32_t)src_pixels.size();
  if (lanes_mode) {
    src_pixels.resize(2 * (size_t)layer_stride);
    for (uint32_t i = 0; i < layer_stride; i += 4) {
      uint32_t t;
      memcpy(&t, &src_pixels[i], 4);
      t ^= 0x00ffffffu;
      memcpy(&src_pixels[layer_stride + i], &t, 4);
    }
  }
  uint32_t src_bufsize   = src_pixels.size();

  uint32_t dst_width   = fmt_format >= 0 ? 64u : (uint32_t)(src_width * scale);
  uint32_t dst_height  = fmt_format >= 0 ? 48u : (uint32_t)(src_height * scale);
  // a wide format returns two words (both channel pairs) a pixel
  const bool fmt_wide = fmt_format >= 0 && gfx_tex::TexFmtClass(fmt_format) >= gfx_tex::TEX_FMT_CLASS_WIDE2;
  uint32_t dst_bpp     = fmt_wide ? 8 : 4;
  uint32_t dst_pitch   = dst_bpp * dst_width;
  uint32_t dst_bufsize = dst_pitch * dst_height;

  // ---- open device + sanity check --------------------------------------
  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t isa_flags;
  RT_CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa_flags));
  if ((isa_flags & VX_ISA_EXT_TEX) == 0) {
    std::cout << "tex extension not enabled (build with -DEXT_TEX_ENABLE)" << std::endl;
    cleanup();
    return -1;
  }

  // -Z: the compare names a descriptor only where the device reads one
  const bool cmp_desc = cmp_f2 && (isa_flags & VX_ISA_EXT_TEX_DESC_CMP) != 0;
  if (cmp_f2) {
    std::cout << "compare: funct2 bit 1 "
              << (cmp_desc ? "names the descriptor (misa ext bit 29)" : "not read, stage 0") << std::endl;
  }
  if (cmp_desc && (isa_flags & VX_ISA_EXT_TEX_FMT) == 0) {
    std::cout << "FAILED: -Z descriptor needs the canonical layout (VX_CFG_EXT_TEX_FMT_ENABLE)" << std::endl;
    cleanup();
    return 1;
  }

  uint64_t num_threads, num_warps;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS,   &num_warps));

  std::cout << "src: " << src_width << "x" << src_height << " (" << src_bufsize << " bytes incl. mipmaps)" << std::endl;
  std::cout << "dst: " << dst_width << "x" << dst_height << " (" << dst_bufsize << " bytes)" << std::endl;

  // ---- load kernel module ----------------------------------------------
  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  if (fmt_format >= 0 && (isa_flags & VX_ISA_EXT_TEX_FMT) == 0) {
    std::cout << "FAILED: -F needs the TEX format extension (VX_CFG_EXT_TEX_FMT_ENABLE)" << std::endl;
    cleanup();
    return 1;
  }
  RT_CHECK(vx_module_get_kernel(module_, fmt_wide ? "kernel_main_fmtw"
                                         : (fmt_format >= 0) ? "kernel_main_fmt"
                                         : (bench_format >= 0) ? (bench_tight ? "kernel_main_bench_tight" : "kernel_main_bench")
                                         : (cmp_func >= 0) ? (cmp_f2 ? "kernel_main_cmp_f2" : "kernel_main_cmp")
                                         : lanes_mode ? "kernel_main_lanes"
                                         : (gather_comp >= 0) ? "kernel_main_gather"
                                         : border_mode ? "kernel_main_border" : "main",
                                &kernel));

  // ---- allocate device buffers -----------------------------------------
  // src_buffer is bound to the TEX unit (VX_DCR_TEX_ADDR); under VM its
  // reads translate through the socket unit MMU like any kernel access.
  RT_CHECK(vx_buffer_create(device, src_bufsize, VX_MEM_READ, &src_buffer));
  RT_CHECK(vx_buffer_address(src_buffer, &src_addr));
  // dst_buffer is kernel-written via the LSU only — no HW-block reader,
  // no need to pin (the per-core MMU translates the VA for the kernel).
  RT_CHECK(vx_buffer_create(device, dst_bufsize, VX_MEM_WRITE, &dst_buffer));
  RT_CHECK(vx_buffer_address(dst_buffer, &dst_addr));
  RT_CHECK(vx_enqueue_write(queue, src_buffer, 0, src_pixels.data(), src_bufsize, 0, nullptr, nullptr));

  // ---- pre-compute LOD + per-pixel delta -------------------------------
  // Match skybox kernel's lod selection: minification = max(width_ratio, height_ratio)
  // expressed as 16.16 fixed-point.
  uint64_t width_ratio_q16  = ((uint64_t)src_width  << 16) / dst_width;
  uint64_t height_ratio_q16 = ((uint64_t)src_height << 16) / dst_height;
  uint64_t minif_q16 = std::max(width_ratio_q16, height_ratio_q16);
  if (minif_q16 < (1ull << 16)) minif_q16 = 1ull << 16;
  // log2floor(minif_q16) - 16 = integer log2 of the minification ratio.
  int lod = 0;
  for (uint64_t v = minif_q16; v > (1ull << 16); v >>= 1) ++lod;
  if (lod > VX_TEX_LOD_MAX) lod = VX_TEX_LOD_MAX;
  uint32_t frac_q8 = (uint32_t)((minif_q16 - ((uint64_t)1 << (lod + 16))) >> (lod + 16 - 8));
  if (lod_override >= 0.0f) {
    float lam = lod_override > (float)VX_TEX_LOD_MAX ? (float)VX_TEX_LOD_MAX : lod_override;
    lod = (int)lam;
    frac_q8 = (uint32_t)((lam - (float)lod) * 256.0f) & 0xff;
  }

  uint32_t deltaX = ((uint32_t)1 << TEX_FXD_FRAC) / dst_width;
  uint32_t deltaY = ((uint32_t)1 << TEX_FXD_FRAC) / dst_height;

  // ---- configure TEX DCRs ----------------------------------------------
  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_TEX_STAGE,  0, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_TEX_DIM, (src_height << 16) | src_width, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_TEX_FORMAT, fmt_format >= 0 ? fmt_format
                                : bench_format >= 0 ? bench_format : format,
                                0, nullptr, nullptr));
  if (fmt_format >= 0) {
    RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_TEX_LAYOUT, fmt_layout, 0, nullptr, nullptr));
  }
  if (bench_format >= 0 && (isa_flags & VX_ISA_EXT_TEX_FMT)) {
    RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_TEX_LAYOUT, bench_layout, 0, nullptr, nullptr));
  }
  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_TEX_WRAP,   (wrap << 16) | wrap, 0, nullptr, nullptr));
  // filter: 0=POINT, 1=BILINEAR, 2=two-level blend composed in the shader (two
  // samples and a lerp) over point taps, 3=the same asked of the texture unit,
  // 4=composed in the shader over bilinear taps, 5=the same asked of the unit.
  //
  // Each pair must produce the identical image: the unit blends the two levels
  // with the same weights over the same texels, so the only thing that differs
  // is who does it. That is why 3 and 5 have no reference of their own and are
  // checked against 2's and 4's.
  //
  // 4/5 are the combination a real trilinear sampler uses -- bilinear taps at
  // each of two levels -- and are the only modes where the per-level tap
  // addressing has to be right at both levels rather than only the lower one.
  const bool bilinear_taps = (filter == VX_TEX_FILTER_BILINEAR || filter == 4 || filter == 5);
  const bool unit_mip      = (filter == 3 || filter == 5);
  const bool shader_mip    = (filter == 2 || filter == 4);
  uint32_t filter_dcr = (bilinear_taps ? VX_TEX_FILTER_BILINEAR : VX_TEX_FILTER_POINT)
                      | (reduction << VX_TEX_FILTER_REDUCTION_SHIFT);
  // the unit blends two levels: 3 over point taps, 5 over bilinear taps
  // (bilinear_taps), the -X bench without -g over bilinear taps
  if (unit_mip || (bench_format >= 0 && !filter_set)) {
    filter_dcr |= VX_TEX_FILTER_MIP_LINEAR;
  }
  if (bench_format >= 0 && !filter_set) {
    filter_dcr |= VX_TEX_FILTER_BILINEAR;
  }
  if (cmp_func >= 0) {
    // a descriptor compare must not take the stage's function: the stage gets
    // the complement
    filter_dcr |= (uint32_t)(cmp_desc ? 7 - cmp_func : cmp_func) << VX_TEX_FILTER_COMPARE_SHIFT;
  }
  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_TEX_FILTER, filter_dcr, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_TEX_ADDR,   src_addr / 64, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_TEX_BORDER,
                                cmp_func >= 0 ? kBorderDepth : kBorderColor, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_TEX_LAYER_STRIDE,
                                (lanes_mode || cmp_func >= 0) ? layer_stride : 0u,
                                0, nullptr, nullptr));
  // Every entry, not only the levels the chain has: a sampler's lod clamp is
  // independent of the chain length, so the unit can be asked for a level past
  // the end, and an entry left unwritten sends it at an address nothing owns.
  // Levels past the last repeat it, which is the offset table the driver builds.
  const uint32_t last_lod = (uint32_t)mip_offsets.size() - 1;
  for (uint32_t i = 0; i <= (uint32_t)VX_TEX_LOD_MAX; ++i) {
    RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_TEX_MIPOFF(i),
                                  mip_offsets[i <= last_lod ? i : last_lod], 0, nullptr, nullptr));
  }

  // ---- pack kernel arg + launch ----------------------------------------
  kernel_arg_t kernel_arg = {};
  kernel_arg.dst_addr      = dst_addr;
  kernel_arg.dst_width     = dst_width;
  kernel_arg.dst_height    = dst_height;
  kernel_arg.dst_pitch     = dst_pitch;
  kernel_arg.dst_stride    = (uint8_t)dst_bpp;
  kernel_arg.filter           = (uint8_t)filter;
  kernel_arg.use_trilinear    = shader_mip ? 1 : 0;
  kernel_arg.deltaX        = deltaX;
  kernel_arg.deltaY        = deltaY;
  // Asking the unit for the blend means handing it the level and the weight in
  // one operand: an integer level with the weight in its low bits. The shader
  // path keeps them apart because it applies the weight itself.
  kernel_arg.lod           = unit_mip
                           ? (((uint32_t)lod << VX_TEX_LOD_FRAC_BITS) | (frac_q8 & 0xff))
                           : (uint32_t)lod;
  kernel_arg.frac          = frac_q8;
  // Twice the texture across the destination, centred: a quarter of the width
  // falls off each side.
  const int32_t kOne = (int32_t)1 << TEX_FXD_FRAC;
  kernel_arg.uv_delta = (int32_t)(deltaX * 2);
  kernel_arg.uv_bias  = (kernel_arg.uv_delta >> 1) - (kOne / 2);
  kernel_arg.gather_comp = gather_comp >= 0 ? (uint32_t)gather_comp : 0u;
  kernel_arg.fmt_mix = fmt_mix ? 1u : 0u;
  if (cmp_desc) {
    // the depth texture as a descriptor: one level, two layers in the
    // canonical layout (HW_LAYOUT index 3: rows w * bpp bytes apart, layers
    // h rows apart), which is how -z packed them
    const uint32_t bpp = gfx_tex::FormatStride(format);
    if (layer_stride != src_width * src_height * bpp) {
      std::cout << "FAILED: -Z descriptor: layer stride " << layer_stride << " is not canonical" << std::endl;
      cleanup();
      return 1;
    }
    gfx_sw_texstate_t ts;
    memset(&ts, 0, sizeof ts);
    ts.base = src_addr;
    ts.logdim = (src_logheight << 16) | src_logwidth;
    ts.format = (uint32_t)format;
    ts.filter = GFX_SW_TEX_FILTER_HW_DESC | (3u << GFX_SW_TEX_FILTER_HW_LAYOUT_SHIFT)
              | (reduction << VX_TEX_FILTER_REDUCTION_SHIFT) | gfx_sw_tex_filter_hw_cmp_pack((uint32_t)cmp_func);
    ts.wrap = (wrap << 16) | wrap;
    ts.width = src_width;
    ts.height = src_height;
    ts.border = kBorderDepth;
    ts.compare_func = (uint32_t)cmp_func;
    ts.depth = 2;
    ts.levels = 1;
    RT_CHECK(vx_buffer_create(device, sizeof ts, VX_MEM_READ, &desc_buffer));
    RT_CHECK(vx_buffer_address(desc_buffer, &kernel_arg.cmp_desc));
    RT_CHECK(vx_enqueue_write(queue, desc_buffer, 0, &ts, sizeof ts, 0, nullptr, nullptr));
  }
  if (bench_format >= 0) {
    // trilinear between levels 0 and 1, half and half; a sixteenth of a level-1
    // texel between samples
    kernel_arg.lod = (!filter_set || unit_mip) ? ((0u << VX_TEX_LOD_FRAC_BITS) | 128u) : 0u;
    kernel_arg.bench_pair = gfx_tex::TexFmtClass(bench_format) == gfx_tex::TEX_FMT_CLASS_WIDE4;
    kernel_arg.bench_step = kOne / 512;
    std::cout << "bench: VX format " << bench_format << ", layout 0x" << std::hex << bench_layout
              << std::dec << ", pair op " << kernel_arg.bench_pair << std::endl;
  }

  // 2D launch: gx ranges [0, dst_width), gy ranges [0, dst_height).
  // block_x fills one CTA: num_threads × num_warps, capped at dst_width.
  uint32_t block_x = std::min<uint32_t>((uint32_t)(num_threads * num_warps), dst_width);
  uint32_t block_y = 1;
  uint32_t grid_x  = (dst_width  + block_x - 1) / block_x;
  uint32_t grid_y  = (dst_height + block_y - 1) / block_y;
  uint32_t grid[2]  = { grid_x, grid_y };
  uint32_t block[2] = { block_x, block_y };
  std::cout << "launch grid=" << grid_x << "x" << grid_y
            << ", block=" << block_x << "x" << block_y
            << ", lod=" << lod << std::endl;

  auto t0 = std::chrono::high_resolution_clock::now();
  vx_event_h launch_ev = nullptr;
  {
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &kernel_arg;
    li.args_size    = sizeof(kernel_arg);
    li.ndim         = 2;
    li.grid_dim[0]  = grid[0];
    li.grid_dim[1]  = grid[1];
    li.block_dim[0] = block[0];
    li.block_dim[1] = block[1];
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }
  RT_CHECK(vx_event_wait_value(launch_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(launch_ev);
  auto t1 = std::chrono::high_resolution_clock::now();
  printf("Elapsed time: %.2f ms\n",
         std::chrono::duration<double, std::milli>(t1 - t0).count());

  // ---- save output PNG --------------------------------------------------
  if (output_file && strcmp(output_file, "null") != 0) {
    std::vector<uint8_t> dst_pixels(dst_bufsize);
    {
      vx_event_h read_ev = nullptr;
      RT_CHECK(vx_enqueue_read(queue, dst_pixels.data(), dst_buffer, 0, dst_bufsize, 0, nullptr, &read_ev));
      RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
      vx_event_release(read_ev);
    }
    RT_CHECK(SaveImage(output_file, FORMAT_A8R8G8B8, dst_pixels.data(),
                       dst_width, dst_height, dst_pitch));
  }

  // ---- border check -----------------------------------------------------
  // Taken where a border and a clamp disagree: outside the texture. A pixel
  // every one of whose taps left [0,1) must be exactly the border colour, and
  // the middle of the image must still be texture. The half-texel band either
  // side of the edge is skipped -- there a bilinear tap set straddles the
  // boundary and the answer is a blend, which this check does not model.
  // ---- unit level blend against the shader's ------------------------------
  // 3 and 5 (the unit blends the two levels) have no reference image of their
  // own: without -r, the same launch runs again as 2 or 4 (two samples and the
  // lerp in the shader, same taps and weights) and the two images must match
  // byte for byte.
  int mip_errors = 0;
  if (unit_mip && !reference_file && !lanes_mode && gather_comp < 0 && cmp_func < 0
   && fmt_format < 0 && bench_format < 0) {
    auto read_dst = [&](std::vector<uint32_t>& v) {
      v.resize(dst_bufsize / 4);
      vx_event_h read_ev = nullptr;
      RT_CHECK(vx_enqueue_read(queue, v.data(), dst_buffer, 0, dst_bufsize, 0, nullptr, &read_ev));
      RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
      vx_event_release(read_ev);
      return 0;
    };
    std::vector<uint32_t> unit_dst, shader_dst;
    if (read_dst(unit_dst) != 0) return -1;
    uint32_t shader_dcr = (bilinear_taps ? VX_TEX_FILTER_BILINEAR : VX_TEX_FILTER_POINT)
                        | (reduction << VX_TEX_FILTER_REDUCTION_SHIFT);
    RT_CHECK(vx_enqueue_dcr_write(queue, VX_DCR_TEX_FILTER, shader_dcr, 0, nullptr, nullptr));
    kernel_arg_t shader_arg = kernel_arg;
    shader_arg.filter        = (uint8_t)(filter - 1);
    shader_arg.use_trilinear = 1;
    shader_arg.lod           = (uint32_t)lod;
    vx_event_h ev = nullptr;
    {
      vx_launch_info_t li = {};
      li.struct_size  = sizeof(li);
      li.kernel       = kernel;
      li.args_host    = &shader_arg;
      li.args_size    = sizeof(shader_arg);
      li.ndim         = 2;
      li.grid_dim[0]  = grid[0];
      li.grid_dim[1]  = grid[1];
      li.block_dim[0] = block[0];
      li.block_dim[1] = block[1];
      RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &ev));
    }
    RT_CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(ev);
    if (read_dst(shader_dst) != 0) return -1;
    for (uint32_t y = 0; y < dst_height; ++y) {
      for (uint32_t x = 0; x < dst_width; ++x) {
        const uint32_t i = x + y * (dst_pitch / 4);
        if (unit_dst[i] != shader_dst[i]) {
          if (mip_errors < 8) {
            std::cout << "FAILED: unit level blend at (" << x << "," << y << "): got 0x" << std::hex
                      << unit_dst[i] << ", the shader's 0x" << shader_dst[i] << std::dec << std::endl;
          }
          ++mip_errors;
        }
      }
    }
    if (mip_errors == 0) {
      std::cout << "mip: " << dst_width * dst_height
                << " px of the unit's level blend matched the shader's" << std::endl;
    } else {
      std::cout << "FAILED: " << mip_errors << " px of the unit's level blend differ from the shader's" << std::endl;
    }
  }

  int border_errors = 0;
  if (border_mode && !lanes_mode && gather_comp < 0 && cmp_func < 0 && fmt_format < 0) {
    std::vector<uint32_t> dst(dst_bufsize / 4);
    {
      vx_event_h read_ev = nullptr;
      RT_CHECK(vx_enqueue_read(queue, dst.data(), dst_buffer, 0, dst_bufsize, 0, nullptr, &read_ev));
      RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
      vx_event_release(read_ev);
    }
    const int32_t one  = (int32_t)1 << TEX_FXD_FRAC;
    const int32_t half = one / (int32_t)(2 * src_width);   // one half-texel
    uint32_t outside = 0, inside = 0;
    for (uint32_t y = 0; y < dst_height && border_errors < 16; ++y) {
      for (uint32_t x = 0; x < dst_width && border_errors < 16; ++x) {
        int32_t u = kernel_arg.uv_bias + kernel_arg.uv_delta * (int32_t)x;
        int32_t v = kernel_arg.uv_bias + kernel_arg.uv_delta * (int32_t)y;
        bool all_out = (u < -half || u >= one + half) || (v < -half || v >= one + half);
        bool all_in  = (u >= half && u < one - half) && (v >= half && v < one - half);
        uint32_t got = dst[x + y * (dst_pitch / 4)];
        if (all_out) {
          ++outside;
          if (got != kBorderColor) {
            std::cout << "FAILED: outside the texture at (" << x << "," << y
                      << "): got 0x" << std::hex << got << ", expected the border 0x"
                      << kBorderColor << std::dec << std::endl;
            ++border_errors;
          }
        } else if (all_in) {
          ++inside;
          if (got == kBorderColor) {
            std::cout << "FAILED: inside the texture at (" << x << "," << y
                      << ") returned the border colour" << std::endl;
            ++border_errors;
          }
        }
      }
    }
    // A span that never left the texture, or never entered it, would pass the
    // two checks above vacuously.
    if (outside == 0 || inside == 0) {
      std::cout << "FAILED: the sampled span did not straddle the texture edge ("
                << outside << " outside, " << inside << " inside)" << std::endl;
      ++border_errors;
    } else {
      std::cout << "border: " << outside << " px outside took the border colour, "
                << inside << " px inside kept their texels" << std::endl;
    }
  }

  // ---- format check ------------------------------------------------------
  // Every pixel against the unit's golden model at the same operand: the
  // level's canonical pitch and layer offset, the taps, each tap decoded by
  // TexFmtDecodeNarrow (a border tap takes the border colour), the 8-bit
  // filter, and the 8-bit level blend.
  int fmt_errors = 0;
  if (fmt_format >= 0) {
    std::vector<uint32_t> dst(dst_bufsize / 4);
    {
      vx_event_h read_ev = nullptr;
      RT_CHECK(vx_enqueue_read(queue, dst.data(), dst_buffer, 0, dst_bufsize, 0, nullptr, &read_ev));
      RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
      vx_event_release(read_ev);
    }
    const bool blk = gfx_tex::TexIsBlockFormat(fmt_format);
    const uint32_t bytes = blk ? gfx_tex::TexBlockBytes(fmt_format) : gfx_tex::FormatStride(fmt_format);
    uint32_t used_layers = 0, used_levels = 0, filtered = 0;
    for (uint32_t y = 0; y < dst_height && fmt_errors < 16; ++y) {
      for (uint32_t x = 0; x < dst_width && fmt_errors < 16; ++x) {
        const uint32_t op = fmt_tex_op(x, y, fmt_mix ? 1u : 0u);
        const uint32_t layer = (op >> VX_TEX_ARG_LAYER_SHIFT) & ((1u << VX_TEX_ARG_LAYER_BITS) - 1u);
        const bool bil = (op >> VX_TEX_ARG_BILINEAR) & 1u;
        const bool mip = (op >> VX_TEX_ARG_MIP_LINEAR) & 1u;
        const uint32_t li = mip ? ((op >> VX_TEX_LOD_FRAC_BITS) & 0xfu) : (op & 0xfu);
        const uint32_t frac = mip ? (op & ((1u << VX_TEX_LOD_FRAC_BITS) - 1u)) : 0u;
        const int32_t fu = kernel_arg.uv_bias + kernel_arg.uv_delta * (int32_t)x;
        const int32_t fv = kernel_arg.uv_bias + kernel_arg.uv_delta * (int32_t)y;
        uint32_t c[2] = { 0, 0 };
        gfx_tex::TexelRequest wrq[2] = {};
        uint32_t wtaps[2][8] = {};
        for (uint32_t k = 0; k < (mip ? 2u : 1u); ++k) {
          const uint32_t l = li + k;
          uint32_t pitch, rows;
          gfx_tex::TexLayoutLevelB(fmt_layout, blk, bytes, src_width, src_height, l, &pitch, &rows);
          const uint64_t base = mip_offsets[l] + (uint64_t)layer * rows * pitch;
          gfx_tex::TexelRequest rq = gfx_tex::tex_compute_request(
              base, 0, (uint32_t)fmt_format, bil ? VX_TEX_FILTER_BILINEAR : VX_TEX_FILTER_POINT,
              (wrap << 16) | wrap, fu, fv, l, src_width, src_height, kBorderColor, pitch);
          if (fmt_wide) {
            wrq[k] = rq;
            for (uint32_t j = 0; j < 4; ++j) {
              uint32_t w[4];
              memcpy(w, &src_pixels[rq.addr[j]], 16);
              for (uint32_t pr = 0; pr < 2; ++pr) {
                wtaps[pr][k * 4 + j] = ((rq.border_mask >> j) & 1u)
                                     ? gfx_tex::TexFmtBorderWide(kBorderColor, pr)
                                     : gfx_tex::TexFmtDecodeWide((uint32_t)fmt_format, w, rq.sub[j], pr);
              }
            }
            continue;
          }
          uint32_t taps[4] = { 0, 0, 0, 0 };
          for (uint32_t j = 0; j < (bil ? 4u : 1u); ++j) {
            if ((rq.border_mask >> j) & 1u) {
              taps[j] = kBorderColor;
              continue;
            }
            uint32_t w[4];
            memcpy(w, &src_pixels[rq.addr[j]], 16);
            taps[j] = gfx_tex::TexFmtDecodeNarrow((uint32_t)fmt_format, w, rq.sub[j]);
          }
          rq.format = VX_TEX_FORMAT_A8R8G8B8;
          rq.border_mask = 0;
          c[k] = gfx_tex::tex_apply_filter(rq, taps);
        }
        if (fmt_wide) {
          // the taps the unit fetches (TexCore's need mask), then the wide filter
          const uint32_t levels = (mip && frac) ? 2u : 1u;
          uint32_t need = 0;
          for (uint32_t k = 0; k < levels; ++k) {
            if (!bil) { need |= 1u << (k * 4); continue; }
            for (uint32_t j = 0; j < 4; ++j) {
              if (((j & 1u) && wrq[k].alpha == 0) || ((j & 2u) && wrq[k].beta == 0)) continue;
              need |= 1u << (k * 4 + j);
            }
          }
          for (uint32_t pr = 0; pr < 2 && fmt_errors < 16; ++pr) {
            const uint32_t want = gfx_tex::tex_wide_apply(wrq, wtaps[pr], need, levels, frac);
            const uint32_t got = dst[2 * x + pr + y * (dst_pitch / 4)];
            if (got != want) {
              std::cout << "FAILED: format " << fmt_format << " at (" << x << "," << y << ") op=0x"
                        << std::hex << op << " pair " << pr << ": got 0x" << got << ", expected 0x" << want
                        << std::dec << std::endl;
              ++fmt_errors;
            }
          }
          used_layers |= 1u << layer;
          used_levels |= 1u << li;
          filtered += bil;
          continue;
        }
        const uint32_t want = mip ? gfx_tex::TexLodLerp(c[0], c[1], frac) : c[0];
        const uint32_t got = dst[x + y * (dst_pitch / 4)];
        used_layers |= 1u << layer;
        used_levels |= 1u << li;
        filtered += bil;
        if (got != want) {
          std::cout << "FAILED: format " << fmt_format << " at (" << x << "," << y << ") op=0x"
                    << std::hex << op << ": got 0x" << got << ", expected 0x" << want
                    << std::dec << std::endl;
          ++fmt_errors;
        }
      }
    }
    if (fmt_errors == 0) {
      std::cout << "format: " << dst_width * dst_height << " px of VX format " << fmt_format
                << " (layout 0x" << std::hex << fmt_layout << ", layers 0x" << used_layers
                << ", levels 0x" << used_levels << std::dec << ", " << filtered
                << " bilinear) matched the golden model" << std::endl;
    }
  }

  // ---- lanes check -------------------------------------------------------
  // Every pixel against the software sampler the unit mirrors, at the same
  // operand: its layer, tap and level blend.
  int lane_errors = 0;
  if (lanes_mode || gather_comp >= 0 || cmp_func >= 0) {
    std::vector<uint32_t> dst(dst_bufsize / 4);
    {
      vx_event_h read_ev = nullptr;
      RT_CHECK(vx_enqueue_read(queue, dst.data(), dst_buffer, 0, dst_bufsize, 0, nullptr, &read_ev));
      RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
      vx_event_release(read_ev);
    }
    gfx_sw::TexState st = {};
    st.base = (uint64_t)(uintptr_t)src_pixels.data();
    for (uint32_t i = 0; i <= (uint32_t)VX_TEX_LOD_MAX; ++i) {
      st.mip_off[i] = mip_offsets[i <= last_lod ? i : last_lod];
    }
    st.logdim = (src_logheight << 16) | src_logwidth;
    st.format = cmp_func >= 0 ? (uint32_t)format : (uint32_t)VX_TEX_FORMAT_A8R8G8B8;
    st.compare_func = cmp_func >= 0 ? (uint32_t)cmp_func : 0u;
    st.filter = reduction << VX_TEX_FILTER_REDUCTION_SHIFT;
    st.wrap = (wrap << 16) | wrap;
    st.width = src_width;
    st.height = src_height;
    st.border = kBorderColor;
    st.border_t[0] = kBorderDepth;
    gfx_sw::tex_packed_pitches(st, layer_stride);
    st.depth = 2;
    st.levels = last_lod + 1;
    st.swizzle = 0u | (1u << 3) | (2u << 6) | (3u << 9);
    for (uint32_t y = 0; y < dst_height && lane_errors < 16; ++y) {
      for (uint32_t x = 0; x < dst_width && lane_errors < 16; ++x) {
        if (cmp_func >= 0) {
          const int32_t fu = kernel_arg.uv_bias + kernel_arg.uv_delta * (int32_t)x;
          const int32_t fv = kernel_arg.uv_bias + kernel_arg.uv_delta * (int32_t)y;
          const uint32_t filt = cmp_bilinear(x, y) ? (uint32_t)VX_TEX_FILTER_BILINEAR
                                                   : (uint32_t)VX_TEX_FILTER_POINT;
          const uint32_t want = gfx_sw::tex_shadow_sw(st, fu, fv, cmp_ref_bits(x, y), filt,
                                                      cmp_layer(x, y), 0);
          const uint32_t got = dst[x + y * (dst_pitch / 4)];
          if (got != want) {
            std::cout << "FAILED: compare at (" << x << "," << y << "): got 0x" << std::hex
                      << got << ", expected 0x" << want << std::dec << std::endl;
            ++lane_errors;
          }
          continue;
        }
        if (gather_comp >= 0) {
          const int32_t fu = kernel_arg.uv_bias + kernel_arg.uv_delta * (int32_t)x;
          const int32_t fv = kernel_arg.uv_bias + kernel_arg.uv_delta * (int32_t)y;
          const uint32_t want = gfx_sw::tex_gather_sw(st, fu, fv, (uint32_t)gather_comp, 0);
          const uint32_t got = dst[x + y * (dst_pitch / 4)];
          if (got != want) {
            std::cout << "FAILED: gather at (" << x << "," << y << "): got 0x" << std::hex << got
                      << ", expected 0x" << want << std::dec << std::endl;
            ++lane_errors;
          }
          continue;
        }
        const uint32_t op = lanes_tex_op(x, y, (uint32_t)lod);
        const uint32_t layer = (op >> VX_TEX_ARG_LAYER_SHIFT) & ((1u << VX_TEX_ARG_LAYER_BITS) - 1u);
        const uint32_t filt = ((op >> VX_TEX_ARG_BILINEAR) & 1u)
                            | (((op >> VX_TEX_ARG_MIP_LINEAR) & 1u) ? (uint32_t)VX_TEX_FILTER_MIP_LINEAR : 0u);
        const uint32_t level = op & ((1u << VX_TEX_ARG_LANE_FILTER) - 1u);
        const int32_t fu = kernel_arg.uv_bias + kernel_arg.uv_delta * (int32_t)x;
        const int32_t fv = kernel_arg.uv_bias + kernel_arg.uv_delta * (int32_t)y;
        const uint32_t want = gfx_sw::tex_sample_sw_layer(st, fu, fv, level, layer, filt);
        const uint32_t got = dst[x + y * (dst_pitch / 4)];
        if (got != want) {
          std::cout << "FAILED: lane sample at (" << x << "," << y << ") op=0x" << std::hex << op
                    << ": got 0x" << got << ", expected 0x" << want << std::dec << std::endl;
          ++lane_errors;
        }
      }
    }
    // A compare that came back all 0 or all 1 would match vacuously: the image
    // has to hold failed and passed pixels, and partly filtered ones too unless
    // the function is an equality (whose footprints rarely mix). Constant
    // functions are exempt, and so is an equality on a unorm format: its exact
    // compare holds only where the reference is 0 or 1, so it is all but
    // constant there.
    const bool cmp_equality = cmp_func == VX_OM_DEPTH_FUNC_EQUAL
                           || cmp_func == VX_OM_DEPTH_FUNC_NOTEQUAL;
    if (cmp_func >= 0 && cmp_func != VX_OM_DEPTH_FUNC_ALWAYS && cmp_func != VX_OM_DEPTH_FUNC_NEVER
        && !(cmp_equality && format != VX_TEX_FORMAT_D32F)) {
      uint32_t zeros = 0, ones = 0, partial = 0;
      for (uint32_t i = 0; i < dst_width * dst_height; ++i) {
        const uint32_t r = dst[(i % dst_width) + (i / dst_width) * (dst_pitch / 4)];
        zeros += r == 0u;
        ones += r == 0x3f800000u;
        partial += r != 0u && r != 0x3f800000u;
      }
      std::cout << "compare: " << zeros << " px 0, " << ones << " px 1, " << partial
                << " px filtered between" << std::endl;
      if (!zeros || !ones || (!partial && !cmp_equality)) {
        std::cout << "FAILED: the compare did not produce all three outcomes" << std::endl;
        ++lane_errors;
      }
    }
    if (lane_errors == 0) {
      std::cout << (cmp_func >= 0 ? "compare: " : gather_comp >= 0 ? "gather: " : "lanes: ")
                << dst_width * dst_height
                << " px matched the software sampler" << std::endl;
    }
  }

  cleanup();

  if (border_errors != 0 || lane_errors != 0 || fmt_errors != 0 || mip_errors != 0) {
    return 1;
  }
  if (lanes_mode || gather_comp >= 0 || cmp_func >= 0 || bench_format >= 0 || fmt_format >= 0) {
    std::cout << "PASSED!" << std::endl;
    return 0;
  }

  // ---- compare to reference --------------------------------------------
  if (reference_file) {
    auto reference_file_s = resolve_path(reference_file, ASSETS_PATHS);
    auto errors = CompareImages(output_file, reference_file_s.c_str(), FORMAT_A8R8G8B8);
    if (0 == errors) {
      std::cout << "PASSED!" << std::endl;
    } else {
      std::cout << "FAILED: " << errors << " errors against reference" << std::endl;
      return 1;  // non-zero exit on mismatch (error count truncates mod 256 as a code)
    }
  } else {
    std::cout << "PASSED!" << std::endl;
  }

  return 0;
}
