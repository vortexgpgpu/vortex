// The software output-merger's merges built for a known attachment format
// (gfx_sw::om_fragment_*_fixed, the form a fragment kernel compiled for its
// attachments' formats calls) against the merge as it was written before the
// per-format and per-attachment decisions were hoisted: one blend factor and
// one equation per channel, the clamp as a select. Each case draws one random
// merger state for the warp, as a draw has, and every lane its own source and
// destination, so the merges run divergent on the data; every result must be
// the reference's to the bit.

#include <vx_spawn2.h>
#include "common.h"
#include "gfx_sw.h"

using namespace gfx_sw;

namespace {

struct rng_t {
  uint32_t s;
  uint32_t next() {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
  }
  uint32_t below(uint32_t n) { return next() % n; }
};

// A colour lane: the boundary values of the clamps and the encoders, and
// numbers on either side of them.
uint32_t rand_lane(rng_t& r) {
  static const uint32_t kSpecial[] = {
      0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x3f000000u, 0x40000000u,
      0x7fc00000u, 0xffc00000u, 0x7f800000u, 0xff800000u, 0x00000001u, 0x3f7fffffu,
      0x3f800001u, 0x477fe000u, 0x47800000u, 0x38800000u, 0x33800000u};
  switch (r.below(4)) {
  case 0:
    return kSpecial[r.below(sizeof(kSpecial) / sizeof(kSpecial[0]))];
  case 1:
    return r.next();
  default: {
    // [-0.5, 1.5) in 1/4096 steps
    const float f = (float)(int32_t)r.below(8192) / 4096.0f - 0.5f;
    return om_f_bits(f);
  }
  }
}

// The half-float conversions as gfx_sw.h wrote them before the device took a
// branch-free form (om_float_to_half, and gfx_tex::HalfToFloat for decode).
uint32_t ref_float_to_half(float f) {
  uint32_t x = om_f_bits(f);
  uint32_t sign = (x >> 16) & 0x8000u;
  uint32_t exp  = (x >> 23) & 0xffu;
  uint32_t man  = x & 0x7fffffu;
  if (exp == 0xffu) {
    return sign | 0x7c00u | (man ? 0x200u : 0u);
  }
  int32_t e = (int32_t)exp - 127 + 15;
  if (e >= 0x1f) {
    return sign | 0x7c00u;
  }
  if (e <= 0) {
    if (e < -10) {
      return sign;
    }
    man |= 0x800000u;
    uint32_t shift = (uint32_t)(14 - e);
    uint32_t h = man >> shift;
    uint32_t rem = man & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (h & 1u))) {
      h++;
    }
    return sign | h;
  }
  uint32_t h = ((uint32_t)e << 10) | (man >> 13);
  uint32_t rem = man & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) {
    h++;
  }
  return sign | h;
}

uint32_t ref_field_decode(uint32_t kind, uint32_t width, uint32_t v) {
  if (kind == OM_KIND_FLOAT && width == 16u) {
    return om_f_bits(gfx_tex::HalfToFloat((uint16_t)v));
  }
  return om_field_decode(kind, width, v);
}

uint32_t ref_field_encode(uint32_t kind, uint32_t width, uint32_t lane) {
  if (kind == OM_KIND_FLOAT && width == 16u) {
    return ref_float_to_half(om_bits_f(lane));
  }
  return om_field_encode(kind, width, lane);
}

// The merge before the hoist (sw/common/gfx_sw.h, om_wide_color_rmw).
float ref_clamp01(float f) {
  return (f > 0.0f) ? ((f < 1.0f) ? f : 1.0f) : 0.0f;
}

// With `bad`, the reference blends channel 0 with its factors swapped: a merge
// the checks must tell apart.
void ref_wide_color_rmw(const om_color_t& c, uintptr_t c_addr, const uint32_t src[4],
                        const uint32_t* src1, bool bad) {
  const om_wide_fmt g = om_wide_geom(c.color_format);
  const bool is_int = (g.kind == OM_KIND_UINT || g.kind == OM_KIND_SINT);
  const bool logic = (c.blend_mode_rgb == VX_OM_BLEND_MODE_LOGICOP) && g.kind != OM_KIND_FLOAT;
  const bool blending = c.blend_enabled && !is_int && !logic;
  uint32_t m4 = c.cbuf_writemask4 & ((1u << g.nch) - 1u);
  if (m4 == 0) {
    return;
  }
  uint32_t raw[4];
  const bool full = (m4 == ((1u << g.nch) - 1u));
  if (!full || blending || logic) {
    om_wide_load_raw(c_addr, g.bpp, raw);
  } else {
    raw[0] = raw[1] = raw[2] = raw[3] = 0;
  }
  float sf[4], df[4], cf[4], s1f[4];
  if (blending) {
    for (uint32_t ch = 0; ch < 4; ++ch) {
      cf[ch] = om_bits_f(c.blend_constf[ch]);
      s1f[ch] = src1 ? om_bits_f(src1[ch]) : 0.0f;
      sf[ch] = om_bits_f(src[ch]);
      if (ch < g.nch) {
        df[ch] = om_bits_f(ref_field_decode(g.kind, g.width[ch], om_field_get(raw, g.off[ch], g.width[ch])));
      } else {
        df[ch] = (ch == 3u) ? 1.0f : 0.0f;
      }
      if (g.kind == OM_KIND_UNORM) {
        sf[ch] = ref_clamp01(sf[ch]);
        s1f[ch] = ref_clamp01(s1f[ch]);
        cf[ch] = ref_clamp01(cf[ch]);
      } else if (g.kind == OM_KIND_SNORM) {
        sf[ch] = om_clamp_snorm(sf[ch]);
        s1f[ch] = om_clamp_snorm(s1f[ch]);
        cf[ch] = om_clamp_snorm(cf[ch]);
      }
    }
  }
  for (uint32_t ch = 0; ch < g.nch; ++ch) {
    if (!((m4 >> ch) & 1u)) {
      continue;
    }
    uint32_t lane = src[ch];
    if (blending) {
      const bool alpha = (ch == 3u);
      float fs = om_blend_factor_f(alpha ? c.blend_src_a : c.blend_src_rgb, ch, sf, df, cf, s1f);
      float fd = om_blend_factor_f(alpha ? c.blend_dst_a : c.blend_dst_rgb, ch, sf, df, cf, s1f);
      if (bad && ch == 0u) {
        const float t = fs;
        fs = fd;
        fd = t;
      }
      float r = om_blend_op_f(alpha ? c.blend_mode_a : c.blend_mode_rgb, sf[ch], df[ch], fs, fd);
      if (g.kind == OM_KIND_UNORM) {
        r = ref_clamp01(r);
      } else if (g.kind == OM_KIND_SNORM) {
        r = om_clamp_snorm(r);
      }
      lane = om_f_bits(r);
    }
    uint32_t v = ref_field_encode(g.kind, g.width[ch], lane);
    if (logic) {
      v = DoLogicOp(c.logic_op, v, om_field_get(raw, g.off[ch], g.width[ch]));
    }
    om_field_set(raw, g.off[ch], g.width[ch], v);
  }
  om_wide_store_raw(c_addr, g.bpp, raw);
}

// The reference colour merge into the texel at c.cbuf_base: the pre-hoist merge
// for a wide format, the unchanged 8-bit one for any other.
__attribute__((noinline)) void ref_color_rmw(const om_color_t& c, const uint32_t* lanes,
                                             const uint32_t* src1, bool bad) {
  if (!c.color_write) {
    return;
  }
  if (om_is_wide(c.color_format)) {
    ref_wide_color_rmw(c, (uintptr_t)c.cbuf_base, lanes, src1, bad);
  } else {
    om_lanes_color_rmw_at(c, (uintptr_t)c.cbuf_base, lanes, src1);
    if (bad) {
      reinterpret_cast<uint8_t*>((uintptr_t)c.cbuf_base)[0] ^= 1u;
    }
  }
}

// The general merge (the format a value the code does not know).
__attribute__((noinline)) void gen_color_rmw(const om_color_t& c, const uint32_t* lanes,
                                             const uint32_t* src1) {
  om_lanes_color_rmw_at(c, (uintptr_t)c.cbuf_base, lanes, src1);
}

// A random attachment descriptor of format `fmt` over the texel `texel`.
om_color_t rand_color(rng_t& r, uint32_t fmt, uint32_t* texel) {
  om_color_t c = {};
  c.cbuf_base = (uint64_t)(uintptr_t)texel;
  c.color_format = fmt;
  // now and then a logic op, or a mode out of range (which adds)
  c.blend_mode_rgb = r.below(16) ? r.below(5) : 5u + r.below(3);
  c.blend_mode_a = r.below(16) ? r.below(5) : 7u;   // an out-of-range mode too
  c.blend_src_rgb = r.below(20);                     // 19 is out of range
  c.blend_src_a = r.below(20);
  c.blend_dst_rgb = r.below(20);
  c.blend_dst_a = r.below(20);
  c.blend_const = r.next();
  c.logic_op = r.below(16);
  c.cbuf_writemask4 = r.below(4) ? 0xfu : r.below(16);
  for (uint32_t ch = 0; ch < 4; ++ch) {
    c.blend_constf[ch] = rand_lane(r);
  }
  resolve_om_color(c);
  if (r.below(8) == 0) {
    c.blend_enabled = 0;
  }
  return c;
}

// An om_state_t whose colour fields are `c`'s and whose depth/stencil test is
// off, for the single-attachment merges.
om_state_t state_of(const om_color_t& c, uint32_t* zbuf) {
  om_state_t s = {};
  s.depth_func = VX_OM_DEPTH_FUNC_ALWAYS;
  for (int f = 0; f < 2; ++f) {
    s.stencil_func[f] = VX_OM_DEPTH_FUNC_ALWAYS;
    s.stencil_zpass[f] = VX_OM_STENCIL_OP_KEEP;
    s.stencil_zfail[f] = VX_OM_STENCIL_OP_KEEP;
    s.stencil_fail[f] = VX_OM_STENCIL_OP_KEEP;
  }
  s.zbuf_base = (uint64_t)(uintptr_t)zbuf;
  resolve_om_state(s);
  s.cbuf_base = c.cbuf_base;
  s.cbuf_pitch = c.cbuf_pitch;
  s.blend_mode_rgb = c.blend_mode_rgb;
  s.blend_mode_a = c.blend_mode_a;
  s.blend_src_rgb = c.blend_src_rgb;
  s.blend_src_a = c.blend_src_a;
  s.blend_dst_rgb = c.blend_dst_rgb;
  s.blend_dst_a = c.blend_dst_a;
  s.blend_const = c.blend_const;
  s.logic_op = c.logic_op;
  s.cbuf_writemask4 = c.cbuf_writemask4;
  s.color_format = c.color_format;
  s.blend_enabled = c.blend_enabled;
  s.cbuf_writemask = c.cbuf_writemask;
  s.color_read = c.color_read;
  s.color_write = c.color_write;
  for (uint32_t ch = 0; ch < 4; ++ch) {
    s.blend_constf[ch] = c.blend_constf[ch];
  }
  return s;
}

bool same_texel(const uint32_t* a, const uint32_t* b) {
  return a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3];
}

static const uint32_t kFormats[] = {
    VX_OM_COLOR_FORMAT_RGBA16,          VX_OM_COLOR_FORMAT_RGBA16F,
    VX_OM_COLOR_FORMAT_RGBA32F,         VX_OM_COLOR_FORMAT_A4R4G4B4_PACK16,
    VX_OM_COLOR_FORMAT_A4B4G4R4_PACK16, VX_OM_COLOR_FORMAT_B4G4R4A4_PACK16,
    VX_OM_COLOR_FORMAT_R5G5B5A1_PACK16, VX_OM_COLOR_FORMAT_B5G5R5A1_PACK16,
    VX_OM_COLOR_FORMAT_A1B5G5R5_PACK16, VX_OM_COLOR_FORMAT_A2R10G10B10,
    VX_OM_COLOR_FORMAT_RGB10A2,         VX_OM_COLOR_FORMAT_R11G11B10F,
    VX_OM_COLOR_FORMAT_RGBA16SN,        VX_OM_COLOR_FORMAT_A2R10G10B10SN,
    VX_OM_COLOR_FORMAT_RG16F,           VX_OM_COLOR_FORMAT_R32F,
    VX_OM_COLOR_FORMAT_R16,             VX_OM_COLOR_FORMAT_RGBA16UI,
    VX_OM_COLOR_FORMAT_A8R8G8B8,        VX_OM_COLOR_FORMAT_SRGB8A8,
    VX_OM_COLOR_FORMAT_A1R5G5B5,        VX_OM_COLOR_FORMAT_R5G6B5};
constexpr uint32_t kNumFormats = sizeof(kFormats) / sizeof(kFormats[0]);

struct tally_t {
  uint32_t general = 0, fixed = 0, wrapper = 0, conv = 0;
  uint32_t* report = nullptr;   // REPORT_WORDS, kind 0 until the first mismatch

  void note(uint32_t kind, const om_color_t& c, uint32_t dual, const uint32_t* lanes,
            const uint32_t* dst, const uint32_t* ref, const uint32_t* got) {
    if (report[0] != 0) {
      return;
    }
    report[0] = kind;
    report[1] = c.color_format;
    report[2] = c.blend_mode_rgb;
    report[3] = c.blend_mode_a;
    report[4] = c.blend_src_rgb;
    report[5] = c.blend_src_a;
    report[6] = c.blend_dst_rgb;
    report[7] = c.blend_dst_a;
    report[8] = c.cbuf_writemask4 | (c.blend_enabled << 4) | (c.logic_op << 8);
    report[9] = dual;
    for (uint32_t k = 0; k < 8; ++k) {
      report[10 + k] = lanes[k];
    }
    for (uint32_t k = 0; k < 4; ++k) {
      report[18 + k] = dst[k];
      report[22 + k] = ref[k];
      report[26 + k] = got[k];
    }
    report[30] = c.blend_constf[0];
    report[31] = c.blend_constf[3];
  }
};

// `cases` random merges built for format F, each checked through the general
// merge and the merge built for F. With `wrap`, also through the
// attachment-level merges built for F -- on a descriptor of format F and, for
// their fallback, of another format; those carry the general merge inline, so
// only a few formats run them.
template <uint32_t F, bool wrap>
__attribute__((noinline)) void check_format(rng_t& r, rng_t& rs, uint32_t cases,
                                            volatile uint32_t* zero, bool bad,
                                            uint32_t* scratch, tally_t& t) {
  for (uint32_t i = 0; i < cases; ++i) {
    // The descriptor's format as a value, so the general merge keeps its
    // per-format dispatch; and now and then another format, which the merges
    // built for F hand to the general merge.
    const bool other = wrap && rs.below(4) == 0;
    const uint32_t fmt = (other ? kFormats[rs.below(kNumFormats)] : F) ^ *zero;
    uint32_t dst[4] = {r.next(), r.next(), r.next(), r.next()};
    uint32_t lanes[8];
    for (uint32_t k = 0; k < 8; ++k) {
      lanes[k] = rand_lane(r);
    }
    const bool dual = rs.below(2) != 0;
    uint32_t* t_ref = scratch;
    uint32_t* t_gen = scratch + 4;
    uint32_t* t_fix = scratch + 8;
    uint32_t* t_wrap = scratch + 12;
    uint32_t* zbuf = scratch + 16;
    zbuf[0] = zbuf[1] = 0;
    for (uint32_t k = 0; k < 4; ++k) {
      t_ref[k] = t_gen[k] = t_fix[k] = t_wrap[k] = dst[k];
    }
    const om_color_t c_ref = rand_color(rs, fmt, t_ref);
    om_color_t c_gen = c_ref;
    c_gen.cbuf_base = (uint64_t)(uintptr_t)t_gen;
    ref_color_rmw(c_ref, lanes, dual ? lanes + 4 : nullptr, bad);
    gen_color_rmw(c_gen, lanes, dual ? lanes + 4 : nullptr);
    if (!same_texel(t_ref, t_gen)) {
      ++t.general;
      t.note(1, c_ref, dual, lanes, dst, t_ref, t_gen);
    }
    if (!other) {
      om_color_t c_fix = c_gen;
      c_fix.cbuf_base = (uint64_t)(uintptr_t)t_fix;
      om_lanes_color_rmw(om_color_as<F>(c_fix), 0, 0, lanes, dual ? lanes + 4 : nullptr);
      if (!same_texel(t_ref, t_fix)) {
        ++t.fixed;
        t.note(2, c_ref, dual, lanes, dst, t_ref, t_fix);
      }
    }
    if constexpr (wrap) {
      om_color_t c_wrap = c_gen;
      c_wrap.cbuf_base = (uint64_t)(uintptr_t)t_wrap;
      const om_state_t s = state_of(c_wrap, zbuf);
      const uint32_t passed =
          dual ? om_fragment_dual_fixed<F>(s, 0, 0, 0, lanes, 0, 0)
               : om_fragment_mrt_wide_fixed<F, OM_FMT_ANY, OM_FMT_ANY, OM_FMT_ANY>(
                     s, &c_wrap, 1, 0, 0, 0, lanes, 0, 0);
      if (passed != 1u || !same_texel(t_ref, t_wrap) || zbuf[0] != 0 || zbuf[1] != 0) {
        ++t.wrapper;
        t.note(3, c_ref, dual, lanes, dst, t_ref, t_wrap);
      }
    }
  }
}

// Every half decoded, and a float in each 2^16-wide slice of the encodings
// (its low bits random) encoded, against the reference conversions: this
// thread's share of them.
__attribute__((noinline)) void check_half(rng_t& r, uint32_t tid, uint32_t threads, bool bad,
                                          tally_t& t) {
  for (uint32_t i = tid; i < 0x10000u; i += threads) {
    const uint32_t ref = om_f_bits(gfx_tex::HalfToFloat((uint16_t)i)) ^ (bad ? 1u : 0u);
    if (om_field_decode(OM_KIND_FLOAT, 16u, i) != ref) {
      ++t.conv;
    }
    const uint32_t x = (i << 16) | (r.next() & 0xffffu);
    if (om_field_encode(OM_KIND_FLOAT, 16u, x) != ref_float_to_half(om_bits_f(x))) {
      ++t.conv;
    }
  }
}

template <uint32_t... Fs>
void check_fixed(rng_t& r, rng_t& rs, uint32_t cases, volatile uint32_t* zero, bool bad,
                 uint32_t* scratch, tally_t& t) {
  (check_format<Fs, false>(r, rs, cases, zero, bad, scratch, t), ...);
}

template <uint32_t... Fs>
void check_wrapped(rng_t& r, rng_t& rs, uint32_t cases, volatile uint32_t* zero, bool bad,
                   uint32_t* scratch, tally_t& t) {
  (check_format<Fs, true>(r, rs, cases, zero, bad, scratch, t), ...);
}

} // namespace

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= arg->num_tasks) {
    return;
  }
  // The merger's state is the draw's, the same for every lane (the driver's
  // merges declare it uniform): it comes from a generator every thread runs
  // alike, the colours and texels from one of the thread's own.
  rng_t r{arg->seed ^ (0x9e3779b9u * (tid + 1))};
  rng_t rs{arg->seed * 0x85ebca6bu + 0x2545f491u};
  r.next();
  rs.next();
  volatile uint32_t zero = 0;
  tally_t t;
  t.report = reinterpret_cast<uint32_t*>(arg->report_addr) + REPORT_WORDS * tid;
  t.report[0] = 0;
  const bool bad = arg->bad_ref != 0;
  uint32_t* scratch = reinterpret_cast<uint32_t*>(arg->scratch_addr) + SCRATCH_WORDS * tid;
  check_fixed<VX_OM_COLOR_FORMAT_RGBA32F, VX_OM_COLOR_FORMAT_A4R4G4B4_PACK16,
              VX_OM_COLOR_FORMAT_A4B4G4R4_PACK16, VX_OM_COLOR_FORMAT_B4G4R4A4_PACK16,
              VX_OM_COLOR_FORMAT_R5G5B5A1_PACK16, VX_OM_COLOR_FORMAT_B5G5R5A1_PACK16,
              VX_OM_COLOR_FORMAT_A1B5G5R5_PACK16, VX_OM_COLOR_FORMAT_A2R10G10B10,
              VX_OM_COLOR_FORMAT_RGB10A2, VX_OM_COLOR_FORMAT_R11G11B10F,
              VX_OM_COLOR_FORMAT_RGBA16SN, VX_OM_COLOR_FORMAT_A2R10G10B10SN,
              VX_OM_COLOR_FORMAT_RG16F, VX_OM_COLOR_FORMAT_R32F, VX_OM_COLOR_FORMAT_R16,
              VX_OM_COLOR_FORMAT_RGBA16UI, VX_OM_COLOR_FORMAT_SRGB8A8,
              VX_OM_COLOR_FORMAT_A1R5G5B5, VX_OM_COLOR_FORMAT_R5G6B5>(r, rs, arg->cases, &zero,
                                                                     bad, scratch, t);
  check_wrapped<VX_OM_COLOR_FORMAT_RGBA16, VX_OM_COLOR_FORMAT_RGBA16F,
                VX_OM_COLOR_FORMAT_A8R8G8B8>(r, rs, arg->cases, &zero, bad, scratch, t);
  check_half(r, tid, arg->num_tasks, bad, t);
  auto out = reinterpret_cast<uint32_t*>(arg->out_addr);
  out[4 * tid + 0] = t.general;
  out[4 * tid + 1] = t.fixed;
  out[4 * tid + 2] = t.wrapper;
  out[4 * tid + 3] = t.conv;
}
