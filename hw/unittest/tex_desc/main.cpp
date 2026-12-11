// Copyright © 2019-2026
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The TEX core's texture-state store (VX_tex_desc with VX_tex_dcr's shadow)
// against SimX's descriptor cache (sim/simx/tex/tex_desc.h), the shared decode
// (gfx_tex_desc.h) and a DCR-state model. Descriptor heads: a texstate table in
// a word memory that answers the fill's reads with random latency and out of
// order; per resolved head, the row, the decoded state, each lane's two level
// offsets (FPGA form), the hit/miss sequence and victims, the miss timeline
// (fill from compare + 1, finalize at last response + 1, resolved two cycles
// later) and the flush. Stage heads: DCR writes at random points, the refresh
// (resolved six cycles after the compare), a write to the stage during the
// refresh (it refreshes again: eleven cycles), the stage row's state and level
// offsets. One head per two cycles on hits of either kind.

#include "VVX_tex_desc_top.h"
#include "tex_desc.h"
#include "vl_simulator.h"
#include <VX_config.h>
#include <VX_types.h>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <vector>

#ifndef TRACE_START_TIME
#define TRACE_START_TIME 0ull
#endif

using namespace vortex;

static constexpr uint32_t NL = 4;
// 16-byte aligned: entries alternate handle[3]; above 4 GB at XLEN 64
#if VX_CFG_XLEN == 64
static constexpr uint64_t kTable = 0x1234560000ull;
static constexpr uint64_t kBaseHi = 0x3full << 32;
#else
static constexpr uint64_t kTable = 0x10000;
static constexpr uint64_t kBaseHi = 0;
#endif
static constexpr uint32_t kEntries = 40;
static constexpr uint32_t kWB = TexDescCache::kWordBytes; // the tcache word
static constexpr uint32_t kStages = VX_TEX_STAGE_COUNT;
static constexpr uint32_t kMipMask = (1u << (2 * VX_TEX_DIM_BITS + 1)) - 1;

static vl_simulator<VVX_tex_desc_top> sim;
static uint64_t ticks = 0, cyc = 0;
static int errors = 0;
static std::mt19937 rng(7);

static std::map<uint64_t, std::array<uint8_t, 16>> mem; // 16-byte word address -> bytes

static void mem_write(uint64_t addr, const void *p, uint32_t n) {
  const uint8_t *b = (const uint8_t *)p;
  for (uint32_t i = 0; i < n; ++i) {
    auto &w = mem[(addr + i) >> 4];
    w[(addr + i) & 15] = b[i];
  }
}
static void mem_read(uint64_t addr, void *p, uint32_t n) {
  uint8_t *b = (uint8_t *)p;
  for (uint32_t i = 0; i < n; ++i) {
    auto it = mem.find((addr + i) >> 4);
    b[i] = (it == mem.end()) ? 0 : it->second[(addr + i) & 15];
  }
}

#define CHECK(c, ...)                                         \
  do {                                                        \
    if (!(c)) {                                               \
      ++errors;                                               \
      if (errors < 20) {                                      \
        std::printf("cycle %llu: ", (unsigned long long)cyc); \
        std::printf(__VA_ARGS__);                             \
        std::printf("\n");                                    \
      }                                                       \
    }                                                         \
  } while (0)

// The format code the unit keeps (tex_format_clamp), for the formats the test
// writes: FF codes, depth, RGBA16F, BC1 and 127, which no build reads.
static uint32_t fmt_clamp(uint32_t v) {
#ifdef VX_CFG_EXT_TEX_FMT_ENABLE
  return (v == 127) ? (uint32_t)VX_TEX_FORMAT_A8R8G8B8 : v;
#else
  switch (v) {
  case VX_TEX_FORMAT_D16: return VX_TEX_FORMAT_FF_MAX + 1;
  case VX_TEX_FORMAT_D32F: return VX_TEX_FORMAT_FF_MAX + 2;
  case VX_TEX_FORMAT_D24: return VX_TEX_FORMAT_FF_MAX + 3;
  default: return (v <= VX_TEX_FORMAT_FF_MAX) ? v : (uint32_t)VX_TEX_FORMAT_A8R8G8B8;
  }
#endif
}

// VX_DCR_TEX_LAYOUT as the top shows it (0 without the format extension)
static uint32_t layout_bits(uint32_t lay) {
#ifdef VX_CFG_EXT_TEX_FMT_ENABLE
  return ((lay & ((1u << VX_TEX_LAYOUT_ROW_ALIGN_BITS) - 1)) << 4) | (((lay & VX_TEX_LAYOUT_CANONICAL) != 0) << 3) | (((lay & VX_TEX_LAYOUT_ALIGN_Y) != 0) << 2) | (((lay & VX_TEX_LAYOUT_ALIGN_X) != 0) << 1);
#else
  (void)lay;
  return 0;
#endif
}

static const uint32_t kFmts[] = {0, 1, 6, 13, 17, 18, 56, 61, 127};

static uint64_t handle_of(uint32_t k) { return kTable + k * (uint64_t)sizeof(gfx_sw_texstate_t); }

static void make_table() {
  static const uint32_t lo[] = {0, 16, 32, 48};
  for (uint32_t k = 0; k < kEntries; ++k) {
    gfx_sw_texstate_t ts;
    std::memset(&ts, 0, sizeof ts);
    ts.base = kBaseHi + (uint64_t)(0x40000000u + (rng() & 0x0fffffc0u) + ((k < 8) ? lo[k & 3] : (rng() & 63)));
    for (uint32_t l = 0; l <= VX_TEX_LOD_MAX; ++l) {
      ts.mip_off[l] = rng() & 0x7fffffffu;
    }
    ts.logdim = (rng() % 16) | ((rng() % 16) << 16);
    ts.format = kFmts[rng() % 9];
    ts.filter = (rng() & 0x3) | ((rng() & 3) << VX_TEX_FILTER_REDUCTION_SHIFT) | ((k % 4) << GFX_SW_TEX_FILTER_HW_LAYOUT_SHIFT) | GFX_SW_TEX_FILTER_HW_DESC | (rng() & 0x00f00000u);
    ts.wrap = (rng() % 4) | ((rng() % 4) << 16);
    const uint32_t kind = rng() % 3; // POT via logdim, NPOT 24x12, 32x8
    ts.width = kind == 0 ? 0 : (kind == 1 ? 24 : 32);
    ts.height = kind == 0 ? 0 : (kind == 1 ? 12 : 8);
    ts.border = rng();
    for (uint32_t l = 0; l <= VX_TEX_LOD_MAX; ++l) {
      ts.row_pitch[l] = rng();
    }
    mem_write(handle_of(k), &ts, sizeof ts);
  }
}

// ---- the DCR stages: the state each holds, and whether its row matches it --

struct StageState {
  uint32_t addr = 0, dim = 0, format = 0, filter = 0, wrap = 0, border = 0, layer_stride = 0, layout = 0;
  uint32_t mipoff[VX_TEX_LOD_MAX + 1] = {};
};
static StageState stages[kStages];
static bool stage_ok[kStages] = {};
static uint32_t cur_stage = 0;

static void stage_apply(uint32_t addr, uint32_t data) {
  if (addr == VX_DCR_TEX_STAGE) {
    cur_stage = data;
    return;
  }
  StageState &st = stages[cur_stage];
  switch (addr) {
  case VX_DCR_TEX_ADDR: st.addr = data; break;
  case VX_DCR_TEX_DIM: st.dim = data; break;
  case VX_DCR_TEX_FORMAT: st.format = data; break;
  case VX_DCR_TEX_FILTER: st.filter = data; break;
  case VX_DCR_TEX_WRAP: st.wrap = data; break;
  case VX_DCR_TEX_BORDER: st.border = data; break;
  case VX_DCR_TEX_LAYER_STRIDE: st.layer_stride = data; break;
  case VX_DCR_TEX_LAYOUT: st.layout = data; break;
  default: st.mipoff[addr - VX_DCR_TEX_MIPOFF_BASE] = data; break;
  }
  stage_ok[cur_stage] = false;
}

// A value for state register `addr`, in the range the unit keeps.
static uint32_t field_value(uint32_t addr) {
  switch (addr) {
  case VX_DCR_TEX_ADDR: return rng() & 0xffffff;
  case VX_DCR_TEX_DIM: return rng();
  case VX_DCR_TEX_FORMAT: return kFmts[rng() % 9];
  case VX_DCR_TEX_FILTER: return (rng() & 3) | ((rng() & 3) << VX_TEX_FILTER_REDUCTION_SHIFT) | ((rng() & 7) << VX_TEX_FILTER_COMPARE_SHIFT);
  case VX_DCR_TEX_WRAP: return (rng() % 4) | ((rng() % 4) << 16);
  case VX_DCR_TEX_BORDER: return rng();
  case VX_DCR_TEX_LAYER_STRIDE: return rng();
  case VX_DCR_TEX_LAYOUT: return rng() & (VX_TEX_LAYOUT_CANONICAL | VX_TEX_LAYOUT_ALIGN_X | VX_TEX_LAYOUT_ALIGN_Y | ((1u << VX_TEX_LAYOUT_ROW_ALIGN_BITS) - 1));
  default: return rng() & kMipMask; // a level offset
  }
}

// A random state write of the current stage.
static void random_state_write(uint32_t *addr, uint32_t *data) {
  *addr = VX_DCR_TEX_ADDR + rng() % (VX_DCR_TEX_LAYOUT - VX_DCR_TEX_ADDR + 1);
  *data = field_value(*addr);
}

// ---- the fill port's memory model ------------------------------------------

struct Pending {
  uint32_t k;
  uint64_t at;
  uint64_t addr;
};

static TexDescCache ref;
static std::vector<Pending> inflight;
static uint32_t rsp_count = 0;
static uint64_t last_rsp_cycle = 0, fin_cycle = 0, first_req_cycle = 0;
static bool saw_req = false;

static void inputs_idle() {
  sim->head_valid = 0;
  sim->head_desc = 0;
  sim->head_cmp = 0;
  sim->head_fire = 0;
  sim->flush = 0;
  sim->dcr_valid = 0;
  sim->fill_rsp_valid = 0;
  sim->fill_req_ready = 0;
}

// One clock: drive the fill port (memory model), then the edge. A DCR write,
// if given, is on the bus for this cycle.
static void cycle_step(bool dcr = false, uint32_t dcr_addr = 0, uint32_t dcr_data = 0) {
  // response: any pending one whose latency elapsed (out of order)
  sim->fill_rsp_valid = 0;
  int pick = -1;
  for (int i = 0; i < (int)inflight.size(); ++i) {
    if (inflight[i].at <= cyc && (pick < 0 || (rng() & 1))) {
      pick = i;
    }
  }
  if (pick >= 0) {
    uint32_t w[4] = {};
    mem_read(inflight[pick].addr * kWB, w, kWB);
    sim->fill_rsp_valid = 1;
    sim->fill_rsp_k = inflight[pick].k;
    for (int j = 0; j < 4; ++j) {
      sim->fill_rsp_data[j] = w[j];
    }
    inflight.erase(inflight.begin() + pick);
    ++rsp_count;
    last_rsp_cycle = cyc;
  }
  sim->fill_req_ready = (rng() % 5) != 0;
  sim->dcr_valid = dcr;
  sim->dcr_addr = dcr_addr;
  sim->dcr_data = dcr_data;
  sim->eval();
  if (sim->fill_req_valid) {
    if (!saw_req) {
      saw_req = true;
      first_req_cycle = cyc;
    }
    if (sim->fill_req_ready) {
      inflight.push_back({(uint32_t)sim->fill_req_k, cyc + 1 + rng() % 20, (uint64_t)sim->fill_req_addr});
    }
  }
  if (sim->fin) {
    fin_cycle = cyc;
  }
  ticks = sim.step(ticks, 2);
  ++cyc;
  sim->dcr_valid = 0;
  if (dcr) {
    stage_apply(dcr_addr, dcr_data);
  }
}

static void dcr_write(uint32_t addr, uint32_t data) { cycle_step(true, addr, data); }

// Every state register of stage `s`, in address order.
static void stage_write_all(uint32_t s) {
  dcr_write(VX_DCR_TEX_STAGE, s);
  for (uint32_t a = VX_DCR_TEX_ADDR; a <= VX_DCR_TEX_LAYOUT; ++a) {
    dcr_write(a, field_value(a));
  }
}

#ifndef TB_ASIC
static uint32_t lane_level(uint32_t arg, uint32_t row_filter, bool cmp) {
  const bool gather = (arg >> VX_TEX_ARG_GATHER) & 1;
  const bool lf = (arg >> VX_TEX_ARG_LANE_FILTER) & 1;
  const bool mipl = (gather || cmp) ? false : (lf ? ((arg >> VX_TEX_ARG_MIP_LINEAR) & 1) : ((row_filter >> 1) & 1));
  return mipl ? ((arg >> VX_TEX_LOD_FRAC_BITS) & 15) : (arg & 15);
}
#endif

static uint32_t lod[NL];
static bool head_cmp = false;

// Present a head, with its args; wait for its resolve. `inject`: the cycle
// (from the compare) at which a random state write of the current stage goes
// on the bus, 0 for none. Returns the resolve cycle, 0 if it never resolved.
static uint64_t present(bool desc, uint32_t stage, uint64_t h, uint32_t inject, uint64_t *t0_out) {
  for (uint32_t i = 0; i < NL; ++i) {
    lod[i] = rng() & ((1u << 20) - 1); // levels, fraction, lane filter/bilinear/mip-linear, gather
  }
  head_cmp = (rng() % 4) == 0;
  sim->head_valid = 1;
  sim->head_desc = desc;
  sim->head_stage = stage;
  sim->head_handle = h;
  sim->head_cmp = head_cmp;
  for (uint32_t i = 0; i < NL; ++i) {
    sim->head_arg[i] = lod[i];
  }
  sim->head_fire = 0;
  const uint64_t t0 = cyc;
  *t0_out = t0;
  for (uint32_t n = 0;; ++n) {
    sim->eval();
    if (sim->resolved) {
      return cyc;
    }
    CHECK(n < 2000, "head (desc=%d stage=%u) never resolved", desc, stage);
    if (n >= 2000) {
      return 0;
    }
    if (inject && n == inject) {
      uint32_t a, d;
      random_state_write(&a, &d);
      cycle_step(true, a, d);
    } else {
      cycle_step();
    }
  }
}

static void fire(uint32_t fire_delay) {
  for (uint32_t d = 0; d < fire_delay; ++d) {
    cycle_step();
    sim->eval();
    CHECK(sim->resolved, "resolve dropped before fire");
  }
  sim->head_fire = 1;
  cycle_step();
  sim->head_fire = 0;
  sim->head_valid = 0;
}

// One descriptor head: present it, wait for resolve, check, fire. `inject`: a
// state write during its wait (it changes no descriptor row).
static void run_head(uint32_t k, uint32_t fire_delay, uint32_t inject = 0) {
  const uint64_t h = handle_of(k);
  gfx_sw_texstate_t ts;
  mem_read(h, &ts, sizeof ts);
  // reference
  int ri = ref.lookup(h);
  const bool ref_miss = ri < 0;
  gfx_tex_desc_state_t st;
  std::memset(&st, 0, sizeof st);
  uint32_t words = 0;
  if (ref_miss) {
    const int v = ref.victim();
    ref.start_fill(v, h, GFX_TEX_DESC_LAYOUT_BYTES, 0);
    auto &f = ref.fill();
    words = f.words;
    for (uint32_t w = 0; w < f.words; ++w) {
      ref.track(w, w);
      uint8_t line[TexDescCache::kLineBytes];
      const uint64_t a = ref.word_addr(w);
      mem_read(a & ~uint64_t(TexDescCache::kLineBytes - 1), line, sizeof line);
      ref.on_response(w, line, 0);
    }
    ri = ref.finalize(&st);
  } else {
    ref.entry(ri).last_use = ref.touch();
  }
  gfx_tex_desc_decode(&ts, &st); // the full reference decode of this texstate

  saw_req = false;
  const uint32_t rsp0 = rsp_count;
  uint64_t t0;
  const uint64_t t_res = present(true, rng() % kStages, h, ref_miss ? inject : 0, &t0);
  if (!t_res) {
    return;
  }
  // timeline
  if (ref_miss) {
    CHECK(saw_req && first_req_cycle == t0 + 1, "k=%u: first fill word at %llu, compare at %llu", k,
          (unsigned long long)first_req_cycle, (unsigned long long)t0);
    CHECK(rsp_count - rsp0 == words, "k=%u: %u fill words, want %u", k, rsp_count - rsp0, words);
    CHECK(fin_cycle == last_rsp_cycle + 1, "k=%u: finalize at %llu, last response at %llu", k,
          (unsigned long long)fin_cycle, (unsigned long long)last_rsp_cycle);
    CHECK(t_res == last_rsp_cycle + 3, "k=%u: resolved at %llu, last response at %llu", k,
          (unsigned long long)t_res, (unsigned long long)last_rsp_cycle);
  } else {
    CHECK(!saw_req, "k=%u: a hit filled", k);
    CHECK(t_res == t0 + 1, "k=%u: hit resolved at %llu, compare at %llu", k,
          (unsigned long long)t_res, (unsigned long long)t0);
  }
  // the row and its state
  const uint64_t base = ts.base;
  CHECK((int)sim->slot == ri, "k=%u: row %u, reference %d", k, sim->slot, ri);
  CHECK(sim->st_baseaddr == (base >> 6), "k=%u: base 0x%llx, want 0x%llx", k,
        (unsigned long long)sim->st_baseaddr, (unsigned long long)(base >> 6));
  CHECK(sim->st_layer_stride == ((uint32_t)base & 63), "k=%u: layer stride %u", k, sim->st_layer_stride);
  CHECK(sim->st_dims == st.dim, "k=%u: dims 0x%x, want 0x%x", k, sim->st_dims, st.dim);
  CHECK(sim->st_wraps == ((st.wrap & 0x7) | (((st.wrap >> 16) & 7) << 16)), "k=%u: wraps 0x%x", k, sim->st_wraps);
  CHECK(sim->st_format == fmt_clamp(st.format), "k=%u: format %u, want %u", k, sim->st_format, fmt_clamp(st.format));
  CHECK(sim->st_filter == (st.filter & 3), "k=%u: filter %u", k, sim->st_filter);
  CHECK(sim->st_reduction == ((st.filter >> VX_TEX_FILTER_REDUCTION_SHIFT) & 3), "k=%u: reduction %u", k, sim->st_reduction);
  CHECK(sim->st_compare == 0, "k=%u: compare %u", k, sim->st_compare);
  CHECK(sim->st_border == st.border, "k=%u: border", k);
  CHECK(sim->st_layout == layout_bits(st.layout), "k=%u: layout 0x%x, want 0x%x", k, sim->st_layout, layout_bits(st.layout));
  const uint32_t base_lo = (uint32_t)base & 63;
#ifdef TB_ASIC
  for (uint32_t l = 0; l <= VX_TEX_LOD_MAX; ++l) {
    CHECK(((sim->st_mipoff[l] + base_lo) & 0x7fffffffu) == (st.mipoff[l] & 0x7fffffffu), "k=%u: mipoff[%u]", k, l);
  }
#else
  for (uint32_t i = 0; i < NL; ++i) {
    const uint32_t l = lane_level(lod[i], st.filter, head_cmp);
    const uint32_t l1 = (l == 15) ? 15 : l + 1;
    CHECK(((sim->mip_off[i * 2 + 0] + base_lo) & kMipMask) == (st.mipoff[l] & kMipMask), "k=%u lane %u: level %u offset 0x%x", k, i, l, sim->mip_off[i * 2 + 0]);
    CHECK(((sim->mip_off[i * 2 + 1] + base_lo) & kMipMask) == (st.mipoff[l1] & kMipMask), "k=%u lane %u: level %u offset", k, i, l1);
  }
#endif
  fire(fire_delay);
}

// One stage head. `inject`: when its row is refreshed, a state write of the
// current stage at that cycle of the refresh (1-4); one to the head's own
// stage makes it refresh again.
static void run_stage_head(uint32_t s, uint32_t fire_delay, uint32_t inject = 0) {
  const bool refresh = !stage_ok[s];
  const bool abort = refresh && inject && (cur_stage == s);
  saw_req = false;
  uint64_t t0;
  const uint64_t t_res = present(false, s, 0, refresh ? inject : 0, &t0);
  if (!t_res) {
    return;
  }
  const uint64_t want = !refresh ? t0 + 1 : (abort ? t0 + 11 : t0 + 6);
  CHECK(t_res == want, "stage %u: resolved at %llu, compare at %llu, want %llu (refresh %d, abort %d)", s,
        (unsigned long long)t_res, (unsigned long long)t0, (unsigned long long)want, refresh, abort);
  CHECK(!saw_req, "stage %u: a stage head filled", s);
  stage_ok[s] = true;
  const StageState &st = stages[s];
  CHECK(sim->slot == TexDescCache::kSlots + s, "stage %u: row %u", s, sim->slot);
  CHECK(sim->st_baseaddr == st.addr, "stage %u: base 0x%llx, want 0x%x", s, (unsigned long long)sim->st_baseaddr, st.addr);
  CHECK(sim->st_layer_stride == st.layer_stride, "stage %u: layer stride", s);
  CHECK(sim->st_dims == st.dim, "stage %u: dims 0x%x, want 0x%x", s, sim->st_dims, st.dim);
  CHECK(sim->st_wraps == st.wrap, "stage %u: wraps 0x%x, want 0x%x", s, sim->st_wraps, st.wrap);
  CHECK(sim->st_format == fmt_clamp(st.format), "stage %u: format %u, want %u", s, sim->st_format, fmt_clamp(st.format));
  CHECK(sim->st_filter == (st.filter & 3), "stage %u: filter %u", s, sim->st_filter);
  CHECK(sim->st_reduction == ((st.filter >> VX_TEX_FILTER_REDUCTION_SHIFT) & 3), "stage %u: reduction", s);
  CHECK(sim->st_compare == ((st.filter >> VX_TEX_FILTER_COMPARE_SHIFT) & 7), "stage %u: compare", s);
  CHECK(sim->st_border == st.border, "stage %u: border", s);
  CHECK(sim->st_layout == layout_bits(st.layout), "stage %u: layout 0x%x, want 0x%x", s, sim->st_layout, layout_bits(st.layout));
#ifdef TB_ASIC
  for (uint32_t l = 0; l <= VX_TEX_LOD_MAX; ++l) {
    CHECK((sim->st_mipoff[l] & kMipMask) == st.mipoff[l], "stage %u: mipoff[%u]", s, l);
  }
#else
  for (uint32_t i = 0; i < NL; ++i) {
    const uint32_t l = lane_level(lod[i], st.filter, head_cmp);
    const uint32_t l1 = (l == 15) ? 15 : l + 1;
    CHECK(sim->mip_off[i * 2 + 0] == st.mipoff[l], "stage %u lane %u: level %u offset 0x%x, want 0x%x", s, i, l, sim->mip_off[i * 2 + 0], st.mipoff[l]);
    CHECK(sim->mip_off[i * 2 + 1] == st.mipoff[l1], "stage %u lane %u: level %u offset", s, i, l1);
  }
#endif
  fire(fire_delay);
}

static void flush() {
  sim->flush = 1;
  cycle_step();
  cycle_step();
  sim->flush = 0;
  ref.invalidate();
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  make_table();
  inputs_idle();
  ticks = sim.reset(0);
  ticks = sim.step(ticks, 2);
  ref.reset();
  for (uint32_t s = 0; s < kStages; ++s) {
    stage_write_all(s);
  }

  uint64_t heads = 0;
  // 1. every entry once (cold), then the alias pairs k, k+16 alternating
  for (uint32_t k = 0; k < 12; ++k) {
    run_head(k, rng() % 3);
    ++heads;
  }
  for (uint32_t r = 0; r < 6; ++r) {
    run_head(2, 0);
    run_head(18, 0);
    heads += 2;
  }
  // 2. back-to-back hits on resident rows, descriptor and stage: one head per
  //    two cycles
  {
    run_head(3, 0);
    run_stage_head(0, 0);
    heads += 2;
    uint64_t t = cyc;
    for (uint32_t r = 0; r < 8; ++r) {
      run_head(3, 0);
      ++heads;
    }
    CHECK(cyc - t == 16, "8 back-to-back descriptor hits took %llu cycles, want 16", (unsigned long long)(cyc - t));
    t = cyc;
    for (uint32_t r = 0; r < 8; ++r) {
      run_stage_head(0, 0);
      ++heads;
    }
    CHECK(cyc - t == 16, "8 back-to-back stage hits took %llu cycles, want 16", (unsigned long long)(cyc - t));
  }
  // 3. a flush empties the descriptor rows, not the stage rows
  flush();
  run_head(3, 0);   // misses again (checked by the timeline)
  run_stage_head(0, 0); // still hits
  heads += 2;
  // 4. a state write to the stage during its refresh, at each refresh cycle
  for (uint32_t inj = 1; inj <= 4; ++inj) {
    dcr_write(VX_DCR_TEX_STAGE, 1);
    dcr_write(VX_DCR_TEX_BORDER, rng());
    run_stage_head(1, 0, inj);
    ++heads;
    run_stage_head(1, 0); // the row now holds the write
    ++heads;
  }
  // 5. random traffic: descriptor heads over more entries than slots, stage
  //    heads, state writes between heads and during fills and refreshes, flushes
  for (uint32_t n = 0; n < 4000; ++n) {
    const uint32_t c = rng() % 16;
    if (c < 3) {
      run_stage_head(rng() % kStages, rng() % 3, (rng() % 2) ? 1 + rng() % 4 : 0);
    } else {
      const uint32_t k = (rng() % 4 == 0) ? (rng() % kEntries) : (rng() % 10);
      run_head(k, rng() % 3, (rng() % 4 == 0) ? 1 + rng() % 6 : 0);
    }
    ++heads;
    if (rng() % 8 == 0) {
      if (rng() % 2) {
        dcr_write(VX_DCR_TEX_STAGE, rng() % kStages);
      }
      uint32_t a, d;
      random_state_write(&a, &d);
      dcr_write(a, d);
    }
    if (rng() % 200 == 0) {
      flush();
    }
  }
  // drain
  for (int i = 0; i < 40; ++i) {
    cycle_step();
  }
  CHECK(inflight.empty(), "fill responses left");

  std::printf("tex_desc: %llu heads, %llu cycles, slots %u, %u-byte fill words, %s\n", (unsigned long long)heads,
              (unsigned long long)cyc, TexDescCache::kSlots, kWB,
#ifdef TB_ASIC
              "ASIC form"
#else
              "FPGA form"
#endif
  );
  if (errors) {
    std::printf("FAILED: %d errors\n", errors);
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
