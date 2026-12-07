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

// VX_tex_desc against SimX's descriptor cache (sim/simx/tex/tex_desc.h) and the
// shared decode (gfx_tex_desc.h): a texstate table in a word memory that
// answers the fill's reads with random latency and out of order; per resolved
// head, the slot, the decoded state (as sums: base, and base + level offset),
// each lane's two level offsets (FPGA form), the hit/miss sequence and victims,
// the miss timeline (fill from compare + 1, finalize at last response + 1,
// resolved two cycles later), the flush, and one head per two cycles on hits.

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
static constexpr uint32_t kTable = 0x10000; // 16-byte aligned: entries alternate handle[3]
static constexpr uint32_t kEntries = 40;

static vl_simulator<VVX_tex_desc_top> sim;
static uint64_t ticks = 0, cyc = 0;
static int errors = 0;
static std::mt19937 rng(7);

static std::map<uint32_t, std::array<uint8_t, 16>> mem; // word address -> bytes

static void mem_write(uint32_t addr, const void *p, uint32_t n) {
  const uint8_t *b = (const uint8_t *)p;
  for (uint32_t i = 0; i < n; ++i) {
    auto &w = mem[(addr + i) >> 4];
    w[(addr + i) & 15] = b[i];
  }
}
static void mem_read(uint32_t addr, void *p, uint32_t n) {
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

static uint32_t fmt_clamp(uint32_t v) {
  // the formats the test writes: FF codes, depth, RGBA16F, BC1 read; 127 does not
  if (v == 127) {
    return VX_TEX_FORMAT_A8R8G8B8;
  }
  return v;
}

static uint32_t handle_of(uint32_t k) { return kTable + k * (uint32_t)sizeof(gfx_sw_texstate_t); }

static void make_table() {
  static const uint32_t fmts[] = {0, 1, 6, 13, 17, 18, 56, 61, 127};
  static const uint32_t lo[] = {0, 16, 32, 48};
  for (uint32_t k = 0; k < kEntries; ++k) {
    gfx_sw_texstate_t ts;
    std::memset(&ts, 0, sizeof ts);
    ts.base = (uint64_t)(0x40000000u + (rng() & 0x0fffffc0u) + ((k < 8) ? lo[k & 3] : (rng() & 63)));
    for (uint32_t l = 0; l <= VX_TEX_LOD_MAX; ++l) {
      ts.mip_off[l] = rng() & 0x7fffffffu;
    }
    ts.logdim = (rng() % 16) | ((rng() % 16) << 16);
    ts.format = fmts[rng() % 9];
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

struct Pending {
  uint32_t k;
  uint64_t at;
  uint32_t addr;
};

static TexDescCache ref;
static std::vector<Pending> inflight;
static uint32_t rsp_count = 0;
static uint64_t last_rsp_cycle = 0, fin_cycle = 0, first_req_cycle = 0;
static bool saw_req = false;

static void inputs_idle() {
  sim->head_valid = 0;
  sim->head_fire = 0;
  sim->flush = 0;
  sim->fill_rsp_valid = 0;
  sim->fill_req_ready = 0;
}

// One clock: drive the fill port (memory model), then the edge.
static void clock(bool front_free) {
  // response: any pending one whose latency elapsed (out of order)
  sim->fill_rsp_valid = 0;
  int pick = -1;
  for (int i = 0; i < (int)inflight.size(); ++i) {
    if (inflight[i].at <= cyc && (pick < 0 || (rng() & 1))) {
      pick = i;
    }
  }
  if (pick >= 0) {
    uint32_t w[4];
    mem_read(inflight[pick].addr * 16, w, 16);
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
  sim->eval();
  if (sim->fill_req_valid) {
    if (!saw_req) {
      saw_req = true;
      first_req_cycle = cyc;
    }
    if (sim->fill_req_ready) {
      inflight.push_back({(uint32_t)sim->fill_req_k, cyc + 1 + rng() % 20, (uint32_t)sim->fill_req_addr});
    }
  }
  if (sim->fin) {
    fin_cycle = cyc;
  }
  (void)front_free;
  ticks = sim.step(ticks, 2);
  ++cyc;
}

#ifndef TB_ASIC
static uint32_t lane_level(uint32_t arg, uint32_t slot_filter) {
  const bool gather = (arg >> VX_TEX_ARG_GATHER) & 1;
  const bool lf = (arg >> VX_TEX_ARG_LANE_FILTER) & 1;
  const bool mipl = gather ? false : (lf ? ((arg >> VX_TEX_ARG_MIP_LINEAR) & 1) : ((slot_filter >> 1) & 1));
  return mipl ? ((arg >> VX_TEX_LOD_FRAC_BITS) & 15) : (arg & 15);
}
#endif

// One descriptor head: present it, wait for resolve, check, fire.
static void run_head(uint32_t k, uint32_t fire_delay) {
  const uint32_t h = handle_of(k);
  gfx_sw_texstate_t ts;
  mem_read(h, &ts, sizeof ts);
  // reference
  int ri = ref.lookup(h);
  const bool ref_miss = ri < 0;
  gfx_tex_desc_state_t st;
  std::memset(&st, 0, sizeof st);
  if (ref_miss) {
    const int v = ref.victim();
    ref.start_fill(v, h, GFX_TEX_DESC_LAYOUT_BYTES, 0);
    auto &f = ref.fill();
    for (uint32_t w = 0; w < f.words; ++w) {
      ref.track(w, w);
      uint8_t line[TexDescCache::kLineBytes];
      const uint64_t a = ref.word_addr(w);
      mem_read((uint32_t)(a & ~uint64_t(TexDescCache::kLineBytes - 1)), line, sizeof line);
      ref.on_response(w, line, 0);
    }
    ri = ref.finalize(&st);
  } else {
    ref.entry(ri).last_use = ref.touch();
  }
  gfx_tex_desc_decode(&ts, &st); // the full reference decode of this texstate

  uint32_t lod[NL];
  for (uint32_t i = 0; i < NL; ++i) {
    lod[i] = rng() & ((1u << 20) - 1); // levels, fraction, lane filter/bilinear/mip-linear, gather
  }
  sim->head_valid = 1;
  sim->head_handle = h;
  for (uint32_t i = 0; i < NL; ++i) {
    sim->head_lod[i] = lod[i];
  }
  sim->head_fire = 0;

  const uint64_t t0 = cyc;
  saw_req = false;
  const uint32_t rsp0 = rsp_count;
  uint64_t t_res = 0;
  for (uint32_t n = 0;; ++n) {
    sim->eval();
    if (sim->resolved) {
      t_res = cyc;
      break;
    }
    CHECK(n < 2000, "head k=%u never resolved", k);
    if (n >= 2000) {
      return;
    }
    clock(true);
  }
  // timeline
  if (ref_miss) {
    CHECK(saw_req && first_req_cycle == t0 + 1, "k=%u: first fill word at %llu, compare at %llu", k,
          (unsigned long long)first_req_cycle, (unsigned long long)t0);
    CHECK(rsp_count - rsp0 == 7, "k=%u: %u fill words, want 7", k, rsp_count - rsp0);
    CHECK(fin_cycle == last_rsp_cycle + 1, "k=%u: finalize at %llu, last response at %llu", k,
          (unsigned long long)fin_cycle, (unsigned long long)last_rsp_cycle);
    CHECK(t_res == last_rsp_cycle + 3, "k=%u: resolved at %llu, last response at %llu", k,
          (unsigned long long)t_res, (unsigned long long)last_rsp_cycle);
  } else {
    CHECK(!saw_req, "k=%u: a hit filled", k);
    CHECK(t_res == t0 + 1, "k=%u: hit resolved at %llu, compare at %llu", k,
          (unsigned long long)t_res, (unsigned long long)t0);
  }
  // the slot and its state (as sums)
  CHECK((int)sim->slot == ri, "k=%u: slot %u, reference %d", k, sim->slot, ri);
  CHECK(sim->st_base == (uint32_t)ts.base, "k=%u: base 0x%x, want 0x%x", k, sim->st_base, (uint32_t)ts.base);
  CHECK(sim->st_layer_stride == ((uint32_t)ts.base & 63), "k=%u: layer stride %u", k, sim->st_layer_stride);
  CHECK(sim->st_dims == st.dim, "k=%u: dims 0x%x, want 0x%x", k, sim->st_dims, st.dim);
  CHECK(sim->st_wraps == ((st.wrap & 0x7) | (((st.wrap >> 16) & 7) << 16)), "k=%u: wraps 0x%x", k, sim->st_wraps);
  CHECK(sim->st_format == fmt_clamp(st.format), "k=%u: format %u, want %u", k, sim->st_format, fmt_clamp(st.format));
  CHECK(sim->st_filter == (st.filter & 3), "k=%u: filter %u", k, sim->st_filter);
  CHECK(sim->st_reduction == ((st.filter >> VX_TEX_FILTER_REDUCTION_SHIFT) & 3), "k=%u: reduction %u", k, sim->st_reduction);
  CHECK(sim->st_border == st.border, "k=%u: border", k);
  const uint32_t lay = st.layout;
  const uint32_t want_lay = ((lay & ((1u << VX_TEX_LAYOUT_ROW_ALIGN_BITS) - 1)) << 4) | (((lay & VX_TEX_LAYOUT_CANONICAL) != 0) << 3) | (((lay & VX_TEX_LAYOUT_ALIGN_Y) != 0) << 2) | (((lay & VX_TEX_LAYOUT_ALIGN_X) != 0) << 1);
  CHECK(sim->st_layout == want_lay, "k=%u: layout 0x%x, want 0x%x", k, sim->st_layout, want_lay);
  const uint32_t base_lo = (uint32_t)ts.base & 63;
#ifdef TB_ASIC
  for (uint32_t l = 0; l <= VX_TEX_LOD_MAX; ++l) {
    CHECK(((sim->st_mipoff[l] + base_lo) & 0x7fffffffu) == (st.mipoff[l] & 0x7fffffffu), "k=%u: mipoff[%u]", k, l);
  }
#else
  for (uint32_t i = 0; i < NL; ++i) {
    const uint32_t l = lane_level(lod[i], st.filter);
    const uint32_t l1 = (l == 15) ? 15 : l + 1;
    const uint32_t m = (1u << (2 * VX_TEX_DIM_BITS + 1)) - 1;
    CHECK(((sim->mip_off[i * 2 + 0] + base_lo) & m) == (st.mipoff[l] & m), "k=%u lane %u: level %u offset 0x%x", k, i, l, sim->mip_off[i * 2 + 0]);
    CHECK(((sim->mip_off[i * 2 + 1] + base_lo) & m) == (st.mipoff[l1] & m), "k=%u lane %u: level %u offset", k, i, l1);
  }
#endif
  // the front takes it after fire_delay cycles
  for (uint32_t d = 0; d < fire_delay; ++d) {
    clock(false);
    sim->eval();
    CHECK(sim->resolved, "k=%u: resolve dropped before fire", k);
  }
  sim->head_fire = 1;
  clock(true);
  sim->head_fire = 0;
  sim->head_valid = 0;
}

static void flush() {
  sim->flush = 1;
  clock(true);
  clock(true);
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

  uint64_t hits = 0, heads = 0;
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
  // 2. back-to-back hits on resident entries: one head per two cycles
  {
    run_head(3, 0);
    ++heads;
    const uint64_t t = cyc;
    for (uint32_t r = 0; r < 8; ++r) {
      run_head(3, 0);
      ++heads;
      ++hits;
    }
    CHECK(cyc - t == 16, "8 back-to-back hits took %llu cycles, want 16", (unsigned long long)(cyc - t));
  }
  // 3. a flush empties the slots
  flush();
  {
    const uint64_t m0 = ref.stats().misses;
    (void)m0;
    run_head(3, 0);
    ++heads; // must miss again (checked by the timeline)
  }
  // 4. random traffic over more entries than slots, with flushes
  for (uint32_t n = 0; n < 3000; ++n) {
    const uint32_t k = (rng() % 4 == 0) ? (rng() % kEntries) : (rng() % 10);
    run_head(k, rng() % 3);
    ++heads;
    if (rng() % 200 == 0) {
      flush();
    }
  }
  // drain
  for (int i = 0; i < 40; ++i) {
    clock(true);
  }
  CHECK(inflight.empty(), "fill responses left");

  std::printf("tex_desc: %llu heads, %llu cycles, slots %u, %s\n", (unsigned long long)heads,
              (unsigned long long)cyc, TexDescCache::kSlots,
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
