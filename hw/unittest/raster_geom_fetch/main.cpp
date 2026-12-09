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

// Test of the geometry front end's pass descriptor and primitive fetch
// (VX_raster_geom_fetch) against the shared helpers the SimX model and the SIMT
// kernel run (gfx_prim_setup.h: pipe_counts, pipe_prim_count,
// pipe_prim_records, pipe_strip_head, pipe_load_prim, pipe_prim_viewport,
// pipe_cull_distance), through a plain memory accessor over the test's memory.
// Random passes: triangles, lines, points, polygons; implicit records, adjacency
// groups, instances, an input assembly with and without a restart map, indexed
// primitive lists with aux ids, device-side counts, pass offsets, viewport
// tables read by ViewportIndex/Layer from the vertex or primitive records, point
// sizes, cull distances and stippled strips. A line memory answers with random
// delays and backpressure.
//
//   raster_geom_fetch [-p passes] [-s seed]

#include "VVX_raster_geom_fetch.h"
#include "vl_simulator.h"
#include <cstddef>
#include <gfx_prim_setup.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <string>
#include <vector>

using Device = VVX_raster_geom_fetch;

static_assert(sizeof(pipe_arg_t) == 384, "pipe_arg_t layout (VX_raster_geom_fetch ARG_* offsets)");
static_assert(offsetof(pipe_arg_t, view_by_id) == 380 && offsetof(pipe_arg_t, vp_table_addr) == 160 &&
                  offsetof(pipe_arg_t, meta_addr) == 328 && offsetof(pipe_arg_t, ia_addr) == 192 &&
                  offsetof(pipe_arg_t, depth_bias) == 68 && offsetof(pipe_arg_t, cull_dist) == 92,
              "pipe_arg_t layout (VX_raster_geom_fetch ARG_* offsets)");
static_assert(offsetof(gfx_ia_t, prims) == 68 && offsetof(gfx_ia_t, map_addr) == 8 &&
                  offsetof(gfx_ia_t, instances) == 44 && offsetof(gfx_ia_t, per) == 56,
              "gfx_ia_t layout");
static_assert(sizeof(setup_vp_slot_t) == 36, "setup_vp_slot_t layout");

namespace {

constexpr uint64_t BASE = 0x1000000, SIZE = 8 << 20;
std::vector<uint8_t> mem(SIZE);

uint8_t *ptr(uint64_t a) {
  if (a < BASE || a >= BASE + SIZE) {
    std::fprintf(stderr, "address 0x%llx out of range\n", (unsigned long long)a);
    std::abort();
  }
  return &mem[a - BASE];
}

// The plain accessor: device pointers are addresses into `mem`.
struct Acc {
  const std::vector<setup_vp_slot_t> *vpt;
  template <typename T>
  struct ptr_t {
    uint64_t a;
    ptr_t operator+(size_t n) const { return ptr_t{a + n * sizeof(T)}; }
  };
  template <typename T>
  using ptr = ptr_t<T>;
  template <typename T>
  static ptr<T> cast(uint64_t a) { return ptr<T>{a}; }
  template <typename T, typename U>
  static ptr<T> recast(ptr<U> p) { return ptr<T>{p.a}; }
  template <typename T>
  static ptr<T> null() { return ptr<T>{0}; }
  template <typename T>
  static bool nonnull(ptr<T> p) { return p.a != 0; }
  template <typename T>
  const T *at(ptr<T> p, size_t i) const { return reinterpret_cast<const T *>(::ptr(p.a + i * sizeof(T))); }
  uint32_t count(uint64_t a) const {
    uint32_t v;
    std::memcpy(&v, ::ptr(a), 4);
    return v;
  }
  const setup_vp_slot_t *vp_slot(const pipe_arg_t *, uint32_t i) const { return &vpt->at(i); }
};

uint32_t fbits(float x) {
  uint32_t b;
  std::memcpy(&b, &x, 4);
  return b;
}

struct Expect {
  uint32_t pos[3][4], rec[3], sub, psize, vp_en, halfz, vp[6], scx, scy, vp_layer, prim_id, head, skip, drop;
};

} // namespace

int main(int argc, char **argv) {
  int passes = 60;
  uint32_t seed = 1;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-p" && i + 1 < argc) {
      passes = std::atoi(argv[++i]);
    } else if (a == "-s" && i + 1 < argc) {
      seed = (uint32_t)std::strtoul(argv[++i], nullptr, 0);
    }
  }
  Verilated::commandArgs(argc, argv);
  std::mt19937 rng(seed);
  auto rnd = [&](uint32_t n) -> uint32_t { return n ? (uint32_t)(rng() % n) : 0u; };
  auto frand = [&](float lo, float hi) { return lo + (hi - lo) * (float)(rng() % 1000000) / 1e6f; };

  vl_simulator<Device> sim;
  uint64_t ticks = 0;
  sim->start = 0;
  sim->rd_ready = 0;
  sim->rsp_valid = 0;
  sim->out_ready = 0;
  ticks = sim.reset(ticks);

  uint64_t errors = 0, total = 0, cycles = 0;
  for (int pass = 0; pass < passes; ++pass) {
    for (auto &b : mem) {
      b = (uint8_t)rng();
    }
    pipe_arg_t arg{};
    const uint64_t A_ARG = BASE + 0x100, A_IA = BASE + 0x400, A_MAP = BASE + 0x1000, A_LIST = BASE + 0x40000,
                   A_VS = BASE + 0x100000, A_VPT = BASE + 0x600, A_VIEW = BASE + 0x500000, A_META = BASE + 0x900,
                   A_NT = BASE + 0x980;
    arg.prim_type = rnd(4);
    arg.width = 1 + rnd(4096);
    arg.height = 1 + rnd(4096);
    arg.cull_mode = rnd(4);
    arg.front_face = rnd(2);
    arg.depth_bias = {rnd(2), rnd(2), frand(-1, 1), frand(-1, 1), frand(-1, 1)};
    arg.line_mode = rnd(3);
    arg.line_width = frand(0.5f, 8);
    arg.poly_front = rnd(3);
    arg.poly_back = rnd(3);
    arg.provoke_last = rnd(2);
    arg.near_clip_off = rnd(2);
    if (rnd(2)) {
      arg.vp_sx = frand(1, 100);
      arg.vp_tx = frand(0, 100);
      arg.vp_sy = frand(-100, 100);
      arg.vp_ty = frand(0, 100);
    }
    arg.vp_minz = rnd(2) ? 0.0f : frand(0, 1);
    arg.vp_maxz = rnd(2) ? 0.0f : 1.0f;
    arg.vp_halfz = rnd(3) == 0;
    arg.vsrec_addr = A_VS;
    arg.vstride = 16 * (1 + rnd(6));
    const uint32_t nrec_max = 2000;
    arg.psize_off = rnd(2) ? 0 : 16;
    arg.point_size = frand(0.5f, 10);
    arg.point_size_max = rnd(2) ? 0.0f : frand(1, 8);
    arg.stipple_strip = arg.prim_type == SETUP_PRIM_LINE && rnd(2);
    arg.adjacency = (arg.prim_type != SETUP_PRIM_POINT) && rnd(4) == 0;
    const bool list = rnd(3) == 0;
    const bool inst = !list && rnd(3) == 0;
    const bool ia = !list && rnd(3) == 0;
    arg.num_tris = 1 + rnd(40);
    arg.prim_base = rnd(3) ? 0 : rnd(50);
    if (inst) {
      arg.inst_prims = 1 + rnd(7);
      arg.inst_verts = arg.inst_prims * 3 + rnd(4);
    }
    if (ia) {
      arg.ia_addr = A_IA;
      gfx_ia_t *g = reinterpret_cast<gfx_ia_t *>(ptr(A_IA));
      std::memset(g, 0, sizeof(*g));
      g->prims = 1 + rnd(30);
      g->instances = 1 + rnd(3);
      g->per = 1 + rnd(3);
      g->map_addr = rnd(2) ? A_MAP : 0;
      if (g->map_addr) {
        gfx_ia_prim_t *m = reinterpret_cast<gfx_ia_prim_t *>(ptr(A_MAP));
        for (uint32_t i = 0; i < 200; ++i) {
          m[i].run = rnd(50);
          m[i].last = rnd(2) ? m[i].run + g->per - 1 : rnd(60);
        }
      }
      if (rnd(2)) {
        arg.inst_prims = 1;
        arg.inst_verts = 3;
      } // counts come from the assembly
    }
    if (list) {
      arg.prim_index_addr = A_LIST;
      arg.list_aux = rnd(3);
      pipe_list_entry_t *e = reinterpret_cast<pipe_list_entry_t *>(ptr(A_LIST));
      for (uint32_t i = 0; i < 400; ++i) {
        for (int k = 0; k < 3; ++k) {
          e[i].rec[k] = rnd(nrec_max);
        }
        e[i].aux = (rng() & 0x80000000u) | rnd(4096);
      }
    }
    if (rnd(4) == 0) {
      arg.num_tris_addr = A_NT;
      const uint32_t cnt = rnd(80);
      std::memcpy(ptr(A_NT), &cnt, 4);
    }
    std::vector<setup_vp_slot_t> vpt;
    if (rnd(2)) {
      arg.vp_table_addr = A_VPT;
      arg.vp_count = rnd(17);
      vpt.resize(std::max(arg.vp_count, 1u));
      for (auto &s : vpt) {
        s.vp = {frand(1, 100), frand(0, 100), frand(-100, 100), frand(0, 100), frand(0, 1), frand(0, 1), rnd(2)};
        s.scissor_x = rng();
        s.scissor_y = rng();
      }
      std::memcpy(ptr(A_VPT), vpt.data(), vpt.size() * sizeof(setup_vp_slot_t));
    }
    if (rnd(2)) {
      arg.view_by_id = list && arg.list_aux == PIPE_LIST_AUX_PRIMREC && rnd(2);
      arg.view_rec_addr = arg.view_by_id ? A_VIEW : A_VS;
      arg.view_rec_stride = arg.view_by_id ? 16 : arg.vstride;
      arg.vpi_off = rnd(2) ? 0 : 4 + 4 * rnd(3);
      arg.layer_off = rnd(2) ? 0 : 4 + 4 * rnd(3);
      arg.layer_max = rnd(8);
      if (arg.view_by_id) {
        for (uint32_t i = 0; i < 4096; ++i) {
          uint32_t v = rnd(20);
          std::memcpy(ptr(A_VIEW + 16 * i + 4), &v, 4);
          v = rnd(10);
          std::memcpy(ptr(A_VIEW + 16 * i + 8), &v, 4);
          v = rnd(20);
          std::memcpy(ptr(A_VIEW + 16 * i + 12), &v, 4);
        }
      }
    }
    if (rnd(3) == 0) {
      arg.cull_dist = SETUP_CULL_DIST_PACK(16 + 4 * rnd(4), 1 + rnd(3));
    }
    arg.meta_addr = A_META;
    arg.prim_addr = BASE + 0x700000;
    arg.vary_addr = BASE + 0x780000;
    // VS records: positions, small view indices, signed cull distances
    for (uint32_t r = 0; r < nrec_max * 8; ++r) {
      const uint64_t a = A_VS + (uint64_t)r * arg.vstride;
      if (a + arg.vstride > BASE + 0x500000) {
        break;
      }
      float p[4] = {frand(-2, 2), frand(-2, 2), frand(-1, 1), frand(0.5f, 2)};
      std::memcpy(ptr(a), p, 16);
      for (uint32_t w = 4; w < arg.vstride / 4; ++w) {
        uint32_t v = (w == arg.psize_off / 4 && arg.psize_off)          ? fbits(frand(0, 12))
                     : (w * 4 == arg.vpi_off || w * 4 == arg.layer_off) ? rnd(20)
                                                                        : fbits(frand(-1, 1));
        std::memcpy(ptr(a + 4 * w), &v, 4);
      }
    }
    std::memcpy(ptr(A_ARG), &arg, sizeof(arg));

    // the reference
    Acc m{&vpt};
    const bool kia = arg.ia_addr != 0;
    const auto c = kia ? gfx_pipe::pipe_counts(m, &arg) : gfx_pipe::pipe_arg_counts(m, &arg);
    const uint32_t ntri = gfx_pipe::pipe_prim_count(m, &arg);
    const uint32_t srun = (arg.stipple_strip && arg.prim_base) ? m.count(arg.meta_addr + 12) : 0u;
    const bool have_vp = arg.vp_sx != 0.0f || arg.vp_tx != 0.0f || arg.vp_sy != 0.0f || arg.vp_ty != 0.0f || arg.vp_halfz != 0;
    setup_viewport_t dvp{arg.vp_sx, arg.vp_tx, arg.vp_sy, arg.vp_ty, arg.vp_minz, arg.vp_maxz, arg.vp_halfz};
    std::vector<Expect> exp;
    bool bad_ref = false;
    for (uint32_t t = 0; t < ntri; ++t) {
      const uint32_t g = arg.prim_base + t;
      Expect e{};
      e.skip = kia && g >= c.prims;
      gfx_pipe::pipe_prim_ref ref{};
      if (!e.skip) {
        ref = gfx_pipe::pipe_prim_records(m, &arg, c, g);
      }
      e.head = arg.stipple_strip ? gfx_pipe::pipe_strip_head(m, &arg, c, g) : false;
      if (!e.skip) {
        for (int k = 0; k < 3; ++k) {
          if ((uint64_t)ref.rec[k] * arg.vstride + 16 > 0x500000 - 0x100000) {
            bad_ref = true;
          }
        }
        if (bad_ref) {
          break;
        }
        setup_vertex_t v[3];
        e.psize = fbits(gfx_pipe::pipe_load_prim(m, &arg, g, ref, v));
        for (int k = 0; k < 3; ++k) {
          for (int q = 0; q < 4; ++q) {
            e.pos[k][q] = fbits(v[k].pos[q]);
          }
        }
        const gfx_pipe::pipe_prim_view view = gfx_pipe::pipe_prim_viewport(m, &arg, ref, have_vp ? &dvp : nullptr);
        e.drop = gfx_pipe::pipe_cull_distance(m, &arg, ref);
        for (int k = 0; k < 3; ++k) {
          e.rec[k] = ref.rec[k];
        }
        e.sub = arg.prim_type == SETUP_PRIM_POLYGON ? ref.sub : 0;
        e.vp_en = view.vp != nullptr;
        if (view.vp) {
          const float f[6] = {view.vp->sx, view.vp->tx, view.vp->sy, view.vp->ty, view.vp->minz, view.vp->maxz};
          for (int k = 0; k < 6; ++k) {
            e.vp[k] = fbits(f[k]);
          }
          e.halfz = view.vp->halfz != 0;
        }
        e.scx = view.scissor_x;
        e.scy = view.scissor_y;
        e.vp_layer = RAST_VARY_VP_LAYER(view.index, view.layer);
        e.prim_id = ref.id;
      }
      exp.push_back(e);
    }
    if (bad_ref) {
      --pass;
      continue;
    } // a record past the test's VS buffer: draw another pass

    sim->arg_addr = (uint32_t)A_ARG;
    sim->start = 1;
    sim->eval();
    ticks = sim.step(ticks, 2);
    sim->start = 0;
    std::deque<std::pair<uint64_t, uint64_t>> rd; // (line, due)
    size_t got = 0;
    uint64_t pc = 0;
    bool checked_desc = false;
    while (pc < 2000000) {
      sim->rd_ready = rnd(4) != 0;
      sim->out_ready = rnd(3) != 0;
      sim->rsp_valid = 0;
      if (!rd.empty() && rd.front().second <= pc) {
        sim->rsp_valid = 1;
        const uint64_t a = rd.front().first * 64;
        for (int w = 0; w < 16; ++w) {
          uint32_t v;
          std::memcpy(&v, ptr(a + 4 * w), 4);
          sim->rsp_data[w] = v;
        }
      }
      sim->eval();
      if (sim->rsp_valid) {
        rd.pop_front();
      }
      if (sim->rd_valid && sim->rd_ready) {
        rd.push_back({(uint64_t)sim->rd_addr, pc + 2 + rnd(40)});
      }
      if (sim->desc_valid && !checked_desc) {
        checked_desc = true;
        bool ok = sim->width == (arg.width & 0xffff) && sim->height == (arg.height & 0xffff) && sim->prim_type == arg.prim_type && sim->cull_mode == arg.cull_mode && sim->front_neg == arg.front_face && sim->line_mode == arg.line_mode && sim->line_width == fbits(arg.line_width) && sim->bias_en == arg.depth_bias.enable && sim->bias_constant == fbits(arg.depth_bias.constant) && sim->poly_front == arg.poly_front && sim->poly_back == arg.poly_back && sim->provoke_last == arg.provoke_last && sim->near_clip_off == arg.near_clip_off && sim->stipple_strip == arg.stipple_strip && sim->stipple_run0 == srun && sim->num_prims == ntri && sim->prim_addr == (uint32_t)arg.prim_addr && sim->vary_addr == (uint32_t)arg.vary_addr && sim->meta_addr == (uint32_t)arg.meta_addr;
        if (!ok && errors++ < 10) {
          std::printf("pass %d: draw state mismatch (num_prims %u exp %u, run0 %u exp %u)\n", pass,
                      (uint32_t)sim->num_prims, ntri, (uint32_t)sim->stipple_run0, srun);
        }
      }
      if (sim->out_valid && sim->out_ready) {
        if (got >= exp.size()) {
          if (errors++ < 10) {
            std::printf("pass %d: extra primitive\n", pass);
          }
        } else {
          const Expect &e = exp[got];
          std::string bad;
          auto chk = [&](const char *n, uint32_t a, uint32_t b) { if (a != b) { char s[96]; std::snprintf(s, sizeof(s), " %s exp %08x got %08x;", n, b, a); bad += s; } };
          chk("skip", sim->out_skip, e.skip);
          chk("head", sim->out_head, e.head);
          if (!e.skip) {
            for (int k = 0; k < 3; ++k) {
              for (int q = 0; q < 4; ++q) {
                chk("pos", sim->out_pos[k * 4 + q], e.pos[k][q]);
              }
            }
            for (int k = 0; k < 3; ++k) {
              chk("rec", sim->out_rec[k], e.rec[k]);
            }
            chk("sub", sim->out_sub, e.sub);
            chk("psize", sim->out_psize, e.psize);
            chk("vp_en", sim->out_vp_en, e.vp_en);
            if (e.vp_en) {
              for (int k = 0; k < 6; ++k) {
                chk("vp", sim->out_vp[k], e.vp[k]);
              }
              chk("halfz", sim->out_vp_halfz, e.halfz);
            }
            chk("scx", sim->out_scissor_x, e.scx);
            chk("scy", sim->out_scissor_y, e.scy);
            chk("vp_layer", sim->out_vp_layer, e.vp_layer);
            chk("prim_id", sim->out_prim_id, e.prim_id);
            chk("drop", sim->out_drop, e.drop);
          }
          if (!bad.empty() && errors++ < 10) {
            std::printf("pass %d prim %zu (type %u list %d inst %d ia %d adj %u):%s\n", pass, got, arg.prim_type, list, inst, ia, arg.adjacency, bad.c_str());
          }
        }
        ++got;
      }
      const bool done = sim->done;
      ticks = sim.step(ticks, 2);
      ++pc;
      ++cycles;
      if (done && rd.empty()) {
        break;
      }
    }
    if (got != exp.size()) {
      std::printf("pass %d: %zu of %zu primitives (TIMEOUT or early done)\n", pass, got, exp.size());
      return 1;
    }
    total += got;
  }
  std::printf("raster_geom_fetch: %d passes, %lu primitives, %lu cycles\n", passes, (unsigned long)total, (unsigned long)cycles);
  std::printf(errors ? "FAILED\n" : "PASSED\n");
  return errors ? 1 : 0;
}
