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

// Pass-level test of the geometry front end (VX_raster_geom): random passes in a
// test memory run through the unit and through the source the SimX model runs
// (gfx_prim_setup.h: the fetch helpers, pipe_prim_setup, pipe_prim_scissor; the
// model's small-primitive cull; its record writer). Checks: the walk gets the
// records in order (pid, head, bbox); every line of a record it takes is final
// (all writes of the pass to it performed); memory ends holding the read set of
// every record, every varying record and the pass's counters, and nothing else.
// The memory performs a write and only then acknowledges it, after random
// delays, out of order; -e makes it acknowledge first (known-bad control: the
// coherence check must fail).
//
//   raster_geom [-p passes] [-s seed] [-e] [-v]

#define GFX_SETUP_DEVICE_CVT 1 // the reference decides as the device (and the SimX model) do
#define GFX_SETUP_GEOM_DIV 1   // and divides as the unit's setup engine does
#include "VVX_raster_geom.h"
#include "vl_simulator.h"
#include <cstddef>
#include <gfx_frag_rast.h>
#include <gfx_prim_setup.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

using Device = VVX_raster_geom;
using vortex::graphics::FloatE;
using vortex::graphics::rast_prim_t;
using vortex::graphics::vec3e_t;

namespace {

constexpr uint64_t BASE = 0x1000000, SIZE = 8 << 20;
constexpr int LINE = 64;
std::vector<uint8_t> mem(SIZE);
uint8_t *ptr(uint64_t a) {
  if (a < BASE || a >= BASE + SIZE) {
    std::fprintf(stderr, "address 0x%llx out of range\n", (unsigned long long)a);
    std::abort();
  }
  return &mem[a - BASE];
}
uint32_t fbits(float x) {
  uint32_t b;
  std::memcpy(&b, &x, 4);
  return b;
}
float bitsf(uint32_t b) {
  float x;
  std::memcpy(&x, &b, 4);
  return x;
}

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

// The SimX model's covers_a_sample.
bool covers(const rast_prim_t &p, bool msaa, uint32_t sl, uint32_t sr, uint32_t st, uint32_t sb) {
  const uint32_t l = std::max(sl, RAST_SCISSOR_LO(p.scissor_x)), r = std::min(sr, RAST_SCISSOR_HI(p.scissor_x));
  const uint32_t t = std::max(st, RAST_SCISSOR_LO(p.scissor_y)), b = std::min(sb, RAST_SCISSOR_HI(p.scissor_y));
  if (r <= l || b <= t) {
    return false;
  }
  if ((uint64_t)(r - l) * (b - t) > 4) {
    return true;
  }
  const FloatE z(0);
  bool tl[3];
  for (int k = 0; k < 3; ++k) {
    tl[k] = (p.edges[k].x > z) || (p.edges[k].x == z && p.edges[k].y > z);
  }
  for (uint32_t py = t; py < b; ++py) {
    for (uint32_t px = l; px < r; ++px) {
      vec3e_t e;
      FloatE *ev[3] = {&e.x, &e.y, &e.z};
      bool in = true;
      for (int k = 0; k < 3; ++k) {
        const uint32_t v = uint32_t(p.edges[k].x.bits) * px + uint32_t(p.edges[k].y.bits) * py + uint32_t(p.edges[k].z.bits);
        *ev[k] = FloatE::make(int32_t(v));
        in = in && (tl[k] ? (*ev[k] >= z) : (*ev[k] > z));
      }
      if (msaa ? gfx_rast::rast_sample_mask(p.edges, e) != 0 : in) {
        return true;
      }
    }
  }
  return false;
}

constexpr uint64_t READ_MASK = GFX_FS_PRIM_READ_MASK;

struct Rec {
  rast_prim_t pr;
  setup_bbox_t bb;
  rast_vary_t vr;
};

} // namespace

int main(int argc, char **argv) {
  int passes = 30;
  uint32_t seed = 1;
  bool early_ack = false, verbose = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-p" && i + 1 < argc) {
      passes = std::atoi(argv[++i]);
    } else if (a == "-s" && i + 1 < argc) {
      seed = (uint32_t)std::strtoul(argv[++i], nullptr, 0);
    } else if (a == "-e") {
      early_ack = true;
    } else if (a == "-v") {
      verbose = true;
    }
  }
  Verilated::commandArgs(argc, argv);
  std::mt19937 rng(seed);
  auto rnd = [&](uint32_t n) -> uint32_t { return n ? (uint32_t)(rng() % n) : 0u; };
  auto frand = [&](float lo, float hi) { return lo + (hi - lo) * (float)(rng() % 1000000) / 1e6f; };

  vl_simulator<Device> sim;
  uint64_t ticks = 0;
  sim->start = 0;
  sim->mem_req_ready = 0;
  sim->mem_rsp_valid = 0;
  sim->out_ready = 0;
  ticks = sim.reset(ticks);

  uint64_t errors = 0, violations = 0, total_recs = 0, total_prims = 0, cycles = 0, culled_total = 0;
  for (int pass = 0; pass < passes; ++pass) {
    std::fill(mem.begin(), mem.end(), 0);
    const uint64_t A_ARG = BASE + 0x100, A_LIST = BASE + 0x40000, A_VS = BASE + 0x100000, A_VPT = BASE + 0x600,
                   A_META = BASE + 0x900, A_PRIM = BASE + 0x600000, A_VARY = BASE + 0x700000;
    pipe_arg_t arg{};
    arg.prim_type = (uint32_t)(pass % 4);
    const int Ws[] = {64, 128, 256, 1920}, Hs[] = {64, 128, 256, 1080};
    const int wk = rnd(4);
    arg.width = Ws[wk];
    arg.height = Hs[wk];
    arg.cull_mode = rnd(3) ? 0 : rnd(4);
    arg.front_face = rnd(2);
    arg.depth_bias = {(uint32_t)(rnd(3) == 0), rnd(2), frand(-1e-3f, 1e-3f), frand(-2, 2), 0.0f};
    arg.line_mode = rnd(3);
    arg.line_width = rnd(2) ? 1.0f : frand(0.5f, 6);
    arg.poly_front = rnd(3);
    arg.poly_back = rnd(2) ? arg.poly_front : rnd(3);
    arg.provoke_last = rnd(2);
    arg.near_clip_off = rnd(5) == 0;
    if (rnd(2)) {
      arg.vp_sx = arg.width * 0.5f;
      arg.vp_tx = arg.width * 0.5f;
      arg.vp_sy = arg.height * (rnd(2) ? 0.5f : -0.5f);
      arg.vp_ty = arg.height * 0.5f;
      arg.vp_halfz = 1;
      arg.vp_maxz = 1.0f;
    }
    arg.vsrec_addr = A_VS;
    arg.vstride = 32;
    arg.psize_off = (arg.prim_type == SETUP_PRIM_POINT && rnd(2)) ? 16 : 0;
    arg.point_size = frand(1, 6);
    arg.stipple_strip = arg.prim_type == SETUP_PRIM_LINE && rnd(2);
    arg.num_tris = 1 + rnd(60);
    arg.meta_addr = A_META;
    arg.prim_addr = A_PRIM;
    arg.vary_addr = rnd(4) ? A_VARY : 0;
    const bool list = rnd(3) == 0;
    std::vector<setup_vp_slot_t> vpt;
    if (rnd(3) == 0) {
      arg.vp_table_addr = A_VPT;
      arg.vp_count = 1 + rnd(4);
      vpt.resize(arg.vp_count);
      for (auto &s : vpt) {
        s.vp = {arg.width * 0.5f, arg.width * 0.5f, arg.height * 0.5f, arg.height * 0.5f, 0.0f, 1.0f, 1};
        const uint32_t x0 = rnd(arg.width / 2), y0 = rnd(arg.height / 2);
        s.scissor_x = RAST_SCISSOR_PACK(x0, x0 + 1 + rnd(arg.width - x0));
        s.scissor_y = RAST_SCISSOR_PACK(y0, y0 + 1 + rnd(arg.height - y0));
      }
      std::memcpy(ptr(A_VPT), vpt.data(), vpt.size() * sizeof(setup_vp_slot_t));
      arg.view_rec_addr = A_VS;
      arg.view_rec_stride = arg.vstride;
      arg.vpi_off = 20;
    }
    if (list) {
      arg.prim_index_addr = A_LIST;
      arg.list_aux = PIPE_LIST_AUX_PRIMID;
      pipe_list_entry_t *e = reinterpret_cast<pipe_list_entry_t *>(ptr(A_LIST));
      for (uint32_t i = 0; i < 200; ++i) {
        for (int k = 0; k < 3; ++k) {
          e[i].rec[k] = rnd(600);
        }
        e[i].aux = (rnd(4) == 0 ? PIPE_LIST_HEAD : 0) | rnd(1000);
      }
    }
    if (rnd(4) == 0) {
      arg.cull_dist = SETUP_CULL_DIST_PACK(24, 1);
    }
    // VS records: small and large primitives around the target, some clipped
    for (uint32_t r = 0; r < 800; ++r) {
      float p[8];
      const float s = rnd(3) == 0 ? 0.02f : 0.6f;
      const float cx = frand(-1.2f, 1.2f), cy = frand(-1.2f, 1.2f), w = frand(0.5f, 2);
      p[0] = (cx + frand(-s, s)) * w;
      p[1] = (cy + frand(-s, s)) * w;
      p[2] = frand(0.05f, 0.95f) * w;
      p[3] = w;
      if (rnd(10) == 0) {
        p[2] = -0.2f * w; // in front of the near plane
      }
      p[4] = frand(0.5f, 8); // point size
      p[5] = bitsf(rnd(6));  // ViewportIndex
      p[6] = frand(-1, 1);   // cull distance
      p[7] = 0;
      std::memcpy(ptr(A_VS + 32ull * r), p, 32);
    }
    std::memcpy(ptr(A_ARG), &arg, sizeof(arg));
    const bool msaa = rnd(2), small_cull = rnd(4) != 0;
    const uint32_t sl = 0, sr = rnd(3) ? arg.width : arg.width / 2, st = 0, sb = arg.height;

    // the reference: records in order, and the memory they write
    Acc m{&vpt};
    const auto c = gfx_pipe::pipe_arg_counts(m, &arg);
    const uint32_t ntri = gfx_pipe::pipe_prim_count(m, &arg);
    const bool have_vp = arg.vp_sx != 0.0f || arg.vp_tx != 0.0f || arg.vp_sy != 0.0f || arg.vp_ty != 0.0f || arg.vp_halfz;
    setup_viewport_t dvp{arg.vp_sx, arg.vp_tx, arg.vp_sy, arg.vp_ty, arg.vp_minz, arg.vp_maxz, arg.vp_halfz};
    std::vector<Rec> recs;
    uint32_t run = 0;
    uint64_t culled = 0;
    for (uint32_t t = 0; t < ntri; ++t) {
      const uint32_t g = arg.prim_base + t;
      gfx_pipe::pipe_prim_ref ref = gfx_pipe::pipe_prim_records(m, &arg, c, g);
      const bool head = arg.stipple_strip ? gfx_pipe::pipe_strip_head(m, &arg, c, g) : false;
      setup_vertex_t v[3];
      const float psize = gfx_pipe::pipe_load_prim(m, &arg, g, ref, v);
      const gfx_pipe::pipe_prim_view view = gfx_pipe::pipe_prim_viewport(m, &arg, ref, have_vp ? &dvp : nullptr);
      const bool cd = gfx_pipe::pipe_cull_distance(m, &arg, ref);
      if (head) {
        run = 0;
      }
      const float start = arg.stipple_strip ? (float)run : 0.0f;
      if (arg.stipple_strip) {
        run += gfx_pipe::pipe_stipple_steps(v[0], v[1], arg.width, arg.height, &arg, view.vp);
      }
      if (cd) {
        continue;
      }
      rast_prim_t pr[SETUP_MAX_SUB];
      setup_bbox_t bb[SETUP_MAX_SUB];
      rast_vary_t vr;
      uint32_t kept = gfx_pipe::pipe_prim_setup(v, ref, psize, start, arg.width, arg.height, &arg, view.vp, true, pr, bb,
                                                arg.vary_addr ? &vr : nullptr);
      kept = gfx_pipe::pipe_prim_scissor(pr, bb, kept, view);
      if (arg.vary_addr) {
        vr.vp_layer = RAST_VARY_VP_LAYER(view.index, view.layer);
        vr.prim_id = ref.id;
      }
      for (uint32_t s = 0; s < kept; ++s) {
        if (small_cull && !covers(pr[s], msaa, sl, sr, st, sb)) {
          ++culled;
          continue;
        }
        Rec r{pr[s], bb[s], {}};
        if (arg.vary_addr) {
          r.vr = vr;
        }
        recs.push_back(r);
      }
    }
    // expected memory words, and which records write each line
    std::map<uint64_t, uint32_t> expect;
    std::map<uint64_t, std::set<size_t>> line_writers;
    std::vector<std::set<uint64_t>> rec_lines(recs.size());
    for (size_t i = 0; i < recs.size(); ++i) {
      const uint32_t *w = reinterpret_cast<const uint32_t *>(&recs[i].pr);
      for (int k = 0; k < (int)(sizeof(rast_prim_t) / 4); ++k) {
        if ((READ_MASK >> k) & 1) {
          const uint64_t a = A_PRIM + i * sizeof(rast_prim_t) + 4 * k;
          expect[a] = w[k];
          line_writers[a / LINE].insert(i);
          rec_lines[i].insert(a / LINE);
        }
      }
      if (arg.vary_addr) {
        const uint32_t *vw = reinterpret_cast<const uint32_t *>(&recs[i].vr);
        for (int k = 0; k < (int)(sizeof(rast_vary_t) / 4); ++k) {
          const uint64_t a = A_VARY + i * sizeof(rast_vary_t) + 4 * k;
          expect[a] = vw[k];
          line_writers[a / LINE].insert(i);
          rec_lines[i].insert(a / LINE);
        }
      }
    }
    expect[A_META] = (uint32_t)recs.size();
    if (arg.stipple_strip) {
      expect[A_META + 12] = run;
    }

    sim->arg_addr = (uint32_t)A_ARG;
    sim->msaa = msaa;
    sim->small_cull = small_cull;
    sim->sc_left = sl;
    sim->sc_right = sr;
    sim->sc_top = st;
    sim->sc_bottom = sb;
    sim->start = 1;
    sim->eval();
    ticks = sim.step(ticks, 2);
    sim->start = 0;

    struct Req {
      bool rw;
      uint64_t line;
      uint8_t data[LINE];
      uint64_t byteen;
      uint32_t tag;
      uint64_t due;
      uint64_t land;
    };
    std::deque<Req> inflight;
    std::deque<Req> rsp_q;                // responses ready to return, in order of readiness
    std::map<uint64_t, uint32_t> written; // word address -> value (writes performed)
    std::vector<std::set<uint64_t>> pending_lines(recs.size());
    std::map<uint64_t, int> line_pending; // line -> writes issued, not yet performed
    size_t got = 0;
    uint64_t pc = 0, perf_culled = 0;
    bool ok_done = false;
    while (pc < 3000000) {
      // memory: perform due writes (and land early-acked ones), answer one response per cycle
      for (size_t i = 0; i < inflight.size();) {
        Req &q = inflight[i];
        if (q.rw && q.land <= pc) {
          for (int b = 0; b < LINE; b += 4) {
            if ((q.byteen >> b) & 0xf) {
              uint32_t v;
              std::memcpy(&v, q.data + b, 4);
              std::memcpy(ptr(q.line * LINE + b), &v, 4);
              written[q.line * LINE + b] = v;
            }
          }
          --line_pending[q.line];
          if (!early_ack) {
            rsp_q.push_back(q);
          }
          inflight.erase(inflight.begin() + i);
          continue;
        }
        if (!q.rw && q.due <= pc) {
          for (int b = 0; b < LINE; ++b) {
            q.data[b] = *ptr(q.line * LINE + b);
          }
          rsp_q.push_back(q);
          inflight.erase(inflight.begin() + i);
          continue;
        }
        ++i;
      }
      sim->mem_rsp_valid = 0;
      if (!rsp_q.empty()) {
        const size_t pick = rnd(rsp_q.size());
        const Req q = rsp_q[pick];
        rsp_q.erase(rsp_q.begin() + pick);
        sim->mem_rsp_valid = 1;
        sim->mem_rsp_tag = q.tag;
        for (int w = 0; w < 16; ++w) {
          uint32_t v;
          std::memcpy(&v, q.data + 4 * w, 4);
          sim->mem_rsp_data[w] = v;
        }
      }
      sim->mem_req_ready = rnd(4) != 0;
      sim->out_ready = rnd(3) != 0;
      sim->eval();
      if (sim->mem_req_valid && sim->mem_req_ready) {
        Req q{};
        q.rw = sim->mem_req_rw;
        q.line = sim->mem_req_addr;
        q.tag = sim->mem_req_tag;
        q.byteen = sim->mem_req_byteen;
        for (int w = 0; w < 16; ++w) {
          uint32_t v = sim->mem_req_data[w];
          std::memcpy(q.data + 4 * w, &v, 4);
        }
        q.due = pc + 2 + rnd(rnd(8) == 0 ? 150 : 25);
        q.land = q.due;
        if (q.rw) {
          if (!sim->mem_req_wrsp && errors++ < 10) {
            std::printf("pass %d: a write without an acknowledgement request\n", pass);
          }
          ++line_pending[q.line];
          if (early_ack) {
            Req a = q;
            rsp_q.push_back(a);
            q.land = pc + 2 + rnd(300);
          }
        }
        inflight.push_back(q);
      }
      if (sim->perf_culled) {
        ++perf_culled;
      }
      if (sim->out_valid && sim->out_ready) {
        const uint32_t pid = sim->out_pid;
        if (got >= recs.size() || pid != got) {
          if (errors++ < 10) {
            std::printf("pass %d: record %u out of order or extra (expected %zu of %zu)\n", pass, pid, got, recs.size());
          }
        } else {
          const Rec &e = recs[pid];
          const uint32_t *w = reinterpret_cast<const uint32_t *>(&e.pr);
          bool ok = true;
          for (int k = 0; k < 14; ++k) {
            ok = ok && sim->out_head[k] == w[k];
          }
          const uint64_t bb = sim->out_bbox;
          ok = ok && ((bb >> 0) & 0xffff) == e.bb.bbL && ((bb >> 16) & 0xffff) == e.bb.bbR && ((bb >> 32) & 0xffff) == e.bb.bbT && ((bb >> 48) & 0xffff) == e.bb.bbB;
          if (!ok && errors++ < 10) {
            std::printf("pass %d: record %u head/bbox mismatch\n", pass, pid);
          }
          // coherence: each line of this record holds its final bytes
          for (uint64_t ln : rec_lines[pid]) {
            bool fin = line_pending[ln] == 0;
            for (auto it = expect.lower_bound(ln * LINE); it != expect.end() && it->first < (ln + 1) * LINE; ++it) {
              if (it->first == A_META || it->first == A_META + 12) {
                continue;
              }
              auto wv = written.find(it->first);
              if (wv == written.end() || wv->second != it->second) {
                fin = false;
              }
            }
            if (!fin) {
              if (violations++ < 6 || verbose) {
                std::printf("pass %d: COHERENCE record %u taken while line 0x%llx is not final\n", pass, pid, (unsigned long long)(ln * LINE));
              }
            }
          }
        }
        ++got;
      }
      const bool busy = sim->busy;
      ticks = sim.step(ticks, 2);
      ++pc;
      ++cycles;
      if (!busy && got == recs.size() && inflight.empty() && rsp_q.empty() && pc > 4) {
        ok_done = true;
        break;
      }
    }
    if (!ok_done) {
      std::printf("pass %d: TIMEOUT (%zu of %zu records taken)\n", pass, got, recs.size());
      return 1;
    }
    for (auto &e : expect) {
      uint32_t v;
      std::memcpy(&v, ptr(e.first), 4);
      if (v != e.second && errors++ < 10) {
        std::printf("pass %d: word 0x%llx expected %08x got %08x\n", pass, (unsigned long long)e.first, e.second, v);
      }
    }
    for (auto &w : written) {
      if (!expect.count(w.first) && errors++ < 10) {
        std::printf("pass %d: stray write to 0x%llx\n", pass, (unsigned long long)w.first);
      }
    }
    if (small_cull && perf_culled != culled && errors++ < 10) {
      std::printf("pass %d: %lu culled, expected %lu\n", pass, (unsigned long)perf_culled, (unsigned long)culled);
    }
    total_recs += recs.size();
    total_prims += ntri;
    culled_total += culled;
  }
  std::printf("raster_geom: %d passes, %lu primitives, %lu records, %lu culled, %lu cycles%s\n", passes,
              (unsigned long)total_prims, (unsigned long)total_recs, (unsigned long)culled_total, (unsigned long)cycles,
              early_ack ? " (early-ack memory)" : "");
  if (violations) {
    std::printf("  %lu coherence violations\n", (unsigned long)violations);
  }
  if (errors || violations) {
    std::printf("FAILED\n");
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
