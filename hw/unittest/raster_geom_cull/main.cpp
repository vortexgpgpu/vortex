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

// Test of the geometry front end's small-primitive cull (VX_raster_geom_cull)
// against the SimX model's covers_a_sample (the walk's coverage test through
// gfx_rast::rast_sample_mask), on random records of at most four pixels and
// larger ones, single-sampled and 4x, with random backpressure. Gradients stay
// below 2^27 so the C's 32-bit sample sums do not wrap (the RTL forms them
// wider, as the RTL walk does).
//
// Known-bad control (-c): the DUT tests pixel centres alone while the model
// tests samples under 4x (the SimX VX_DBG_GEOM_SMALL_CULL_1X control); it must
// fail.
//
//   raster_geom_cull [-n records] [-s seed] [-c]

#include "VVX_raster_geom_cull.h"
#include "vl_simulator.h"
#include <gfx_frag_rast.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <random>
#include <string>

using Device = VVX_raster_geom_cull;
using vortex::graphics::FloatE;
using vortex::graphics::vec3e_t;

namespace {

struct Rec {
  uint32_t scx, scy;
  int32_t e[3][3];
  uint32_t id;
};

bool covers(const Rec &p, bool msaa, uint32_t sl, uint32_t sr, uint32_t st, uint32_t sb, bool &empty) {
  const uint32_t l = std::max(sl, p.scx & 0xffff), r = std::min(sr, p.scx >> 16);
  const uint32_t t = std::max(st, p.scy & 0xffff), b = std::min(sb, p.scy >> 16);
  empty = r <= l || b <= t;
  if (empty) {
    return false;
  }
  if ((uint64_t)(r - l) * (b - t) > 4) {
    return true;
  }
  const FloatE z(0);
  vec3e_t edges[3];
  bool tl[3];
  for (int k = 0; k < 3; ++k) {
    edges[k].x = FloatE::make(p.e[k][0]);
    edges[k].y = FloatE::make(p.e[k][1]);
    edges[k].z = FloatE::make(p.e[k][2]);
    tl[k] = (edges[k].x > z) || (edges[k].x == z && edges[k].y > z);
  }
  for (uint32_t py = t; py < b; ++py) {
    for (uint32_t px = l; px < r; ++px) {
      vec3e_t e;
      FloatE *ev[3] = {&e.x, &e.y, &e.z};
      bool in = true;
      for (int k = 0; k < 3; ++k) {
        const uint32_t v = uint32_t(p.e[k][0]) * px + uint32_t(p.e[k][1]) * py + uint32_t(p.e[k][2]);
        *ev[k] = FloatE::make(int32_t(v));
        in = in && (tl[k] ? (*ev[k] >= z) : (*ev[k] > z));
      }
      if (msaa ? gfx_rast::rast_sample_mask(edges, e) != 0 : in) {
        return true;
      }
    }
  }
  return false;
}

} // namespace

int main(int argc, char **argv) {
  uint64_t n = 200000;
  uint32_t seed = 1;
  bool control = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-n" && i + 1 < argc) {
      n = std::strtoull(argv[++i], nullptr, 0);
    } else if (a == "-s" && i + 1 < argc) {
      seed = (uint32_t)std::strtoul(argv[++i], nullptr, 0);
    } else if (a == "-c") {
      control = true;
    }
  }
  Verilated::commandArgs(argc, argv);
  std::mt19937 rng(seed);
  auto rnd = [&](uint32_t m) { return m ? rng() % m : 0u; };
  vl_simulator<Device> sim;
  uint64_t ticks = 0;
  sim->in_valid = 0;
  sim->out_ready = 1;
  sim->enable = 1;
  ticks = sim.reset(ticks);

  uint64_t errors = 0, kept = 0, culled_n = 0, small_n = 0, checked = 0;
  for (int batch = 0; checked < n; ++batch) {
    const bool msaa = rnd(2);
    const uint32_t sl = rnd(3) ? 0 : rnd(64), sr = rnd(3) ? 0xffff : 64 + rnd(64);
    const uint32_t st = rnd(3) ? 0 : rnd(64), sb = rnd(3) ? 0xffff : 64 + rnd(64);
    sim->msaa = msaa && !control;
    sim->sc_left = sl;
    sim->sc_right = sr;
    sim->sc_top = st;
    sim->sc_bottom = sb;
    std::deque<Rec> pend, exp;
    for (int i = 0; i < 200; ++i) {
      Rec r{};
      const uint32_t x = rnd(120), y = rnd(120), w = rnd(8) ? 1 + rnd(4) : 1 + rnd(20), h = rnd(8) ? 1 + rnd(4) : 1 + rnd(20);
      r.scx = ((x + w) << 16) | x;
      r.scy = ((y + h) << 16) | y;
      const int sh = rnd(4) == 0 ? 26 : 16 + rnd(4);
      for (int k = 0; k < 3; ++k) {
        r.e[k][0] = (int32_t)(rng() % (2u << sh)) - (1 << sh);
        r.e[k][1] = (int32_t)(rng() % (2u << sh)) - (1 << sh);
        if (rnd(10) == 0) {
          r.e[k][0] = 0;
        }
        // the edge passes near the rectangle: c = -(a*cx + b*cy) + noise
        const int64_t cx = x + rnd(w + 1), cy = y + rnd(h + 1);
        r.e[k][2] = (int32_t)(-(int64_t)r.e[k][0] * cx - (int64_t)r.e[k][1] * cy + (int64_t)(rng() % (2u << sh)) - (1 << sh));
      }
      r.id = (uint32_t)(checked + i);
      bool empty = false;
      const bool keep = covers(r, msaa, sl, sr, st, sb, empty);
      if ((uint64_t)(std::min(sr, r.scx >> 16) - std::max(sl, r.scx & 0xffff)) * (std::min(sb, r.scy >> 16) - std::max(st, r.scy & 0xffff)) <= 4) {
        ++small_n;
      }
      pend.push_back(r);
      if (keep) {
        exp.push_back(r);
      } else {
        ++culled_n;
      }
    }
    uint64_t cyc = 0;
    while ((!pend.empty() || !exp.empty()) && cyc < 100000) {
      const bool offer = !pend.empty() && rnd(4) != 0;
      sim->in_valid = offer;
      if (!pend.empty()) {
        const Rec &r = pend.front();
        sim->in_scissor_x = r.scx;
        sim->in_scissor_y = r.scy;
        for (int k = 0; k < 3; ++k) {
          for (int c = 0; c < 3; ++c) {
            sim->in_edges[k * 3 + c] = (uint32_t)r.e[k][c];
          }
        }
        sim->in_data = r.id & 1;
      }
      sim->out_ready = rnd(3) != 0;
      sim->eval();
      if (sim->out_valid && sim->out_ready) {
        if (exp.empty()) {
          if (errors++ < 10) {
            std::printf("unexpected record\n");
          }
        } else {
          exp.pop_front();
          ++kept;
        }
      }
      if (offer && sim->in_ready) {
        pend.pop_front();
        ++checked;
      }
      ticks = sim.step(ticks, 2);
      ++cyc;
    }
    for (int k = 0; k < 8; ++k) { // drain
      sim->in_valid = 0;
      sim->out_ready = 1;
      sim->eval();
      if (sim->out_valid) {
        if (exp.empty()) {
          if (errors++ < 10) {
            std::printf("extra record\n");
          }
        } else {
          exp.pop_front();
          ++kept;
        }
      }
      ticks = sim.step(ticks, 2);
    }
    if (!exp.empty()) {
      errors += exp.size();
      std::printf("batch %d: %zu kept records missing\n", batch, exp.size());
    }
  }
  std::printf("raster_geom_cull: %lu records (%lu small), %lu kept, %lu culled\n", (unsigned long)checked,
              (unsigned long)small_n, (unsigned long)kept, (unsigned long)culled_n);
  std::printf(errors ? "FAILED\n" : "PASSED\n");
  return errors ? 1 : 0;
}
