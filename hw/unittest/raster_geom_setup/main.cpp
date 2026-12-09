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

// Constrained-random C-model vs RTL test of the geometry front end's triangle
// setup engine (VX_raster_geom_setup). Each vector (geom_setup_ref.cpp's
// stimulus: on-screen and sub-pixel triangles, the snapping grid's rounding
// points, w at or near 0, vertices past +-32K px, subnormals, NaN/Inf,
// degenerate triangles, and the triangles of line and point quads) runs
// through the C reference (the setup source itself) and the engine, with
// random input gaps and output backpressure; every output word must match
// bit for bit (a NaN float output matches any NaN).
//
//   raster_geom_setup [-n vectors] [-s seed] [-c watchdog cycles per vector] [-v]

#include "VVX_raster_geom_setup.h"
#include "geom_setup_ref.h"
#include "vl_simulator.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <string>

using Device = VVX_raster_geom_setup;

static const char *kOutNames[GS_OUT_COUNT] = {
    "kept", "facing", "bbL", "bbR", "bbT", "bbB",
    "edge0_x", "edge0_y", "edge0_z", "edge1_x", "edge1_y", "edge1_z", "edge2_x", "edge2_y", "edge2_z",
    "z_a", "z_b", "z_c", "zbias_q", "zf_a", "zf_b", "zf_c", "zo_x", "zo_y"};
static const char *kCatNames[GS_CAT_COUNT] = {
    "onscreen", "snap", "w~0", "far>32K", "subnormal", "nan/inf", "degenerate", "line", "point", "raw"};

static void drive(Device *d, const uint32_t *in) {
  d->in_v0_x = in[0];
  d->in_v0_y = in[1];
  d->in_v0_z = in[2];
  d->in_v0_w = in[3];
  d->in_v1_x = in[4];
  d->in_v1_y = in[5];
  d->in_v1_z = in[6];
  d->in_v1_w = in[7];
  d->in_v2_x = in[8];
  d->in_v2_y = in[9];
  d->in_v2_z = in[10];
  d->in_v2_w = in[11];
  d->in_vp_en = in[GS_IN_VP_EN] & 1;
  d->in_vp_halfz = in[GS_IN_VP_HALFZ] & 1;
  d->in_vp_sx = in[GS_IN_VP_SX];
  d->in_vp_tx = in[GS_IN_VP_TX];
  d->in_vp_sy = in[GS_IN_VP_SY];
  d->in_vp_ty = in[GS_IN_VP_TY];
  d->in_vp_minz = in[GS_IN_VP_MINZ];
  d->in_vp_maxz = in[GS_IN_VP_MAXZ];
  d->in_width = in[GS_IN_WIDTH];
  d->in_height = in[GS_IN_HEIGHT];
  d->in_cull_mode = in[GS_IN_CULL];
  d->in_front_neg = in[GS_IN_FRONT_NEG] & 1;
  d->in_bias_en = in[GS_IN_BIAS_EN] & 1;
  d->in_bias_float = in[GS_IN_BIAS_FLOAT] & 1;
  d->in_bias_constant = in[GS_IN_BIAS_CONST];
  d->in_bias_slope = in[GS_IN_BIAS_SLOPE];
  d->in_bias_clamp = in[GS_IN_BIAS_CLAMP];
  d->in_zbias = in[GS_IN_ZBIAS];
  d->in_scissor_x = in[GS_IN_SCISSOR_X];
  d->in_scissor_y = in[GS_IN_SCISSOR_Y];
}

static void sample(Device *d, uint32_t *o) {
  o[GS_OUT_KEPT] = d->out_kept;
  o[GS_OUT_FACING] = d->out_facing;
  o[GS_OUT_BBL] = d->out_bbL;
  o[GS_OUT_BBR] = d->out_bbR;
  o[GS_OUT_BBT] = d->out_bbT;
  o[GS_OUT_BBB] = d->out_bbB;
  o[GS_OUT_EDGE0_X + 0] = d->out_edge0_x;
  o[GS_OUT_EDGE0_X + 1] = d->out_edge0_y;
  o[GS_OUT_EDGE0_X + 2] = d->out_edge0_z;
  o[GS_OUT_EDGE0_X + 3] = d->out_edge1_x;
  o[GS_OUT_EDGE0_X + 4] = d->out_edge1_y;
  o[GS_OUT_EDGE0_X + 5] = d->out_edge1_z;
  o[GS_OUT_EDGE0_X + 6] = d->out_edge2_x;
  o[GS_OUT_EDGE0_X + 7] = d->out_edge2_y;
  o[GS_OUT_EDGE0_X + 8] = d->out_edge2_z;
  o[GS_OUT_Z_A] = d->out_z_a;
  o[GS_OUT_Z_B] = d->out_z_b;
  o[GS_OUT_Z_C] = d->out_z_c;
  o[GS_OUT_ZBIAS_Q] = d->out_zbias_q;
  o[GS_OUT_ZF_A] = d->out_zf_a;
  o[GS_OUT_ZF_B] = d->out_zf_b;
  o[GS_OUT_ZF_C] = d->out_zf_c;
  o[GS_OUT_ZO_X] = d->out_zo_x;
  o[GS_OUT_ZO_Y] = d->out_zo_y;
}

int main(int argc, char **argv) {
  uint64_t n = 20000, seed = 1;
  uint64_t cpv = 64; // watchdog: cycles per vector (an engine with a larger initiation interval needs more)
  bool verbose = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-n" && i + 1 < argc) {
      n = std::strtoull(argv[++i], nullptr, 0);
    } else if (a == "-s" && i + 1 < argc) {
      seed = std::strtoull(argv[++i], nullptr, 0);
    } else if (a == "-v") {
      verbose = true;
    } else if (a == "-c" && i + 1 < argc) {
      cpv = std::strtoull(argv[++i], nullptr, 0);
    }
  }
  Verilated::commandArgs(argc, argv);

  struct Exp {
    uint64_t idx;
    uint32_t cat;
    uint32_t in[GS_IN_COUNT];
    uint32_t out[GS_OUT_COUNT];
  };
  std::deque<Exp> q;
  std::mt19937 rng((uint32_t)seed * 7919u + 13u);
  vl_simulator<Device> sim;
  uint64_t ticks = 0;
  sim->in_valid = 0;
  sim->out_ready = 1;
  ticks = sim.reset(ticks);

  uint64_t fed = 0, checked = 0, errors = 0, cycles = 0, stalls = 0;
  uint64_t per_cat[GS_CAT_COUNT] = {}, kept_cat[GS_CAT_COUNT] = {}, err_cat[GS_CAT_COUNT] = {};
  uint32_t out_err[GS_OUT_COUNT] = {};
  Exp cur{};
  bool have = false;
  const uint64_t max_cycles = (n + 64) * cpv + 100000;
  while (checked < n && cycles < max_cycles) {
    if (!have && fed < n) {
      cur.idx = fed;
      cur.cat = geom_setup_vector(seed, fed, cur.in);
      geom_setup_ref(cur.in, cur.out);
      have = true;
    }
    const bool offer = have && (rng() % 8 != 0); // random input gaps
    sim->in_valid = offer;
    if (have) {
      drive(sim.operator->(), cur.in);
    }
    sim->out_ready = (rng() % 5 != 0); // random output backpressure
    sim->eval();
    if (offer && sim->in_ready) {
      q.push_back(cur);
      have = false;
      ++fed;
    }
    if (sim->out_valid && !sim->out_ready) {
      ++stalls;
    }
    if (sim->out_valid && sim->out_ready) {
      if (q.empty()) {
        std::printf("ERROR: output with no triangle outstanding (cycle %lu)\n", (unsigned long)cycles);
        return 1;
      }
      Exp e = q.front();
      q.pop_front();
      uint32_t got[GS_OUT_COUNT];
      sample(sim.operator->(), got);
      const uint32_t d = geom_setup_diff(e.out, got);
      ++per_cat[e.cat];
      kept_cat[e.cat] += e.out[GS_OUT_KEPT];
      if (d) {
        ++err_cat[e.cat];
        for (int i = 0; i < GS_OUT_COUNT; ++i) {
          if (d >> i & 1) {
            ++out_err[i];
          }
        }
        if (errors < 8 || verbose) {
          std::printf("MISMATCH vector %lu (%s):", (unsigned long)e.idx, kCatNames[e.cat]);
          for (int i = 0; i < GS_OUT_COUNT; ++i) {
            if (d >> i & 1) {
              std::printf(" %s exp %08x got %08x", kOutNames[i], e.out[i], got[i]);
            }
          }
          std::printf("\n  in:");
          for (int i = 0; i < GS_IN_COUNT; ++i) {
            std::printf(" %08x", e.in[i]);
          }
          std::printf("\n");
        }
        ++errors;
      }
      ++checked;
    }
    ticks = sim.step(ticks, 2);
    ++cycles;
  }
  std::printf("raster_geom_setup: %lu vectors, %lu cycles (%.2f cycles/triangle with gaps and stalls), %lu stall cycles\n",
              (unsigned long)checked, (unsigned long)cycles, checked ? (double)cycles / checked : 0.0,
              (unsigned long)stalls);
  for (int c = 0; c < GS_CAT_COUNT; ++c) {
    std::printf("  %-10s %7lu vectors, %7lu kept, %lu mismatches\n", kCatNames[c], (unsigned long)per_cat[c],
                (unsigned long)kept_cat[c], (unsigned long)err_cat[c]);
  }
  if (errors) {
    std::printf("  mismatching outputs:");
    for (int i = 0; i < GS_OUT_COUNT; ++i) {
      if (out_err[i]) {
        std::printf(" %s %u", kOutNames[i], out_err[i]);
      }
    }
    std::printf("\n");
  }
  if (checked < n) {
    std::printf("FAILED: timed out after %lu cycles with %lu of %lu vectors checked\n", (unsigned long)cycles,
                (unsigned long)checked, (unsigned long)n);
    return 1;
  }
  if (errors) {
    std::printf("FAILED: %lu of %lu vectors mismatch\n", (unsigned long)errors, (unsigned long)checked);
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
