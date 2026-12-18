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

// C-model vs RTL test of the geometry front end's primitive datapath
// (VX_raster_geom_core: preparation, setup, record assembly). Random passes,
// each with its own draw state (primitive type -- triangles, lines, points,
// polygons -- polygon and line modes, cull, winding, depth bias, near clip,
// target size, stippled strips), run random primitives (geom_prim_ref.cpp's
// stimulus: on-screen, clipped by the near and far planes, w at or near 0,
// NaN/Inf) through gfx_pipe::pipe_prim_setup + pipe_prim_scissor and through
// the RTL; the record stream must match word for word (a NaN float word matches
// any NaN), with every word outside the head and the read set zero. Pass 0
// leads with directed triangles (kDirected), drawn with the near plane on and
// no cull.
//
//   raster_geom_core [-p passes] [-n prims per pass] [-s seed] [-v]

#include "VVX_raster_geom_core.h"
#include "geom_prim_ref.h"
#include "vl_simulator.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <string>
#include <vector>

using Device = VVX_raster_geom_core;

namespace {

float f(uint32_t b) {
  float x;
  std::memcpy(&x, &b, 4);
  return x;
}
uint32_t u(float x) {
  uint32_t b;
  std::memcpy(&b, &x, 4);
  return b;
}

struct Rec {
  uint32_t prim[55];
  uint32_t vary[14];
  uint32_t bbox[4];
  uint64_t prim_idx;
};

bool float_prim_word(int w) { return (w >= 17 && w <= 39) && !(w >= 32 && w <= 34); }

// Triangles whose near clip cuts a vertex that rounds onto the other side of
// the far plane than both ends of its edge: geom_prim_vector seed 1, index
// 79652 (w = inf, halfz), and a finite one in both clip-z conventions.
struct Directed {
  float pos[12];
  bool halfz;
};
const Directed kDirected[] = {
    {{0x1.5edcacp-1f, -0x1.267c74p-1f, 0x1.fdb564p+0f, 0x1.636b08p-1f,
      0x1.30d74ep+1f, -0x1.a368aap+0f, -0x1.cb0326p+2f, __builtin_inff(),
      0x1.4bf168p-1f, -0x1.248be2p-1f, 0x1.b274f2p-3f, 0x1.62a8b8p-1f},
     true},
    {{-0x1.0d3b48p-2f, 0x1.37c854p-1f, 0x1.54cbcp-2f, 0x1.209b9p-1f,
      0x1.d9ded8p-2f, 0x1.b6431p-1f, -0x1.08e07p+15f, -0x1.88594cp+16f,
      0x1.b954acp-1f, -0x1.30c3dp-1f, 0x1.2141ap-24f, 0x1.189d2p-25f},
     false},
    {{-0x1.0d3b48p-2f, 0x1.37c854p-1f, 0x1.54cbcp-2f, 0x1.209b9p-1f,
      0x1.d9ded8p-2f, 0x1.b6431p-1f, -0x1.08e07p+15f, -0x1.88594cp+16f,
      0x1.b954acp-1f, -0x1.30c3dp-1f, 0x1.2141ap-24f, 0x1.189d2p-25f},
     true},
};
const int kNumDirected = sizeof(kDirected) / sizeof(kDirected[0]);

// A directed triangle's vertices and viewport (halfz needs one) into in[].
void set_directed(uint32_t *in, const Directed &d) {
  for (int i = 0; i < 12; ++i) {
    in[GP_IN_V0X + i] = u(d.pos[i]);
  }
  const float w = (float)in[GP_IN_WIDTH], h = (float)in[GP_IN_HEIGHT];
  in[GP_IN_VP_EN] = d.halfz;
  in[GP_IN_VP_HALFZ] = d.halfz;
  in[GP_IN_VP_SX] = u(0.5f * w);
  in[GP_IN_VP_TX] = u(0.5f * w);
  in[GP_IN_VP_SY] = u(0.5f * h);
  in[GP_IN_VP_TY] = u(0.5f * h);
  in[GP_IN_VP_MINZ] = u(0.0f);
  in[GP_IN_VP_MAXZ] = u(1.0f);
}

} // namespace

int main(int argc, char **argv) {
  int passes = 30, per_pass = 60;
  uint64_t seed = 1;
  bool verbose = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-p" && i + 1 < argc) {
      passes = std::atoi(argv[++i]);
    } else if (a == "-n" && i + 1 < argc) {
      per_pass = std::atoi(argv[++i]);
    } else if (a == "-s" && i + 1 < argc) {
      seed = std::strtoull(argv[++i], nullptr, 0);
    } else if (a == "-v") {
      verbose = true;
    }
  }
  Verilated::commandArgs(argc, argv);
  std::mt19937_64 rng(seed * 7 + 3);
  auto rnd = [&](uint32_t n) { return n ? (uint32_t)(rng() % n) : 0u; };
  const int *rec_words = geom_prim_rec_words();

  vl_simulator<Device> sim;
  uint64_t ticks = 0;
  sim->in_valid = 0;
  sim->rec_ready = 1;
  sim->start = 0;
  ticks = sim.reset(ticks);

  uint64_t total_prims = 0, total_recs = 0, errors = 0, cycles = 0, idx = 0;
  uint64_t per_type[4] = {}, recs_type[4] = {};
  for (int pass = 0; pass < passes; ++pass) {
    // the pass's draw state, taken from one random vector
    uint32_t draw[GP_IN_COUNT];
    geom_prim_vector(seed, 1000000 + pass, draw);
    const uint32_t ptype = (uint32_t)(pass % 4);
    draw[GP_IN_PRIM_TYPE] = ptype;
    if (pass == 0) {
      draw[GP_IN_NEAR_OFF] = 0;
      draw[GP_IN_CULL] = 0;
    }
    const bool strip = ptype == 1 && rnd(2);
    const uint32_t run0 = rnd(3) ? 0 : rnd(100);
    sim->width = draw[GP_IN_WIDTH];
    sim->height = draw[GP_IN_HEIGHT];
    sim->prim_type = ptype;
    sim->cull_mode = draw[GP_IN_CULL];
    sim->front_neg = draw[GP_IN_FRONT_NEG];
    sim->bias_en = draw[GP_IN_BIAS_EN];
    sim->bias_float = draw[GP_IN_BIAS_FLOAT];
    sim->bias_constant = draw[GP_IN_BIAS_CONST];
    sim->bias_slope = draw[GP_IN_BIAS_SLOPE];
    sim->bias_clamp = draw[GP_IN_BIAS_CLAMP];
    sim->line_mode = draw[GP_IN_LINE_MODE];
    sim->line_width = draw[GP_IN_LINE_WIDTH];
    sim->poly_front = draw[GP_IN_POLY_FRONT];
    sim->poly_back = draw[GP_IN_POLY_BACK];
    sim->provoke_last = draw[GP_IN_PROVOKE_LAST];
    sim->near_clip_off = draw[GP_IN_NEAR_OFF];
    sim->stipple_strip = strip;
    sim->stipple_run0 = run0;
    sim->start = 1;
    sim->eval();
    ticks = sim.step(ticks, 2);
    sim->start = 0;

    // expected records, and the primitives' inputs
    std::deque<Rec> expect;
    struct In {
      uint32_t v[GP_IN_COUNT];
      uint32_t vp_layer, prim_id;
      bool head, skip, drop;
    };
    std::vector<In> prims(per_pass);
    uint32_t run = run0;
    for (int p = 0; p < per_pass; ++p) {
      In &in = prims[p];
      geom_prim_vector(seed, idx++, in.v);
      static const int draw_fields[] = {GP_IN_PRIM_TYPE, GP_IN_POLY_FRONT, GP_IN_POLY_BACK, GP_IN_PROVOKE_LAST,
                                        GP_IN_CULL, GP_IN_FRONT_NEG, GP_IN_BIAS_EN, GP_IN_BIAS_FLOAT, GP_IN_BIAS_CONST, GP_IN_BIAS_SLOPE,
                                        GP_IN_BIAS_CLAMP, GP_IN_LINE_MODE, GP_IN_LINE_WIDTH, GP_IN_NEAR_OFF, GP_IN_WIDTH, GP_IN_HEIGHT};
      for (int fld : draw_fields) {
        in.v[fld] = draw[fld];
      }
      if (ptype != 3) {
        in.v[GP_IN_SUB] = 0;
      }
      in.vp_layer = (uint32_t)rng();
      in.prim_id = (uint32_t)rng();
      in.head = strip && rnd(6) == 0;
      in.skip = rnd(40) == 0;
      in.drop = !in.skip && rnd(40) == 0;
      if (pass == 0 && p < kNumDirected) {
        set_directed(in.v, kDirected[p]);
        in.skip = in.drop = false;
      }
      const uint32_t start = in.head ? 0 : run;
      in.v[GP_IN_STIPPLE] = strip ? u((float)start) : 0;
      uint32_t out[GP_OUT_COUNT];
      geom_prim_ref(in.v, out);
      if (strip && !in.skip) {
        run = start + out[GP_OUT_STEPS];
      } else if (strip) {
        run = start;
      }
      if (in.skip || in.drop) {
        continue;
      }
      for (uint32_t s = 0; s < out[GP_OUT_KEPT]; ++s) {
        Rec r{};
        const uint32_t *o = out + GP_OUT_REC0 + s * GP_REC_STRIDE;
        for (int i = 0; i < GP_REC_WORDS; ++i) {
          r.prim[rec_words[i]] = o[i];
        }
        for (int i = 0; i < 4; ++i) {
          r.bbox[i] = o[GP_REC_WORDS + i];
        }
        for (int i = 0; i < 9; ++i) {
          r.vary[i] = out[GP_OUT_BARY + i];
        }
        for (int i = 0; i < 3; ++i) {
          r.vary[9 + i] = out[GP_OUT_VREC + i];
        }
        r.vary[12] = in.vp_layer;
        r.vary[13] = in.prim_id;
        r.prim_idx = p;
        expect.push_back(r);
      }
      ++per_type[ptype];
      recs_type[ptype] += out[GP_OUT_KEPT];
    }

    int fed = 0;
    uint64_t pc = 0, got = 0;
    while (pc < 400000) {
      const bool offer = fed < per_pass && rnd(3) != 0;
      sim->in_valid = offer;
      if (fed < per_pass) {
        const In &in = prims[fed];
        for (int k = 0; k < 3; ++k) {
          for (int c = 0; c < 4; ++c) {
            sim->in_pos[k * 4 + c] = in.v[GP_IN_V0X + 4 * k + c];
          }
        }
        for (int k = 0; k < 3; ++k) {
          sim->in_rec[k] = in.v[GP_IN_REC0 + k];
        }
        sim->in_sub = in.v[GP_IN_SUB];
        sim->in_psize = in.v[GP_IN_PSIZE];
        sim->in_vp_en = in.v[GP_IN_VP_EN];
        sim->in_vp_halfz = in.v[GP_IN_VP_HALFZ];
        for (int k = 0; k < 6; ++k) {
          sim->in_vp[k] = in.v[GP_IN_VP_SX + k];
        }
        sim->in_scissor_x = in.v[GP_IN_SCISSOR_X];
        sim->in_scissor_y = in.v[GP_IN_SCISSOR_Y];
        sim->in_vp_layer = in.vp_layer;
        sim->in_prim_id = in.prim_id;
        sim->in_head = in.head;
        sim->in_skip = in.skip;
        sim->in_drop = in.drop;
      }
      sim->rec_ready = rnd(4) != 0;
      sim->eval();
      if (offer && sim->in_ready) {
        ++fed;
      }
      if (sim->rec_valid && sim->rec_ready) {
        if (expect.empty()) {
          if (errors++ < 10) {
            std::printf("pass %d: unexpected record\n", pass);
          }
        } else {
          const Rec e = expect.front();
          expect.pop_front();
          std::vector<std::string> bad;
          for (int w = 0; w < 55; ++w) {
            const uint32_t d = sim->rec_prim[w];
            if (d == e.prim[w]) {
              continue;
            }
            if (float_prim_word(w) && std::isnan(f(d)) && std::isnan(f(e.prim[w]))) {
              continue;
            }
            char b[64];
            std::snprintf(b, sizeof(b), "prim[%d] exp %08x got %08x", w, e.prim[w], d);
            bad.push_back(b);
          }
          for (int w = 0; w < 14; ++w) {
            const uint32_t d = sim->rec_vary[w];
            if (d == e.vary[w]) {
              continue;
            }
            if (w < 9 && std::isnan(f(d)) && std::isnan(f(e.vary[w]))) {
              continue;
            }
            char b[64];
            std::snprintf(b, sizeof(b), "vary[%d] exp %08x got %08x", w, e.vary[w], d);
            bad.push_back(b);
          }
          const uint64_t bb = sim->rec_bbox;
          for (int i = 0; i < 4; ++i) {
            if (((bb >> (16 * i)) & 0xffff) != e.bbox[i]) {
              bad.push_back("bbox");
              break;
            }
          }
          if (!bad.empty()) {
            if (errors++ < 8 || verbose) {
              std::printf("pass %d (type %u) prim %lu record mismatch:", pass, ptype, (unsigned long)e.prim_idx);
              for (size_t i = 0; i < bad.size() && i < 8; ++i) {
                std::printf(" %s;", bad[i].c_str());
              }
              std::printf("\n");
            }
          }
        }
        ++got;
      }
      ticks = sim.step(ticks, 2);
      ++cycles;
      ++pc;
      if (fed == per_pass && expect.empty() && !sim->busy) {
        // let anything stray come out
        bool stray = false;
        for (int k = 0; k < 800; ++k) {
          sim->rec_ready = 1;
          sim->in_valid = 0;
          sim->eval();
          if (sim->rec_valid) {
            stray = true;
            break;
          }
          ticks = sim.step(ticks, 2);
        }
        if (stray && errors++ < 10) {
          std::printf("pass %d: extra record\n", pass);
        }
        break;
      }
    }
    if (!expect.empty()) {
      std::printf("pass %d: TIMEOUT, %zu records missing (%d of %d prims fed)\n", pass, expect.size(), fed, per_pass);
      return 1;
    }
    if (sim->stipple_run != run && errors++ < 10) {
      std::printf("pass %d: stipple run %u, expected %u\n", pass, (uint32_t)sim->stipple_run, run);
    }
    total_prims += per_pass;
    total_recs += got;
  }
  static const char *tn[4] = {"triangle", "line", "point", "polygon"};
  std::printf("raster_geom_core: %d passes, %lu primitives, %lu records, %lu cycles\n", passes,
              (unsigned long)total_prims, (unsigned long)total_recs, (unsigned long)cycles);
  for (int t = 0; t < 4; ++t) {
    std::printf("  %-8s %6lu primitives set up, %6lu records\n", tn[t], (unsigned long)per_type[t], (unsigned long)recs_type[t]);
  }
  if (errors) {
    std::printf("FAILED: %lu mismatches\n", (unsigned long)errors);
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
