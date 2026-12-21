// Copyright © 2019-2023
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

#pragma once

// Fixed-function geometry front end (VX_CFG_EXT_GEOM_ENABLE), stepped by the
// cluster's GeomCore.
//
// Armed by VX_DCR_GEOM_ARG, it takes over the producer side of a frame: it reads
// the pass's pipe_arg_t, then for each primitive in API order fetches what the
// primitive needs (its list entry, its vertices' positions and per-vertex
// words) into an 8-line vertex line buffer, runs the setup the SIMT front end
// runs (assembly, cull distance, clip, cull, viewport, triangle/line/point
// setup, scissor; the fetch and setup are sw/common/gfx_prim_setup.h, the
// kernel's own source), drops a small primitive that covers no sample, writes
// the words of each kept record the fragment stage reads (GFX_FS_PRIM_READ_MASK
// of rast_prim_t, all of rast_vary_t) where it reads them by pid, and hands the
// record to the walk. The walk then visits the record's bins in order, so
// fragments leave in API order.
//
// Memory: one line-wide port of its own into the cluster's L2 arbiter (one line
// request a cycle, a load ahead of a store). A record write asks for a store
// response, which the L2 sends once it has performed the write (without an L2,
// the memory once it has taken it): the L2 is where the cores' L1 misses look.
//
// A record goes to the walk only once its writes, and those of the two records
// after it, are acknowledged: a record line the fragment stage caches then never
// holds bytes of a record not yet written (rast_vary_t is 56 bytes, so a line
// spans at most three).

#include "types.h"
#include <cstdint>
#include <memory>
#include <vector>

namespace vortex {

// One record the geometry front end hands the walk.
struct GeomPrim {
  uint32_t pid;
  // rast_prim_t words 0..13: scissor_x, scissor_y, edges[3] (Q15.16), the depth plane.
  uint32_t head[14];
  // Screen bbox, clamped to the render target and the primitive's rectangle.
  uint32_t bbL, bbR, bbT, bbB;
};

class GeomFrontEnd {
public:
  struct PerfStats {
    uint64_t prims = 0;        // primitives the passes took
    uint64_t records = 0;      // records written and walked
    uint64_t small_culled = 0; // records dropped by the small-primitive cull
    uint64_t mem_reads = 0;    // line reads
    uint64_t mem_writes = 0;   // line writes
    uint64_t clipped = 0;      // primitives the near/far clip ran for
    uint64_t jobs = 0;         // setup jobs (triangles prep made of the primitives)
    uint64_t busy_cycles = 0;  // cycles from the kick to the last record's release
  };

  GeomFrontEnd(const char *name,
               SimPortOutArray<MemReq> &req_out,
               SimPortInArray<MemRsp> &rsp_in,
               uint32_t cluster = 0);
  ~GeomFrontEnd();

  void reset();

  // Start a pass: `arg_addr` is the pipe_arg_t's device address. `msaa` and the
  // draw-wide scissor are the walk's, which the small-primitive cull mirrors.
  void start(uint64_t arg_addr, bool msaa, uint32_t sc_left, uint32_t sc_right,
             uint32_t sc_top, uint32_t sc_bottom);

  // `out_held`: records already taken from the FIFO that the walk has not yet
  // taken; they keep their FIFO slots, as the RTL writer's FIFO is the walk's
  // queue.
  void step(uint64_t cycle, uint32_t out_held = 0);

  // The pass is over: every record released and every write acknowledged.
  bool idle() const;

  bool out_valid() const;
  const GeomPrim &out_front() const;
  void out_pop();

  // The dense bin grid's width, from the pass's pipe_arg_t.
  uint32_t bin_cols() const;

  const PerfStats &perf_stats() const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace vortex
