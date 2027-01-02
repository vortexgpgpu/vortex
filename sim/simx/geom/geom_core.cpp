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

#include "geom_core.h"
#include "constants.h"
#include "debug.h"
#include <VX_types.h>
#include <gfx_frag_rast.h>

using namespace vortex;

class GeomCore::Impl {
public:
  Impl(GeomCore *simobject, uint32_t cluster_id)
      : simobject_(simobject)
      , fe_(simobject->name().c_str(), simobject->mem_req_out, simobject->mem_rsp_in, cluster_id) {}

  void reset() {
    fe_.reset();
    cycle_ = 0;
    kick_pending_ = false;
    start_pending_ = false;
    active_ = false;
    busy_sent_ = false;
    // The DCR state survives: it is written before each draw's kick.
  }

  void kick() { kick_pending_ = true; }

  void dcr_write(uint32_t addr, uint32_t value) {
    switch (addr) {
    case VX_DCR_GEOM_ARG_LO:
      arg_ = (arg_ & ~uint64_t(0xffffffff)) | value;
      break;
    case VX_DCR_GEOM_ARG_HI:
      arg_ = (arg_ & uint64_t(0xffffffff)) | (uint64_t(value) << 32);
      break;
    case VX_DCR_RASTER_SAMPLES:
      msaa_ = (value == uint32_t(gfx_rast::RAST_MSAA_SAMPLES));
      break;
    case VX_DCR_RASTER_SCISSOR_X:
      scissor_x_ = value;
      break;
    case VX_DCR_RASTER_SCISSOR_Y:
      scissor_y_ = value;
      break;
    default:
      break;
    }
  }

  void tick() {
    ++cycle_;
    // The kick is registered: the pass starts the cycle after it, as the
    // raster engine starts its walk, and steps from the cycle after that.
    const bool start = start_pending_;
    start_pending_ = false;
    if (kick_pending_) {
      kick_pending_ = false;
      start_pending_ = (arg_ != 0);
    }
    if (start) {
      // The scissor fields are VX_RASTER_DIM_BITS wide, as VX_geom_core keeps them.
      constexpr uint32_t kDim = (1u << VX_RASTER_DIM_BITS) - 1;
      fe_.start(arg_, msaa_, scissor_x_ & kDim, (scissor_x_ >> 16) & kDim,
                scissor_y_ & kDim, (scissor_y_ >> 16) & kDim);
      active_ = true;
    } else if (active_) {
      // The record leaves the FIFO for the engine's two-entry output buffer
      // (the port, capacity 2) and reaches the engine the next cycle.
      auto &out = simobject_->rec_out;
      fe_.step(cycle_);
      if (fe_.out_valid() && !out.full()) {
        out.send(GeomRec{fe_.out_front(), fe_.bin_cols()}, 1);
        DT(4, simobject_->name() << " rec: pid=" << fe_.out_front().pid);
        fe_.out_pop();
      }
    }
    const bool busy = start_pending_ || (active_ && (!fe_.idle() || fe_.out_valid() || out_pending()));
    if (busy != busy_sent_) {
      simobject_->busy_out.send(busy, 0);
      busy_sent_ = busy;
    }
  }

  const GeomFrontEnd::PerfStats &perf_stats() const { return fe_.perf_stats(); }

private:
  // records in the output buffer, in flight or not yet taken by the engine
  bool out_pending() const { return simobject_->rec_out.size() != 0; }

  GeomCore *simobject_;
  GeomFrontEnd fe_;
  uint64_t cycle_ = 0;

  // DCR state
  uint64_t arg_ = 0;
  bool msaa_ = false;
  uint32_t scissor_x_ = 0;
  uint32_t scissor_y_ = 0;

  bool kick_pending_ = false;
  bool start_pending_ = false;
  bool active_ = false;
  bool busy_sent_ = false;
};

GeomCore::GeomCore(const SimContext &ctx, const char *name, uint32_t cluster_id)
    : SimObject<GeomCore>(ctx, name)
    , mem_req_out(this, GEOM_MEM_PORTS)
    , mem_rsp_in(this, GEOM_MEM_PORTS, 2)
    , rec_out(this)
    , busy_out(this)
    , kick_in(this)
    , impl_(new Impl(this, cluster_id)) {
  kick_in.bind(this, &GeomCore::on_kick);
}

GeomCore::~GeomCore() = default;

void GeomCore::on_reset() { impl_->reset(); }
void GeomCore::on_tick() { impl_->tick(); }
void GeomCore::on_kick(const FrameKick &) { impl_->kick(); }

void GeomCore::dcr_write(uint32_t addr, uint32_t value) { impl_->dcr_write(addr, value); }

const GeomFrontEnd::PerfStats &GeomCore::perf_stats() const { return impl_->perf_stats(); }
