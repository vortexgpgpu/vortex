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

// Vortex public host-side graphics API. Triangle setup + tile binning
// for the RASTER hardware unit, plus DCR address helpers. Self-contained:
// the only external dependency is <vx_graphics.h> (canonical on-wire
// ABI) and <VX_types.h> (generated constants).
//
// Consumers: mesa-vortex (vortexpipe Gallium driver), regression tests,
// and any downstream tool that programs the RASTER unit. Implementation
// ships in libvortex.so.

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <vx_graphics.h>
#include <VX_types.h>
#include <vortex2.h>
#include <gfx_dcr.h>

namespace vortex {
namespace graphics {

///////////////////////////////////////////////////////////////////////////////
// DCR address → state-index helpers live in <gfx_dcr.h> (shared with the simx
// FF models). Triangle-setup + tile-binning input types follow.
///////////////////////////////////////////////////////////////////////////////

// One vertex in clip space, plus RASTER-interpolable attributes. Byte-identical
// to gfx_frontend::setup_vertex_t so the host can feed Binning() directly.
struct vertex_t {
  float pos[4];        // clip-space x, y, z, w
  float color[4];      // r, g, b, a in [0, 1]
  float texcoord[2];   // u, v
  float varying2[6];   // extra varying scalars -> setup planes w0..w5
};

// One triangle, by vertex index into the caller's vertex container.
struct primitive_t {
  uint32_t i0, i1, i2;
};

///////////////////////////////////////////////////////////////////////////////
// Binning: triangle setup + tile assignment. HOST COVERAGE REFERENCE.
//
// Produces two device-ready buffers:
//   - primbuf: contiguous array of rast_prim_t (edge equations + attribute
//     deltas in Q15.16 / Q23.8 fixed-point form the RASTER unit reads).
//   - tilebuf: the coarse-bin layout — a dense rast_bin_header_t
//     block (each header's pids_offset an ABSOLUTE index into the pid array)
//     followed by the sorted primitive-ID array.
//
// This is a COVERAGE REFERENCE, NOT a bit-exact model of the on-device front
// end: it back-face *flips* winding rather than culling, and does not apply the
// device front end's SETUP_CULL_* modes or its near-plane sub-triangle clip
// (sw/gfx/gfx_frontend_k.h `pipe_clip_and_setup`). For front-facing,
// within-near-plane geometry it agrees with the device bit-for-bit — the
// gfx_pipeline_* cross-checks rely on that — but for culled / near-clipped
// scenes the on-device front end is authoritative.
//
// Returns the number of tiles produced (>= 0). Width / height are the
// render-target dimensions in pixels. near / far are the depth-range
// extents in [0, 1]. tileLogSize is log2 of the RASTER bin size; must match
// VX_CFG_RASTER_BIN_LOG_SIZE (gfx_v2 coarse bins, typically 7 → 128px).
///////////////////////////////////////////////////////////////////////////////

uint32_t Binning(std::vector<uint8_t>& tilebuf,
                 std::vector<uint8_t>& primbuf,
                 const std::unordered_map<uint32_t, vertex_t>& vertices,
                 const std::vector<primitive_t>& primitives,
                 uint32_t width,
                 uint32_t height,
                 float near,
                 float far,
                 uint32_t tileLogSize);

///////////////////////////////////////////////////////////////////////////////
// DrawCommands — host-side builder for a self-contained device draw / pass.
//
// Accumulate the ordered kernel launches and fixed-function (DCR) config
// writes, then submit() the whole sequence as a single CP ring batch
// (vx_enqueue_commands): one doorbell, one completion event, the host
// untouched between stages. The CP's launch-drain serialization provides the
// device-wide inter-stage barrier the sort-middle front end needs (setup →
// binning → raster). This is the graphics command-sequence
// builder; vortexpipe and the regression tests emit a draw through it instead
// of issuing per-stage launches with a host round-trip each.
//
// The builder copies each launch's argument blob and owns the launch
// descriptors, so the only valid arg-pointer lifetime callers must respect is
// the duration of the launch() call itself. Reusable across draws: build once,
// submit() per pass.
///////////////////////////////////////////////////////////////////////////////

class DrawCommands {
public:
  // Append a kernel launch. `args` / `args_size` is the kernel-argument blob
  // (copied immediately); pass nullptr / 0 for the legacy escape hatch (caller
  // pre-programmed the ARG DCRs). grid / block are `ndim`-element arrays
  // (ndim in 1..3). Returns *this for chaining.
  DrawCommands& launch(vx_kernel_h kernel,
                       const void* args, size_t args_size,
                       uint32_t ndim,
                       const uint32_t grid[3], const uint32_t block[3],
                       uint32_t lmem_size = 0);

  // Append one fixed-function / device-config-register write.
  DrawCommands& dcr_write(uint32_t addr, uint32_t value);

  // Number of commands accumulated so far.
  size_t size() const { return entries_.size(); }

  // Drop all accumulated commands (reuse the builder for the next pass).
  void clear() { entries_.clear(); }

  // Encode the accumulated sequence and submit it as one CP batch on `q`.
  // Wait-list + single completion event semantics match vx_enqueue_commands.
  vx_result_t submit(vx_queue_h q,
                     uint32_t n_wait_events, const vx_event_h* wait_events,
                     vx_event_h* out_event);

private:
  struct Entry {
    bool        is_launch = false;
    uint32_t    dcr_addr  = 0;        // VX_COMMAND_DCR_WRITE
    uint32_t    dcr_value = 0;
    vx_kernel_h kernel    = nullptr;  // VX_COMMAND_LAUNCH
    uint32_t    ndim      = 0;
    uint32_t    grid[3]   = {1, 1, 1};
    uint32_t    block[3]  = {1, 1, 1};
    uint32_t    lmem_size = 0;
    std::vector<uint8_t> args;
  };
  std::vector<Entry> entries_;
};

///////////////////////////////////////////////////////////////////////////////
// FrontEndPool — the on-device setup+binning working set + launch emitter.
//
// Owns the device-resident scratch + output buffers the nine-stage front end
// reads/writes (the tiling pool), allocated once sized to a
// triangle / key high-water mark. Per draw, append() emits the front end's
// nine launches into a DrawCommands, reading the runtime counts from pipe_arg_t
// so the launch dims stay static. The pool is OVERWRITTEN by each draw and so
// is reused across a frame's draws (reset-by-reuse): the prior draw's RASTER
// pass has fully drained before the next draw's front end runs (CP launch-drain
// serialization), so one pool backs an entire pass. primbuf/tilebuf are the
// pinned outputs the RASTER unit consumes; num_bins() is the host-static tile
// count RASTER walks.
//
// This is the front end as a runtime-provided capability: callers
// (regression tests, vortexpipe) get the front end without re-deriving its
// ~16-buffer layout or stage schedule. The two kernel entries are supplied by
// the caller (app-loaded module) until the front-end kernels ship in the
// kernel library.
///////////////////////////////////////////////////////////////////////////////

class FrontEndPool {
public:
  FrontEndPool() = default;
  ~FrontEndPool();
  FrontEndPool(const FrontEndPool&) = delete;
  FrontEndPool& operator=(const FrontEndPool&) = delete;

  // Allocate the working set on `dev` for up to `max_tris` triangles into a
  // (width x height) target binned at `tile_log` (log2 tile edge in px), with
  // `keys_cap` bounding the per-draw (tile,prim)-pair count. `setup_k` /
  // `binning_k` are the front-end kernel entries. `block_dim` / `grid_dim` are
  // the device-filling launch dims (e.g. from vx_device_max_occupancy_grid).
  // Re-init releases the prior pool first.
  vx_result_t init(vx_device_h dev, vx_kernel_h setup_k, vx_kernel_h binning_k,
                   uint32_t max_tris, uint32_t width, uint32_t height,
                   uint32_t tile_log, uint32_t keys_cap,
                   uint32_t block_dim, uint32_t grid_dim);

  // Append the nine front-end launches for `num_tris` triangles sourced from
  // `verts_addr` (a device setup_vertex_t[3*num_tris]) into `dc`. num_tris must
  // not exceed the max_tris the pool was sized for, nor PIPE_PASS_MAX_PRIMS
  // (GFX_RASTER_MAX_PRIMS / SETUP_MAX_SUB = 21845): one append feeds one RASTER
  // pass of at most GFX_RASTER_MAX_PRIMS records, and the near/far clip emits up
  // to SETUP_MAX_SUB (3) records per triangle.
  vx_result_t append(DrawCommands& dc, uint64_t verts_addr, uint32_t num_tris) const;

  uint64_t primbuf_addr() const;   // dense rast_prim_t output (pinned)
  uint64_t tilebuf_addr() const;   // dense tile headers + sorted pids (pinned)
  uint32_t num_bins()     const;   // dense tile-grid count == RASTER tile_count
  uint32_t bin_cols()     const;

  // Output buffer handles, owned by the pool (do NOT release) — exposed for
  // host readback / inspection; RASTER consumes them via *_addr() above.
  vx_buffer_h prim_buffer() const;
  vx_buffer_h tile_buffer() const;

  void release();

private:
  struct Impl;
  Impl* impl_ = nullptr;
};

///////////////////////////////////////////////////////////////////////////////
// Fixed-function unit state + register emitters (the genxml / si_emit pattern).
//
// Each *_state_t is the canonical host-side configuration for one FF unit — the
// single source of truth a driver or test fills, which program_* translates to
// that unit's VX_DCR_* writes. This centralizes the register packing that was
// otherwise duplicated inline across the vortexpipe driver and every gfx test
// (the radeonsi si_emit_* / Intel genxml *_pack model): libvortex owns the
// hardware register knowledge, callers own only the state. Buffer addresses are
// plain byte device addresses (as returned by vx_buffer_address); the emitter
// converts to the 64-byte block index each DCR encodes.
//
// Two emit targets share one sequence:
//   - program_*(vx_queue_h, ...)    immediate: one vx_enqueue_dcr_write per reg.
//   - program_*(DrawCommands&, ...) batched:   appended to a CP command batch.
///////////////////////////////////////////////////////////////////////////////

struct raster_state_t {
  uint64_t tbuf_addr   = 0;   // tile-buffer byte address
  uint32_t tile_count  = 0;
  uint64_t pbuf_addr   = 0;   // primitive-buffer byte address
  uint32_t pbuf_stride = 0;
  uint32_t width       = 0;   // scissor extents (pixels)
  uint32_t height      = 0;
  uint64_t frag_entry  = 0;   // fragment-shader entry PC (raster engine launches the FS here)
  uint64_t frag_param  = 0;   // fragment-shader kernel-argument pointer
};

struct om_state_t {
  // colour target
  uint64_t cbuf_addr  = 0;    // colour-buffer byte address
  uint32_t cbuf_pitch = 0;
  uint32_t colormask  = 0xF;
  // depth/stencil target — z-buffer registers emitted only when zbuf_addr != 0
  uint64_t zbuf_addr  = 0;    // depth-buffer byte address
  uint32_t zbuf_pitch = 0;
  // depth (defaults disable: ALWAYS-pass, no writes)
  uint32_t depth_func      = VX_OM_DEPTH_FUNC_ALWAYS;
  uint32_t depth_writemask = 0;
  // D24S8, D16, S8, D32F or D32FS8 (a float z-buffer holds the floats, which
  // the merger compares as ordered keys, and a colour+depth pair carries the
  // face and attachment in its address)
  uint32_t depth_format = VX_OM_DEPTH_FORMAT_D24S8;
  // Early-Z mode (VX_OM_EARLYZ_*). OWNED: the FS cannot change depth (no depth
  // export, discard or sample-mask write); on a D24S8 target with a monotone
  // function and no stencil test, early-Z tests and writes depth in primitive
  // order, so blending is allowed. Under MSAA the FS then exports only the
  // samples that passed early-Z (vx_frag_mask() bits [7:4]). OWNED_ORDERED:
  // OWNED, and the FS merges in primitive order (vx_frag_order_wait/release),
  // so the OM runs no depth test. TEST: the FS may discard or write
  // the sample mask, and stencil writes are off; early-Z only reads depth and
  // culls what is occluded whatever the draw does. OFF (default): late-Z only.
  uint32_t earlyz_mode     = VX_OM_EARLYZ_OFF;
  // ── fragment-export aperture ───────────────
  // The FS exports a fragment by STORING to VX_MEM_OM_BASE_ADDR + offset. The
  // encoding is SHIFT-ONLY so the OM ingress decodes it by bit-slicing rather
  // than dividing:
  //     offset = ((face << (xbits+ybits)) | (y << xbits) | x) << record_shift
  // Hence the pitch is padded to a power of two. The aperture is virtual --
  // nothing is stored there -- so the padded address space costs nothing.
  //
  // Set these with om_state_t::set_aperture(); the shader needs the same three
  // numbers to build its address, so pass them through to the kernel arg.
  uint32_t aperture_xbits    = 0;   // ceil(log2(width))
  uint32_t aperture_ybits    = 0;   // ceil(log2(height))
  // Record shape: 2 = one word (colour only, or depth only), 3 = colour+depth.
  // A shader emits colour only (early-Z owns the depth test AND write -- the
  // common case), depth only (z-prepass / shadow map), or both (gl_FragDepth).
  uint32_t aperture_record_shift = 2;
  uint32_t aperture_depth_only   = 0;   // disambiguates the two one-word modes
  // stencil (defaults disable)
  uint32_t stencil_func      = VX_OM_DEPTH_FUNC_ALWAYS;
  uint32_t stencil_zpass     = VX_OM_STENCIL_OP_KEEP;
  uint32_t stencil_zfail     = VX_OM_STENCIL_OP_KEEP;
  uint32_t stencil_fail      = VX_OM_STENCIL_OP_KEEP;
  uint32_t stencil_ref       = 0;
  uint32_t stencil_mask      = OM_STENCIL_MASK;
  uint32_t stencil_writemask = 0;
  // blend / logic-op (defaults: opaque src-copy, no logic-op)
  uint32_t blend_mode  = (VX_OM_BLEND_MODE_ADD << 16) | VX_OM_BLEND_MODE_ADD;
  uint32_t blend_func  = (VX_OM_BLEND_FUNC_ZERO << 24) | (VX_OM_BLEND_FUNC_ZERO << 16)
                       | (VX_OM_BLEND_FUNC_ONE  << 8)  |  VX_OM_BLEND_FUNC_ONE;
  uint32_t blend_const = 0;
  uint32_t logic_op    = 0;
};

struct tex_state_t {
  uint32_t        stage       = 0;
  uint64_t        addr        = 0;    // texture byte address
  uint32_t width = 1;                 // mip-0 texels
  uint32_t height = 1;
  uint32_t        format      = 0;    // VX_TEX_FORMAT_*
  uint32_t        filter      = VX_TEX_FILTER_POINT;
  uint32_t        wrap_u      = 0;
  uint32_t        wrap_v      = 0;
  const uint32_t* mip_offsets = nullptr;  // num_mips entries; null => only mip 0 at base
  uint32_t        num_mips    = 0;
};

// Immediate emit (one vx_enqueue_dcr_write per register). Returns the first
// non-VX_SUCCESS status, or VX_SUCCESS.
vx_result_t program_raster(vx_queue_h q, const raster_state_t& s);

// Bits the fragment-export aperture window spans.
constexpr uint32_t om_aperture_bits() {
  uint64_t span = uint64_t(VX_MEM_OM_END_ADDR) - uint64_t(VX_MEM_OM_BASE_ADDR);
  uint32_t b = 0;
  while ((uint64_t(1) << b) < span) { ++b; }
  return b;
}

// Whether a width x height framebuffer fits the aperture for a record shape: a
// colour+depth pair addresses the pixel only (its attachment, face and sample
// ride the depth word); a one-word record also carries the face above y, and
// under 4x multisampling (`msaa`) the two-bit sample index between y and the
// face; a pair on a float depth target, whose depth fills the word, carries the
// sample, the face and `rt_bits` of attachment index there. The same fields the
// OM ingress decodes (VX_om_ingress: sb, face_addr, rt_addr).
constexpr bool om_aperture_fits(uint32_t xbits, uint32_t ybits, bool pair,
                                bool float_depth = false, uint32_t rt_bits = 0,
                                bool msaa = false) {
  const bool addr_meta = !pair || float_depth;
  const uint32_t sample_bits = msaa ? 2u : 0u; // log2 of the 4 samples
  return xbits + ybits + (addr_meta ? sample_bits + 1u + (pair ? rt_bits : 0u) : 0u) + (pair ? 3u : 2u) <= om_aperture_bits();
}

// Derive the aperture encoding from the framebuffer and the shader's output
// signature. `has_colour`/`has_depth` must match the funct7 mask the shader
// passes to vx_om_export, or the ingress will misread the record. Set
// s.depth_format first: a float depth target moves the face into the address.
// Returns false, leaving the aperture fields set, when the framebuffer does
// not fit the window (om_aperture_fits); the caller then draws the target
// another way (vortexpipe routes it to the software merger).
inline bool set_aperture(om_state_t &s, uint32_t width, uint32_t height,
                         bool has_colour, bool has_depth) {
  auto ceil_log2 = [](uint32_t v) {
    uint32_t b = 0;
    while ((1u << b) < v) ++b;
    return b;
  };
  s.aperture_xbits = ceil_log2(width);
  s.aperture_ybits = ceil_log2(height);
  s.aperture_record_shift = (has_colour && has_depth) ? 3 : 2;
  s.aperture_depth_only   = (!has_colour && has_depth) ? 1 : 0;
  // The aperture is a fixed window and the encoding pads each field to a power
  // of two, so a large enough framebuffer runs the record index off the top and
  // wraps two pixels onto one. Nothing downstream can detect that, so it is
  // caught here where the width and height are still in hand. om_state_t
  // programs no multisampling (VX_DCR_OM_SAMPLES), so the record has no sample
  // field here.
  return om_aperture_fits(s.aperture_xbits, s.aperture_ybits,
                          s.aperture_record_shift == 3,
                          s.depth_format == VX_OM_DEPTH_FORMAT_D32F || s.depth_format == VX_OM_DEPTH_FORMAT_D32FS8);
}

vx_result_t program_om    (vx_queue_h q, const om_state_t& s);
vx_result_t program_tex   (vx_queue_h q, const tex_state_t& s);

// Batched emit (append to a CP command batch).
void program_raster(DrawCommands& dc, const raster_state_t& s);
void program_om    (DrawCommands& dc, const om_state_t& s);
void program_tex   (DrawCommands& dc, const tex_state_t& s);

///////////////////////////////////////////////////////////////////////////////
// draw — thin "flush + dispatch" for the simple single-pass consumer.
//
// Programs the FF units from the supplied state, then dispatches the
// fragment-shader kernel. The si_draw_vbo / nvk_CmdDraw composition point: the
// caller owns buffer allocation/upload and the (kernel-ABI-specific) argument
// blob; richer consumers call program_* directly and dispatch themselves. tex
// == nullptr leaves the TEX unit unprogrammed (untextured draw). grid / block
// are ndim-element arrays (ndim in 1..3); a null/short array defaults to 1.
///////////////////////////////////////////////////////////////////////////////

vx_result_t draw(vx_queue_h q, vx_kernel_h fs_kernel,
                 const raster_state_t& raster,
                 const om_state_t& om,
                 const tex_state_t* tex,
                 const void* args, size_t args_size,
                 uint32_t ndim, const uint32_t grid[3], const uint32_t block[3]);

} // namespace graphics
} // namespace vortex
