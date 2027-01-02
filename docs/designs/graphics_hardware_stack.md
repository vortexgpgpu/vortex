# Graphics Hardware Stack

**Scope:** the graphics subsystem as a whole: which fixed-function (FF) units
exist, where they sit, and the contracts between them, the SIMT cores and
software. Each unit's internals live in its own doc:
[geometry front end (GEOM)](geometry_pipeline_architecture.md),
[rasterizer (RASTER)](rasterizer_architecture.md),
[texture sampler (TEX)](texture_sampler_architecture.md),
[output merger (OM)](output_merger_architecture.md) and
[ray tracing (RTU)](ray_tracing_architecture.md). The software side (driver,
on-device front end, compiler) is in
[`graphics_software_stack.md`](graphics_software_stack.md) and
[`vortexpipe_architecture.md`](vortexpipe_architecture.md). Sources covered
here: the cluster wrapper [`VX_graphics.sv`](../../hw/rtl/VX_graphics.sv), the
graphics busy and launch merge in [`VX_cluster.sv`](../../hw/rtl/VX_cluster.sv),
the `custom1` decode in [`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv), the
kernel ABI [`vx_graphics.h`](../../sw/kernel/include/vx_graphics.h) and
[`vx_gfx_abi.h`](../../sw/common/vx_gfx_abi.h), and the FF↔SIMT check
[`gfx_doctrine.h`](../../sim/simx/gfx_doctrine.h).

![One draw through the graphics hardware](../assets/img/gfx_hw_pipeline.svg)

---

## 1. What does it do, and why does it exist?

Vortex runs every shader on its SIMT cores. The FF units take the per-pixel
steps whose cost on SIMT would dominate a frame: coverage (RASTER), primitive
set-up (GEOM, optional), texture filtering (TEX), and depth/stencil/blend
(OM). The RTU does the same for ray traversal. Every unit is optional: the
driver reads which ones the device has and runs the rest as on-device SIMT
software, never on the host.

Placement: RASTER, GEOM (one unit feeding all the cluster's raster engines)
and OM are shared by a **cluster** and live in `VX_graphics`; TEX and the RTU are shared by a **socket** (a group of
`SOCKET_SIZE` cores). Each unit has its own cache: rcache (RASTER buffers),
ocache (framebuffer), tcache (textures), rtcache (BVH).

![Where each graphics unit sits](../assets/img/gfx_hw_system.svg)

Terms used below:

- **DCR**: a device configuration register, written by the command processor
  and broadcast to every instance of a unit. FF state is per device, set per
  draw.
- **Frame kick**: the signal that starts the raster engines on a draw.
- **Wave**: the fragments of one fragment warp, `NUM_THREADS / 4` 2×2 quads.
- **Stamp**: a lane's pixel position, coverage mask and primitive id.
- **Aperture**: the virtual address range a fragment is exported to.
- **Early-Z**: a depth test before the fragment shader that removes hidden
  quads.

---

## 2. How do you use it?

This section holds the contracts that span units. Each unit's own
instructions, registers and memory structures are in its doc, §2.

### 2.1 Feature discovery

Each unit has a build knob and a misa extension bit, reported in
`VX_CAPS_ISA_FLAGS` bit `32 + n` (`VX_ISA_EXT_*` in
[`vortex2.h`](../../sw/runtime/include/vortex2.h)); the table is in §6. The
driver takes the software path for every clear bit. Dependencies: GEOM requires
RASTER; early-Z requires RASTER and OM; TEX_FMT requires TEX; TEX always
brings descriptor mode (bit 22); OM_SRGB requires OM.

### 2.2 Instruction map

All graphics instructions are `custom1` (opcode 0x2B), selected by funct3
([`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv)):

| funct3 | instruction | unit | executes in |
|---|---|---|---|
| 0 | WGATHER (a SIMT lane gather, not graphics) | — | — |
| 1 | `vx_tex_cmp` | [TEX](texture_sampler_architecture.md) | SFU |
| 2 | free | | |
| 3 | `vx_om_export` | [OM](output_merger_architecture.md) | LSU (word stores) |
| 4 | `vx_frag_order_wait`, `_release` (funct2 0, 1) | [RASTER](rasterizer_architecture.md) | warp control |
| 5 | `vx_tex` | [TEX](texture_sampler_architecture.md) | SFU |
| 6, 7 | hit-window reads; `vx_rt_*` trace and wait | [RTU](ray_tracing_architecture.md) | SFU |

RASTER has no fetch instruction: it pushes work to the cores (§3.4). A fragment
reads its stamp from the `FRAG_POS`, `FRAG_PID`, `FRAG_MASK` and `FRAG_ZMASK` CSRs.

### 2.3 DCR map

| range | unit |
|---|---|
| 0x040–0x058 | [TEX](texture_sampler_architecture.md) |
| 0x060–0x06A | [RASTER](rasterizer_architecture.md) |
| 0x080–0x09E | [OM](output_merger_architecture.md) |
| 0x0A0–0x0A8 | [RTU](ray_tracing_architecture.md) |
| 0x0B0–0x0B1 | [GEOM](geometry_pipeline_architecture.md); a non-zero `GEOM_ARG` at the frame kick selects the geometry front end |

DCRs are broadcast to every instance of a unit. Each raster engine selects its
own bins by its instance index (bin mod N). One DCR crosses units: the raster engines
read `OM_EARLYZ_SAFE` (0x092, the early-Z mode) and the OM depth state to run
early-Z.

### 2.4 FF↔SIMT handoff rule

Every value that crosses between an FF unit and a shader is either
**scoreboarded** (the instruction retires under a destination register) or
**side-effect free**, so no shared side-band state can be read by the wrong
warp:

| crossing | how |
|---|---|
| texture sample | operands in registers; texel in `rd`, scoreboarded |
| fragment export | ordinary posted store to the aperture (`rd = x0`); completion is the OM's `busy` |
| fragment launch | the stamp travels inside the launch message into the warp's launch registers before the warp starts |
| order merge | `vx_frag_order_wait/release`: side-effect free, the warp parks until its turn |
| ray tracing | handle and hit window, scoreboarded ([RTU doc](ray_tracing_architecture.md)) |

SimX checks the rule on every decoded FF instruction
([`gfx_doctrine.h`](../../sim/simx/gfx_doctrine.h)): an FF instruction with no
declared class, or a scoreboarded one without a destination, aborts.

### 2.5 Shared ABI

- [`vx_graphics.h`](../../sw/kernel/include/vx_graphics.h): the kernel
  intrinsics of every unit and the fragment stamp readers (`vx_frag_load`,
  `vx_frag_pos`, `vx_frag_pid`, `vx_frag_mask`, `vx_frag_zmask`).
- [`vx_gfx_abi.h`](../../sw/common/vx_gfx_abi.h): the in-memory layouts
  shared by the runtime, device kernels, SimX and RTL.
- Performance counters: MPM classes RASTER 12, TEX 13, OM 14, RTU 15.

---

## 3. How does it work?

The figure at the top shows one draw across the command processor, the KMU,
the FF units and the SIMT cores; the steps below walk it.

### 3.1 ① Program and kick

The command processor writes each unit's DCRs, including the fragment shader's
entry and argument (`RASTER_FRAG_ENTRY`, `RASTER_FRAG_PARAM`). A draw is then a
grid-less KMU launch, the **delegated draw launch**: the KMU walks no CTAs and
forwards the frame kick to every raster engine
([CTA dispatch §3.2](cta_dispatch_architecture.md)). From then on the draw
needs no host round-trip.

### 3.2 ② Set up and bin

Without GEOM, SIMT kernels (`setup_k`, `binning_k`; one fused `frontend_k` launch when the pass fits one CTA) write primitive records
and per-tile bins to memory, which the raster engines read through the rcache
([software stack](graphics_software_stack.md),
[rasterizer](rasterizer_architecture.md)). With GEOM armed, the cluster's
geometry front end fetches vertices, clips and sets up primitives in IEEE
binary32, as the SIMT set-up does except that triangle setup divides on the
TFU's table reciprocal, and hands them to every raster engine of the cluster,
which walks them in primitive order
([geometry](geometry_pipeline_architecture.md)).

### 3.3 ③ Rasterize

Each raster engine walks the bins it owns (bin mod N) to covered 2×2 quads under the
top-left fill rule (4 samples per pixel under 4× MSAA), runs early-Z, and packs
quads into waves ([rasterizer](rasterizer_architecture.md)).

**Early-Z contract.** Early-Z reads and writes depth through the OM's ocache,
so it sees the same data the OM does, with no snoop or copy. The driver picks
the draw's mode in `OM_EARLYZ_SAFE` (`VX_OM_EARLYZ_*`):

- **owned** (the fragment shader cannot change depth: no depth export, discard
  or sample-mask write), no stencil test, D24S8, monotone
  function, depth writes on: early-Z is the depth test of record. It tests with
  the exact function and writes the surviving samples' depth before shading.
  A pixel belongs to one slice, which takes its waves in primitive order, so
  each test reads exactly the earlier primitives' depth: the culled set is a
  function of the draw stream, not of timing. The OM writes no depth; an opaque
  attachment re-tests read-only with the strictly-behind function below (a later
  primitive's nearer write may already be there), a blended one ignores the
  re-test.
  Blending is allowed, since a fragment reaches the shader only once it is the
  nearest so far, as in an in-order depth test.
  **Owned ordered** (`VX_OM_EARLYZ_OWNED_ORDERED`) is owned with the shader
  merging in primitive order (`vx_frag_order_wait`/`release`). No fragment
  reaches the OM out of order, so there is nothing for the re-test to settle:
  the OM runs no depth test and an opaque attachment writes its colour without
  reading depth. A build without early-Z runs the full test, as for OFF.
- **owned or test, depth writes off:** the exact test, read-only. Depth does not
  change during the draw, so the result is again a function of the stream.
- **test, depth writes on** (a shader that discards or writes the sample mask):
  read-only, and the OM stays the test of record. The depth early-Z reads may
  already hold the fragment's own later write or a nearer write from a later
  primitive, because fragments reach the OM out of submission order, so it drops
  a pixel only when **strictly behind**: `LESS`/`LEQUAL` test as `LEQUAL` (cull
  iff candidate > stored), `GREATER`/`GEQUAL` as `GEQUAL`, other functions never
  cull. A visible fragment's depth equals the final value, which is ≤ anything
  early-Z can read, so it is never culled. How much it culls follows timing.

Any other draw is late-Z only. The RTL
([`VX_raster_earlyz.sv`](../../hw/rtl/raster/VX_raster_earlyz.sv),
[`VX_om_core.sv`](../../hw/rtl/om/VX_om_core.sv)) and SimX decode the mode with
one rule (`earlyz_mode` in
[`gfx_ff_model.h`](../../sw/common/gfx_ff_model.h)). The early-Z write leg keeps
the raster engine busy and holds the OM flush until its writes reach the ocache.

### 3.4 ④ Launch fragments

The raster engine **pushes** work: each wave becomes a 1-warp fragment CTA,
launched over the KMU bus (merged with the device's grid launches in
`VX_cluster`) onto the core that owns the wave's bin. The stamps ride in the
launch message, and the CTA dispatcher writes them to the warp's launch
registers before the warp starts. One lane is one pixel; helper lanes are
launched too, so every quad has the neighbours its derivatives need. Message
layout and owner affinity: [rasterizer](rasterizer_architecture.md).

*Decision:* push instead of a shader polling the raster unit for work. Polling
needs a per-lane CSR latch shared across warps, cores and draws; a launch
carries its own data.

### 3.5 ⑤ Shade and sample

The fragment shader reads its stamp, interpolates attributes, computes its LOD
from quad derivatives, and samples with `vx_tex`: the SFU sends the request to
the socket's TEX, and the texel returns in `rd`
([texture sampler](texture_sampler_architecture.md)).

### 3.6 ⑥ Order and export

Blending is order-dependent, so fragments of one pixel must merge in primitive
order. No global reorder buffer exists; each link of the chain is a static route
or a hold-until-done:

1. RASTER sends all of a pixel's fragments to one core (tile owner affinity).
2. The packer never puts two fragments of one pixel in one wave.
3. Per core, `vx_frag_order_wait` holds a warp until earlier primitives'
   fragments have exported; `vx_frag_order_release` passes the turn on
   ([rasterizer](rasterizer_architecture.md)).
4. `vx_om_export` stores leave the core in issue order on one trunk (a fixed
   path from a pixel's aperture address).
5. Each trunk maps to one OM core, so a pixel has one OM core.
6. The OM core holds a pixel from its read until its write, and issues a
   write bypass, which has no read, in arrival order
   ([output merger](output_merger_architecture.md)).

### 3.7 ⑦ Merge

The OM tests depth and stencil, blends, and writes through the ocache
([output merger](output_merger_architecture.md)). The export is posted, so
completion is by `busy`: each raster engine is busy from the kick until it has
drained, and the OM until every exported fragment in its steers, cores and
ocache is written. `VX_graphics` ORs these into one graphics busy, which
`VX_cluster` adds to the device busy signal. A flush or fence
after the draw orders every export before it.

*Decisions across units:*

- **Shared, not per core.** RASTER and OM are per cluster and TEX per socket:
  their rate is set by their caches, not by core count, so one unit serves
  several cores.
- **A cache per unit.** Each unit's traffic (tiles, textures, framebuffer) has
  its own locality; separate caches keep it from evicting shader data, and the
  ocache gives early-Z coherence for free.
- **Fixed point.** RASTER's walk, TEX and OM use no floating-point unit (TEX's
  wide filter is integer arithmetic on half-float fields). GEOM uses binary32
  as the SIMT set-up does, except that triangle setup's reciprocals are the
  TFU's table ([geometry §3](geometry_pipeline_architecture.md#3-how-does-it-work));
  the RTU traverses in FP32.

---

## 4. How is it made fast and efficient?

### 4.1 Optimizations inside the units

Each unit's doc, §4, holds its own optimizations with problem, mechanism, gain
and cost:

| unit | optimizations |
|---|---|
| [GEOM](geometry_pipeline_architecture.md#4-how-is-it-made-fast-and-efficient) | time-multiplexed binary32 units, lifetime-shared registers, overlapped stages, divisions once per pass, line buffer, read-set-only writes, small-primitive cull, release window, storage and DSP mapping, timing closure |
| [RASTER](rasterizer_architecture.md#4-how-is-it-made-fast-and-efficient) | head-only record fetch, pipelined fetch, edges at the bin origin, hierarchical walk, early-Z, warp packing, stamps in the launch, footprint skip, storage mapping, timing closure |
| [TEX](texture_sampler_architecture.md#4-how-is-it-made-fast-and-efficient) | read dropping and broadcast, tcache, descriptor slots, quad-width filter, pre-adder lerp, shared units, storage mapping, timing closure |
| [OM](output_merger_architecture.md#4-how-is-it-made-fast-and-efficient) | write bypass, dropping no-op work, reads in flight, ocache, sRGB tables, timing closure |
| [RTU](ray_tracing_architecture.md#4-how-is-it-made-fast-and-efficient) | interleaved walks, shared PEs, compressed-wide nodes, nearest-first descent, short stack, precomputed ray setup, storage mapping, timing closure |

The sections below are the ones that span units.

### 4.2 Order by static routes

- **Problem:** blending needs per-pixel primitive order, but fragments reach the
  OM from several engines, cores and trunks. A global reorder buffer would hold
  every in-flight fragment and a network would route them to it.
- **Mechanism:** every link of the chain in §3.6 is a fixed route or a
  hold-until-done: a bin has one raster engine (bin mod N), a pixel one owner
  core and one OM core, and the per-core merge orders only warps whose
  footprints overlap.
- **Gain:** no reorder buffer and no cross-unit ordering network; disjoint
  fragments never wait for each other.
- **Cost:** work follows the screen: a draw whose fragments fall in few bins
  loads few engines and cores (not measured).

### 4.3 Decoupled handoffs

- **Problem:** a shader that waited for each unit's result would stall for the
  unit's whole latency.
- **Mechanism:** every FF↔SIMT crossing (§2.4) lets the warp run on: a texture
  sample retires under the scoreboard, so the warp stalls only at the first use
  of the texel; an export is a posted store; a trace is non-blocking until its
  wait; fragment launches carry their stamps, so a shader never fetches its
  work.
- **Gain:** a warp stalls only on a data dependency; export and launch add no
  round trip.
- **Cost:** completion by `busy` and flush order (§3.7) instead of per-request
  acknowledgements.

### 4.4 Early-Z on the merger's cache

- **Problem:** an early depth test needs depth the OM is writing; a private
  copy would need snooping or flushing.
- **Mechanism:** RASTER's early-Z reads depth through the OM's ocache and, in
  an owned draw, writes it there in primitive order (§3.3).
- **Gain:** no snoop, no copy and no extra depth storage; a culled quad costs
  no shader lanes ([rasterizer §4.5](rasterizer_architecture.md#45-early-z)),
  and in an owned draw the OM's depth write disappears.
- **Cost:** a second ocache port; a draw that discards culls only
  strictly-behind pixels.

### 4.5 Performance model

| step | rate set by | doc |
|---|---|---|
| set-up, binning | SIMT cores, or GEOM pipelines | [geometry](geometry_pipeline_architecture.md) |
| rasterize | raster engines × slices | [rasterizer](rasterizer_architecture.md) |
| sample | tcache banks (0.25 bilinear lane-samples per bank per cycle) | [texture sampler](texture_sampler_architecture.md) |
| merge | OM cores × ocache banks | [output merger](output_merger_architecture.md) |

**Gate entries** (measured numbers live there):

- area, depth, Fmax of the whole graphics configuration: keys `gfx` and
  `gfxvm` (with VM) in
  `ci/baselines/synthesis/{xilinx,yosys}/graphics.json` (the logic gate measures
  it in its `gpu` group);
  per-unit keys `geom`, `raster`, `tex`, `om`, `rtu` in those and in
  `ci/baselines/synthesis/{beacon,beacon_asic}/graphics.json`;
- cycles of a full draw: `sim_graphics:draw3d-evilskull:rtlsim` in
  `ci/baselines/sim_gate/sim_graphics.json` (`ci/testcases/sim_graphics.yaml`).

---

## 5. What are its limits?

- **Software fallback.** What the FF units cannot represent runs as on-device
  SIMT code (`sw/gfx/`): texture formats TEX does not decode, attachment formats
  and blend factors the OM does not handle, the MSAA resolve
  (`msaa_resolve_k`). Each unit's doc lists its cases in §5.
- **Samples:** 1 or 4 per pixel.
- **Early-Z:** D24S8 only; never for draws that export depth or write
  stencil. Early-Z owns the test of draws whose shader cannot change depth; a
  draw that discards keeps the read-only test. Under MSAA an owned draw's
  shader exports the samples that passed early-Z (`FRAG_ZMASK`).
- **Ordering:** guaranteed per pixel by the chain of §3.6; nothing orders
  fragments of different pixels.
- **Virtual memory:** under `VX_CFG_VM_ENABLE` every graphics master translates
  (TEX through the socket MMU; RASTER, GEOM and OM through the cluster MMU), so
  every address in a graphics DCR is a device virtual address
  ([virtual memory §3.8–3.9](virtual_memory_subsystem.md)).

---

## 6. How is it checked and configured?

**SimX** ([`sim/simx/raster/`](../../sim/simx/raster/),
[`tex/`](../../sim/simx/tex/), [`om/`](../../sim/simx/om/)) models each unit
with real cache traffic and the same reference arithmetic as the software path
([`gfx_ff_model.h`](../../sw/common/gfx_ff_model.h)); each unit's doc, §6,
says what its model approximates.

**Cross-unit checks:**

- [`graphics_parity.yaml`](../../ci/testcases/graphics_parity.yaml): a
  2-draw scene over multi-core × multi-cluster configurations, on SimX and
  rtlsim, each matching one reference image with tolerance 0;
- the `draw3d-evilskull` case of the `sim_graphics` gate suite
  ([`sim_graphics.yaml`](../../ci/testcases/sim_graphics.yaml)) and the `gfx_draw3d`,
  `gfx_frag_order` cases of
  [`graphics.yaml`](../../ci/testcases/graphics.yaml) (all units together).

| knob | misa bit | unit | requires |
|---|---|---|---|
| `VX_CFG_EXT_TEX_ENABLE` | 6 | TEX | |
| `VX_CFG_EXT_RASTER_ENABLE` | 7 | RASTER | |
| `VX_CFG_EXT_OM_ENABLE` | 8 | OM | |
| `VX_CFG_EXT_RTU_ENABLE` | 11 | RTU | |
| `VX_CFG_EXT_OM_SRGB_ENABLE` | 18 | OM sRGB conversion (on with OM) | OM |
| `VX_CFG_EXT_TEX_FMT_ENABLE` | 19 | TEX format extension (on with TEX) | TEX |
| `VX_CFG_TEX_FMT_BPTC_ENABLE` | 20 | BC6H/BC7 decoders (default on) | TEX_FMT |
| `VX_CFG_EXT_GEOM_ENABLE` | 21 | GEOM | RASTER |
| `VX_CFG_EXT_TEX_ENABLE` | 22 | TEX descriptor mode (on with TEX) | TEX |
| `VX_CFG_RASTER_EARLYZ_ENABLE` | — | early-Z (on when RASTER and OM are) | RASTER, OM |

Bits 23 and up are unassigned. Unit sizing knobs are in each unit's doc, §6.

---

## Appendix

### A.1 Implementation detail

- `VX_graphics.sv` is a module of its own rather than code inside
  `VX_cluster.sv`: it instantiates the raster and OM arbiters and cores, the
  rcache and ocache, the steers on the socket→L2 trunks, the ocache read port
  early-Z uses, and the geometry front end with its L2 port. `VX_cluster.sv` keeps the per-socket buses, the busy OR and the
  performance-counter sums.

### A.2 Rejected alternatives

- **Pull dispatch** (`vx_rast` polled by the shader, a per-(warp, primitive,
  lane) CSR latch, a sticky cross-core arbiter): state shared across warps,
  cores and draws can be read by the wrong one; the push launch carries its own
  data (§3.4).
- **A graphics register window** (`SETW`/`GETW`) for FF operands and results:
  registers (TEX), the aperture (OM) and the launch (RASTER) carry the same
  data without one; only the RTU keeps a hit window.
- **Reset-clean DCRs** (every register reset): rejected for the block-RAM cost;
  a draw programs what it uses.
- **An external graphics model library** (cocogfx): the in-tree
  [`gfx_ff_model.cpp`](../../sw/common/gfx_ff_model.cpp) is the one reference
  model SimX and the tests share.
