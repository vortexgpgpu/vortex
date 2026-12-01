# Graphics Hardware Stack (RASTER / GEOM / TEX / OM) — Design

**Scope:** the Vortex graphics fixed-function (FF) hardware — the
rasterizer (RASTER) and its optional geometry front end (GEOM), the texture
sampler (TEX), and the output-merger / ROP (OM) — plus the SIMT-side plumbing
that binds them (the fragment dispatch path and the shared graphics register
window). Covers the RTL
([`hw/rtl/raster/`](../../hw/rtl/raster/), [`hw/rtl/tex/`](../../hw/rtl/tex/),
[`hw/rtl/om/`](../../hw/rtl/om/), [`hw/rtl/VX_graphics.sv`](../../hw/rtl/VX_graphics.sv)),
the SimX models ([`sim/simx/raster/`](../../sim/simx/raster/),
[`sim/simx/tex/`](../../sim/simx/tex/), [`sim/simx/om/`](../../sim/simx/om/)),
and the kernel ABI.

This document covers the **hardware microarchitecture, ISA, dispatch, and
VM tie-in**. The complementary **software / compiler / rendering pipeline**
(the vortexpipe Gallium driver, the on-device front end, NIR→Vortex
lowering, `vkCmdDraw` flow) is documented in
[`graphics_software_stack.md`](graphics_software_stack.md) and
[`vortexpipe_architecture.md`](vortexpipe_architecture.md). The rasterizer
deep-dive — buffer ABI and memory layout, binning, DCR reference, fetch
engine, walker stages, parallelism, and the CTA-dispatch hook — is
[`rasterizer_architecture.md`](rasterizer_architecture.md); the geometry front
end that can replace the SIMT setup and binning kernels is
[`geometry_pipeline_architecture.md`](geometry_pipeline_architecture.md); the output-merger
deep-dive — export ISA/aperture ABI, steer/ingress transport, ROP pipeline,
ocache interface, and ordering — is
[`output_merger_architecture.md`](output_merger_architecture.md); the
texture-sampler deep-dive — `vx_tex` ISA/SIMT integration, texture ABI,
sampler pipeline, tcache, and scaling — is
[`texture_sampler_architecture.md`](texture_sampler_architecture.md); and the
ray-tracing deep-dive — `vx_rt_*` ISA/hit-window ABI, the async traversal
microarchitecture, the candidate-return proceed loop, CW-BVH format, and
scaling — is [`ray_tracing_architecture.md`](ray_tracing_architecture.md).

The units are RISC-V ISA extensions under `custom1` (`INST_EXT2 = 0x2B`),
each advertised by a misa extension bit (`VX_CAPS_ISA_FLAGS` bit 32 + n,
`VX_ISA_EXT_*` in [`vortex2.h`](../../sw/runtime/include/vortex2.h)) and gated
by its build knob. Each of GEOM, RASTER, TEX and OM can be built without the
others, except that GEOM requires RASTER (and early-Z needs RASTER and OM);
the driver reads the bits and takes the software path for a missing feature.

| bit | feature | knob |
|---|---|---|
| 6 | TEX | `VX_CFG_EXT_TEX_ENABLE` |
| 7 | RASTER | `VX_CFG_EXT_RASTER_ENABLE` |
| 8 | OM | `VX_CFG_EXT_OM_ENABLE` |
| 11 | RTU ([ray tracing](ray_tracing_architecture.md)) | `VX_CFG_EXT_RTU_ENABLE` |
| 18 | OM_SRGB — the merger's sRGB conversion | `VX_CFG_EXT_OM_SRGB_ENABLE` (on with OM) |
| 19 | TEX_FMT — the texture format extension | `VX_CFG_EXT_TEX_FMT_ENABLE` (with TEX) |
| 20 | TEX_BPTC — BC6H/BC7 decoders | `VX_CFG_TEX_FMT_BPTC_ENABLE` (with TEX_FMT) |
| 21 | GEOM — the geometry front end | `VX_CFG_EXT_GEOM_ENABLE` (requires RASTER) |
| 22 | TEX_DESC — descriptor-mode TEX | `VX_CFG_EXT_TEX_DESC_ENABLE` (with TEX_FMT; XLEN 32 only) |

Bits 23 and above are not assigned by this RTL.

---

## 1. Architecture overview

The graphics units are **shared** fixed-function engines (not per-core):
RASTER and OM are cluster-level, TEX is **socket-resident** (per-socket
sampler cores + private tcache, in
[`VX_socket.sv`](../../hw/rtl/VX_socket.sv)). RASTER **pushes** fragment
work onto the SIMT cores; the fragment shader invokes TEX through a per-core
**SFU processing element** ([`VX_sfu_unit.sv`](../../hw/rtl/core/VX_sfu_unit.sv),
`PE_IDX_TEX`) and exports to the OM by **storing to its aperture**. Each
unit has a dedicated cache — tcache (textures, socket), rcache (raster
tile/prim buffers, cluster), ocache (color + depth framebuffers, cluster,
coherent with early-Z reads). The cluster wrapper
[`VX_graphics.sv`](../../hw/rtl/VX_graphics.sv) instantiates the RASTER/OM
arbiters, cores, caches, and DCR fan-out.

![Graphics fixed-function pipeline](../assets/img/gfx_hw_pipeline.svg)

The on-device front end (or, with GEOM, the raster engine itself) sets up
and bin-sorts primitives and programs the RASTER DCRs; the covered-quad stamp
rides the launch into the FS; the texel returns in a scoreboarded register; the
FS brackets its export with the per-core primitive-order merge; the OM export
is a posted aperture store; and early-Z reads committed depth back through the
coherent ocache. Per-unit deep dives:
[`rasterizer_architecture.md`](rasterizer_architecture.md),
[`geometry_pipeline_architecture.md`](geometry_pipeline_architecture.md),
[`texture_sampler_architecture.md`](texture_sampler_architecture.md),
[`output_merger_architecture.md`](output_merger_architecture.md).

The pre-doctrine **pull** model (`vx_rast`/`vx_rast_begin` polled by the
shader, per-`(warp,pid,lane)` CSR latch, a sticky cross-core arbiter) has
been **retired** in favor of this push/launch path (§4).

---

## 2. ISA, opcodes, and state

- **Opcodes** (all under `custom1 = 0x2B`), decoded by funct3 in
  [`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv):
  - `vx_tex_cmp` — funct3=1, R4-type: depth-compare sample; u/v (with the
    layer and level above the coordinates) and the f32 reference in
    registers, the PCF result in rd.
  - `vx_om_export` — funct3=3, R4-type: fragment export to the OM aperture.
  - `vx_frag_order_wait` / `vx_frag_order_release` — funct3=4, funct2 0 / 1:
    the per-core primitive-order merge (RASTER builds;
    [rasterizer §9.5](rasterizer_architecture.md#95-primitive-order-merge--vx_frag_order)).
  - `vx_tex` — funct3=5, R4-type: texture sample; u/v/lod in registers, texel in rd.
  - funct3=6 and funct3=7 belong to the **RTU** (the hit-window reads
    `CB_RET`/`GETWF`/`GETW`, and `vx_rt_wtrace`/`vx_rt_wait`) — the graphics
    `SETW`/`GETW` window ops are retired; see
    [`ray_tracing_architecture.md`](ray_tracing_architecture.md).
  - RASTER has **no fetch op** — the raster engine launches the fragment
    shader (push); the shader's only raster-side ops are the merge's wait and
    release.
- **Kernel intrinsics**
  ([`sw/kernel/include/vx_graphics.h`](../../sw/kernel/include/vx_graphics.h)):
  `vx_om_export(...)`, `vx_tex(...)`, `vx_tex_cmp(...)`,
  `vx_frag_order_wait/release()`, and the fragment-stamp readers
  `vx_frag_load` / `vx_frag_pos` / `vx_frag_pid` / `vx_frag_mask` — the FS
  reads its stamp straight out of the warp's launch registers via the
  `FRAG_POS`/`FRAG_PID`/`FRAG_MASK` CSRs; no window op and no memory traffic.
- **DCR state** ([`VX_types.toml`](../../VX_types.toml)):
  - **TEX** `0x040–0x058`: per-stage addr / dim / format / filter (with the
    reduction and compare fields) / wrap, the per-level `MIPOFF` byte-offset
    table, the `BORDER` colour a `CLAMP_TO_BORDER` tap returns, the array
    `LAYER_STRIDE` and (TEX_FMT) the canonical `LAYOUT`.
  - **RASTER** `0x060–0x06A`: tbuf/pbuf addrs+stride, tile_count, scissor,
    the fragment-shader launch descriptor `FRAG_ENTRY_LO/HI`
    (0x066/0x067), `FRAG_PARAM_LO/HI` (0x068/0x069) — the CP/runtime writes
    these so the raster engine can launch the FS with no host round-trip —
    and `SAMPLES` (0x06A) for 4× MSAA (full register reference in
    [`rasterizer_architecture.md`](rasterizer_architecture.md) §4).
  - **GEOM** `0x0B0–0x0B1`: `GEOM_ARG_LO/HI`, the pass descriptor's address;
    non-zero at the frame kick selects the geometry front end.
  - **OM** `0x080–0x09E`: color/depth buffer addrs + pitches, depth
    func/writemask, full stencil state, blend mode/func/const, logic-op,
    `EARLYZ_SAFE` (0x092) — the per-draw gate that arms early-Z — the
    aperture geometry (`APERTURE_{XBITS, YBITS, RECORD_SHIFT, DEPTH_ONLY}`),
    `RT_SELECT` (0x097), which names the colour attachment the
    per-attachment registers program (`VX_OM_MAX_RT` = 8 banks — MRT), the
    depth and colour formats, occlusion counting (`OCC_CTRL`/`OCC_COUNT`),
    and `SAMPLES` with the per-attachment sample strides. The OM carries
    **no CSRs**: per-export state (the attachment index, the face, the
    sample) rides the aperture address or the pair's depth word.
  DCRs are broadcast to all cluster instances; each raster instance
  self-selects its tile stripe by `INSTANCE_IDX`.
- **Perf** MPM classes RASTER=12, TEX=13, OM=14, RTU=15 (ray tracing, see
  [ray_tracing_architecture.md §8.1](ray_tracing_architecture.md#81-performance-counters-mpm-class-15)).

### 2.1 The graphics register window (FF↔SIMT handoff)

FF operands and results move in **registers**: TEX takes u/v/lod and returns its
texel in rd, the OM exports through its **aperture** (an ordinary store), and a
fragment's stamp rides its **launch** and is read as CSRs. The only register window
left is the RTU's hit window (RTL
[`VX_rtu_unit.sv`](../../hw/rtl/rtu/VX_rtu_unit.sv)), which the RTU writes and
the shader reads. This satisfies the **interface law**: every FF↔SIMT
value is scope-partitioned to the window, single-issue, and — critically —
handed off through **scoreboarded** registers so the op retires in order
(C1–C3), with no shared mutable side-band outliving the op (C4). `vx_tex`
returns its texel through a scoreboarded rd; `vx_om_export` is a posted
store (`rd = x0`, fire-and-forget — the OM's `busy` output is its only
completion signal); RASTER delivers its payload inside the launch message,
landed in the FS warp's launch registers before the warp activates.

---

## 3. RTL module inventory

### 3.1 RASTER ([`hw/rtl/raster/`](../../hw/rtl/raster/))

A cluster-shared, fixed-point coverage walker feeding a push dispatcher.
The math path fetches its bin stripe (`VX_raster_mem` via rcache, striped by
`INSTANCE_IDX`) and walks **tile → block → quad** (`te` → `be` →
`slice`/`edge`/`extents` → `qe`), emitting 2×2 covered-quad stamps under the
**Vulkan top-left fill rule** so a shared edge is covered by exactly one
triangle (no cracks, no double-cover). The dispatch path then runs optional
early-Z (`VX_raster_earlyz`, §5), compacts sparse quads into dense fragment
waves (`VX_raster_packer`), and launches each wave as one 1-warp fragment
CTA (`VX_raster_launch`, §4). Under 4× MSAA (`RASTER_SAMPLES`) the walk
tests every sample and each pixel carries its sample mask. The old per-core
pull consumer (`VX_raster_unit`) and window dispatcher (`VX_raster_dispatch`)
are **removed**. Full fetch/walk/launch microarchitecture, the fill-rule
derivation, and the parallelism model are in
[`rasterizer_architecture.md`](rasterizer_architecture.md).

**GEOM** (`VX_raster_geom`, inside each raster engine): with
`VX_CFG_EXT_GEOM_ENABLE` and a non-zero `GEOM_ARG` at the frame kick, the engine
fetches the pass's vertex records itself, clips and sets up each primitive
(modulo-scheduled IEEE binary32 pipelines, bit-exact with the SIMT setup),
writes the records the fragment shader reads, and hands each record to the walk
in primitive order — in place of the `setup_k` / `binning_k` launches and the
tile buffer. Its loads and acknowledged record writes use an L2 port of their
own. See [`geometry_pipeline_architecture.md`](geometry_pipeline_architecture.md).

### 3.2 TEX ([`hw/rtl/tex/`](../../hw/rtl/tex/))

**Socket-resident**: a per-core SFU PE (`VX_tex_unit`, outstanding-op tag
store) fans into the socket sampler (`VX_tex_core`) over `VX_tex_bus_arb`,
backed by a socket-private read-only tcache. The core pipeline is
address-gen → texel fetch → format decode → filter, with
CLAMP/REPEAT/MIRROR/BORDER/MIRROR_CLAMP wrap — a `BORDER` tap returns the
`TEX_BORDER` DCR colour instead of a texel. The base unit reads 7 fixed
formats (plus the depth formats `vx_tex_cmp` compares); the format extension
(TEX_FMT, misa 19/20) adds a decoder at the tcache response (narrow 8/16-bit
colour formats, BC1–BC7, half and packed float, sRGB, snorm) and a shared
half-float wide filter. A mip-linear sample runs as **two passes** of the one
single-level datapath, the second blending with the first's held result by the
weight in the lod operand's fraction bits — real trilinear in a single op.
Gather, min/max reduction, depth compare and array layers ride the same path.
Descriptor mode (TEX_DESC, misa 22) lets a `vx_tex` name its texture by the
warp's `VX_CSR_TEX_DESC` address instead of a DCR stage, through an 8-slot
descriptor cache at the sampler's input, so compute and ray-tracing shaders
reach the unit.
`vx_tex` otherwise takes an integer mip level; a lane derives it from its 2×2
quad neighbours via `vx_tex_auto_lod()` (helper lanes keep the derivative
shuffle fed). Full ISA/ABI/pipeline/tcache spec in
[`texture_sampler_architecture.md`](texture_sampler_architecture.md).

### 3.3 OM ([`hw/rtl/om/`](../../hw/rtl/om/))

The fragment export is a **posted store to a virtual aperture**
(`vx_om_export` → 1–2 ordinary word stores tagged `is_addr_om`/`is_addr_io`
by the LSU). The transport peels the write off the socket→L2 trunk
(`VX_om_steer`), reconstructs `{rt, x, y, face}` and pairs colour+depth
(`VX_om_ingress`), and arbitrates into `VX_om_core` (one fragment wide),
which runs depth/stencil (`VX_om_ds`) then blend (`VX_om_blend`) or logic-op
(`VX_om_logic_op`) and read-modify-writes color+depth through the ocache
(`VX_om_mem`). Colour state is **per attachment** (`VX_OM_MAX_RT` banks
latched under `RT_SELECT`); a fragment exports once per attachment, the
attachment index riding its export. The merger handles the A8R8G8B8, sRGB
(OM_SRGB, misa 18), R8, RG8, R5G6B5 and A1R5G5B5 colour formats and the
D24S8, D16, S8, D32F and D32FS8 depth formats, merges one sample per export
under 4× MSAA, and counts passing fragments for occlusion queries. A **same-pixel
R-M-W interlock** stalls a later same-address
fragment's read until the earlier write leaves; the OM is the
**authoritative late-Z** even when early-Z is active. Full
export/transport/pipeline/ordering spec in
[`output_merger_architecture.md`](output_merger_architecture.md).

### 3.4 Cluster glue

[`VX_graphics.sv`](../../hw/rtl/VX_graphics.sv) is a real wrapper module
(kept, not inlined into `VX_cluster.sv`): it instantiates the raster/om
arbiters and cores, the rcache/ocache as `VX_cache_cluster` instances
(TEX and its tcache live in [`VX_socket.sv`](../../hw/rtl/VX_socket.sv)),
sets each raster core's `INSTANCE_IDX`, exposes the ocache read port early-Z
uses, merges the geometry front ends' line ports onto their L2 port, and fans
DCRs out per unit.
[`VX_cluster.sv`](../../hw/rtl/VX_cluster.sv) carries the per-socket bus
arrays, the `gfx_busy` aggregation (so the device stays busy while raster
dispatch / packer / early-Z have work in flight), and perf aggregation.

---

## 4. Fragment dispatch v2 (RASTER → SIMT, push/launch)

The RASTER control path is a **push** model — the root fix for the
recurring multi-core / multi-drawcall dropped-draw-call class. Its four
defining properties:

- **Push, not pull.** `VX_raster_launch` launches a 1-warp fragment CTA per
  packed wave onto the wave's owner core (via the KMU bus, merged with the
  device-KMU stream by `VX_kmu_bus_arb`). The shader never polls — it runs
  straight-line and reads its payload with `vx_frag_load` (C1–C3);
  `vx_rast` and the bcoord CSRs are gone.
- **In-launch delivery.** The wave's stamps ride inside the launch message
  and `VX_cta_dispatch` lands them in the warp's launch-register RAM before
  activation; the FS reads them back as the `FRAG_POS`/`FRAG_PID` CSRs — no
  shared side-band outlives the launch (C4). A wave is sized off
  `NUM_THREADS`: `NUM_THREADS/4` quads of four adjacent lanes, one lane =
  one pixel (helper lanes included, so derivatives always have neighbours).
- **DCR-launched.** The FS entry/argument descriptor rides the RASTER DCRs
  (`FRAG_ENTRY_LO/HI`, `FRAG_PARAM_LO/HI`); a draw is a **grid-less KMU
  launch** — the KMU's **delegated draw launch**: it walks no CTAs and
  forwards the frame kick to every raster engine, which self-services the
  draw with no host round-trip
  ([`cta_dispatch_architecture.md`](cta_dispatch_architecture.md) §3.2).
- **Device-busy.** Each engine holds `busy` from the frame kick until fully
  drained; the cluster ORs the engines and launch-arb occupancy into
  `gfx_busy`, so the device never reports idle mid-frame.

The launch-message layout, owner affinity, and the `VX_cta_dispatch` hook
are detailed in
[`rasterizer_architecture.md`](rasterizer_architecture.md) §9. SimX models
this dispatch 1:1 with the RTL for trace-diffable parity.

---

## 5. Early-Z (occlusion cull)

`VX_raster_earlyz` ([`hw/rtl/raster/VX_raster_earlyz.sv`](../../hw/rtl/raster/VX_raster_earlyz.sv))
is a **read-only** occlusion stage upstream of the shader: it evaluates each
covered pixel's screen-space depth plane (bit-identical to the FS/OM late-Z
math), reads committed depth through the coherent ocache, and narrows the
coverage mask; the ROP remains the authoritative late-Z. Gated by
`VX_CFG_RASTER_EARLYZ_ENABLE` (compile; on wherever RASTER and OM are) +
`VX_DCR_OM_EARLYZ_SAFE` (per-draw; armed only for monotone `LESS`/`LEQUAL`
with no FS depth export) on a D24S8 depth attachment, per sample under 4×
MSAA. The stage mechanics are
in [`rasterizer_architecture.md`](rasterizer_architecture.md) §7.5; the
**correctness argument that makes early-Z image-identical** — canonical here,
since that doc refers back to it — follows.

### 5.1 Correctness — strict-behind cull

The committed depth early-Z reads is **not causally pinned** to the
fragment: it may already contain the fragment's own eventual write, a
co-planar (equal-depth) write, or a causally-later nearer write (fragments
do not reach the OM strictly in submission order). So a covered pixel may
be dropped only when it is **strictly behind** the read depth — the
**reflexive relaxation** of the depth func (`LESS`/`LEQUAL` → cull iff
`cand > stored`; `GREATER`/`GEQUAL` → cull iff `cand < stored`; other
funcs never early-cull). A visible fragment has `cand == final-buffer depth
≤ any value early-Z reads`, so strict-behind can never cull it: enabling
early-Z is **image-identical** to the ROP-only path, independent of read
freshness or pipeline ordering. Culling on equality (testing with the exact
func) is the bug that would drop own/co-planar/final writes. The SimX model
(`earlyz_occluded`) mirrors the RTL compare (`earlyz_func` →
`VX_om_compare`) bit-for-bit.

---

## 6. SimX models

SimX ([`sim/simx/{raster,tex,om}/`](../../sim/simx/)) mirrors each unit as a
`*Core` (and, for TEX/OM, a `*Unit` SFU-PE) driving real `MemReq`/`MemRsp`
traffic against the rcache/tcache/ocache, applying the shared host-reference
primitives (`Rasterizer`, `DepthTencil`, `Blender`, `TextureSampler` from
[`sw/common/gfx_ff_model.h`](../../sw/common/gfx_ff_model.h)). `raster_core.cpp`
holds the producer FSM + TE/BE walker, the early-Z stage (which reads committed
depth through the ocache it shares with the OM, behind a per-port arbiter), the
warp packer and the fragment launch builder; `raster_geom.cpp` the geometry
front end (the SIMT setup's own source, in binary32); `raster_unit.h` holds the
stamp encoding a fragment launch carries and the FRAG_* CSRs decode. SimX is the **SimX-first** development + evaluation engine
and the correctness oracle; the RTL FF datapaths are built out (§7), and the
features SimX was once alone in modelling are now built on both sides.

---

## 7. Hardware datapaths and the arithmetic invariant

- **RASTER** — coverage math (with 4× MSAA), early-Z, packer, fragment
  dispatch and the per-core primitive-order merge are in RTL; the old pull
  consumer is deleted. **GEOM** replaces the SIMT setup and binning launches
  when built and armed.
- **TEX** — `VX_tex_core`: addr → mem (→ TEX_FMT decoder) → 8-bit filter or
  half-float wide filter, one pass per mip level; trilinear (two passes, the
  hold RAM), clamp-to-border (the `BORDER` DCR colour), gather, min/max
  reduction, depth compare and array layers; mip LOD supplied per lane via
  `vx_tex_auto_lod`.
- **OM** — `VX_om_core`: mem-RMW → depth/stencil → blend + folded logic-op;
  MRT (`VX_OM_MAX_RT` colour attachments over one shared depth attachment,
  banked under `RT_SELECT`), the colour and depth formats of §3.3, sRGB,
  per-sample merge, occlusion counting.

The vortexpipe driver programs all of them — the `MIPOFF` table, the border
colour, the per-attachment banks, the formats — so mipmapped, bordered,
multi-attachment and multisampled draws run on the FF units. The FPGA register
cuts (`VX_CFG_TEX_XCUTS`, the RTU's `VX_CFG_RTU_RECIP_DSP_SEED`) follow the
target: every Vivado build has them, every ASIC flow builds without them.

The per-fragment units are **fixed-point** (mobile-class): no floating-point
unit inside RASTER's walk, TEX (its wide filter is integer arithmetic on
half-float fields) or OM. The exceptions are deliberate: **GEOM** is IEEE
binary32 because it must be bit-identical to the SIMT setup it replaces, and
the **RTU** traverses in FP32. Anything the FF units cannot represent (exotic
attachment formats, unrepresentable blend factors, the MSAA resolve) is served
by the on-device SIMT software fallback (`sw/gfx/libgfx_sw.mk`,
`gfx_sw_abi.cpp`, the `msaa_resolve_k` device kernel), never by the host.

---

## 8. Virtual memory

Under `VX_CFG_VM_ENABLE` every graphics master translates: TEX through the
socket unit MMU, RASTER, GEOM and OM through the cluster unit MMU in front of
the rcache, the geometry L2 port and the ocache (see
[`virtual_memory_subsystem.md`](virtual_memory_subsystem.md) §3.8-3.9), so the
addresses in the TEX/RASTER/OM DCRs are ordinary device virtual addresses and
a texture, tile, primitive, pass descriptor, color or depth buffer needs no
`VX_MEM_PHYS`. The
VM/MMU subsystem is documented in
[`virtual_memory_subsystem.md`](virtual_memory_subsystem.md).

---

## 9. Scope boundaries and companion documents

This document is the FF **overview**: the shared ISA surface, the C1–C5
interface law, the push/launch dispatch design, the early-Z correctness
argument, the dual-path principle (FF fast path + mandatory on-device SIMT
software fallback), and the VM tie-in. Per-unit microarchitecture lives in
the deep-dive docs linked in the intro
([`rasterizer_architecture.md`](rasterizer_architecture.md),
[`geometry_pipeline_architecture.md`](geometry_pipeline_architecture.md),
[`texture_sampler_architecture.md`](texture_sampler_architecture.md),
[`output_merger_architecture.md`](output_merger_architecture.md),
[`ray_tracing_architecture.md`](ray_tracing_architecture.md)); the software
side (vortexpipe driver, on-device front end, CP orchestration) in
[`graphics_software_stack.md`](graphics_software_stack.md),
[`vortexpipe_architecture.md`](vortexpipe_architecture.md), and
[`command_processor.md`](command_processor.md).

**Superseded / rejected directions** (recorded to avoid revival): the
`vx_rast` pull + `pos_mask==0` sentinel + per-`(warp,pid,lane)` CSR latch
dispatch protocol (replaced by push/launch, §4); the cocogfx dependency
(eliminated in favor of `sw/common/gfx_ff_model.cpp`); inlining
`VX_graphics.sv` into `VX_cluster.sv` (the wrapper was kept); and
reset-clean DCRs (rejected for the BRAM cost).
