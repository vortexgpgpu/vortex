# vortexpipe: the Vulkan driver for Vortex

**Scope.** vortexpipe is the Gallium driver under lavapipe (Mesa's Vulkan
front end) that runs Vulkan draws, dispatches, transfers and ray tracing on the
Vortex device. This document covers its decorator over llvmpipe, its shader
compiler (NIR to `.vxbin`), resource residency, and the path of one draw and
one dispatch to the device. The driver lives in the Mesa fork
[vortexgpgpu/mesa](https://github.com/vortexgpgpu/mesa) (branch `vortex_3.1`)
under `src/gallium/drivers/vortexpipe/`; file names below are relative to that
directory. This document matches Mesa commit `d6393456d15`, the build the CI
toolchain ships. The device kernels it launches are in this repository:
[`sw/gfx/`](../../sw/gfx/), with their ABIs in [`sw/common/`](../../sw/common/).
Hub: [graphics_software_stack.md](graphics_software_stack.md) (layers, file
inventory, cross-layer boundaries). Hardware it drives:
[graphics_hardware_stack.md](graphics_hardware_stack.md),
[geometry](geometry_pipeline_architecture.md),
[rasterizer](rasterizer_architecture.md),
[texture](texture_sampler_architecture.md),
[output merger](output_merger_architecture.md),
[ray tracing](ray_tracing_architecture.md); the batch runs on the
[command processor](command_processor.md).

![vortexpipe: one vkCmdDraw, from draw_vbo to completion](../assets/img/vortexpipe_draw_sequence.svg)

---

## 1. What does it do, and why does it exist?

lavapipe translates Vulkan into Gallium calls and NIR shaders; llvmpipe runs
them on the host CPU. vortexpipe creates the llvmpipe screen and context, then
replaces the hooks it can serve on the device. Every other hook, and every call
the device cannot serve, stays on llvmpipe. The application therefore sees
lavapipe's full Vulkan surface, the device runs what it can, and llvmpipe is
both the fallback and the reference the tests compare against.

![vortexpipe layering: a decorator on llvmpipe](../assets/img/vortexpipe_layering.svg)

| Term | Meaning |
|---|---|
| Decorator | vortexpipe saves each llvmpipe hook it replaces in `struct vp_screen` / `struct vp_context` (`vp_private.h`), found through a pointer-keyed table (`vp_reg_get`). It created the llvmpipe objects, so it owns the hooks it patches. |
| Fallback | A call the device cannot serve runs on llvmpipe, per call, with one reason from `enum vp_cpu_reason` (§5). |
| STRICT | `MESA_VORTEX_STRICT=1`: a fallback that would execute shader work logs an error once per reason and the work is dropped, so a test sees missing output instead of a CPU-computed pass. |
| Residency | How the device reaches a host allocation: **import** (the allocation mapped into the device address space, no copy) or **mirror** (a device copy with one dirty bit per 4 KiB page). |
| Translator | `vp_nir_to_llvm`: a walker that turns one NIR shader into one LLVM IR module, emitting Vortex instructions as inline assembly. |
| Variant | One compiled form of a shader for one key: the vertex fetch key (`vp_vs_fetch_key`) or the fragment key (`vp_fs_variant_key`, §2.4). |
| Unit routing | Per fixed-function unit (RASTER, TEX, OM), whether a fragment variant uses the unit or its SIMT software form in `libgfx_sw` ([`gfx_sw_abi.cpp`](../../sw/gfx/gfx_sw_abi.cpp)). Software routing keeps the draw on the device. |
| Arg block | The `i64` array of device addresses a kernel receives; the contract between translator and launcher (§2.3). |
| Draw batch | One command-processor command list holding every launch and DCR write of a draw, submitted with `vx_enqueue_draw`. |
| Front-end blob | `gfx_frontend{32,64}.vxbin`: the driver's own device kernels (setup, binning, input assembly, scans, tessellation stitch, mesh post-pass, clear, copy, blit, resolve, texture pack, acceleration-structure encode), built from `sw/gfx` and embedded in the driver (`vp_gfx_frontend.c`). |

---

## 2. How do you use it?

### 2.1 Selecting the driver

The lavapipe ICD loads vortexpipe when `GALLIUM_DRIVER=vortexpipe`
(`src/gallium/auxiliary/target-helpers/sw_helper.h`). The screen opens device
0 once per process and shares it. It refuses a device without the RISC-V A
extension (every kernel is built for it); lavapipe then reports no physical
device. Without any Vortex device the screen is plain llvmpipe and reports
llvmpipe's name; with one, the device name starts `vortexpipe (Vortex on ...)`.

lavapipe ([`lvp_device.c`](https://github.com/vortexgpgpu/mesa)) trims what it
advertises on a vortexpipe screen:

| Feature | Advertised when |
|---|---|
| Task and mesh shaders | one CTA holds 128 invocations and 32 KiB of workgroup memory |
| 64-bit integer atomics | the device has `.D` atomics (XLEN 64, or the AMO64 extension) and Zacas |
| `VK_EXT_shader_atomic_float2` | the device has `amocas` (Zacas) |
| `VK_KHR_ray_tracing_pipeline` | the device has the RTU |
| Dual-source blend | always, one attachment (`maxFragmentDualSrcAttachments = 1`) |
| Compute workgroup size | clamped to one CTA (threads × warps per core) |

### 2.2 Device capabilities

Read once at screen creation (`vp_screen.c`) from `VX_CAPS_ISA_FLAGS` and other
caps:

| Screen field | Source | Effect |
|---|---|---|
| `has_raster`, `has_om`, `has_tex` | `VX_ISA_EXT_RASTER/OM/TEX` | a missing unit routes to software (§3.2) |
| `has_geom` | `VX_ISA_EXT_GEOM` and `has_raster` | the [geometry unit](geometry_pipeline_architecture.md) replaces the SIMT setup and binning kernels |
| `has_tex_fmt`, `has_tex_desc` | `VX_ISA_EXT_TEX_FMT`; `TEX_DESC` with `has_tex_fmt`, at XLEN 32 only (the device has it at XLEN 64 too) | wider texture formats and descriptor-mode sampling on the unit |
| `has_om_srgb` | `VX_ISA_EXT_OM_SRGB` | the merger may encode sRGB |
| `has_rtu`, `hw_rtu_trace_depth` | `VX_ISA_EXT_RTU`, `VX_CAPS_RTU_TRACE_DEPTH` | ray queries lower to the RTU (§3.2) |
| `has_zacas`, `has_int64_atomics` | `VX_ISA_EXT_ZACAS`, `AMO64` | `-march` suffix `_zacas`; atomics caps |
| `cp_indirect` | `VX_CAPS_CP_INDIRECT` | the command processor reads indirect arguments and predicates (§3.1) |
| `hw_num_threads`, `hw_num_warps`, `hw_max_block_size` | `VX_CAPS_*` | warp width for subgroups; the one-CTA workgroup limit |
| `import_host` | probe of `VX_MEM_IMPORT_HOST` | import or mirror residency (§3.3) |
| `sparse_vm` | probe of `VX_MEM_SPARSE` | sparse resources through the device page table (Appendix A.3) |

### 2.3 Arg block

Defined in `vp_nir_to_llvm.h`. `VP_ARG_SLOTS` = 15 slots of 8 bytes, passed
inline with the launch.

| Slot | Compute | Vertex stage |
|---|---|---|
| 0 | push constants | output vertex records |
| 1 | set-0 descriptor blob | attribute table |
| 2, 3 | `vkCmdDispatchBase` group base (x\|y, z) | input assembly `gfx_ia_t`; vertices per instance |
| 4–7 | raw shader-buffer slots (`VP_MAX_SSBO` = 4) | 4 base instance, 5 base vertex, 6 vertex count (`VP_ARG_VS_COUNT`), 7 view index (`VP_ARG_VS_VIEW`) |
| 8 | — | descriptor table (`VP_ARG_DESC`) |
| 9, 10 | — | `gl_DrawID`, first vertex |
| 11 | buffer-device-address table (`VP_ARG_BDA`) | — |
| 12 | — | transform-feedback state (`VP_ARG_VS_XFB`) |
| 13, 14 | ray-tracing scratch base and per-thread stride | — |

The fragment stage has its own block, `GFX_FS_ARG_*` in
[`gfx_fs_desc_abi.h`](../../sw/common/gfx_fs_desc_abi.h) (29 slots); the
geometry, tessellation and mesh kernels have `VP_GS_ARG_*`, `VP_TCS_ARG_*`,
`VP_TES_ARG_*` and `gfx_mesh_wg_t`
([`gfx_mesh_abi.h`](../../sw/common/gfx_mesh_abi.h)).

### 2.4 Fragment variant key

`struct vp_fs_variant_key` in `vp_private.h`. Each field changes the code the
wrapper emits, so none can be a draw-time argument.

| Field | Meaning |
|---|---|
| `routing` | `{sw_tex, sw_om, sw_raster, tex_wide}`: unit routing; `sw_raster` implies `sw_om` |
| `samples` | 1, or the pass's sample count (4) |
| `bgra_mask`, `wide_mask`, `srgb_mask` | per attachment: blue-first byte order, a format wider than 8 bits per channel (forces `sw_om`), sRGB encoded in the shader |
| `int_fmt[]`, `om_fmt[]` | per attachment: integer format; format the software merger stores |
| `zfmt` | depth format |
| `ms_flags` | alpha-to-coverage, alpha-to-one, sample-rate shading |
| `color_limit` | attachments the draw binds (≤ `GFX_OM_MAX_RT` = 8) |

---

## 3. How does it work?

The figure at the top shows one `vkCmdDraw` from lavapipe's `draw_vbo` to
completion: steps ① to ⑤ and ⑧ run in vortexpipe on the host, ⑥ is the call
into libvortex that hands the batch to the device, and ⑦ runs on the device;
the steps below walk it.

### 3.1 ① Eligibility

`vp_draw_vbo` / `vp_draw` (`vp_context.c`). In order:

- A render condition on a query is decided on the host. A predicate in memory
  rides the draw's launches and the command processor tests it
  (`cp_indirect`, the CP's indirect launch); without `cp_indirect`, or while a
  host-counted query or transform feedback is active, the host reads it.
- An indirect draw (and its draw count) is read on the host and re-entered as
  direct draws. A transform-feedback byte-count draw is sized by the command
  processor for up to 3072 vertices; the rest is drawn after it from the
  counter.
- A multi-draw is split into single draws, each with its own `gl_DrawID`.
- The device path needs: a device, a translated vertex or mesh shader, a list
  or strip topology (points, lines, triangles, their adjacency forms, patches;
  strips and fans), and at least one instance.
- Then: geometry, tessellation and mesh checks; 1 or 4 samples; no open query
  the device does not count (occlusion, pipeline statistics, primitives
  generated and stream-output statistics are counted on the device); a
  transform-feedback layout the vertex kernel can carry; a texture format the
  device can sample.

A draw that fails any test runs on llvmpipe (§5). The step owns no state; it
reads the bound Gallium state the context captured at bind time, already
encoded as Vortex DCR values (`vp_create_dsa_state`, `vp_create_blend_state`,
the sampler and rasterizer captures).

### 3.2 ② Shader variants

The vertex variant is chosen by `vp_vs_fetch_key` (vertex formats, topology,
index size, restart, provoking vertex); the fragment variant by
`vp_fs_variant_key` (§2.4). A key seen for the first time is compiled.

**Unit routing.** `vp_fs_routing` starts from the device caps and
`VORTEXPIPE_FORCE_SW`. The draw then forces `sw_om` for: an attachment format
the merger cannot store, dual-source blend, a tiled sparse attachment, a shader
that exports stencil, a multi-attachment draw that writes depth or stencil, a
layer stack over 2^15 rows, a multisample row over 2^15 samples, and a target
the OM aperture cannot address. A texture op the unit has no form for compiles
`sw_tex`. Routing is per unit: the draw stays on the device.

![vortexpipe compile pipeline](../assets/img/vortexpipe_compile.svg)

**Compile** (`vp_compile.c`), in the five numbered stages of the figure above:

1. **Finalize** (`vp_finalize_nir`, `vp_screen.c`): inline every function,
   lower ray queries to RTU intrinsics when the device has an RTU, lower
   subgroups for the warp width. llvmpipe gets its own copy: when lavapipe
   supplies `fallback_nir` (ray queries walked in software), llvmpipe runs that
   form.
2. **Translate** (`vp_nir_to_llvm`): one scalar walk, no LLVM pass manager.
   Compute and vertex stages become `kernel_main(ptr arg)`; a fragment shader
   becomes `fs_main` inside a run-once wrapper (§3.7). A NIR operation with no
   mapping fails the variant; the draw or dispatch then falls back with reason
   `no-kernel`.
3. **Compile and link**: clang from the Vortex toolchain with
   `+xvortex +zicond`, `-O3`, `-ffixed-x31`, `-disable-loop-idiom-all`,
   `-vortex-divergence-max-bbs=65536`, `-march=rv32imaf` or `rv64imafd`
   (plus `_zacas`), linked with `libvortex2.a`. The device FPU is Zfinx, so
   this `-march` is out of date (§5). A variant that uses a software
   unit co-compiles [`gfx_sw_abi.cpp`](../../sw/gfx/gfx_sw_abi.cpp) (and
   [`gfx_tess_abi.cpp`](../../sw/gfx/gfx_tess_abi.cpp) for tessellation);
   image helpers from [`gfx_image_abi.cpp`](../../sw/gfx/gfx_image_abi.cpp)
   are linked in as IR when used.
4. **Package**: `vxbin.py` turns the ELF into a `.vxbin`; the result is cached
   on disk ([§4.1](#41-shader-caches)).
5. **Load**: `vx_module_load_bytes` once; the module stays resident on the
   shader object.

Each stage links at its own address so modules co-reside:

| Stage | Base |
|---|---|
| Fragment and compute | `0x80000000` |
| Front-end blob | `0x80200000` |
| Vertex (and mesh) | `0x80400000` |
| Geometry (and task) | `0x80600000` |
| Tessellation control | `0x80800000` |
| Tessellation evaluation | `0x80a00000` |

Fragment and compute share a base; the context records the owner
(`startup_fs_owner`) and reloads on a switch.

**Ray tracing.** A ray query lowers in step 1
(`vp_nir_lower_ray_tracing_to_rtu.c`) to the RTU's trace, wait, continue and
window-read instructions ([ray_tracing_architecture.md §2](ray_tracing_architecture.md)).
The ray is issued where the query is initialized; when that would hold more
traces open than `hw_rtu_trace_depth`, at the first proceed instead; when both
would, the shader is refused (`nested-trace`). Each query keeps its own state
and copies what it needs out of the hit window right after each wait. A trace
left open is drained when the query is re-initialized and at shader end. A
ray-tracing pipeline arrives as one compute shader built by lavapipe
(`lvp_compile_ray_tracing_pipeline_rtu`): stages split at their shader calls
into a dispatch loop, any-hit and intersection shaders inline in the candidate
loop. A recursive call graph is refused (`recursive-call`).

### 3.3 ③ Residency

`vp_screen_resident_addr` (`vp_screen.c`) gives each host allocation a device
address on its first device use, by one of two modes chosen per screen:

| Mode | How | Cost |
|---|---|---|
| Import | `vx_buffer_create(VX_MEM_IMPORT_HOST)` on the page-aligned host mapping; SimX and RTL simulation alias the device pages onto the host pages | no copy |
| Mirror | a device copy; host writes Gallium reports, every submit (mapped memory may change without a call) and every llvmpipe fallback mark 4 KiB pages dirty; a device read uploads dirty pages; a device write is read back when the operation ends | dirty pages moved |

`VORTEXPIPE_NO_IMPORT` forces mirror mode on a device that imports, which keeps
it tested. An import is dropped when its memory is freed or unmapped.

What can go stale is derived data: texture packs (the TEX unit's copy of a
texture in the layout it addresses, built on the device by `tex_pack_k`) and,
in mirror mode, the render pass's attachment planes. Every host write Gallium
reports and every device write to a resource's bytes marks its packs stale
(`vp_dirty_resource`). Render targets in imported memory are rendered in
place; in mirror mode a pass renders into device planes loaded once
(`vp_fb_ensure`) and written back at its end (`vp_fb_sync_out`).

Descriptors are relocated per launch: each descriptor the translator found
(`vp_scan_descriptors`, at most `VP_MAX_DESCS` = 256) has its pointer
rewritten to a device address in a copy of the descriptor blob. Only
descriptors the shader may write are read back in mirror mode. An
acceleration structure is encoded on the device when it is built
(`vp_encode_acceleration_structure` → `as_k`) into a driver region of its own
memory, which stays resident (`vp_as_resident`).

### 3.4 ④ Geometry batch

`vp_raster_draw` (`vp_raster.cpp`) records the draw as one command list. Each
launch drains before the next starts (the command processor's launch barrier,
[command_processor.md](command_processor.md)), so stages hand data through
device memory with no host round trip.

| Stage | Kernel | Role |
|---|---|---|
| Input assembly | `ia_k` (blob) | only with a restart index: finds the primitive runs and writes the primitive count to the device; with `cp_indirect`, a predicate on that count skips the rest of the batch when it is 0 |
| Vertex | the vertex variant | one thread per vertex; reads its index from the application's index buffer at the corner its topology gives; writes one record per vertex |
| Tessellation | control variant, evaluation variant, `tess_stitch_k` (blob) | the D3D11 reference tessellator in [`gfx_tess.h`](../../sw/common/gfx_tess.h), 16.16 fixed point, bit-identical to llvmpipe; a device scan places each patch's points and primitives |
| Geometry | geometry variant, `gs_post` | thread per (input primitive, invocation); a device scan orders the primitives when counts are not static |
| Task and mesh | `task_k`, `mesh_k` ([`gfx_mesh_k.h`](../../sw/gfx/gfx_mesh_k.h)) around the translated shaders, `mesh_launch_k`, `mesh_post_k` | persistent grids walk the workgroups; a mesh draw replaces the vertex stage |
| Front end | `setup_k` + `binning_k` (nine stages, or one `frontend_k` launch when one CTA suffices), or the geometry unit (`VX_DCR_GEOM_ARG`) | clip, cull and setup to `rast_prim_t`; bin into the tile buffer ([rasterizer §2–3](rasterizer_architecture.md)) |

Every stage after the vertex stage writes records in the vertex-record layout,
so setup and the fragment stage read them the same way. Large draws are split:
at most `PIPE_PASS_MAX_PRIMS` primitives per front-end pass, and geometry,
tessellation and mesh work in batches of 32 MiB (`VP_GS_BATCH_BYTES`,
`VP_TS_BATCH_BYTES`, `VP_MESH_WINDOW_BYTES`, `VP_TASK_CHUNK_BYTES`). Appendix
A.1 holds the stage details.

### 3.5 ⑤ Unit state

Before the first fragment launch the batch writes, from the captured state:

- **RASTER** (skipped under `sw_raster`): tile and primitive buffer addresses,
  tile count, `PBUF_STRIDE` = 220 (`VP_RAST_PRIM_STRIDE`), the render target as
  the draw-wide scissor, `SAMPLES`, and the fragment launch descriptor
  `FRAG_ENTRY` (the fragment variant's entry PC) and `FRAG_PARAM` (its arg
  block's device address). `OM_EARLYZ_SAFE` is set only for a draw the merger
  takes with a depth state that permits early-Z
  ([rasterizer §3.7](rasterizer_architecture.md#3-how-does-it-work)).
- **OM** (skipped under `sw_om`): per attachment, under `RT_SELECT`, address,
  pitch, format, write mask and blend; then depth, two-sided stencil, logic op,
  occlusion counting and the aperture geometry
  ([output_merger_architecture.md §2](output_merger_architecture.md)).
- **TEX** (for each texture the unit samples): the texture pack's address,
  size, format, filter, wrap, border and mip offsets
  ([texture_sampler_architecture.md §2.3](texture_sampler_architecture.md)).

DCR values are sticky, so every draw writes every register its units read.

### 3.6 ⑥ Submit

`vx_enqueue_draw` (libvortex) hands the batch to the command processor: one
doorbell, one completion. The command processor runs the batch's launches and
DCR writes in order, draining each launch before the next. Under `sw_raster` the fragment stage is instead an ordinary launch
in the same batch, one warp per 8×8-pixel tile, walking the primitives of the
tile in order.

### 3.7 ⑦ Fragment stage

RASTER launches a one-warp fragment CTA per wave of covered quads
([rasterizer §3.9](rasterizer_architecture.md#3-how-does-it-work)). The wrapper the translator
emits (`emit_fs_wrapper`, `vp_nir_to_llvm.c`) runs once per launch:

1. Read `FRAG_POS`, `FRAG_PID` and `FRAG_MASK` (CSRs) and load the primitive
   record by `pid`.
2. Recompute the edge values from the record's edge planes and interpolate the
   inputs (perspective, `noperspective`, flat, centroid or sample, per the
   [rasterizer's shader contract](rasterizer_architecture.md)).
3. Run `fs_main` on every lane; an uncovered lane is a helper for
   derivatives. `discard` and `demote` clear a per-lane live flag; that lane's
   stores and atomics are diverted.
4. Merge: inside a `vx_frag_order` wait/release bracket (primitive order),
   `vx_om_export` once per attachment, or the software merger
   (`gfx_om_fragment_sw` and variants) under `sw_om`. Texturing is `vx_tex`
   or `gfx_tex_sample_sw` under `sw_tex`.

### 3.8 ⑧ Completion

The host waits for the batch (`vx_queue_finish`). Every Gallium call that uses
the device finishes before it returns, so the device holds no cache line
across calls and host writes are visible to the next operation. In mirror mode
the pass's planes are written back when the pass ends. llvmpipe runs
asynchronously, so any call that hands it work sets `lp_pending`, and the next
device operation first waits for llvmpipe (`vp_cpu_sync`).

### A dispatch (not in the figure)

A `vkCmdDispatch` takes the same steps without ④, ⑤ and ⑦. `vp_launch_grid`
checks eligibility (one CTA per workgroup, no open host-counted query, a
translated kernel, a subgroup size equal to the warp width); `vp_launch`
(`vp_launch.c`) relocates descriptors, fills the arg block and submits with
`vx_enqueue_launch`. The command processor reads an indirect dispatch's
record and skips a zero grid; the host reads it only under the same conditions
as a memory render condition (§3.1). A
ray-tracing launch also gets device scratch, one slice per hardware thread
sized from the pipeline's stack size (`VP_ARG_SCRATCH`).

Transfers (clear, copy, blit, resolve, buffer ↔ image) run as blob kernels
(`clear_k`, `texel_copy_k`, `blit_k`, `msaa_resolve_k`) or DMA on device
addresses; a transfer between imported resources moves nothing through the
host.

**Decisions.**

- *Decorator over a new driver.* Inheriting llvmpipe gives the full Vulkan
  surface and a per-call fallback; a new driver would have to implement every
  Gallium hook before running anything. Patching only the hooks it serves
  beats a full decorator of about 140 forwarding thunks (Appendix B).
- *Software unit before llvmpipe.* A missing or unfit unit routes to its SIMT
  form, so the draw and its data stay on the device; llvmpipe is the last
  resort.
- *One batch per draw* ([§4.3](#43-one-batch-per-draw)).

---

## 4. How is it made fast and efficient?

No gate entry measures vortexpipe. The graphics performance entries
(`ci/testcases/sim_graphics.yaml`, e.g. `sim_graphics:draw3d-evilskull:rtlsim`)
run [`tests/graphics/gfx_draw3d`](../../tests/graphics/gfx_draw3d), which drives
the same units without the driver. Gains below are counts from the design;
`VORTEXPIPE_ATTRIB=1` measures them per context ([§4.9](#49-cost-model)).

### 4.1 Shader caches

- **Problem:** a first compile forks clang and `vxbin.py`, the largest host
  cost of a short run.
- **Mechanism:** ② keeps compiled variants on the shader object (8 vertex
  variants recycled round-robin; a fragment table of 8, 4 of them used without
  TEX_FMT) and a disk cache of `.vxbin` files. The disk key is a 64-bit FNV-1a
  hash of the whole toolchain command, the LLVM IR and the size and mtime of
  every link input (`vp_compile.c`), so a toolchain or library change never
  serves a stale binary.
- **Gain:** a variant hit costs no compile; a disk hit skips both processes,
  across processes.
- **Cost:** disk space; `VORTEXPIPE_NO_CACHE` bypasses it.

### 4.2 Import residency and dirty pages

- **Problem:** copying every host allocation to the device on every operation
  moves bytes the device does not need.
- **Mechanism:** ③ imports host memory into the device address space (no
  copy) when the device supports it. Otherwise a mirror tracks one dirty bit per
  4 KiB page and uploads only dirty pages; only descriptors the shader may write
  are read back. Render targets in imported memory are rendered in place; a
  mirror pass loads its planes once and writes them back at the pass end.
- **Gain:** import: no bytes copied; mirror: dirty pages up, written resources
  back, once per pass for attachments.
- **Cost:** mirror marks every range dirty after an llvmpipe fallback and at
  every submit for mapped memory.

### 4.3 One batch per draw

- **Problem:** a draw is several launches (input assembly, vertex, front end,
  fragment state); a host round trip per launch would serialize host and
  device at every stage.
- **Mechanism:** ④–⑥ record the draw as one command-processor list; stages hand
  off in device memory under the command processor's launch barrier
  ([command_processor.md](command_processor.md)).
- **Gain:** one doorbell and one wait per draw instead of one per launch
  (at least 11 with the nine-stage SIMT front end).
- **Cost:** the host waits for the batch; no host/device overlap across calls
  (§5).

### 4.4 Fewer front-end launches

- **Problem:** the SIMT front end is nine stages; a launch per stage drains the
  device between stages.
- **Mechanism:** ④ picks the cheapest front end: the
  [geometry unit](geometry_pipeline_architecture.md) when `has_geom` (one DCR
  write, no SIMT launch); else one `frontend_k` launch with barriers between
  stages when the pass fits one CTA, using a power-of-two thread count of at
  most one warp for small passes; else nine launches.
- **Gain:** 0 or 1 front-end launch instead of 9.
- **Cost:** the fused kernel's stages share one CTA's threads.

### 4.5 Fast paths in the geometry stages

| case | shortcut | saved |
|---|---|---|
| no restart index | the host's closed-form primitive count; no `ia_k` | the 1–3 input-assembly launches |
| restart index, ≤ `VP_IA_ONE_CTA` = 32 positions per thread | COUNT, SCAN and EMIT as one launch | 2 launches |
| geometry shader with static counts | primitive `k` of thread `g` at list entry `g·S + k` | the three-launch scan and `gs_post` |
| tessellation with constant levels | the host processes the levels once and sizes batches from the known counts | the per-patch level epilogue |
| `cp_indirect` | the command processor reads predicates, indirect dispatch records and scan totals | a host read-back and wait (12 bytes for a tessellation batch) |

### 4.6 Bind-time state encoding

- **Problem:** translating Gallium state into DCR values on every draw repeats
  the same work.
- **Mechanism:** the context encodes depth/stencil, blend, sampler and
  rasterizer state into Vortex DCR values when the state object is created
  (`vp_create_dsa_state`, `vp_create_blend_state`); ⑤ copies them into the
  batch.
- **Gain:** no per-draw encoding; not measured.
- **Cost:** every draw still writes every register its units read, since DCRs
  are sticky.

### 4.7 Cached texture packs

- **Problem:** the TEX unit reads a packed chain, not the application's layout;
  packing per draw would repeat a device pass for every texture.
- **Mechanism:** a pack, built on the device by `tex_pack_k`, is cached under
  the resource and its formats and rebuilt only once a host or device write
  marks it stale (`vp_dirty_resource`).
- **Gain:** one pack per texture change, not per draw.
- **Cost:** the pack's device memory beside the texture.

### 4.8 Unit routing before fallback

A missing or unfit unit compiles its SIMT form into the variant, so the draw
and its data stay on the device (§3, decisions). The alternative moves every
attachment and buffer back to the host ([Appendix B](#b-rejected-alternatives)).

### 4.9 Cost model

| Cost | Size |
|---|---|
| First use of a variant | one clang and one `vxbin.py` process, or a disk-cache hit (`VORTEXPIPE_CACHE_DIR`, else `$XDG_CACHE_HOME/vortexpipe`, else `~/.cache/vortexpipe`) |
| Per draw | one batch, one doorbell, one wait |
| Residency | import: none; mirror: dirty 4 KiB pages up, written pages back |
| Variant storage | §4.1 |

`VORTEXPIPE_ATTRIB=1` prints, per context: device/total launches and draws,
bytes uploaded, read back and converted on the host, queue finishes, plane
syncs, host reads of device-written words, and llvmpipe executions by reason.

---

## 5. What are its limits?

Work runs on llvmpipe (or is dropped under STRICT) for these reasons
(`enum vp_cpu_reason`, `vp_private.h`; the name is what
`VORTEXPIPE_ATTRIB` prints):

| Reason | When |
|---|---|
| `no-device` | no Vortex device opened |
| `no-kernel` | the shader did not translate, or its fragment variant table is full |
| `topology` | a topology outside §3.1 |
| `indirect` | an indirect buffer the host cannot map |
| `sample-count` | samples other than 1 or 4 |
| `open-query` | a query type the device does not count is open |
| `vertex-input`, `index-upload` | vertex or index data the device fetch cannot describe |
| `framebuffer`, `no-fragment-shader` | an unusable attachment; no fragment shader |
| `raster-unit` | no fragment path for this draw (`VORTEXPIPE_SW_RASTER`, or a unit absent with no software variant) |
| `texture-format` | a format the device cannot sample (pure-integer formats beyond what it decodes) |
| `device-error` | an upload, residency or launch failed |
| `workgroup-size` | a workgroup larger than one CTA |
| `copy`, `clear`, `blit`, `query-result` | a transfer or query write outside the device kernels |
| `mesh-draw`, `geometry-shader`, `tessellation` | a stage the device kernels cannot run, or a batch over its budget |
| `transform-feedback` | a capture layout the vertex kernel cannot carry, or geometry capture after tessellation |
| `sparse-image` | a sparse storage image reached through a run-time-indexed descriptor |
| `nested-trace`, `recursive-call` | more ray traces open than the trace depth; a recursive call graph |
| `forced` | `VORTEXPIPE_FORCE_LLVMPIPE` |

Other limits:

- The driver compiles kernels with `-march=rv32imaf` or `rv64imafd` (§3.2), the
  F and D extensions with f registers, but the device FPU is Zfinx
  ([floating_point_unit.md](floating_point_unit.md)): its FP loads, stores and
  moves are illegal instructions there, and its FP operations would name x
  registers. Shaders that use floating point do not run correctly on the device
  until the driver compiles for `rv32ima_zfinx` (`rv64ima_zdinx`) with the
  `ilp32` (`lp64`) ABI and links matching libraries. This is an open item.
- A compute shader that requires a subgroup size other than the warp width
  runs on llvmpipe; if llvmpipe cannot run that width either (lavapipe's
  acceleration-structure build kernels on a narrow device), the dispatch is
  dropped with an error.
- Descriptors: 256 per shader; 4 raw shader-buffer slots; 32 vertex
  attributes; 8 attachments.
- Every device operation is synchronous; there is no overlap between host
  recording and device execution.
- Sparse resources need host import (only the simulators follow host page
  remaps) or a device MMU (Appendix A.3).
- Unit capacity limits (texture size, formats, merger aperture) are the units'
  own: see each hardware doc's §5.

---

## 6. How is it checked and configured?

**Tests.** `tests/vulkan/` holds about 180 Vulkan apps, run under the lavapipe
ICD with `GALLIUM_DRIVER=vortexpipe` ([`common.mk`](../../tests/vulkan/common.mk))
by [`ci/testcases/vulkan.yaml`](../../ci/testcases/vulkan.yaml) (SimX, XLEN 32
and 64) and `vulkan_long.yaml`. Each test checks its output itself. The
harness runs with STRICT on by default and fails on any `MESA: error` line or a
device name without `vortex`. Per-test switches pin where work ran:
`NO_IMPORT=1` (mirror mode), `FF_OM` / `FF_RASTER` (no software variant may be
compiled), `EXPECT_ATTRIB` / `EXPECT_CPU` (device placement and llvmpipe
reasons), `FORCE_LLVMPIPE` (the fallback itself).

**Oracle.** llvmpipe: a test run with STRICT off and `FORCE_LLVMPIPE` computes
the same result on the CPU.

**Known-bad controls** (each must make its test fail):
`VORTEXPIPE_TEX_DESC_BAD`, `VORTEXPIPE_TEX_ANISO_FAULT`,
`VORTEXPIPE_DBG_IGNORE_GEOM_CAP`, `VORTEXPIPE_IGNORE_TEX_FMT`,
`VORTEXPIPE_IGNORE_TEX_BPTC`, `VORTEXPIPE_DBG_DIVERGENT_EXPORT`,
`VORTEXPIPE_DBG_IGNORE_RTU_CAP` (read by lavapipe).

**Knobs** (environment variables):

| Knob | Default | Effect |
|---|---|---|
| `GALLIUM_DRIVER` | — | `vortexpipe` selects the driver |
| `MESA_VORTEX_STRICT` | off | drop fallback work instead of running it on llvmpipe |
| `MESA_VORTEX_XLEN` | 32 | 64 compiles rv64 kernels |
| `VORTEX_HOME`, `VORTEX_TOOLDIR`, `VORTEX_BUILD` | build-time paths | Vortex tree, toolchain and build used by the compiler |
| `VORTEXPIPE_CACHE_DIR`, `VORTEXPIPE_NO_CACHE` | `~/.cache/vortexpipe`, off | kernel cache location; bypass it |
| `VORTEXPIPE_KEEP_TMP` | off | keep the compile directory |
| `VORTEXPIPE_FORCE_LLVMPIPE` | — | `launch`, `draw` or `all` to llvmpipe (reason `forced`) |
| `VORTEXPIPE_FORCE_SW` | — | `tex`, `om`, `raster` or `all` to their software form |
| `VORTEXPIPE_SW_RASTER` | off | every draw to llvmpipe |
| `VORTEXPIPE_NO_IMPORT` | off | mirror residency |
| `VORTEXPIPE_NO_GEOM` | off | SIMT setup and binning on a device with the geometry unit |
| `VORTEXPIPE_NO_TEX_FMT`, `VORTEXPIPE_NO_TEX_DESC` | off | ignore those TEX extensions |
| `VORTEXPIPE_TEX_DESC` | on | `0`: no descriptor-mode sampling in compute and vertex stages |
| `VORTEXPIPE_TEX_DESC_EXPLICIT` | 0 | descriptor layout selection (test control) |
| `VORTEXPIPE_TEX_ANISO` | `a_lazy` | anisotropic filter form: `sw`, `a`, `a_lazy` |
| `VORTEXPIPE_CAPS_MASK`, `VORTEXPIPE_CAPS_FORCE` | — | clear or set caps (`tex`, `raster`, `om`, `rtu`, `zacas`, `amo64`, `om_srgb`, `cp_indirect`) |
| `VORTEXPIPE_TS_BATCH_BYTES`, `VORTEXPIPE_BYTECOUNT_BOUND` | 32 MiB, 3072 | smaller tessellation batches; smaller byte-count bound (tests) |
| `VORTEXPIPE_ATTRIB` | off | placement and traffic counters ([§4.9](#49-cost-model)) |
| `VORTEXPIPE_IA_REUSE` | off | print vertex-reuse statistics |
| `VORTEXPIPE_DEBUG`, `_DEBUG_NIR`, `_DEBUG_IR` | off | log; dump NIR; dump LLVM IR |

---

## Appendix

### A.1 Geometry stages

- **Input assembly.** `gfx_ia_t`
  ([`gfx_frontend_abi.h`](../../sw/common/gfx_frontend_abi.h)) describes the
  index buffer in place (u8/u16/u32), topology, provoking vertex and restart
  index. With a restart index, `ia_k` runs COUNT, SCAN and EMIT (one launch
  for draws of at most `VP_IA_ONE_CTA` = 32 positions per thread) and writes
  each primitive's last position and the count to `gfx_ia_t::prims`. The
  host's closed-form count only sizes launches.
- **Geometry.** Thread `g` runs invocation `g % N` of input primitive
  `g / N`, so thread order is the specification's output order. With static
  counts (`nir_gs_count_vertices_and_primitives`) primitive `k` of thread `g`
  is list entry `g·S + k`; otherwise a three-launch device scan (`scan_k`) and
  `gs_post` compact the per-thread lists. Strips become lists at emit time.
- **Tessellation.** A control-stage CTA is one warp of whole patches; its
  epilogue processes the levels into a `gfx_tess_patch_t`. With constant
  levels the host does that once. Otherwise `scan_k` gives each patch its
  first point, primitive and stitch unit; when the batch fits, the command
  processor sizes the evaluation and stitch grids from the scan's totals
  (indirect launch), else the batch is cut for a 12-byte read-back.
  `tess_stitch_k` writes the triangles or isolines in the reference order.
- **Task and mesh.** Each stage kernel is a fixed grid of CTAs walking
  workgroups up to a count in device memory, so no zero-size grid reaches
  the dispatcher. Task payloads go to device memory; a scan gives each task
  its first mesh workgroup. Mesh output uses fixed slots per workgroup; with
  run-time counts or culling, a CTA scan and `mesh_post_k` compact live
  primitives in order. A mesh-only indirect draw is read on the device by
  `mesh_launch_k`.
- **Transform feedback and queries.** Captured by the last vertex-processing
  stage per stream, a primitive written only where every buffer of the stream
  has room; filled sizes and counters are committed on the device
  (`gfx_xfb_desc_t`). Pipeline statistics are counted on the device into the
  context's query block, or added on the host when known statically.

### A.2 Layered and multiview rendering

A vertex shader writing `gl_Layer` draws every layer in one pass. On the
merger the layers stack as one tall target, row `y + L · rows`
(`GFX_FS_ARG_LAYER_ROWS`), which needs every attachment to step a layer by
the same whole number of rows and the stack to fit 2^15 rows; otherwise the
draw merges in software. Early-Z is off for a layered draw. A multiview pass
draws once per view with each attachment's base moved to that view's layer.

### A.3 Sparse resources

llvmpipe reserves a sparse resource's virtual range and implements a bind as
a `MAP_FIXED` remap. With import, the screen imports the reservation, so the
device follows every remap with no device work; a texture also gets a
residency bitmap (one bit per 64 KiB tile). Every device path addresses tiles
through [`gfx_sparse.h`](../../sw/common/gfx_sparse.h). Sparse textures are
sampled by the software sampler; a sparse attachment wider than one tile
merges in software. `device_sparse_binding` is reported only when the device
imports host memory. On a device with an MMU (`sparse_vm`), each sparse
resource gets a device reservation instead, bound with `vx_buffer_bind`;
unbound pages read 0. Fixed-function units issue physical addresses, so they
never receive a sparse reservation.

### B. Rejected alternatives

| Alternative | Reason |
|---|---|
| Fork llvmpipe's SoA code generator (about 238 KB) | too large to own |
| NIR → SPIR-V → `llvm-spirv` → LLVM | `llvm-spirv` rejects Vulkan SPIR-V |
| A full decorator (about 140 forwarding thunks) | patching the hooks of a screen it created gives the same result with a small, auditable override set |
| In-process LLVM instead of forking clang | ties the driver to one LLVM build; the disk cache removes the repeat cost |
| Re-tiling an oversized workgroup into smaller CTAs | NIR folds the compile-time workgroup size into `gl_GlobalInvocationID`, so a smaller block addresses memory outside its dispatch |
| Run the whole draw on llvmpipe when a unit is missing | moves every attachment and buffer back to the host; the software unit keeps the draw on the device |
