# Graphics Software Stack

**Scope.** The software hub for Vortex graphics: the layers that carry a Vulkan
draw from the application to the device, where each layer's source lives, and
the contracts between layers. It spans two repositories: the Mesa fork
[vortexgpgpu/mesa](https://github.com/vortexgpgpu/mesa) (branch `vortex_3.1`,
the vortexpipe driver) and this tree (runtime [`sw/runtime/`](../../sw/runtime/),
device kernels [`sw/gfx/`](../../sw/gfx/), ABIs [`sw/common/`](../../sw/common/),
intrinsics [`sw/kernel/include/`](../../sw/kernel/include/), SimX models
[`sim/simx/`](../../sim/simx/), RTL [`hw/rtl/`](../../hw/rtl/), tests). Each
layer's internals belong to its own document:

| Document | Owns |
|---|---|
| [vortexpipe_architecture.md](vortexpipe_architecture.md) | the driver: decorator, compiler, residency, draw and dispatch paths, fallback |
| [graphics_hardware_stack.md](graphics_hardware_stack.md) | the hardware hub: ISA, DCR map, fixed-function pipeline |
| [geometry_pipeline_architecture.md](geometry_pipeline_architecture.md) | the geometry front end unit (GEOM) |
| [rasterizer_architecture.md](rasterizer_architecture.md) | RASTER, the primitive and tile buffers, the on-device setup and binning kernels |
| [texture_sampler_architecture.md](texture_sampler_architecture.md) | TEX |
| [output_merger_architecture.md](output_merger_architecture.md) | OM |
| [ray_tracing_architecture.md](ray_tracing_architecture.md) | the RTU and its BVH format |
| [command_processor.md](command_processor.md) | the command processor that runs a draw batch |
| [cta_dispatch_architecture.md](cta_dispatch_architecture.md) | CTA launch, including fragment launches |

![One draw through the stack, vkCmdDraw to completion](../assets/img/gfx_render_flow.svg)

---

## 1. What does it do, and why does it exist?

The stack runs Vulkan applications on Vortex. Mesa's lavapipe front end and
the vortexpipe driver turn Vulkan into device work; the Vortex runtime submits
it; device kernels and fixed-function units execute it. Between submit and
completion a draw touches no host code: every stage hands off in device
memory.

| Term | Meaning |
|---|---|
| SDK boundary | Mesa consumes this tree as an SDK, one way: headers and `libvortex.so` from the install (`$VORTEX_PATH`), kernel sources and the toolchain from the source tree (`$VORTEX_HOME`, `$VORTEX_TOOLDIR`). Nothing in this tree depends on Mesa. |
| Backend boundary | The runtime runs the same kernels on SimX, RTL simulation or an FPGA, chosen at run time by `VORTEX_DRIVER`. |
| Front-end kernels | The driver's own device kernels in [`sw/gfx/`](../../sw/gfx/): setup, binning, input assembly, scans, tessellation stitch, mesh post-pass, clear, copy, blit, resolve, texture pack, acceleration-structure encode. Mesa builds them into an embedded blob from these sources; tests in this tree compile the same files. |
| Software units | `libgfx_sw` ([`gfx_sw_abi.cpp`](../../sw/gfx/gfx_sw_abi.cpp), [`gfx_sw.h`](../../sw/common/gfx_sw.h)): SIMT forms of RASTER, TEX and OM that a fragment shader links when a unit is absent or cannot take the draw's state. |
| Oracles | llvmpipe for the driver (a fallback draw computes the same image on the CPU); the reference model [`gfx_ff_model.cpp`](../../sw/common/gfx_ff_model.cpp) and the host binner `graphics::Binning` for the units and kernels. |

---

## 2. How do you use it?

### 2.1 Where the source lives

**Mesa fork**, `src/gallium/drivers/vortexpipe/`:

| File | Contains |
|---|---|
| `vp_screen.c` | device open, caps, NIR finalize (ray-query lowering), residency table |
| `vp_context.c` | the replaced Gallium hooks: state capture, draw and dispatch entry, fallback, transfers, queries |
| `vp_raster.cpp`, `vp_raster.h` | the draw batch |
| `vp_launch.c`, `vp_launch.h` | dispatch launch and descriptor relocation |
| `vp_nir_to_llvm.c`, `vp_nir_to_llvm.h` | NIR to LLVM IR; the arg-block contract |
| `vp_nir_lower_ray_tracing_to_rtu.c` | ray queries to RTU instructions |
| `vp_compile.c`, `vp_compile.h` | LLVM IR to `.vxbin`; kernel cache; link bases |
| `vp_private.h`, `vp_public.h` | driver structures; screen entry point |
| `vp_gfx_frontend.c`, `kernels/gfx_frontend/` | the embedded front-end blob and its build recipe |

lavapipe changes for vortexpipe sit in `src/gallium/frontends/lavapipe/`
(feature trimming in `lvp_device.c`, the ray-tracing pipeline as one compute
shader, the device acceleration-structure encode hook).

**This tree:**

| Path | Contains |
|---|---|
| [`sw/runtime/`](../../sw/runtime/) | `libvortex.so`: the `vortex2.h` API (device, memory, queues, `vx_enqueue_draw`); [`graphics.h`](../../sw/runtime/include/graphics.h) (`FrontEndPool`, `program_raster/om/tex`, host `Binning`) for native graphics tests; [`raytrace.h`](../../sw/runtime/include/raytrace.h) (host BVH builder) |
| [`sw/gfx/`](../../sw/gfx/) | front-end kernels (`gfx_*_k.h`), the software units (`gfx_sw_abi.cpp`, [`libgfx_sw.mk`](../../sw/gfx/libgfx_sw.mk)), tessellator and image helper ABIs |
| [`sw/common/`](../../sw/common/) | ABIs shared by host, kernels, SimX and RTL tests (§2.2); setup math ([`gfx_setup.h`](../../sw/common/gfx_setup.h)); software raster, texture and merge code ([`gfx_sw.h`](../../sw/common/gfx_sw.h), [`gfx_frag_rast.h`](../../sw/common/gfx_frag_rast.h), [`gfx_frag_tex.h`](../../sw/common/gfx_frag_tex.h)); the tessellator ([`gfx_tess.h`](../../sw/common/gfx_tess.h)); the reference model |
| [`sw/kernel/include/`](../../sw/kernel/include/) | [`vx_graphics.h`](../../sw/kernel/include/vx_graphics.h) (`vx_tex`, `vx_tex_cmp`, `vx_om_export`, `vx_frag_order_*`, fragment CSR readers), [`vx_raytrace.h`](../../sw/kernel/include/vx_raytrace.h) |
| [`sim/simx/`](../../sim/simx/) | `raster/` (with `raster_geom`, `frag_order`), `tex/`, `om/`, `rtu/` |
| [`hw/rtl/`](../../hw/rtl/) | `raster/` (with the GEOM stages), `tex/`, `om/`, `rtu/`, [`VX_graphics.sv`](../../hw/rtl/VX_graphics.sv) |
| [`tests/`](../../tests/) | §6 |

### 2.2 Cross-layer contracts

Each structure has one home; every layer includes it from there.

| Contract | Header | Producer → consumer |
|---|---|---|
| Graphics instructions and fragment CSRs | [`vx_graphics.h`](../../sw/kernel/include/vx_graphics.h) | translator and kernels → cores, units |
| CSR, DCR and window numbers | [`VX_types.toml`](../../VX_types.toml) → `sw/VX_types.h`, `hw/VX_types.vh` | every layer |
| Primitive, tile and bin buffers (`rast_prim_t`, `rast_bin_header_t`) | [`vx_gfx_abi.h`](../../sw/common/vx_gfx_abi.h) | setup and binning kernels, GEOM → RASTER, fragment shader |
| Front-end pass (`pipe_arg_t`, `gfx_ia_t`, `PIPE_STAGE_*`) | [`gfx_frontend_abi.h`](../../sw/common/gfx_frontend_abi.h) | vortexpipe, `FrontEndPool` → front-end kernels, GEOM |
| Fragment arg block (`GFX_FS_ARG_*`, `GFX_OM_MAX_RT`) | [`gfx_fs_desc_abi.h`](../../sw/common/gfx_fs_desc_abi.h) | vortexpipe → fragment wrapper |
| Software unit state (`gfx_sw_texstate_t`, `gfx_sw_omstate_t`) | [`gfx_sw_abi.h`](../../sw/common/gfx_sw_abi.h) | vortexpipe → `libgfx_sw` |
| Texture descriptor | [`gfx_tex_desc.h`](../../sw/common/gfx_tex_desc.h) | vortexpipe → TEX descriptor mode, software sampler |
| Mesh workgroup (`gfx_mesh_wg_t`) | [`gfx_mesh_abi.h`](../../sw/common/gfx_mesh_abi.h) | vortexpipe → `task_k`, `mesh_k` |
| Sparse tile addressing | [`gfx_sparse.h`](../../sw/common/gfx_sparse.h) | every sparse path |
| Kernel arg block (`VP_ARG_*`) | `vp_nir_to_llvm.h` (Mesa) | launcher → translated kernels; private to the driver |

### 2.3 Boundaries

![Graphics software stack: layers, repositories and boundaries](../assets/img/gfx_software_stack.svg)

- **SDK, one way.** Mesa reads this tree; this tree never reads Mesa. The
  front-end kernel sources stay here so SimX tests and the driver compile the
  same files. A change to an ABI header above changes both sides together.
- **Driver and hardware.** The driver reaches the units only through
  `vortex2.h` calls, DCR writes in a command list, and the instructions in
  `vx_graphics.h`. Unit internals are invisible to it.
- **Backends.** Kernels and the command list are the same on SimX, RTL and
  FPGA; only `VORTEX_DRIVER` changes.
- **Toolchain.** The CI toolchain (`TOOLCHAIN_REV`) ships a prebuilt Mesa
  ([`ci/mesa_install.sh.in`](../../ci/mesa_install.sh.in),
  [`ci/toolchain_prebuilt.sh.in`](../../ci/toolchain_prebuilt.sh.in)); tests run
  the installed driver.

---

## 3. How does it work?

The figure at the top shows one draw from `vkCmdDraw` to completion across the
Mesa fork, the runtime and the device, with the Gallium, SDK and backend
boundaries it crosses; the steps below walk it.

### 3.1 ① Record

lavapipe records Vulkan commands and replays them at submit as Gallium calls:
state objects, then `draw_vbo`. Shaders arrive as NIR. lavapipe advertises its
Vulkan surface minus the features a vortexpipe device cannot run
([vortexpipe §2.1](vortexpipe_architecture.md)).

### 3.2 ② Drive

vortexpipe checks whether the device can take the draw, else hands it to
llvmpipe with a reason. It compiles each new shader variant with the Vortex
toolchain (clang, `vxbin.py`) and gives every buffer, image and attachment a
device address, by importing the host allocation or mirroring it
([vortexpipe §3.1–3.3](vortexpipe_architecture.md)).

### 3.3 ③ Build

The draw becomes one command list: vertex-stage launches, front-end kernel
launches (or the GEOM DCR), then RASTER, OM and TEX DCR writes and the fragment
launch descriptor ([vortexpipe §3.4–3.5](vortexpipe_architecture.md)).

### 3.4 ④ Submit

`vx_enqueue_draw` (`vortex2.h`) submits the list with one doorbell; the
backend's command processor runs it in order and drains each launch before the
next ([command_processor.md](command_processor.md)).

### 3.5 ⑤ Geometry

The SIMT cores run the vertex variant and the front-end kernels from
[`sw/gfx/`](../../sw/gfx/), writing vertex records, `rast_prim_t` records and
tile bins to device memory ([rasterizer §3](rasterizer_architecture.md)). On a
device with GEOM, the unit replaces setup and binning
([geometry_pipeline_architecture.md](geometry_pipeline_architecture.md)).

### 3.6 ⑥ Fragments

RASTER walks the bins and launches a one-warp fragment CTA per wave of covered
quads ([graphics_hardware_stack.md §3.4](graphics_hardware_stack.md)). The
fragment shader samples with `vx_tex` and exports with `vx_om_export`; OM tests,
blends and writes the attachments. A unit routed to software is a call into
`libgfx_sw` in the same shader.

### 3.7 ⑦ Complete

The batch completes and vortexpipe returns to lavapipe. Attachments are
written in place (imported memory) or copied back when the pass ends
(mirrored). The application then reads or presents the image.

A dispatch takes ①, ②, ④ and ⑦ with a single launch in place of ③, ⑤
and ⑥ ([vortexpipe §3, a dispatch](vortexpipe_architecture.md#3-how-does-it-work)).

**Decisions.**

- *Front end on the device.* Setup and binning run as device kernels (or
  GEOM), so the host never reads transformed geometry. The host binner
  `graphics::Binning` stays as a test oracle only.
- *Software units on the device.* A missing or unfit unit costs a SIMT
  function, not a trip to the host.
- *Kernels in the SDK.* One copy of each kernel source; the driver embeds a
  build of it.

---

## 4. How is it made fast and efficient?

### 4.1 Optimizations inside the layers

The driver's host-side optimizations (shader caches, import residency and
dirty pages, one batch per draw, fewer front-end launches, geometry fast paths,
bind-time state, cached texture packs) are in
[vortexpipe §4](vortexpipe_architecture.md#4-how-is-it-made-fast-and-efficient);
each unit's are in its hardware doc, §4, indexed in
[graphics_hardware_stack.md §4.1](graphics_hardware_stack.md#41-optimizations-inside-the-units).

### 4.2 A draw stays on the device

- **Problem:** a host step in the middle of a draw (setup, binning, a missing
  unit) means a device-to-host read, host work and a host-to-device write per
  draw.
- **Mechanism:** setup and binning run as device kernels or on GEOM, and a
  missing or unfit unit runs as `libgfx_sw` code in the same shader (the §3
  decisions). Between submit and completion the draw touches no host code.
- **Gain:** no host read of transformed vertices and no host write of bins per
  draw; a software unit costs SIMT cycles, not a host trip. Not measured: no
  gate runs the driver.
- **Cost:** front-end kernels and software units run on the SIMT cores the
  shaders need.

### 4.3 Performance model

Measured numbers are kept in gate baselines, not here:

| Gate | Entries |
|---|---|
| Performance ([`ci/baselines/perf/graphics.json`](../../ci/baselines/perf/graphics.json)) | `graphics:perf_gate-{draw3d,raster,tex,om}-{nt4,nt16}:rtlsim`, `graphics:perf_gate-draw3d-mc:rtlsim` |
| Performance ([`ci/baselines/perf/raytracing.json`](../../ci/baselines/perf/raytracing.json)) | `raytracing:perf_gate-rt_raycast-{nt4,nt16,mc}:rtlsim` |
| Synthesis (`ci/baselines/synthesis/{beacon,beacon_asic,xilinx,yosys}/graphics.json`) | `geom`, `om`, `raster`, `rtu`, `tex`; also `gfx`, `gfxvm` in `xilinx` and `yosys` |

These entries run native test apps; no gate measures the Vulkan driver. Its
host costs are in [vortexpipe §4.9](vortexpipe_architecture.md#49-cost-model).

---

## 5. What are its limits?

- Vulkan coverage on the device is what vortexpipe runs; the rest runs on
  llvmpipe, with the reasons in [vortexpipe §5](vortexpipe_architecture.md).
- Every device operation is synchronous: the host does not record while the
  device runs.
- One Vortex device per process.
- Unit limits (formats, sizes, samples) are in each hardware document's §5 and
  [graphics_hardware_stack.md §5](graphics_hardware_stack.md).

---

## 6. How is it checked and configured?

| Suite | Checks | CI cases |
|---|---|---|
| [`tests/vulkan/`](../../tests/vulkan/) | about 180 Vulkan apps through lavapipe and vortexpipe; STRICT on, so any CPU fallback fails | [`vulkan.yaml`](../../ci/testcases/vulkan.yaml), `vulkan_long.yaml` |
| [`tests/graphics/`](../../tests/graphics/) | native apps on the units and front end, compared with reference images (`gfx_draw3d`, `gfx_raster`, `gfx_tex`, `gfx_om`, `gfx_pipeline_*`, ...) | [`graphics.yaml`](../../ci/testcases/graphics.yaml), `graphics_parity.yaml` |
| [`tests/regression/`](../../tests/regression/) `gfx_*_kernel` | setup, binning, pipeline and tessellator kernels against host references | `graphics.yaml` |
| [`tests/unittest/`](../../tests/unittest/) `gfx_*` | host units: binning, MSAA, MRT merge, software raster and sampler, texture formats, depth plane | `graphics.yaml` |
| [`tests/raytracing/`](../../tests/raytracing/) | native RTU tests (`rt_smoke_*`, `rt_raycast`, ...) | [`raytracing.yaml`](../../ci/testcases/raytracing.yaml) |

| Knob | Where | Effect |
|---|---|---|
| `VX_CFG_EXT_{RASTER,TEX,OM,GEOM,RTU}_ENABLE`, `VX_CFG_EXT_TEX_FMT_ENABLE` (TEX brings descriptor mode), `VX_CFG_EXT_OM_SRGB_ENABLE`, `VX_CFG_TEX_FMT_BPTC_ENABLE` | hardware build ([configuration_reference.md](../configuration_reference.md)) | which units and extensions the device reports |
| `VORTEX_DRIVER` | runtime | backend: `simx`, `rtlsim`, `xrt`, `opae`, and others under [`sw/runtime/`](../../sw/runtime/) |
| `GALLIUM_DRIVER=vortexpipe` | lavapipe | selects the driver |
| `MESA_VORTEX_STRICT`, `MESA_VORTEX_XLEN`, `VORTEXPIPE_*` | vortexpipe | [vortexpipe §6](vortexpipe_architecture.md) |

---

## Appendix

### A. Rejected alternatives

| Alternative | Reason |
|---|---|
| Host setup and binning (`graphics::Binning` in the draw path) | a host read of transformed vertices and a host write of the bins per draw; kept as the test oracle |
| A copy of the front-end kernel sources in Mesa | two copies drift; the SimX tests would no longer cover what the driver runs |
| Falling back to llvmpipe when a unit is missing | moves the draw and its data off the device; the software units keep it there |
