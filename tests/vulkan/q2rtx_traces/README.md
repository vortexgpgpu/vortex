# Quake II RTX traces on Vortex (recipe only)

This directory holds the scripts and patches that regenerate the Quake II RTX (Q2RTX) GFXReconstruct traces. It also
replays them on lavapipe and on vortexpipe + SimX and compares the frames pixel by pixel.

**Content rules.** Traces, game data, screenshots and any other images derived from the game must never be committed
here or uploaded anywhere. The game data is under its own licence; fetch it yourself with `fetch_build.sh`.

**Not a CI test.** This directory has no Makefile and is not in the `TESTS` list of `tests/vulkan/Makefile`.
Neither `make -C tests/vulkan` nor any `ci/testcases` entry builds or runs it. One frame takes SimX one to two hours.

## Pinned inputs
| input | pin |
|---|---|
| Q2RTX source | github.com/NVIDIA/Q2RTX tag `v1.8.1`, commit `2ab526ae` |
| Q2RTX release data | `q2rtx-1.8.1-linux.tar.gz`, sha256 `31dfd0a924366272161d3e1ff728e8f1ae8304142e3ce954d0fa73d9ff5b7562`; its `pak0.pak` holds the free demo maps `demo1`..`demo3` |
| GFXReconstruct | github.com/LunarG/gfxreconstruct tag `vulkan-sdk-1.4.328.1`, commit `614fbd3` |
| xcb-util-keysyms | 0.4.0 header, sha256 `0ef8490ff1dede52b7de533158547f8b454b241aa3e4dcca369507f66f216dd9` |
| Mesa | a vortexpipe tree with the three Q2RTX fixes below (they are on `hw-integ-m4`) |

## Files
| file | what it does |
|---|---|
| `fetch_build.sh <workdir>` | clones, patches and builds Q2RTX and GFXReconstruct; downloads and checksums the release data; sets up the run directory |
| `mesa_gen_x11.sh` | builds Mesa (lavapipe + vortexpipe) with X11 WSI, which Q2RTX needs for recording |
| `env.sh` | environment shared by the capture and replay scripts (variables listed at its top) |
| `cap.sh`, `cap_one.sh`, `make_traces.sh` | record the six traces on lavapipe under a private Xvfb |
| `xrun.sh` | runs a command on a private Xvfb |
| `rep.sh` | replays one trace offscreen on `lvp` or `vp` and writes one PNG per frame plus wall-clock stamps |
| `compare.py` | exact per-pixel comparison, with lavapipe's own filter-sensitivity mask |
| `build_shader.sh` | rebuilds one Q2RTX shader for `gfxrecon-replay --replace-shaders` (shader ID table inside) |
| `q2rtx_local.patch` | applied to the recorded build (see Patches) |
| `gfxr_local.patch` | applied to GFXReconstruct (see Patches) |
| `q2rtx_tonecurve_barrier.patch`, `q2rtx_taau_exact_bilinear.patch`, `q2rtx_post_exact_bilinear.patch` | evidence patches, used only through `--replace-shaders`; not in the traces |

## Steps
Run every build and replay inside your memory-capped cgroup, with `nice` and `-j4`, on a shared host.

1. **Fetch and build.** Run `fetch_build.sh $Q2W`. If the host has no X11/xcb development files, set `Q2_X11=<prefix>`.
2. **Build Mesa.** Run `mesa_gen_x11.sh <mesa-tree> <vx-tree> <build-dir> <prefix> <tooldir>`.
   - `<vx-tree>` needs `build_vkf` (installed) and `build64`, as the vx snapshot scripts make them.
   - The install prefix becomes `MESA_PREFIX`.
3. **Set the environment.** Export `Q2W`, `MESA_PREFIX`, `VORTEX_HOME`, `VORTEX_BUILD` and `VORTEX_TOOLDIR`.
   - lavapipe needs these too, because `libvulkan_lvp.so` links `libvortex.so`.
   - `VORTEX_BUILD` is the SimX runtime dir, for example `build_vkrhf4`.
4. **Record.** Run `make_traces.sh <tracedir>`.
   - This records six traces (maps demo1..3, each with the denoiser off and on), frames 60-62 each, about 285-305 MB per trace.
   - Settings: 320x240, `ray_tracing_api query`, `s_enable 0`, `fixedtime 100`, `cheats 1`, `in_grab 0`, `sensitivity 0`.
   - OFF adds `flt_enable 0` and `flt_taa 0`.
   - Two lavapipe replays of the same trace are byte-identical.
   - Two recordings are not: the loading frames vary, so a new recording shows a different view at frame 60.
   - Verdicts therefore belong to one set of trace files. Keep them, with the `trace.sha256` that `cap_one.sh` writes.
5. **Replay.** Run `rep.sh lvp|vp <trace> <outdir> <timeout-s> -m rebind`.
   - `-m rebind` is required. The default allocator claims the opaque capture addresses and skips buffer-device-address and acceleration-structure address replacement, which crashes these cross-process replays.
   - Screenshots `shot_frame_1..3.png` are trace frames 60..62.
6. **Compare.** Run `compare.py <lvp-out> <vp-out> [<lvpF-out>]`.
   - `<lvpF-out>` is the same trace replayed on lavapipe with `GALLIVM_PERF=no_aos_sampling,no_quad_lod`.

### Expected SimX cost
Measured with runtime `build_vkrhf4` (4 cores, MT5, quantum 100, byte-exact to lockstep), all fixes, on a loaded host:
- **State load:** 25-45 min.
- **Denoiser-OFF frame:** 40-55 min.
- **Denoiser-ON frame:** about 100 min.
- **Memory:** about 2 GB per replay.

The 16-core x 16-warp runtimes cannot replay these traces under `MESA_VORTEX_STRICT=1`. lavapipe's
acceleration-structure build needs 1024-wide workgroups, and that configuration caps workgroups at 512.

## Patches
**`q2rtx_local.patch`** (in the recorded build)
1. **Clears `VKPT_IMG_CLEAR` at creation.**
   - Q2RTX binds this never-written image as final_blit's "no debug lines" overlay.
   - Its undefined contents tint every frame on drivers that do not hand out zeroed memory; lavapipe shows pink.
2. **Clamps every image Q2RTX creates to at most 256 texels per side**, using its own smaller mip level, to keep the SimX workload manageable.
   - Clamped: material, pic and sky textures; the god-ray shadow map; the sky cubes and shadow map.
   - The 320x240 screen targets are unchanged.

**`gfxr_local.patch`** (GFXReconstruct)
1. **The resource initializer waits for its upload fence without a time limit.**
   - Before: it waited 10 s, then reused a command buffer that was still executing, a use-after-free on slow devices.
2. **The address replacer judges an acceleration structure reusable by the structure's own size and offset**, not its backing buffer's.
   - Q2RTX keeps all BLASes in one 128 MB buffer.
   - A replay device that needs larger structures, as Vortex does, otherwise gets builds that overrun their neighbours.
3. **Debug knob `GFXR_LANE_FORCE_SHADOW_AS=1`**, for diagnostics only.

**Vortex-side fixes these traces found.** Use a Mesa that has all four:
- "lavapipe: never assume a storage image store in bounds". Without it, bloom blur stores past its 80x60 image and blacks out row 0 of every frame.
- "vortexpipe: evaluate 32-bit exp2, log2 and pow inline". Without it, pow runs in soft double precision and a frame takes 4-13 h.
- "vortexpipe: encode a storage image access in its view's format". Without it, the R16_SFLOAT view depth written through `r32f` garbles memory, and denoiser-ON frames come out dark and ringed.
- "vortexpipe: round a texture result to its narrowed 16-bit destination". Without it, asvgf_taau's `packHalf2x16(texelFetch(motion))` preload packs garbage, so every moving pixel (the first-person weapon) reprojects its TAA history wrongly.

The vx tests `imgoob`, `transc`, `imgviewfmt` and `tex16pack` pin these fixes.

## Reading a comparison
The reference is lavapipe, so compare against it pixel by pixel. `compare.py` applies no tolerance. Every differing
pixel above 2 codes needs a class or a root cause.

| class | meaning | how it is shown |
|---|---|---|
| S | arithmetic or encode rounding, +-1..2 codes | flat regions, within 2 codes |
| F | texture-filter precision. Vortex snaps sub-texel weights to the 2^-8 grid (`subTexelPrecisionBits` = 8); lavapipe is finer | on lavapipe's own sensitivity mask (`onF`), or gone when the filtering is done in the shader on both drivers |
| R | a sub-pixel edge or a precision flip | a 3x3 neighbour holds the other driver's value |

**Application effects to remove before blaming a driver:**
- **`tone_mapping_curve.comp` (sh51) races on shared memory.** It has no barrier between the slope blur and `computePrefixSum`.
  - The curve therefore depends on how invocations are scheduled.
  - Compare with `q2rtx_tonecurve_barrier.patch` (`build_shader.sh <dir> sh51 tone_mapping_curve.comp <patch>`) on the reference side, or on both sides.
- **`bloom_composite.comp` (sh48) reads `TAA_OUTPUT` through a bilinear sampler** while the same dispatch overwrites it in place.
  - The result depends on workgroup order (+-1 on tile edges between runtimes).
- **Class-F evidence:** do the filtering in the shader on both drivers with `--replace-shaders`.
  - `q2rtx_post_exact_bilinear.patch` does it for final_blit, bloom_blur and bloom_composite (sh36/47/48), each with its image's sampler wrap mode.
  - `q2rtx_taau_exact_bilinear.patch` does it for asvgf_taau's history resample (sh46), which only the denoiser-ON path runs.
  - On lavapipe these shaders give the same frames as its own `textureLod` (at most 1 px differs by 1 code), so the sets
    move only Vortex. Vortex truncates the sub-texel fraction to the 2^-8 grid: `floor(256 f) / 256`.
  - Example (denoiser OFF): `build_shader.sh $X sh36 final_blit.frag q2rtx_post_exact_bilinear.patch`, the same for
    sh47 `bloom_blur.comp` and sh48 `bloom_composite.comp`, then sh51 with the barrier patch. Replay both drivers with
    `--replace-shaders $X`.
