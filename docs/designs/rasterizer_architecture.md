# Rasterizer (RASTER) Microarchitecture — Design

**Scope:** the complete rasterizer subsystem — the on-wire buffer ABI and its
memory layout, how the on-device front end constructs it, the DCR state, the
fetch engine, the coverage-walk pipeline, the fragment packing/launch path and
its hook into the CTA dispatcher, the shader-side fragment contract, and the
parallelism model. Covers the RTL ([`hw/rtl/raster/`](../../hw/rtl/raster/)),
the SimX model ([`sim/simx/raster/`](../../sim/simx/raster/)), and the software
producers ([`sw/gfx/gfx_frontend_k.h`](../../sw/gfx/gfx_frontend_k.h),
[`sw/runtime/common/graphics.cpp`](../../sw/runtime/common/graphics.cpp)).

The wider graphics stack — TEX, OM, the interface law, early-Z correctness, and
the software/driver side — is documented in
[`graphics_hardware_stack.md`](graphics_hardware_stack.md) and
[`graphics_software_stack.md`](graphics_software_stack.md). The optional
fixed-function geometry front end that can replace the SIMT setup and binning
kernels (`VX_raster_geom`, misa bit 21) has its own deep-dive,
[`geometry_pipeline_architecture.md`](geometry_pipeline_architecture.md). This
document is the rasterizer deep-dive.

![Rasterizer microarchitecture](../assets/img/raster_microarchitecture.svg)

---

## 1. Overview

The rasterizer is a **cluster-shared fixed-function engine** operating in a
sort-middle (binned) pipeline:

1. The **on-device front end** (SIMT compute kernels: `setup_k` — clip and
   triangle setup — then `binning_k`) sets up the draw's primitives and
   bin-sorts the visible ones into two flat device-memory buffers: the
   **primitive buffer** and the **tile buffer**. With the geometry front end
   (`VX_CFG_EXT_GEOM_ENABLE`) the raster engine does this itself and the walk
   takes its records directly ([geometry doc](geometry_pipeline_architecture.md)).
2. The host/CP programs the RASTER DCRs with the two buffer addresses (or the
   `GEOM_ARG` descriptor) and issues the draw as a **delegated draw launch** (a
   grid-less KMU launch).
3. Each raster engine fetches its stripe of bins, walks
   **bin → block → quad** coverage with fixed-point edge functions, optionally
   culls occluded quads against committed depth (early-Z), compacts covered
   quads into dense fragment waves, and **launches** each wave as a bare
   1-warp fragment CTA onto its owner core.
4. The fragment shader reads its pixel from the warp's launch registers
   (`FRAG_*` CSRs) and runs to completion, sampling through TEX, ordering its
   output merge with `vx_frag_order_{wait,release}` (§9.5) and exporting to the
   OM with aperture stores.

There is no shader-issued raster instruction and no polling: RASTER is a pure
**push** producer.

---

## 2. On-wire ABI and memory layout

All structures are defined in
[`sw/common/vx_gfx_abi.h`](../../sw/common/vx_gfx_abi.h) (host writes,
hardware reads — the single source of truth). All words are 32-bit
little-endian.

### 2.1 Fixed-point formats

| Type | Format | Used for |
|---|---|---|
| `FloatE` (`fixed16_t`) | Q15.16 | edge-equation coefficients |
| `FloatA` (`fixed24_t`) | Q7.24 | attribute planes, incl. the depth plane |

### 2.2 Tile buffer (`tbuf`)

Two dense blocks, back to back:

![Tile and primitive buffer memory layout](../assets/img/raster_tilebuf_layout.svg)

`rast_bin_header_t` (3 words):

| word | field | meaning |
|---|---|---|
| 0 | `{bin_y[31:16], bin_x[15:0]}` | bin coordinates, in **bin units** (pixel origin = `bin_x << BIN_LOG_SIZE`) |
| 1 | `pids_offset` (u32) | **absolute** word index into `sorted_pids` |
| 2 | `pids_count` (u32) | primitives overlapping this bin |

Load-bearing properties:

- **Pointer-free headers.** `bin_x`/`bin_y` are pre-decoded bin indices, so
  the hardware never divides — the bin's pixel origin is one shift. The
  device front end emits a **dense grid** (`num_bins = bin_cols × bin_rows`,
  row-major `bin_id` order); a bin no primitive touches carries
  `pids_count = 0` and is skipped in one FSM step — crucially, its pid fetch
  is skipped entirely, because the DCR buffers persist across draws and a
  fetch would return a stale pid from a previous draw's pool. (The host
  oracle emits only touched bins; both are legal — `TILE_COUNT` names the
  emitted header count.)
- **Absolute pid offsets.** The pid-list base is computed once:
  `pids_base = tbuf + num_bins × 12`, and each bin's list starts at
  `pids_base + pids_offset × 4`. Headers carry no per-bin pointers, and the
  single `sorted_pids` array is shared by all striped raster instances.
- **Per-bin pid order is ascending submission order** (the binning sort is
  order-preserving), which is what makes same-pixel blend order correct with
  no hardware reorder logic (§9).

### 2.3 Primitive buffer (`pbuf`)

A flat array of `rast_prim_t` records, indexed by `pid`, with byte stride
`pbuf_stride` (= `sizeof(rast_prim_t)` = 220 B; any 4-byte-multiple stride is
legal — the hardware computes `pid × pbuf_stride`):

| words | bytes | field | format | read by |
|---|---|---|---|---|
| 0–1 | 0–7 | `scissor_x`, `scissor_y` — the primitive's pixel rectangle, `{max[31:16], min[15:0]}` per axis (max exclusive) | u16×2 | RASTER |
| 2–10 | 8–43 | `edges[3]` — three `{A, B, C}` edge equations | Q15.16 | RASTER |
| 11–13 | 44–55 | `attribs.z` — screen-space depth plane `{A′, B′, C′}` | Q7.24 | RASTER (early-Z only) + FS |
| 14–52 | 56–211 | `attribs.{r,g,b,a,u,v,rhw,w0–w5}` — barycentric-delta planes | Q7.24 | FS only |
| 53 | 212–215 | `facing` — source winding | u32 | FS only |
| 54 | 216–219 | `rhw_scale` — `rhw` premultiply factor | f32 | FS only |

The scissor rectangle, the edges and the depth plane sit **contiguously at
the head of the record** so the entire hardware-visible slice is one 11-word
(14-word with early-Z) burst. The rectangle is the primitive's own: setup
writes its viewport slot's `viewport ∩ scissor` rectangle there (the render
target when unscissored), and RASTER tests every pixel against its
intersection with the `RASTER_SCISSOR_X/Y` DCR rectangle, which is how a
viewport array selects its scissor per primitive with no register table. Everything
after it is never touched by the rasterizer; the fragment shader reads it by
`pid`. The twelve generic varying planes (`r,g,b,a,u,v,w0–w5` — enough for
three vec4 varyings, packed in declaration order by the front end) are
perspective-premultiplied (`a·(1/w)`), with `rhw` carrying the max-normalized
`1/w` plane — see the `rast_attribs_t` comment in `vx_gfx_abi.h` for the
interpolation contract. The two trailing scalars are per-primitive facts only
the shader needs: `facing` is the source triangle's winding
(`gl_FrontFacing`), recorded before setup flips the edges to make the interior
positive; `rhw_scale` is the combined factor folded into the `rhw` plane (the
per-triangle max normalization times the power-of-2 range fold) — it cancels
in the FS's varying divide, but `gl_FragCoord.w` reads the `rhw` plane alone
and must undo it (`1/w = interp(rhw) / rhw_scale`).

An edge function is `E_k(x, y) = A_k·x + B_k·y + C_k` in Q15.16; a pixel is
inside when all three are non-negative (with the top-left tie rule of §7.4).

### 2.4 Fragment stamp

The rasterizer's output unit is the **quad stamp**
(`raster_stamp_t`, [`VX_raster_pkg.sv`](../../hw/rtl/raster/VX_raster_pkg.sv)):

| field | width | meaning |
|---|---|---|
| `pos_x`, `pos_y` | `VX_RASTER_DIM_BITS−1` each | quad position (pixel / 2) |
| `mask` | 4 × `RASTER_SAMPLES` (4) | each pixel's sample coverage — all four samples under `RASTER_SAMPLES` = 4 (§7.4), bit 0 alone at one sample; a pixel is covered when any of its samples is |
| `pid` | `VX_RASTER_PID_BITS` (16) | primitive index |

No per-corner edge values (bcoords) are carried — the FS recomputes them from
the primitive's edges and its own pixel. The shader-visible per-lane view is
`frag_payload_t` (§11).

---

## 3. Buffer construction (binning)

### 3.1 On-device front end — the real path

[`sw/gfx/gfx_frontend_k.h`](../../sw/gfx/gfx_frontend_k.h). `setup_k` emits
the dense `rast_prim_t` array plus a per-primitive bbox array, then
`binning_k` runs an **order-preserving counting sort** in six barrier-separated
stages:

| stage | work | parallel shape |
|---|---|---|
| `BCOUNT` | per-prim count of overlapped bins from its bbox | grid-strided over prims |
| `BSCAN` | exclusive prefix-scan of the counts → per-prim key-write offsets | CTA-cooperative scan |
| `BEMIT` | expand each prim's bbox rectangle into `(bin_id << PIPE_PRIM_BITS) \| pid` keys | grid-strided over prims |
| `BHIST` | per-bin key histogram (per-thread `thist` then reduce) | bin-striped blocks |
| `BBASE` | prefix-scan of bin counts; writes every `rast_bin_header_t` (`bin_x = b % bin_cols`, `bin_y = b / bin_cols`, absolute `pids_offset`) | CTA-cooperative scan |
| `BSCATTER` | counting-sort scatter of pids into `sorted_pids`, preserving key order per bin | bin-striped blocks |

Binning is **conservative**: membership is bbox/bin overlap, so a primitive
can appear in bins it does not actually cover — the tile engine's extent test
(§7.3) culls those at one evaluation each.

### 3.2 Host reference — the oracle

`graphics::Binning()`
([`sw/runtime/common/graphics.cpp`](../../sw/runtime/common/graphics.cpp)) is
the sequential coverage oracle used by tests: same triangle-setup SSOT
(`gfx_setup::setup_triangle`), bbox → overlapped-bin loop, serialized into the
identical header-block + pid-array layout. It also enforces the **pid aliasing
guard**: a scene with more visible primitives than `VX_RASTER_PID_BITS` can
address is rejected loudly rather than aliased on device.

Both producers must bin at `VX_CFG_RASTER_BIN_LOG_SIZE` granularity — the
raster core scales `bin_x`/`bin_y` by exactly that size.

---

## 4. DCR state

Defined in [`VX_types.toml`](../../VX_types.toml), latched by
[`VX_raster_dcr.sv`](../../hw/rtl/raster/VX_raster_dcr.sv). The DCR bus is
**broadcast** to every raster engine; each engine self-selects its work stripe
by `INSTANCE_IDX` (§6.2). The buffer and scissor DCRs are not reset — a draw
must program every register it depends on; values persist across draws.
`SAMPLES` and the early-Z gate reset to single-sample / off.

| addr | name | encoding / semantics |
|---|---|---|
| 0x060 | `RASTER_TBUF_ADDR` | tile-buffer base, as a **64-byte-block address** (byte address ≫ 6) |
| 0x061 | `RASTER_TILE_COUNT` | number of bin headers in the tile buffer (the device front end emits the dense grid, empty bins included) |
| 0x062 | `RASTER_PBUF_ADDR` | primitive-buffer base, 64-byte-block address |
| 0x063 | `RASTER_PBUF_STRIDE` | `rast_prim_t` byte stride (must be a multiple of 4) |
| 0x064 | `RASTER_SCISSOR_X` | `{xmax[31:16], xmin[15:0]}` destination window |
| 0x065 | `RASTER_SCISSOR_Y` | `{ymax[31:16], ymin[15:0]}` destination window |
| 0x066/67 | `RASTER_FRAG_ENTRY_LO/HI` | fragment-shader function address (the launch's `entry`) |
| 0x068/69 | `RASTER_FRAG_PARAM_LO/HI` | fragment-shader kernel argument pointer (the launch's `param`) |
| 0x06A | `RASTER_SAMPLES` | samples per pixel: 1, or 4 at the standard positions (§7.4); other values reserved |
| 0x0B0/B1 | `GEOM_ARG_LO/HI` | `VX_CFG_EXT_GEOM_ENABLE`: device address of the pass's `pipe_arg_t`; non-zero at the frame kick takes the pass's records from the geometry front end instead of TBUF/PBUF ([geometry doc](geometry_pipeline_architecture.md)) |

[`VX_raster_launch`](../../hw/rtl/raster/VX_raster_launch.sv) additionally
snoops `VX_DCR_KMU_STARTUP_ADDR0/1` (the shared `__vx_cta_entry` startup PC),
so an injected fragment warp starts exactly where a KMU-launched CTA does.

With `VX_CFG_RASTER_EARLYZ_ENABLE`, [`VX_raster_dcr`](../../hw/rtl/raster/VX_raster_dcr.sv)
also snoops the **OM depth DCRs** off the same broadcast bus (no extra
routing): `OM_ZBUF_ADDR`, `OM_ZBUF_PITCH`, `OM_ZBUF_SAMPLE_STRIDE`,
`OM_DEPTH_FUNC`, `OM_DEPTH_FORMAT` (early-Z tests only a D24S8 plane) and
`OM_EARLYZ_SAFE` (the per-draw gate that arms early-Z).

---

## 5. Frame kick and drain

There is no raster "begin" op. A draw submits as: DCR writes, then a
**grid-less KMU launch** (any grid dimension zero). The KMU
([`VX_kmu.sv`](../../hw/rtl/VX_kmu.sv)) walks no CTAs for such a launch
and instead forwards a **frame kick** over `VX_raster_launch_if`, fanned out
to every raster engine by
[`VX_raster_launch_fork`](../../hw/rtl/raster/VX_raster_launch_fork.sv).
Command ordering guarantees the kick arrives after every DCR write of the
draw.

Inside the engine ([`VX_raster_core.sv`](../../hw/rtl/raster/VX_raster_core.sv)):

- The kick sets `armed`, pulses the fetch FSM's `start`, and raises `busy`.
- The kick carries the draw's launch context (`ctx_id`, the KMU's 8-bit
  launch identity). The engine latches it, and every fragment launch of the
  draw carries it, so the CTA dispatcher reruns the startup stub on lanes
  that ran an earlier draw.
- `busy` stays high until the engine is **fully drained**: fetch FSM idle,
  nothing in the edge/slice pipelines (tracked by a `VX_pending_size`
  in-flight counter), no buffered quads on the output bus, packer and launch
  builder empty, early-Z idle.
- An engine whose stripe is empty this frame (`my_tile_count == 0` — possible
  with uneven striping) drains immediately; otherwise the drain test is gated
  on the fetch unit having actually started, so `busy` cannot glitch low in
  the kick→fetch gap. In geometry mode the record source is the front end
  instead, and the engine never takes the empty-stripe shortcut.
- Engine `busy` aggregates into the cluster's `gfx_busy` and the device busy
  tree, so the host's launch-drain fence observes the entire in-flight frame
  (raster → shader → OM).

Frames serialize: the host drains one frame before kicking the next.

---

## 6. The fetch engine — `VX_raster_mem`

[`VX_raster_mem.sv`](../../hw/rtl/raster/VX_raster_mem.sv) turns the two
buffers into a stream of `(xloc, yloc, pid, edges[, zplane])` records — one
per (bin, primitive) reference.

### 6.1 Fetch FSM

Three states (`IDLE`/`TILE`/`PRIM`), issuing word-granularity reads through a
`VX_mem_scheduler`; the tag carries a 2-bit fetch kind, the pid and a sequence
number:

- **`TILE`** — a 3-word masked request for one bin header. On response:
  latch the bin's pixel origin (`bin_x << TILE_LOGSIZE`); if
  `pids_count == 0`, advance to the next header (or idle on the last);
  otherwise compute `pids_addr` and enter `PRIM`.
- **`PID`** — stream the bin's pid list one word at a time. Pid requests are
  pipelined: the FSM does not wait for a pid's primitive data before
  requesting the next pid. Each pid takes a **sequence number**, and a
  `VX_pending_size` **credit counter** caps in-flight pids at
  `QUEUE_SIZE − 1` (`QUEUE_SIZE = VX_CFG_RASTER_MEM_FIFO_DEPTH`) so a
  returning record always finds its slot (memory-deadlock avoidance).
- **`PDATA`** — each returned pid enters a pipelined multiplier
  (`pid × pbuf_stride`, `LATENCY_IMUL`); the product addresses one full-mask
  11-word (14 with early-Z) request for the record's hardware-visible slice.
  The pid rides in the request tag's upper bits, so the response is
  self-identifying. Each response writes
  `{xloc, yloc, scissor, edges[, zplane], pid}` into slot `seq` of a
  `QUEUE_SIZE`-entry **reorder buffer**, the record's rectangle already
  intersected with the DCR one; the output reads the head slot, which advances
  only when that record is present. The output is a register: each cycle it
  loads the slot the head will point at next (taking a record written there on
  the same edge), so the slot multiplexer ends at a flop rather than feeding
  the edge multipliers. An rcache hit can return before an earlier
  miss, so this is what keeps the output in the bin's pid (API) order. When the
  bin's last response lands, the FSM returns to `TILE` (or `IDLE`).

The scheduler (`CORE_REQS` = 11/14 words, `MEM_CHANNELS = RCACHE_NUM_REQS`,
`RSP_PARTIAL = 0`) gathers each multi-word request into a single response and
feeds the **rcache** through a `VX_lsu_adapter`. Raster reads have no
instruction UUID; the tag is zero-padded to the scheduler's UUID field.

### 6.2 Instance striping

With `N = VX_CFG_NUM_CLUSTERS × VX_CFG_NUM_RASTER_CORES` engines device-wide,
engine `i` starts at header `i` and strides by `N` headers:

```
start_addr   = tbuf + i × 12
stride       = N × 12
my_bin_count = (tile_count + N − 1 − i) >> log2(N)
```

The header grid is the only striped structure — `sorted_pids` and the
primitive buffer are shared. Striping is static and deterministic, so the
SimX model reproduces the exact same bin→engine assignment.

---

## 7. The coverage pipeline

### 7.1 Edge evaluation and extents (engine front)

Before slice distribution ([`VX_raster_core.sv`](../../hw/rtl/raster/VX_raster_core.sv)):

- [`VX_raster_edge`](../../hw/rtl/raster/VX_raster_edge.sv) evaluates all
  three edge functions at the bin origin over an `LATENCY_IMUL` multiplier
  pipeline; a matching shift register carries the record alongside, and the
  evaluated values replace the `C` coefficients — downstream stages work in
  **bin-local coordinates** with add/shift only (no further multiplies).
- [`VX_raster_extents`](../../hw/rtl/raster/VX_raster_extents.sv) computes,
  combinationally per edge, the maximum positive edge-value swing across a
  bin-sized square: `extent_k = max(0, A_k)·2^TILE_LOGSIZE + max(0, B_k)·2^TILE_LOGSIZE`.
  This turns square-vs-half-plane overlap into one corner evaluation plus a
  precomputed extent.

A `VX_stream_switch` then distributes records across the `NUM_SLICES` walker
slices **by bin**: slice `((xloc ≫ TILE_LOGSIZE) + (yloc ≫ TILE_LOGSIZE)) mod
NUM_SLICES`. Every primitive of a bin goes to the same slice, so a pixel's
fragments leave the rasterizer in primitive order whatever the slice count;
the slices share the screen bin by bin, not primitive by primitive.

### 7.2 Slice structure

Each [`VX_raster_slice`](../../hw/rtl/raster/VX_raster_slice.sv) is
**TE → block buffer → BE(QE)**, followed by early-Z when enabled.

### 7.3 Tile engine (TE) — recursive descent

[`VX_raster_te.sv`](../../hw/rtl/raster/VX_raster_te.sv) walks a 4-ary
subdivision from bin size down to block size:

- State per square: origin, level, and the three edge values at its origin.
- **Overlap test**: `E_k(origin) + (extent_k >> level) < 0` for any edge ⇒
  the primitive misses the square ⇒ reject (this is where conservative
  bbox binning gets corrected).
- A surviving square at block size is emitted to the BE. Otherwise its four
  children are computed **incrementally** —
  `E(child) = E(parent) + i·(A ≪ s) + j·(B ≪ s)` with `s` the child log
  size — and pushed into four per-quadrant FIFOs; child 0 can bypass the
  FIFO to keep the pipe hot. A priority arbiter drains the FIFOs before new
  input is accepted, so the walk is depth-first-ish and bounded.
- FIFO capacity is `4^(TILE_LOGSIZE − BLOCK_LOGSIZE)` entries each — this
  grows fast with the bin size (the `TILE_LOGSIZE = 7`, `BLOCK_LOGSIZE = 2`
  default gives 1024-deep FIFOs), which is the area trade for coarse bins.

### 7.4 Block engine (BE) + quad evaluator (QE)

[`VX_raster_be.sv`](../../hw/rtl/raster/VX_raster_be.sv) expands each block
into its 2×2-pixel quads
(`(2^(BLOCK_LOGSIZE−1))²` per block) and drives
[`VX_raster_qe.sv`](../../hw/rtl/raster/VX_raster_qe.sv), which evaluates
each pixel of each quad against all three edges and the primitive's
rectangle (its record's, intersected with the scissor DCRs; carried with the
primitive through the tile evaluator and the block buffer), producing per-quad
4-bit coverage masks.

Under `RASTER_SAMPLES = 4` (`VX_DCR_RASTER_SAMPLES` = 4) QE tests every
sample at the standard 4× positions — offsets `(−2,−6), (6,−2), (−6,2), (2,6)`
in 1/16 px from the pixel centre (`raster_sample_offset`, folded with the
origin term into one compressor and one add, `raster_sample_corg`) — and each
pixel carries its 4-bit sample mask; a quad is emitted when any sample is
covered. At one sample only bit 0 is used.

QE applies the **Vulkan top-left fill rule**: a sample exactly on an edge
(`E == 0`) is covered only if that edge is top-left (`A > 0`, or
`A == 0 && B > 0`). The two triangles sharing an edge see opposite-sign
gradients, so a shared-edge sample is covered exactly once — no cracks, no
double cover. The classification is per-edge, once per primitive (only the
origin term varies per quad).

Covered quads are buffered (`QUAD_FIFO_DEPTH`) and emitted as **waves of
`OUTPUT_QUADS` stamps** (`OUTPUT_QUADS = VX_CFG_NUM_THREADS`), all from one
primitive and one block — so a wave is mostly sparse for small triangles.

### 7.5 Early-Z (optional)

Per slice, [`VX_raster_earlyz`](../../hw/rtl/raster/VX_raster_earlyz.sv)
evaluates each covered pixel's plane depth (bit-identical to the FS late-Z
math), reads committed depth through the coherent ocache (per-slice buses
merged onto the engine's single ocache port), and clears coverage bits that
are **strictly behind**. Under 4× MSAA every covered sample is tested against
its own depth image (`ZBUF_SAMPLE_STRIDE` apart, the four reads issued back to
back); a pixel is culled only when every sample it covers is strictly behind,
and a pixel that keeps any sample keeps its whole mask. Each pixel's plane
value without a sample offset (the quad's base plus the pixel's
`zc + i0·za + i1·zb`) is summed before the depth reads (state `EVAL1B`), so a
sample's candidate only adds its sample offset once the read returns. Pass-through when
`earlyz_safe` is clear. Semantics
and the strict-behind correctness argument are in
[`graphics_hardware_stack.md` §5](graphics_hardware_stack.md).

Slice outputs merge through
[`VX_raster_bus_arb`](../../hw/rtl/raster/VX_raster_bus_arb.sv) (round-robin,
registered output) onto the engine's single stamp stream.

---

## 8. Fragment wave packing — `VX_raster_packer`

[`VX_raster_packer.sv`](../../hw/rtl/raster/VX_raster_packer.sv) compacts the
sparse per-block waves into dense fragment warps. A quad owns
`FRAG_QUAD_LANES = 4` adjacent lanes (helper lanes included — a partially
covered quad still takes all four so derivatives have neighbours), so a full
warp is `NUM_THREADS / 4` quads.

- **Scan/append**: the latched input wave is scanned one quad per cycle;
  covered quads (`mask != 0`) append to the fill buffer.
- **Flush triggers**: buffer full; **same-pixel collision** (an incoming quad
  addressing a `(pos_x, pos_y)` already buffered flushes first, so same-pixel
  fragments land in distinct, sequentially launched warps — the guarantee the
  OM's same-pixel RMW interlock builds on); **owner change** (§9); and an
  **idle timeout** (32 cycles) that flushes a partial tail at frame drain —
  the stamp stream has no end-of-frame token.
- Quads are consumed in arrival order, preserving per-bin submission order
  end to end.

---

## 9. Fragment launch and the CTA-dispatcher hook

### 9.1 Owner affinity

Every quad has a deterministic **owner core**
(`raster_owner()` in [`VX_raster_pkg.sv`](../../hw/rtl/raster/VX_raster_pkg.sv)):

```
bin_lin = (pos_x >> (BIN_LOG_SIZE−1)) + (pos_y >> (BIN_LOG_SIZE−1))   // quad coords
owner   = bin_lin % VX_CFG_NUM_CORES                                   // core within the cluster
```

Same pixel ⇒ same bin ⇒ same core, always — which is what makes same-pixel
blend order safe with in-order per-core delivery. A wave's quads all come
from one block, hence one bin, hence one owner; the packer never mixes owners
in a warp.

### 9.2 The launch message

[`VX_raster_launch.sv`](../../hw/rtl/raster/VX_raster_launch.sv) turns each
packed wave into one launch message on the KMU launch bus, merged with the
device-KMU compute stream by [`VX_kmu_bus_arb`](../../hw/rtl/core/VX_kmu_bus_arb.sv)
and routed by `dest` (the owner core's global index; each fan-out level
consumes its slice of the index, core-in-socket first):

- **Header beat**, a `kmu_req_t` describing a degenerate one-warp CTA: `PC` =
  the snooped KMU startup PC (`__vx_cta_entry`), `entry` = `FRAG_ENTRY`,
  `param` = `FRAG_PARAM`, no LMEM, grid `(1,1,1)`, block index 0,
  `block_dim = (4 × quads, 1, 1)`, cluster size 1, and `has_lane_payload`.
- **Payload beat** (`eop`): the lanes' launch words. A quad's 60-bit stamp
  (`FRAG_STAMP_BITS`: two 14-bit positions, the 16-bit per-pixel sample masks,
  the 16-bit pid) is **striped across its four lanes** (lane `l` carries slice
  `l & 3` of quad `l >> 2`'s stamp), 15 bits per lane.

`valid` is held from the header through the payload beat, so the arbiters'
message lock keeps the two together. The builder takes the next packed wave
once the payload beat has left, so it launches at most one wave every three
cycles. A core's dispatcher takes at most one launch every three cycles
(header, then the payload beat with the warp's selection, then the warp's
fire), and holds the next header until the last fragment warp's words have
reached its record, so a faster builder bought no cycles, on one core or two.
The two beats do halve how many launches the 2-entry buffers between the
builder and the dispatcher hold, which back-pressures the raster engine
earlier: draw3d at NT=4 takes 54 cycles more (0.01 %), and buffers twice as
deep give the one-beat cycles back exactly.

### 9.3 Consumption — `VX_cta_dispatch`

The per-core CTA dispatcher
([`VX_cta_dispatch.sv`](../../hw/rtl/core/VX_cta_dispatch.sv)) admits the
header like any CTA, into one slot, and knows nothing of fragments. A header
with a lane payload makes it wait for the payload beat, whose words replace
the computed thread indices in the warp's lane records (`cta_lane_t` is the
overlay of the two). The record is written into the warp's launch-register
RAM before the warp is activated, so the shader's stamp is readable at its
first instruction with no memory traffic; the FRAG_* CSRs gather a quad's
four slices back.

### 9.4 What a real GPU does

This is the mainstream shape: the rasterizer pushes pixel waves with their
payload attached; the pixel shader has `gl_FragCoord` and no `threadIdx`; the
shader never fetches its own stamp.

### 9.5 Primitive-order merge — `VX_frag_order`

Fragment warps of one core may run their shaders out of order; their **output
merge** must not, where they share a pixel. Each fragment warp takes a
**ticket** at launch in [`VX_frag_order`](../../hw/rtl/core/VX_frag_order.sv),
held by [`VX_frag_order_unit`](../../hw/rtl/core/VX_frag_order_unit.sv) (per
core, beside the warp scheduler, which it only watches: the KMU launch beat
gives the footprint, the dispatcher's next warp fire takes the ticket, the
warp-control requests carry the wait, release and exit, and a registered grant
joins the barrier-unlock mask; SimX `FragOrder` in the SFU). The shader brackets its export with
`vx_frag_order_wait()` / `vx_frag_order_release()` (`custom1` funct3 = 4,
funct2 0 / 1, warp-stalling SFU ops): the wait is granted once every warp
launched before it on the core that **may cover one of its pixels** has
released. "May cover" is a footprint overlap — the warp's quad bounding box and
an `S × S`-quad periodic occupancy signature, `S = 2^VX_CFG_FRAG_ORDER_SIG_LOG`
— captured at launch against the tickets then held; a release clears its column
from every waiting warp's row. Vulkan orders fragment operations per sample
location only, and a pixel always shades on one core in launch (primitive)
order, so this orders every pair of overlapping merges while disjoint warps skip
the wait. `FRAG_RELEASE` also waits for the warp's export stores to drain; a
warp that never waits releases at exit.

`VX_CFG_FRAG_ORDER_MODE`: 1 (default) the footprint skip; 0 strict launch order
(every older ticket); 2 no ordering, a known-bad control for the ordering tests
only. MPM core counters `FRAG_WAITS` (0xB18) and `FRAG_SKIPS` (0xB19) count the
waits and the waits granted while an older ticket was held.

---

## 10. Parallelism model

Four independent axes, all order-safe by construction:

| axis | mechanism | ordering guarantee |
|---|---|---|
| raster engines (`NUM_CLUSTERS × NUM_RASTER_CORES`) | static bin striping of the header grid (§6.2) | a bin is walked by exactly one engine |
| slices per engine (`RASTER_NUM_SLICES`) | bin → slice map (§7.1) | every primitive of a bin walks on one slice, in pid order |
| fetch pipelining | pid stream ∥ prim-data fetches, credit-bounded | sequence-numbered reorder buffer; output order = pid-list order |
| fragment cores | `raster_owner` bin→core map (§9.1) | a pixel only ever lands on one core, in submission order |

The end-to-end ordering chain — sorted per-bin pid lists → in-order fetch
(reorder buffer) → per-bin slice → packer collision/owner flushes →
dest-routed in-order launch → per-core primitive-order merge (§9.5) → OM
same-pixel interlock — is what replaces a global reorder buffer.

---

## 11. Shader-side contract

Intrinsics in
[`sw/kernel/include/vx_graphics.h`](../../sw/kernel/include/vx_graphics.h);
payload macros in [`sw/common/vx_gfx_abi.h`](../../sw/common/vx_gfx_abi.h).

- One lane = one pixel; a 2×2 quad = four adjacent lanes. Lane `l` holds
  sub-pixel `l & 3` at `(2·qx + (sub & 1), 2·qy + (sub >> 1))`.
- `vx_frag_load(p)` fills `frag_payload_t {pos, pid}` from two CSR reads:
  `VX_CSR_FRAG_POS` (0xCE2, `{covered[31], y[30:16], x[15:0]}`) and
  `VX_CSR_FRAG_PID` (0xCE3). The CSR read gathers the quad's four launch-
  register slices back into the lane's view. `VX_CSR_FRAG_MASK` (0xCE4) is the
  lane's sample coverage (bit k = sample k; bit 0 alone at one sample).
- **Helper lanes**: a lane whose pixel the primitive misses still runs the
  shader (its quad neighbours need it for `vx_quad_ddx/ddy` derivatives and
  texture LOD) but must not export; `covered` — never the thread mask — gates
  the export. Wholly absent quads (beyond `count`) are thread-inactive.
- The FS recomputes per-corner edge values from the primitive's edges (loaded
  by `pid` from the primitive buffer) and its own pixel; there is no bcoord
  payload and no graphics-window op in the fragment path.

---

## 12. Configuration

[`VX_config.toml`](../../VX_config.toml) `[raster]`, instantiated in
[`VX_graphics.sv`](../../hw/rtl/VX_graphics.sv):

| knob | default | meaning |
|---|---|---|
| `VX_CFG_NUM_RASTER_CORES` | `max(1, ⌈cores/16⌉)` | raster engines per cluster |
| `VX_CFG_RASTER_NUM_SLICES` | 1 | walker slices per engine |
| `VX_CFG_RASTER_BIN_LOG_SIZE` | 7 (128 px) | bin size; **is** the engine's `TILE_LOGSIZE` (the front end bins at this granularity and the TE descends from it) |
| `VX_CFG_RASTER_BLOCK_LOG_SIZE` | 2 (4 px) | TE recursion floor / BE block size |
| `VX_CFG_RASTER_MEM_FIFO_DEPTH` | 8 | fetch reorder buffer entries (pid credit bound = depth − 1) |
| `VX_CFG_RASTER_QUAD_FIFO_DEPTH` | 32 | BE covered-quad buffering |
| `VX_CFG_RASTER_MEM_QUEUE_SIZE` | 4 | mem-scheduler core queue |
| `VX_CFG_RASTER_EARLYZ_ENABLE` | `EXT_RASTER and EXT_OM` | early-Z occlusion cull, on wherever legal (it reads depth through the OM's ocache) |
| `VX_CFG_FRAG_ORDER_MODE` | 1 | primitive-order merge: 1 footprint skip, 0 strict, 2 none (control) |
| `VX_CFG_FRAG_ORDER_SIG_LOG` | 3 | footprint signature `S = 2^SIG_LOG` quads (`S·S ≤ 64`) |
| `VX_CFG_EXT_GEOM_ENABLE` | false | fixed-function geometry front end (misa 21; requires RASTER) — knobs in the [geometry doc](geometry_pipeline_architecture.md) |

Sizing note: the TE quadrant FIFOs scale as `4^(BIN−BLOCK)` (§7.3) — raising
`BIN_LOG_SIZE` buys fewer, larger bins (smaller tile buffer, less prim-fetch
duplication) at exponential TE buffering cost.

`OUTPUT_QUADS` is fixed to `VX_CFG_NUM_THREADS`, and raster requires
`NUM_THREADS` to be a multiple of 4 (a quad is four lanes — statically
asserted in the packer and launch builder). The launch bus is as wide as the
wider of its two beats, `KMU_DATAW = MAX($bits(kmu_req_t), NT × 15)`: the
header dominates at the small thread counts, and the payload beat's per-lane
stamp slices at NT = 32.

## 13. SimX model and performance counters

[`sim/simx/raster/raster_core.cpp`](../../sim/simx/raster/raster_core.cpp)
mirrors the RTL 1:1 for trace-diffable parity: the same header → pid-list →
prim-record fetch phases (modeled as cache-line fetches against the rcache),
the same static bin striping, the same TE/BE walk, early-Z, packer, and
fragment-launch shape; [`raster_geom.cpp`](../../sim/simx/raster/raster_geom.cpp)
models the geometry front end. The `graphics_parity` and `model_parity` CI
cases hold the two in lockstep.

Perf: MPM class `RASTER` (12) — `RASTER_READS` (0xB03), `RASTER_LAT` (0xB04),
`RASTER_ST` (0xB05): fetch requests, accumulated outstanding-read latency,
and output-stall cycles per engine.
