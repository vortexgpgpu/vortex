# Rasterizer (RASTER)

**Scope:** the rasterizer: the record and tile-buffer formats it reads, the
software that builds them, its DCRs, the fetch, the coverage walk, early-Z,
fragment packing and launch, and the fragment shader's side of the contract.
Covers the RTL ([`hw/rtl/raster/`](../../hw/rtl/raster/)), the SimX model
([`sim/simx/raster/raster_core.cpp`](../../sim/simx/raster/raster_core.cpp)),
the record ABI ([`sw/common/vx_gfx_abi.h`](../../sw/common/vx_gfx_abi.h),
[`gfx_frontend_abi.h`](../../sw/common/gfx_frontend_abi.h)) and the producers
([`sw/gfx/gfx_frontend_k.h`](../../sw/gfx/gfx_frontend_k.h),
[`sw/runtime/common/graphics.cpp`](../../sw/runtime/common/graphics.cpp)). Hub:
[`graphics_hardware_stack.md`](graphics_hardware_stack.md) (TEX, OM, early-Z
correctness). The fixed-function producer that replaces the SIMT setup and
binning is [`geometry_pipeline_architecture.md`](geometry_pipeline_architecture.md);
the driver side is [`graphics_software_stack.md`](graphics_software_stack.md).

![Rasterizer microarchitecture in the device](../assets/img/raster_microarchitecture.svg)

---

## 1. What does it do, and why does it exist?

RASTER turns set-up primitives into fragment warps. It is a cluster-shared
fixed-function engine in a **sort-middle** pipeline: a producer sets up the
draw's primitives and sorts them by screen bin; each engine walks its bins'
coverage and pushes the covered pixels, packed into warps, onto the cores that
own them. There is no shader-issued raster instruction and no polling.

Key concepts:

- **Bin:** a 2^`BIN_LOG_SIZE` = 128-pixel square. Bins are the unit of work
  distribution and of ordering.
- **Block:** a 4-pixel square, where the coarse walk stops. **Quad:** 2×2
  pixels, four adjacent lanes of a warp.
- **Record:** a primitive's `rast_prim_t`, indexed by **pid**, its number
  within the pass. The **head** (rectangle, edges, depth plane, words 0–13) is
  what the walk reads.
- **Engine:** one `VX_raster_core`. There are N = `NUM_CLUSTERS ×
  NUM_RASTER_CORES`; engine i walks bins b with b mod N = i. **Slice:** one of
  `NUM_SLICES` coverage walkers in an engine.
- **Stamp:** a covered quad with its sample masks and pid. **Wave:** the stamps
  of one block. **Owner core:** the core that shades a bin's pixels.

---

## 2. How do you use it?

### 2.1 DCR state

Defined in [`VX_types.toml`](../../VX_types.toml), latched by
[`VX_raster_dcr.sv`](../../hw/rtl/raster/VX_raster_dcr.sv). The DCR bus is
broadcast to every engine. Buffer and scissor DCRs are not reset and persist
across draws, so a draw programs every register it depends on. `SAMPLES` and
the early-Z gate reset to one sample and off.

| addr | name | meaning |
|---|---|---|
| 0x060 | `RASTER_TBUF_ADDR` | tile-buffer base, a 64-byte-block address (byte address ≫ 6) |
| 0x061 | `RASTER_TILE_COUNT` | bin headers in the tile buffer |
| 0x062 | `RASTER_PBUF_ADDR` | `rast_prim_t` array base, 64-byte-block address |
| 0x063 | `RASTER_PBUF_STRIDE` | record stride in bytes, a multiple of 4 |
| 0x064 / 0x065 | `RASTER_SCISSOR_X` / `_Y` | draw rectangle `{max[31:16], min[15:0]}`, max exclusive |
| 0x066 / 0x067 | `RASTER_FRAG_ENTRY_LO/HI` | fragment-shader entry (the launch's `entry`) |
| 0x068 / 0x069 | `RASTER_FRAG_PARAM_LO/HI` | fragment-shader argument pointer (the launch's `param`) |
| 0x06A | `RASTER_SAMPLES` | 1, or 4 at the standard positions ([§3.6](#3-how-does-it-work)); others reserved |
| 0x0B0 / 0x0B1 | `GEOM_ARG_LO/HI` | non-zero at the kick: records come from GEOM, not TBUF/PBUF ([geometry §2](geometry_pipeline_architecture.md#2-how-do-you-use-it)) |

Snooped from the same bus: `KMU_STARTUP_ADDR0/1` (the `__vx_cta_entry` PC a
fragment warp starts at) and, with `VX_CFG_RASTER_EARLYZ_ENABLE`, the OM depth
DCRs `OM_ZBUF_ADDR`, `OM_ZBUF_PITCH`, `OM_ZBUF_SAMPLE_STRIDE`, `OM_DEPTH_FUNC`,
`OM_DEPTH_WRITEMASK`, `OM_DEPTH_FORMAT` and `OM_EARLYZ_SAFE`, the draw's
early-Z mode (`VX_OM_EARLYZ_*`).

### 2.2 Frame kick and drain

A draw is DCR writes, then a grid-less KMU launch (a grid dimension of 0). The
KMU ([`VX_kmu.sv`](../../hw/rtl/VX_kmu.sv)) walks no CTA for it and sends a
**frame kick** over `VX_raster_launch_if`, forked to every engine. Command order
puts the kick after the draw's DCR writes.

- The kick carries the draw's 8-bit launch context (`ctx_id`); every fragment
  launch of the draw carries it, so the CTA dispatcher reruns the startup stub
  on lanes that ran an earlier draw.
- `busy` rises at the kick and falls when the engine is drained: fetch idle,
  nothing in the edge or slice pipelines, packer and launch empty, early-Z idle
  and its depth writes accepted by the ocache.
  An engine with no bins this frame drains at once (not in GEOM mode).
- Engine `busy` feeds the cluster's `gfx_busy` and the device busy tree, so the
  host's drain fence covers raster, shader and OM. The host drains one frame
  before the next kick.

### 2.3 Primitive record (`rast_prim_t`)

[`vx_gfx_abi.h`](../../sw/common/vx_gfx_abi.h): 55 32-bit little-endian words,
220 bytes, indexed by pid. Formats: `FloatE` = Q15.16 (edges), `FloatA` = Q7.24
(planes). A record has two forms. A **native** record (draws of
`setup_vertex_t` vertices) carries its varyings as planes. A **VS-record**
record (draws fed from vertex-shader output records, the Vulkan path) carries
coverage and depth only; its varyings come from `rast_vary_t`, and some free
planes hold per-primitive values.

| words | bytes | field | native | VS-record | read by |
|---|---|---|---|---|---|
| 0–1 | 0–7 | `scissor_x`, `scissor_y` | rectangle `{max[31:16], min[15:0]}` (viewport ∩ scissor ∩ bbox) | same | walk |
| 2–10 | 8–43 | `edges[3]` `{A, B, C}` Q15.16 | edge equations | same | walk; native FS |
| 11–13 | 44–55 | `attribs.z` Q7.24 | depth plane | same | early-Z, FS |
| 14–16 | 56–67 | `attribs.r` | varying plane | word 14: depth bias (`SETUP_PRIM_DEPTH_BIAS`) | FS |
| 17–19 | 68–79 | `attribs.g` | varying plane | point centre and size | FS |
| 20–22 | 80–91 | `attribs.b` | varying plane | line stipple plane | FS |
| 23–31 | 92–127 | `attribs.a, u, v` | varying planes | smooth-line across, along, size | FS |
| 32–34 | 128–139 | `attribs.rhw` | 1/w plane | unset | FS |
| 35–40 | 140–163 | `attribs.w0, w1` | varying planes | float depth plane (35–37), its origin (38–39) | FS |
| 41–52 | 164–211 | `attribs.w2–w5` | varying planes | unset | FS |
| 53 | 212–215 | `facing` | 1 = source triangle wound backwards | same | FS |
| 54 | 216–219 | `rhw_scale` | factor folded into `rhw` | unset | FS |

- The walk reads words 0–10, plus 11–13 with early-Z: one 11- or 14-word burst.
  The fragment shader reads the rest by pid.
- The rectangle is the primitive's own: a viewport array selects its scissor per
  primitive with no register table. The walk intersects it with the
  `RASTER_SCISSOR` rectangle.
- A pixel is inside when `E_k(x, y) = A_k·x + B_k·y + C_k` ≥ 0 for k = 0..2,
  with the top-left rule on ties ([§3.6](#3-how-does-it-work)).
- Native varying planes are perspective-premultiplied (`a·(1/w)`) and `rhw`
  holds the max-normalized 1/w plane; `gl_FragCoord.w` = `interp(rhw) /
  rhw_scale`. The `rast_attribs_t` comment in `vx_gfx_abi.h` gives the
  interpolation contract.
- **Fragment read set** (`GFX_FS_PRIM_READ_MASK`,
  [`gfx_frontend_abi.h`](../../sw/common/gfx_frontend_abi.h)): the 25 words of a
  VS-record record the Vulkan fragment shader reads, byte offsets 44–163 in the
  table's VS-record column plus `facing` at 212. It never reads the edges. GEOM
  writes only these words.

![Tile buffer and primitive record layout](../assets/img/raster_tilebuf_layout.svg)

### 2.4 Varying record (`rast_vary_t`)

[`gfx_frontend_abi.h`](../../sw/common/gfx_frontend_abi.h): 14 words, 56 bytes,
indexed by pid, written by the SIMT front end and GEOM for VS-record draws. The
fragment shader interpolates varyings straight from the VS output records.

| words | field | meaning |
|---|---|---|
| 0–8 | `bary[3][3]` (float) | per vertex i, a plane F_i = `bary[i][0]·x + bary[i][1]·y + bary[i][2]` at integer pixel (x, y), half-pixel offset folded in; β_i = F_i / ΣF. Planes of the **source** triangle, so clipping never touches a varying. A line keeps two planes, a point one. |
| 9–11 | `vrec[3]` | VS record index of each vertex; a flat input reads `vrec[0]` or `vrec[2]` by the provoking-vertex mode |
| 12 | `vp_layer` | viewport in bits 15:0, layer in bits 31:16 (`RAST_VARY_VP_LAYER`) |
| 13 | `prim_id` | `gl_PrimitiveID`, or the primitive record index (`PIPE_LIST_AUX_PRIMREC`) |

### 2.5 Tile buffer

Two dense blocks, back to back (figure above). The header grid is first:
`rast_bin_header_t` ([`vx_gfx_abi.h`](../../sw/common/vx_gfx_abi.h)), 3 words.

| word | field | meaning |
|---|---|---|
| 0 | `{bin_y[31:16], bin_x[15:0]}` | bin coordinates in bins; pixel origin = `bin_x ≪ BIN_LOG_SIZE` |
| 1 | `pids_offset` | absolute word index into `sorted_pids` |
| 2 | `pids_count` | primitives overlapping the bin |

- **No divides, no pointers.** The device front end emits the dense grid
  (`num_bins = bin_cols × bin_rows`, row-major), so bin b's header is at
  `tbuf + 12·b`. The pid lists start at `pids_base = tbuf + 12·num_bins`, and
  bin b's list at `pids_base + 4·pids_offset`. The host oracle emits only
  touched bins; `TILE_COUNT` names the emitted count either way.
- **An empty bin** (`pids_count = 0`) is skipped in one step, with no pid fetch:
  the buffers persist across draws, so a fetch would return a stale pid.
- **Per-bin pid order is submission order.** The sort is stable, which is what
  orders same-pixel blending ([§3.11](#3-how-does-it-work)).

### 2.6 Producers

Every producer bins at `VX_CFG_RASTER_BIN_LOG_SIZE`; the engine scales
`bin_x`/`bin_y` by exactly that size.

- **SIMT front end** ([`gfx_frontend_k.h`](../../sw/gfx/gfx_frontend_k.h)), the
  default: nine CP-sequenced launches per pass. `setup_k` (stages SETUP, SCAN,
  EMIT) writes the dense `rast_prim_t` array, a bbox per record and, for
  VS-record draws, `rast_vary_t`. `binning_k` then runs a stable counting sort:

  | stage | work | shape |
  |---|---|---|
  | `BCOUNT` | per record, bins its bbox overlaps | grid-strided over records |
  | `BSCAN` | prefix sum of the counts: each record's key offset | CTA scan |
  | `BEMIT` | keys `(bin_id ≪ PIPE_PRIM_BITS) \| pid` | grid-strided over records |
  | `BHIST` | per-bin key histogram | bin-striped blocks |
  | `BBASE` | prefix sum of bin counts; writes every header | CTA scan |
  | `BSCATTER` | stable scatter of pids into `sorted_pids` | bin-striped blocks |

  Binning is conservative (bbox overlap); the tile engine rejects the extra
  bins at one evaluation each ([§3.5](#3-how-does-it-work)).
- **GEOM** builds no tile buffer: it hands records to step 4 directly
  ([geometry doc](geometry_pipeline_architecture.md)).
- **Host oracle** `graphics::Binning()`
  ([`graphics.cpp`](../../sw/runtime/common/graphics.cpp)): the same setup
  source, serialized into the same layout; used by tests.

A pass holds at most `GFX_RASTER_MAX_PRIMS` = 2^16 records (16-bit pids). A
front-end pass takes at most `PIPE_PASS_MAX_PRIMS` = 21,845 primitives (3
records each at most); a larger draw runs as consecutive passes starting at
`pipe_arg_t::prim_base`, each with its own records, bins and frame kick.

### 2.7 Fragment-shader contract

Intrinsics in [`vx_graphics.h`](../../sw/kernel/include/vx_graphics.h); payload
macros in [`vx_gfx_abi.h`](../../sw/common/vx_gfx_abi.h).

| CSR | address | lane value |
|---|---|---|
| `VX_CSR_FRAG_POS` | 0xCE2 | `{covered[31], y[30:16], x[15:0]}` |
| `VX_CSR_FRAG_PID` | 0xCE3 | the quad's pid |
| `VX_CSR_FRAG_MASK` | 0xCE4 | the pixel's sample coverage (bit k = sample k; bit 0 alone at 1 sample) |
| `VX_CSR_FRAG_ZMASK` | 0xCE5 | the covered samples that passed early-Z (= `FRAG_MASK` where early-Z did not test) |

- One lane is one pixel; lane l holds sub-pixel `l & 3` of its quad, at
  `(2·qx + (sub & 1), 2·qy + (sub ≫ 1))`. `vx_frag_load` fills
  `frag_payload_t {pos, pid}` from two CSR reads.
- **Helper lanes:** a lane whose pixel the primitive misses still runs, for its
  neighbours' derivatives (`vx_quad_ddx/ddy`, texture LOD), but must not export.
  `covered` gates the export, never the thread mask. Lanes past the warp's last
  quad are inactive.
- **Records read:** a native-path shader loads the whole `rast_prim_t` and
  recomputes its edge values from the edges and its pixel. A VS-record shader
  loads only the read set ([§2.3](#23-primitive-record-rast_prim_t)) and its
  `rast_vary_t`.
- **Export order:** the shader brackets its export with `vx_frag_order_wait()`
  and `vx_frag_order_release()` ([§3.11](#3-how-does-it-work)).

---

## 3. How does it work?

The figure at the top shows the rasterizer in the device: the tile buffer and
records in memory, the DCRs and the KMU's frame kick, one engine's stages, and
the owner core that runs the fragment warps. The steps below walk one bin
through it. In GEOM mode the cluster's geometry front end (`VX_geom_core`, one
per cluster) replaces steps ①–③: records arrive on the engine's
`VX_geom_rec_if` in primitive order, already set up, the same stream to every
engine of the cluster.

**Decision: sort-middle with static bin ownership.** Primitives are sorted by
bin in memory (or streamed in order by GEOM), and each bin has one engine, one
slice and one owner core, all fixed by its coordinates. Per-pixel order then
follows from in-order processing per bin, with no global reorder buffer. The
alternative, dynamic work distribution, needs reordering before the OM.

**Decision: push launch.** The engine launches fragment warps with their stamps
attached; the shader has its pixel at its first instruction and never fetches
it. This is the mainstream GPU shape: pixel waves carry their payload. A
shader-issued fetch would need a raster instruction and polling.

### 3.1 ① Bin header fetch

[`VX_raster_mem`](../../hw/rtl/raster/VX_raster_mem.sv), state `TILE`. Engine i
starts at header i and strides by N headers. It walks
`(TILE_COUNT + N − 1 − i) ≫ log2(N)` headers, so N must be a power of two
([§5](#5-what-are-its-limits)). One 3-word masked request per header; an empty
bin goes to the next header (or idle). Requests go through a
`VX_mem_scheduler` into the cluster's **rcache** (raster cache) via a
`VX_lsu_adapter`.

### 3.2 ② Pid stream

State `PRIM`: the bin's pids, one word per request, pipelined. Each pid takes a
sequence number. A credit counter caps pids in flight at `QUEUE_SIZE − 1`
(`QUEUE_SIZE` = `VX_CFG_RASTER_MEM_FIFO_DEPTH` = 8), so every returning record
finds a slot.

### 3.3 ③ Record fetch and reorder

Each returned pid enters a pipelined multiplier (`pid × PBUF_STRIDE`); the
product addresses one 11-word request (14 with early-Z). The pid and sequence
number ride in the tag. A response writes `{bin origin, rectangle ∩ draw
rectangle, edges[, depth plane], pid}` into slot `seq` of an 8-entry
**reorder buffer**; the output takes the head slot only when it is present. An
rcache hit can overtake an earlier miss, so this keeps the output in the bin's
pid order. After the bin's last response the FSM returns to `TILE`.

### 3.4 ④ Edge evaluation

[`VX_raster_edge`](../../hw/rtl/raster/VX_raster_edge.sv) evaluates the three
edges at the bin origin on an `LATENCY_IMUL` multiplier pipeline and replaces
each `C`; from here the walk uses bin-local coordinates and add/shift only.
[`VX_raster_extents`](../../hw/rtl/raster/VX_raster_extents.sv) computes per
edge `extent_k = (max(0, A_k) + max(0, B_k)) · 2^BIN_LOG_SIZE`, the largest
increase of the edge across a bin, so a square-vs-half-plane test is one corner
evaluation plus a shift. A `VX_stream_switch` sends the record to slice
`(bx + by) mod NUM_SLICES`. Every primitive of a bin goes to one slice, so a
pixel's fragments stay in primitive order at any slice count.

### 3.5 ⑤ Tile engine

[`VX_raster_te`](../../hw/rtl/raster/VX_raster_te.sv), the first stage of a
[`VX_raster_slice`](../../hw/rtl/raster/VX_raster_slice.sv), walks a 4-ary
subdivision from the bin down to blocks.

- State per square: origin, level, the three edge values at its origin.
- **Reject** when `E_k(origin) + (extent_k ≫ level) < 0` for any edge: this is
  where conservative binning is corrected.
- A square at block size goes to the block engine. Otherwise its four children
  (`E(child) = E(parent) + i·(A ≪ s) + j·(B ≪ s)`) go to four quadrant FIFOs;
  child 0 can bypass its FIFO. The FIFOs drain before new input is taken, so
  the walk is depth-first and bounded. A ready FIFO entry is granted before the
  bypass, and which entries are ready depends on how long the block output
  stalled, so the block order of a large primitive follows backpressure (§5).
- Each FIFO holds `4^(BIN_LOG_SIZE − BLOCK_LOG_SIZE)` = 1,024 entries at the
  defaults: the area cost of coarse bins.

### 3.6 ⑥ Block engine and quad evaluator

[`VX_raster_be`](../../hw/rtl/raster/VX_raster_be.sv) splits a block into its
`(2^(BLOCK_LOG_SIZE−1))²` = 4 quads and
[`VX_raster_qe`](../../hw/rtl/raster/VX_raster_qe.sv) tests every pixel of all
of them in parallel against the three edges and the rectangle.

- **Samples.** At `RASTER_SAMPLES` = 4 each sample is tested at the standard
  offsets `(−2,−6), (6,−2), (−6,2), (2,6)` (1/16 pixel, from the pixel centre)
  and each pixel carries a 4-bit mask; a quad is emitted when any sample is
  covered. At one sample only bit 0 is used.
- **Fill rule.** Vulkan's top-left rule: a sample with `E = 0` is covered only
  if the edge is top-left (`A > 0`, or `A = 0` and `B > 0`). Two triangles
  sharing an edge see opposite gradients, so a shared-edge sample is covered
  exactly once.
- Out: `raster_quad_t` ([`VX_raster_pkg.sv`](../../hw/rtl/raster/VX_raster_pkg.sv)),
  in waves of `OUTPUT_QUADS` = `NUM_THREADS` slots, one block and one primitive
  per wave, buffered `QUAD_FIFO_DEPTH` deep.

| stamp field | width | meaning |
|---|---|---|
| `pos_x`, `pos_y` | `VX_RASTER_DIM_BITS − 1` = 14 each | quad position (pixel / 2) |
| `mask` | 4 × 4 | per-pixel sample coverage |
| `pid` | 16 | primitive index |

The launched stamp, `raster_stamp_t`, adds `zmask` (4 × 4) above the position
when early-Z is built: each pixel's covered samples that passed early-Z, equal
to `mask` where early-Z did not test.

### 3.7 ⑦ Early-Z

[`VX_raster_earlyz`](../../hw/rtl/raster/VX_raster_earlyz.sv), per slice,
in the draw's early-Z mode (`OM_EARLYZ_SAFE`): evaluates each covered pixel's
plane depth (bit-identical to the shader's late-Z), reads depth through the
OM's coherent **ocache**, and clears the pixels that fail. Only a D24S8 plane
is tested. The modes and the correctness argument are in
[graphics hardware stack §3.3](graphics_hardware_stack.md#3-how-does-it-work):

| draw | compare | after the reads |
|---|---|---|
| owned or owned ordered, depth writes on | exact function | writes each surviving sample's depth (bytes 0–2; stencil kept) |
| owned or test, depth writes off | exact function | — |
| test, depth writes on | strictly behind | — |

A wave runs RUN (the reads), then WRITE in an owned draw, then SEND, so the
next wave's reads issue after this wave's writes. Each pixel belongs to one
slice, whose waves arrive in primitive order, and the ocache serves a port's
requests in order, so every read sees exactly the earlier primitives' depth.
With several ocache ports (`OCACHE_NUM_BANKS` > 1) a read could pass a write
on another port, so in an owned draw an engine holds its reads while any of
its writes is outstanding. A simulation check compares every read against the slice's own
writes. The write leg keeps `busy` up and holds the OM flush
([`VX_graphics`](../../hw/rtl/VX_graphics.sv)) until the ocache has accepted
every write.

Under 4× MSAA each covered sample reads its own depth image
(`ZBUF_SAMPLE_STRIDE` apart, four reads back to back); a pixel is culled only
when every covered sample fails, and a pixel that keeps any sample keeps its
whole mask, since the shader's input sample mask is the rasterized one. The
stamp's `zmask` names the samples that passed (`FRAG_ZMASK`). An owned draw
tests and writes each sample, and its shader exports only the `zmask` samples,
so a sample that failed is not written over a nearer one.
Slice outputs merge round-robin
([`VX_raster_bus_arb`](../../hw/rtl/raster/VX_raster_bus_arb.sv)) into one stamp
stream per engine.

### 3.8 ⑧ Packing

[`VX_raster_packer`](../../hw/rtl/raster/VX_raster_packer.sv) compacts waves
into full warps of `NUM_THREADS / 4` quads. A quad takes 4 lanes even when
partly covered (helper lanes). It scans the input wave one slot per cycle and
appends covered quads. It flushes when the warp is full, before a quad that
hits a pixel already buffered (same-pixel fragments land in different, ordered
warps, which the OM interlock relies on), before a wave of another owner core,
and once the engine upstream of it is drained: fetch idle, nothing in the edge,
slice or early-Z pipelines, no wave on its input. That last flush closes the
draw's tail warp; no other rule closes a partial warp, so the warps a draw
launches depend on its quad order alone, never on timing.

Holding a partial warp never stalls the packer's input, and nothing upstream
waits on a fragment that has not launched: fetch and early-Z wait only on
memory (early-Z reads committed depth), the OM interlock holds only fragments
it has admitted, and the primitive-order merge (§3.11) waits only on launched
warps. So the next quad or the drain always arrives.

**Owner core** (`raster_owner()`,
[`VX_raster_pkg.sv`](../../hw/rtl/raster/VX_raster_pkg.sv)):
`owner = ((qx ≫ (BIN_LOG_SIZE − 1)) + (qy ≫ (BIN_LOG_SIZE − 1))) mod NUM_CORES`,
i.e. `(bx + by) mod NUM_CORES` within the cluster. A pixel always lands on one
core; a wave comes from one block, so one owner, and a warp never mixes owners.

### 3.9 ⑨ Launch

[`VX_raster_launch`](../../hw/rtl/raster/VX_raster_launch.sv) turns a packed
warp into one launch on the KMU launch bus, merged with compute launches by
[`VX_kmu_bus_arb`](../../hw/rtl/core/VX_kmu_bus_arb.sv) and routed by `dest`
(the owner core's global index):

- **Header beat:** a `kmu_req_t` for a one-warp CTA: PC = the snooped
  `__vx_cta_entry`, `entry` = `FRAG_ENTRY`, `param` = `FRAG_PARAM`, no LMEM,
  grid (1,1,1), `block_dim = (4 × quads, 1, 1)`, `has_lane_payload`.
- **Payload beat:** each quad's stamp striped over its 4 lanes: 76 bits, 19 per
  lane (two 14-bit positions, 16 mask bits, 16 early-Z mask bits, 16-bit pid),
  or 60 bits, 15 per lane, without early-Z built.

`valid` holds from header to payload, so the arbiters keep the two together.
The builder launches at most one warp every 3 cycles.

### 3.10 ⑩ Dispatch

[`VX_cta_dispatch`](../../hw/rtl/core/VX_cta_dispatch.sv) admits the header like
any CTA. A header with a lane payload waits for the payload beat, whose words
replace the computed thread indices in the warp's lane records. The record is
in the warp's launch-register RAM before the warp starts, so its stamp is
readable at the first instruction with no memory traffic; the `FRAG_*` CSRs
gather a quad's four slices. A core takes at most one launch every 3 cycles.

### 3.11 ⑪ Primitive-order merge

Fragment warps of one core may run out of order; their output merge must not,
where they share a pixel. [`VX_frag_order`](../../hw/rtl/core/VX_frag_order.sv)
(in [`VX_frag_order_unit`](../../hw/rtl/core/VX_frag_order_unit.sv), beside the
warp scheduler; SimX `FragOrder` in the SFU) gives each fragment warp a
**ticket** at launch. `vx_frag_order_wait()` / `vx_frag_order_release()`
(`custom1` funct3 = 4, funct2 0 / 1, warp-stalling) bracket the export: a wait is
granted once every older warp on the core that **may cover one of its pixels**
has released.

- "May cover" is a footprint overlap: the warp's quad bounding box and an
  `S × S`-quad periodic occupancy signature, `S` = 8 (64 bits),
  captured against the tickets held at launch. A release clears its column from
  every waiting warp's row.
- Vulkan orders fragment operations per sample, and a pixel always shades on
  one core in launch (primitive) order, so this orders every overlapping pair;
  disjoint warps skip the wait.
- `FRAG_RELEASE` also waits for the warp's export stores to drain; a warp that
  never waits releases at exit.

The full order chain: per-bin pid order (§2.5) → in-order fetch (§3.3) → one
slice per bin (§3.4) → packer flushes (§3.8) → one owner core per pixel, in-order
launch (§3.9, §3.10) → this merge → the OM's same-pixel interlock, or its
in-order writes for a fragment that bypasses the read.

---

## 4. How is it made fast and efficient?

No gate toggles these optimizations, so their gains are estimates from the
design numbers unless a gate entry is named.

### 4.1 Head-only record fetch

- **Problem:** a `rast_prim_t` is 220 bytes, and the walk fetches a record once
  per (bin, primitive) pair.
- **Mechanism:** the walk's words (rectangle, edges, depth plane) are words
  0–13 of the record; ③ reads them as one 11-word request (14 with early-Z).
- **Gain:** 44 or 56 bytes per pair instead of 220 (−80 % or −75 %).
- **Cost:** the record layout is fixed by the walk: the head must stay first.

### 4.2 Pipelined fetch with a reorder buffer

- **Problem:** each record read is an rcache round trip; one at a time, a bin
  of k primitives costs k round trips.
- **Mechanism:** ② streams pids while ③ fetches records, up to 7 in flight
  (credit `QUEUE_SIZE` − 1). Hits may overtake misses; the 8-entry reorder
  buffer restores the bin's pid order.
- **Gain:** up to 7 round trips overlap, so a bin of k primitives costs about
  k / 7 round trips when the rcache latency dominates.
- **Cost:** the 8-entry reorder buffer and a sequence number in each tag.

### 4.3 Edges at the bin origin, extents precomputed

- **Problem:** testing a square against an edge needs `A·x + B·y + C`, two
  multiplies per edge per square or pixel.
- **Mechanism:** ④ evaluates the three edges once per record at the bin origin
  on six 3-cycle multipliers and computes each edge's extent across a bin. From
  there ⑤ and ⑥ use bin-local coordinates, adds and shifts only: a child square
  is its parent plus shifted `A` and `B`, and a square-vs-edge test is one
  corner value plus the extent shifted by the level.
- **Gain:** 6 multipliers per engine; the walk's up to 1,365 square tests and
  16 pixels × 4 samples per block need none.
- **Cost:** 3 cycles of latency per record in ④.

### 4.4 Hierarchical tile walk

- **Problem:** a bin holds 1,024 blocks. Testing every block of every
  (bin, primitive) pair costs 1,024 cycles per pair, most of them on empty
  blocks for a small primitive.
- **Mechanism:** ⑤ descends a 4-ary tree from the bin to blocks and drops every
  square the primitive misses (§3.5).
- **Gain:** a primitive inside one block costs 1 + 4 × 5 = 21 square tests;
  a fully covered bin costs 1,365 for its 1,024 blocks.
- **Cost:** 4 quadrant FIFOs of 1,024 entries per slice ([§4.9](#49-storage-and-arithmetic-mapping));
  33 % more cycles than a flat scan on a fully covered bin.

### 4.5 Early-Z

- **Problem:** a fragment that fails the depth test still costs its lanes in a
  fragment warp, the shader's texture reads and the OM's depth
  read-modify-write.
- **Mechanism:** ⑦ tests each covered pixel against depth before packing and,
  in an owned draw, writes the survivors' depth in primitive order (§3.7), so
  the test is exact and the OM's depth write disappears. ⑧ drops a quad left
  with no covered pixel. Under 4× MSAA the four sample reads are issued back to
  back, so their latencies overlap.
- **Gain:** not measured (no `sim_gate` entry compares it). Per culled quad:
  4 lanes, and a whole warp when every quad of it is culled.
- **Cost:** one depth read per covered pixel (four under 4× MSAA) through the
  ocache, before shading, and in an owned draw one write per surviving pixel
  (the OM's write moves here); the early-Z pipeline per slice. Only in a draw
  whose mode enables it.

### 4.6 Warp packing

- **Problem:** a wave holds one block's quads (at most 4). Launched as is, a
  warp of `NUM_THREADS / 4` quads is partly empty: at NT = 32 a full block
  fills 4 of 8 quad slots; an edge block with 1 covered quad fills 1.
- **Mechanism:** ⑧ appends the covered quads of successive waves into one warp
  until it is full or a flush rule applies (§3.8).
- **Gain:** up to `NUM_THREADS / 4` quads per launch: at NT = 32, half the
  launches for full blocks. NT = 4 (one quad per warp) gains nothing.
- **Cost:** one wave slot per cycle (`NUM_THREADS` cycles per block); quads
  held through an input pause launch only when the warp fills or the draw
  drains.

### 4.7 Stamps in the launch

- **Problem:** a fragment warp needs each lane's pixel, coverage and pid. In
  memory, that is a write by the engine and a read by every warp.
- **Mechanism:** ⑨ sends each quad's stamp in the launch's payload beat,
  and ⑩ writes it into the warp's launch registers (§3, push launch).
- **Gain:** no memory traffic for stamps; the shader reads its stamp with two
  CSR reads.
- **Cost:** the launch bus is `max($bits(kmu_req_t), NT × 19)` bits wide (`NT × 15`
  without early-Z).

### 4.8 Footprint skip in the primitive-order merge

- **Problem:** strict launch order makes every fragment warp wait for every
  older warp on its core, sharing a pixel or not.
- **Mechanism:** ⑪ compares footprints (quad bounding box and a 64-bit
  occupancy signature) at launch; a warp waits only for older warps it may
  overlap.
- **Gain:** disjoint warps run their merge without waiting. `FRAG_SKIPS`
  counts them; no gate compares it with strict launch order (the known-bad
  control `VX_DBG_FRAG_ORDER_MODE=0`).
- **Cost:** a `NUM_WARPS` × `NUM_WARPS` conflict matrix and one footprint per
  warp per core.

### 4.9 Storage and arithmetic mapping

| structure | size | FPGA | ASIC |
|---|---|---|---|
| ⑤ quadrant FIFOs | 4 × 1,024 × 132 b per slice | BRAM (`FORCE_BRAM` from 64 entries) | SRAM macro |
| ③ reorder buffer, quad FIFO | 8, 32 entries | LUTRAM or flops | flops |
| ④ edge multipliers, ③ `pid × PBUF_STRIDE`, ⑦ plane products | 3-cycle pipelines | DSP48E2 | multiplier cells |

**Gain:** at c4a8d1956 (key `raster`): Vivado 8 BRAM, 1,438 LUTRAM, 38 DSP;
Yosys ASAP7 3,728 µm² of SRAM in 19,053 µm².

**Cost:** the quadrant FIFOs are the area that grows with `BIN_LOG_SIZE`
(4× per step).

### 4.10 Timing closure

| step | technique |
|---|---|
| ③ | the reorder buffer's output register loads the slot the head will point at next, so the slot multiplexer ends at a flop instead of feeding ④'s multipliers |
| ⑤ | the overlap test, `E + (extent ≫ level) − bias`, is one 3:2 compressor and one add |
| ⑥ | each sample offset is folded with the origin term into one compressor and one add (`raster_sample_corg`) |
| ⑦ | each pixel's plane sum without the sample offset is made before the depth reads; a sample adds its offset when its read returns |

**Gain:** Vivado 306.5 MHz, Yosys ASAP7 1,067 MHz at c4a8d1956 (key
`raster`); the gain of each technique is not measured.
**Cost:** none in cycles.

### 4.11 Performance model

**Throughput, per engine, from design numbers** (defaults: 128-pixel bins,
4-pixel blocks):

| stage | rate |
|---|---|
| fetch (§3.1–3.3) | one 11/14-word record request per (bin, primitive) pair, through the rcache, 7 in flight |
| tile engine (§3.5) | one square per cycle per slice; a fully covered bin is 1,365 squares for 1,024 blocks |
| block engine (§3.6) | one block (4 quads, 16 pixels) per cycle per slice |
| packer (§3.8) | one wave slot per cycle, covered or not: a block costs `NUM_THREADS` cycles |
| launch, dispatch (§3.9, §3.10) | one warp (`NUM_THREADS / 4` quads) per 3 cycles; one launch per 3 cycles per core |

So an engine emits at most min(4 / `NUM_THREADS`, `NUM_THREADS` / 12) quads per
cycle: 1 quad per 3 cycles at NT = 4, 0.5 at NT = 8, 0.25 at NT = 16, whatever
the slice count. Slices add tile-engine and early-Z bandwidth for large bins,
not output rate.

**Scaling:**

| axis | mechanism | order guarantee |
|---|---|---|
| engines (N) | bin b to engine b mod N (§3.1) | a bin has one engine |
| slices per engine | bin to slice (bx + by) mod S (§3.4) | a bin's primitives walk on one slice, in pid order |
| fetch | pid stream ∥ record fetches, credit-bounded (§3.2) | reorder buffer: output in list order |
| cores | owner (bx + by) mod cores (§3.8) | a pixel shades on one core, in submission order |

**Counters:** MPM class `RASTER` (12): `RASTER_READS` (0xB03), `RASTER_LAT`
(0xB04), `RASTER_ST` (0xB05): fetch requests, summed outstanding-read latency,
output-stall cycles; `RCACHE_READS`, `_MISS_R`, `_BANK_ST`, `_MSHR_ST`
(0xB06–0xB09). Core class: `FRAG_WAITS` (0xB18), `FRAG_SKIPS` (0xB19), the
merge's waits and the waits granted while an older ticket was held.

**Measured:** cycles in `ci/baselines/sim_gate/sim_graphics.json`
(`sim_graphics:raster:rtlsim`, `…:draw3d-evilskull:…`, `…:om:…`,
`…:tex:…`); area and Fmax under key `raster` in
`ci/baselines/synthesis/{beacon,beacon_asic,xilinx,yosys}/graphics.json` (and `gfx`, `gfxvm` in the
`xilinx` and `yosys` ones). At
c4a8d1956 (NT = 16, W = 16): Vivado 16,226 LUT, 15,082 FF, 38 DSP, 8 BRAM at
306.5 MHz; Yosys ASAP7 19,053 µm² at 1,067 MHz.

---

## 5. What are its limits?

- **Pass size:** 2^16 records (16-bit pid); 65,535 bin headers (16-bit
  `TILE_COUNT`). The host oracle rejects a larger scene; the device front end
  splits draws into passes ([§2.6](#26-producers)).
- **Target:** 2^15 = 32,768 pixels per axis (`VX_RASTER_DIM_BITS` = 15).
- **Samples:** 1 or 4. Early-Z tests D24S8 only, in the mode the driver sets
  in `OM_EARLYZ_SAFE`.
- **Threads:** `NUM_THREADS` must be a multiple of 4 (asserted in the packer
  and launch builder).
- **Engine count:** with the bin-list fetch, N must be a power of two. The
  per-engine header count is `≫ log2(N)` (`CLOG2`), so for N = 3 an engine
  walks about a quarter of its bins instead of a third. Not asserted; GEOM mode
  is unaffected (it uses `bin mod N`).
- **Errors:** none reported. A stale or wrong `TILE_COUNT`, pid list or stride
  is read as given; the DCRs persist across draws.
- **Frames serialize:** one frame drains before the next kick.
- **Timing-independent packing:** the waves are a function of the quad order,
  but that order can still follow timing in up to three places:
  - the round-robin merge of several slices' outputs (§3.7);
  - the tile engine (§3.5): the next square is the first quadrant FIFO's ready
    entry, else the bypass, and which entries are ready depends on how long
    the block output stalled, so a primitive larger than a block can emit its
    blocks in an order that follows backpressure;
  - early-Z in a draw that discards (the read-only, strictly-behind test),
    which culls against the depth the OM has committed when it reads. In every
    other early-Z draw the culled set is a function of the draw stream.

---

## 6. How is it checked and configured?

**SimX model** ([`raster_core.cpp`](../../sim/simx/raster/raster_core.cpp)): the
same fetch phases (cache-line fetches through the rcache), walk, early-Z,
packer and launch shape; the coverage math is the shared
[`gfx_frag_rast.h`](../../sw/common/gfx_frag_rast.h). It approximates the
engine and core mapping: SimX models one engine per cluster
(`NUM_RASTER_CORES` is not modelled), gives a cluster the bins whose
`bin mod (total cores)` falls in its core range, and picks the owner core as
`bin mod cores` with `bin = by · bin_cols + bx`. The RTL stripes by engine
(`bin mod N`) and picks `(bx + by) mod cores`. The two agree on one cluster
with one core, and on one cluster whenever `bin_cols mod cores` = 1.

**Tests:**

| level | cases |
|---|---|
| unit RTL | `hw/unittest/raster_core` |
| apps, SimX and rtlsim | `ci/testcases/graphics.yaml`: `gfx_raster-*`, `gfx_raster-redraw-*`, `gfx_raster-scissor-*`, `gfx_draw3d-*` |
| multi-core, multi-cluster, multi-draw | `ci/testcases/graphics_parity.yaml`: both drivers against one golden image, tolerance 0 |
| Vulkan | `ci/testcases/vulkan.yaml` (`gfx-blendorder`, `gfx-cullmatrix-*`, …) |
| model parity and cycles | `sim_gate`: `ci/testcases/sim_graphics.yaml` |
| early-Z order | `gfx_raster-earlyz-write*` and `gfx_draw3d-earlyz-*`: the cull count against the in-order replay; SimX `VX_DBG_EARLYZ_REQ_DELAY` and `VX_DBG_OM_REQ_DELAY` add cycles to early-Z's and the OM's ocache requests, which must leave every count unchanged |
| cost | `logic_gate` / `fpga_gate` / `asic_gate` key `raster` |

**Knobs** ([`VX_config.toml`](../../VX_config.toml) `[raster]`):

| knob | default | meaning |
|---|---|---|
| `VX_CFG_NUM_RASTER_CORES` | `max(1, ⌈cores / 16⌉)` | engines per cluster |
| `VX_CFG_RASTER_NUM_SLICES` | 1 | walkers per engine |
| `VX_CFG_RASTER_BIN_LOG_SIZE` | 7 (128 px) | bin size; the producers bin at it and the tile engine starts from it |
| `VX_CFG_RASTER_BLOCK_LOG_SIZE` | 2 (4 px) | block size |
| `VX_CFG_RASTER_MEM_FIFO_DEPTH` | 8 | reorder-buffer entries (pids in flight = depth − 1) |
| `VX_CFG_RASTER_QUAD_FIFO_DEPTH` | 32 | block-engine stamp buffer |
| `VX_CFG_RASTER_MEM_QUEUE_SIZE` | 4 | memory-scheduler queue |
| `VX_CFG_RASTER_EARLYZ_ENABLE` | `EXT_RASTER and EXT_OM` | early-Z (reads depth through the OM's ocache) |
| `VX_CFG_EXT_GEOM_ENABLE` | false | geometry front end; its knobs are in the [geometry doc](geometry_pipeline_architecture.md#6-how-is-it-checked-and-configured) |

Sizing: raising `BIN_LOG_SIZE` gives fewer, larger bins (a smaller tile buffer,
fewer record fetches per primitive) at 4× the tile-engine FIFO area per step.
The launch bus is `KMU_DATAW = max($bits(kmu_req_t), NT × 19)` wide (`NT × 15`
without early-Z): the header
dominates at small thread counts, the payload at NT = 32.

---

## Appendix

### A.1 Implementation detail

- **Scheduler.** `CORE_REQS` = 11/14 words, `MEM_CHANNELS` = `RCACHE_NUM_REQS`,
  `RSP_PARTIAL` = 0: a multi-word request returns as one response. Raster reads
  have no instruction UUID; the tag is zero-padded.
- **Drain.** The drain test waits until the fetch has started, so `busy` cannot
  drop between the kick and the fetch.

### A.2 Rejected alternatives

- **One-beat launch** (header and payload together): the dispatcher takes one
  launch per 3 cycles either way, so it gained no cycles on one core or two.
  The two-beat launch halves how many launches the 2-entry buffers before the
  dispatcher hold, which back-pressures the engine earlier; buffers twice as
  deep remove that back-pressure. The cycle cost is not measured on the
  current design.
- **Per-bin pointers in headers:** absolute `pids_offset` into one shared array
  needs no per-engine layout and no divide.
- **Primitive-by-primitive slice split:** slices would then need a merge to
  restore per-pixel order; bin-by-bin needs none.
