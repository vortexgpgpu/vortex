# Geometry Front End (GEOM) Microarchitecture — Design

**Scope:** the fixed-function geometry front end inside the rasterizer — how a
draw selects it, the pass descriptor it reads, its pipeline (fetch →
preparation → setup → record assembly → small-primitive cull → record writer →
bin expander), its memory port, the ordering it guarantees, its arithmetic, and
its SimX model. Covers the RTL
([`hw/rtl/raster/VX_raster_geom*.sv`](../../hw/rtl/raster/), the generators
[`hw/scripts/geom_setup_gen.py`](../../hw/scripts/geom_setup_gen.py) and
[`geom_prep_prog.py`](../../hw/scripts/geom_prep_prog.py)), the SimX model
([`sim/simx/raster/raster_geom.cpp`](../../sim/simx/raster/raster_geom.cpp)) and
the shared source both run
([`sw/common/gfx_prim_setup.h`](../../sw/common/gfx_prim_setup.h),
[`sw/common/gfx_setup.h`](../../sw/common/gfx_setup.h),
[`sw/common/gfx_frontend_abi.h`](../../sw/common/gfx_frontend_abi.h)).

The rasterizer it feeds — the walk, early-Z, packing and the fragment launch —
is [`rasterizer_architecture.md`](rasterizer_architecture.md); the stack
overview is [`graphics_hardware_stack.md`](graphics_hardware_stack.md).

---

## 1. Overview

Without GEOM, a draw's primitives reach the rasterizer through two SIMT
compute kernels of the on-device front end
([`sw/gfx/gfx_frontend_k.h`](../../sw/gfx/gfx_frontend_k.h)): `setup_k` clips
and sets up every primitive into a dense `rast_prim_t` array, and `binning_k`
bin-sorts them into the tile buffer the raster engine then fetches
([rasterizer §3](rasterizer_architecture.md#3-buffer-construction-binning)).

GEOM (`VX_CFG_EXT_GEOM_ENABLE`, misa extension bit 21) moves that work into
the raster engine. Each `VX_raster_core` carries a `VX_raster_geom` that reads
the pass descriptor, fetches the primitives' vertex records, clips and sets up
each primitive in fixed-function hardware, writes the records the fragment
shader reads, and hands each record's head **directly to the walk in primitive
(API) order** — no setup launch, no binning launch, no tile buffer.

```mermaid
flowchart LR
  DCR["GEOM_ARG DCR<br/>(pipe_arg_t address)"] --> F
  subgraph G["VX_raster_geom (one per raster engine)"]
    F["fetch<br/>VX_raster_geom_fetch<br/>descriptor, IA, vertex words<br/>8-line LRU buffer"] --> P["prep<br/>VX_raster_geom_prep<br/>clip / line / point / polygon<br/>II 64"]
    P --> S["sequencer<br/>stipple run,<br/>1-3 setup jobs"]
    S --> U["setup<br/>VX_raster_geom_setup<br/>one triangle per job<br/>II 64"]
    U --> A["record assembly<br/>rast_prim_t read set<br/>+ rast_vary_t"]
    A --> C["small-primitive cull<br/>VX_raster_geom_cull"]
    C --> W["writer + release window<br/>VX_raster_geom_writer"]
  end
  W -->|"record head, pid, bbox"| B["bin expander<br/>VX_raster_geom_bins<br/>this engine's bins"]
  B --> E["edge / extents → slices<br/>(the walk)"]
  F <-->|loads| L2[("L2 line port")]
  W -->|"line writes, acknowledged"| L2
```

The datapath is fixed-latency and in order: prep and setup are modulo-scheduled
pipelines that each take a new primitive (or triangle) every 64 cycles, and
everything a primitive needs later waits beside them in order in side FIFOs
(`VX_raster_geom_core`).

---

## 2. Selection and the pass

- **Build.** `VX_CFG_EXT_GEOM_ENABLE` (default off) requires
  `VX_CFG_EXT_RASTER_ENABLE`: GEOM without RASTER is a build error
  ([`VX_define.vh`](../../hw/rtl/VX_define.vh); SimX `constants.h`). It is
  independent of TEX and OM. The device reports it as `VX_ISA_EXT_GEOM`
  (`VX_CAPS_ISA_FLAGS` bit 32 + 21); the driver uses it only when the device
  reports both GEOM and RASTER, and otherwise keeps the SIMT front end.
- **Per draw.** `VX_DCR_GEOM_ARG_LO/HI` (0x0B0/0x0B1) hold the device address
  of the pass's `pipe_arg_t` (HI written last). The raster engine latches
  `geom_mode = (GEOM_ARG ≠ 0)` at the frame kick: that frame's records then come
  from the front end instead of the `TBUF`/`PBUF` fetch. The register is sticky,
  so every draw on a device with the unit writes it (0 = off).
- **The pass.** `pipe_arg_t` ([`gfx_frontend_abi.h`](../../sw/common/gfx_frontend_abi.h))
  is the same descriptor the SIMT kernels read: the render-target size and bin
  grid, cull mode and front face, the viewport transform (or a viewport array
  with per-primitive viewport index and layer), depth range and bias, near-clip
  enable, cull distances, the primitive type (`SETUP_PRIM_TRIANGLE`, `LINE`,
  `POINT`, `POLYGON` with per-facing polygon modes), line mode/width and
  stipple, point size, provoking vertex, instancing, adjacency, an indexed
  primitive list or input-assembly record (`ia_addr`), and the VS output
  records (`vsrec_addr`, `vstride`). The output addresses are `prim_addr`
  (`rast_prim_t[]`) and `vary_addr` (`rast_vary_t[]`).
- **Not covered.** A draw that supplies `setup_vertex_t` vertices
  (`verts_addr`) instead of VS records keeps the SIMT front end.

The pass's per-frame state from the RASTER DCRs still applies: the destination
scissor (`RASTER_SCISSOR_X/Y`) narrows every record, and `RASTER_SAMPLES`
selects 4× sample positions for the cull and the walk.

---

## 3. Pipeline

### 3.1 Fetch — `VX_raster_geom_fetch`

Runs the shared fetch helpers of
[`gfx_prim_setup.h`](../../sw/common/gfx_prim_setup.h) (`init_step`,
`fetch_step`): first the pass descriptor, the input assembly's counts, the
device-side primitive count, the viewport table and the stipple run a previous
pass left; then, per primitive, its vertex records (an indexed list, or the
implicit records of lists, adjacency groups, instances and polygons), the
strip head, the vertex positions and point size (`pipe_load_prim`), its
viewport and layer, and its cull distances.

Words are read through an 8-line LRU **line buffer** (`LINE_BUF`) on the front
end's line port: one word per cycle on a hit within the line of the last word
(one more cycle after a jump or a line edge), one line miss outstanding. The
divisions by the instance's primitive count and by 3 are made once per pass by
a serial divider; per primitive the quotients and remainders step. Record
addresses (`index × stride`) use `VX_raster_geom_amul`, a 3-cycle 32 × 32
multiplier (a Wallace tree and a Kogge-Stone add on an ASIC, a DSP48E2 on an
FPGA). A fetched primitive waits in a look-ahead register while the next one is
fetched. A word read for the descriptor, the input-assembly counts, the
viewport table or a vertex position is captured with its index beside the line
buffer and written to its register a cycle later (every reader comes two
cycles or more after), and the tests that pick the FSM's words and steps (the
descriptor's optional fields being non-zero, the per-primitive enables, the
first primitive of an instance) are registered flags.

### 3.2 Preparation — `VX_raster_geom_prep`

`gfx_pipe::pipe_prim_setup` up to its `setup_triangle` calls: clipping, the quad
of a wide line or a point, and the polygon modes, producing up to **three setup
jobs** per primitive (1–3 triangles of a clipped triangle, 2 for a line's or a
point's quad, none for a culled one). The module is **generated at configure
time** into `<build>/hw/raster/VX_raster_geom_prep.sv` by
`geom_setup_gen.py --kernel prep --ii 64 --share --fast-int --oreg --fp-split --en-regs --ce-split`
(about 0.5 MB, so not kept in git; regenerated when its generator changes). The
generated header records: II = 64; units FCVT ×1, FDIV ×1, FMA ×10, FSQRT ×1;
latency 507 cycles.

### 3.3 Sequencer

Advances a stippled strip's stipple run (one FCVT and one FMA) and issues the
primitive's setup jobs to setup in turn, one per setup round. Prep stalls,
round counter and all, while the sequencer cannot take its output.

### 3.4 Setup — `VX_raster_geom_setup`

`gfx_setup::setup_triangle` (coverage only) followed by `setup_scissor`, one
triangle per job: whether it is kept, the record head (rectangle, edge
equations, depth plane), the depth planes and the bounding box. The module is
generated by `geom_setup_gen.py` and checked in; its header records: II = 64;
units FCVT ×1, FDIV ×1, FMA ×5, IMUL ×1; latency 383 cycles, generated with
`--en-regs` (write enables registered one cycle ahead, operand multiplexers
total, so no clock enable decodes the phase) and `--ce-split` (the stall clock
enable in copies, one per unit and per group of value registers, each a LUT of
its own flop copy of the output slot, so no net carries the whole engine's
enable; prep takes both too). The snapped-edge path's exact integer products
use `VX_raster_geom_imul`.

### 3.5 Record assembly

A kept job's records: the setup words plus the primitive's own (point plane,
stipple plane, smooth line planes, facing) as `rast_prim_t`, and its
`rast_vary_t` (barycentric planes of the source triangle, the three VS record
indices, viewport/layer and `gl_PrimitiveID`). The planes are those of the
**source** triangle, so clipping never touches a varying.

### 3.6 Small-primitive cull — `VX_raster_geom_cull`

With `VX_CFG_GEOM_SMALL_CULL` (default 1): a record whose rectangle — its own
intersected with the draw's — is empty is dropped, and one whose rectangle
holds at most four pixels is dropped when the walk would cover none of their
samples. The test is the walk's own (each edge at the pixel centre in wrapping
32-bit arithmetic, the top-left rule, and under 4× MSAA the four sample
offsets), so the cull is exact: it removes only records the walk would emit
nothing for. One record at a time; the edges at the rectangle's corner come
from a Wallace tree over `a·l + b·t + c` (two cycles), then each pixel is
tested every two cycles; every decision is registered.

### 3.7 Record writer and release window — `VX_raster_geom_writer`

Each kept record gets the next **pid**. The `rast_prim_t` words the fragment
stage reads (`GFX_FS_PRIM_READ_MASK`: the depth plane, depth bias, point,
stipple and smooth planes; the walk takes the scissor rectangle and the edges
from the front end directly, so those are not written; every word with
`VX_CFG_GEOM_FULL_RECORD`) and the
whole `rast_vary_t` are packed into **line writes**, one line per cycle with
byte enables, into a 4-deep store queue (`STORE_QUEUE`). Every write asks for
an **acknowledgement** from where it is performed (the L2, or memory without
one). The record's head and bounding box wait in a 4-deep queue (`OUT_FIFO`)
for the walk.

**Release rule.** The walk may take record `r` only once the writes of `r` and
of the `RELEASE_AHEAD` (2) records after it are acknowledged — a line the
fragment stage caches can hold bytes of a record and of its successors (a
64-byte line spans up to three 56-byte `rast_vary_t`) — or once the pass has
no more records and every write is acknowledged. So a fragment shader that
loads its primitive's record by pid always reads final bytes.

### 3.8 Bin expander — `VX_raster_geom_bins`

A released record covers the bins its bounding box touches. The expander walks
them row by row and passes on each bin **this engine owns** — bin
`by·bin_cols + bx` belongs to instance `bin mod NUM_INSTANCES`, the same
interleave `VX_raster_mem` uses for tile-buffer headers — as the walk's input
`{bin origin, rectangle ∩ draw rectangle, edges, depth plane, pid}`, exactly
what the bin-list fetch would have handed it. From there the walk (edge
evaluation, slices, early-Z, packer, launch) is unchanged, except that in GEOM
mode there is no record queue in between: the expander's ready is the edge
stage's not-stalled, and it takes a new record only when it was idle at the
start of the cycle (SimX models the same).

Every raster engine runs the pass's whole primitive stream and walks only its
own bins.

---

## 4. Memory port

One line-wide (`VX_CFG_L1_LINE_SIZE`) memory port per front end, **loads first**
(setup waits on them; a store only delays a release). The tag's top bit marks a
store, whose response is its acknowledgement (`MEM_ATTR_WRSP`): the L2 (or,
without one, the L3) sends it, with no data, as the write commits its first pass, and without an L2 or L3
`VX_mem_wrsp` at the device memory port does
([cache subsystem §4.7](cache_subsystem.md#47-commit-responses-and-memory-requests)). In
[`VX_graphics.sv`](../../hw/rtl/VX_graphics.sv) the engines' ports merge through
a round-robin `VX_mem_bus_arb` (registered both ways) into the cluster's
`geom_l2_bus_if`, an L2 port of its own — the front end does not use the
rcache. Under `VX_CFG_VM_ENABLE` the port translates through the cluster unit
MMU (`CMMU_GEOM_IDX`), so every address in `pipe_arg_t` is a device virtual
address.

---

## 5. Ordering

Records reach the walk in primitive order: the datapath is in order with fixed
latencies, the writer releases its queue head first, and the bin expander
finishes one record's bins before taking the next. Within a bin, primitives are
therefore walked in API order, as the sorted per-bin pid lists of the SIMT path
guarantee; the downstream ordering chain (packer, owner-core launch,
primitive-order merge, OM interlock) is the rasterizer's
([rasterizer §10](rasterizer_architecture.md#10-parallelism-model)).

---

## 6. Arithmetic

GEOM is the one fixed-function graphics unit with **IEEE binary32**
arithmetic, because its job is to be bit-identical to the setup the SIMT
kernel and the SimX model run. `geom_setup_gen.py` transcribes the C source of
`gfx_setup::setup_triangle` (and, for prep, `pipe_prim_setup`) operation by
operation in C evaluation order (the kernel and SimX build with
`-ffp-contract=off`): every add, subtract, multiply, divide and conversion is
one binary32 operation, round to nearest even, with subnormals. Branches become
selects. The result is a modulo-scheduled pipeline with initiation interval II:
each expensive operation class (add/sub/mul on `VX_fma_unit_rtl` without
fusion, divide on `VX_fdiv_unit_rtl`, square root, conversions on
`VX_fcvt_unit`, 64-bit integer multiply) has `⌈ops/II⌉` units, each running one
operation per phase of the II-cycle round; compares, selects and integer logic
are spatial. A value produced in round `r` and read in round `r + k` sits in a
`k`-deep register chain; registers are shared by lifetime (`--share`). A
whole-engine clock enable stalls everything at once. The round's last phase
(`round_end`) is a flop loaded with the decode of the phase before it;
`in_ready` is `round_end` alone when the output slot falls on another phase,
and `ce && round_end` when it does not (the checked-in setup engine's case). Multipliers map to
DSP48E2 under `VX_CFG_FPU_USE_DSP` and to Wallace trees otherwise.

---

## 7. SimX model

[`raster_geom.cpp`](../../sim/simx/raster/raster_geom.cpp) runs the same shared
setup and fetch source in binary32 with no contraction, through a line-buffer
accessor, and times the engine as the RTL is written. These
[`VX_config.toml`](../../VX_config.toml) values are read by both: the RTL
builds the buffers from them, and each generated engine asserts at elaboration
that its II and latency equal its knobs, so SimX cannot time a machine the RTL
does not build.

| knob | default | models |
|---|---|---|
| `VX_CFG_GEOM_PREP_II` / `_PREP_LATENCY` | 64 / 507 | prep's initiation interval and latency (generated; asserted) |
| `VX_CFG_GEOM_SETUP_II` / `_SETUP_LATENCY` | 64 / 383 | setup's initiation interval and latency (generated; asserted) |
| `VX_CFG_GEOM_LINE_BUF` | 8 | line-buffer entries (RTL `LINE_BUF`) |
| `VX_CFG_GEOM_OUT_FIFO` / `_STORE_QUEUE` | 4 / 4 | records waiting for the walk / queued line writes (RTL `OUT_FIFO`, `STORE_QUEUE`) |

The fixed counts of the hand-written stages are SimX constants: the
sequencer's 17 cycles per primitive, the fetch's 10 per-primitive steps
(stepping states and the 3-cycle record-address multiply) and its 110
per-pass steps after the descriptor (three serial divisions, set-up states).
The fetch is serial (one primitive at a time, one word a cycle on a hit, one
line miss outstanding) with one look-ahead register. The line buffer's victim
is the RTL's: the lowest free entry, else the largest 8-bit saturating age, the
highest index among equals.

The `model_parity` Vulkan cases with `parity_geom` compare SimX's and the RTL's
passes (records and small culls) as well as cycles.

## 8. Configuration

| knob | default | meaning |
|---|---|---|
| `VX_CFG_EXT_GEOM_ENABLE` | false | the front end (misa 21; requires RASTER) |
| `VX_CFG_GEOM_SMALL_CULL` | 1 | small-primitive cull (§3.6) |
| `VX_CFG_GEOM_FULL_RECORD` | 0 | write whole records instead of the fragment read set (parity/debug) |
| `VX_CFG_GEOM_*` timing and buffers | see §7 | the generated engines' timing (asserted) and the buffer depths |
