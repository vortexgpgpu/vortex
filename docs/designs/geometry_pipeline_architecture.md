# Geometry Front End (GEOM)

**Scope:** the fixed-function geometry front end inside each raster engine. It
reads a draw pass's descriptor, assembles, clips, culls and sets up the pass's
primitives, writes the records the fragment shader reads, and hands each record
to the rasterizer's walk in primitive order. Covers the RTL
([`hw/rtl/raster/VX_raster_geom*.sv`](../../hw/rtl/raster/), generators
[`hw/scripts/geom_setup_gen.py`](../../hw/scripts/geom_setup_gen.py) and
[`geom_prep_prog.py`](../../hw/scripts/geom_prep_prog.py)), the SimX model
([`sim/simx/raster/raster_geom.cpp`](../../sim/simx/raster/raster_geom.cpp)) and
the C source both are built from
([`sw/common/gfx_prim_setup.h`](../../sw/common/gfx_prim_setup.h),
[`gfx_setup.h`](../../sw/common/gfx_setup.h),
[`gfx_frontend_abi.h`](../../sw/common/gfx_frontend_abi.h)). Hub:
[`graphics_hardware_stack.md`](graphics_hardware_stack.md). The walk it feeds and
the record layouts are in [`rasterizer_architecture.md`](rasterizer_architecture.md);
the driver that selects it is [`vortexpipe_architecture.md`](vortexpipe_architecture.md).

![GEOM in the device](../assets/img/geom_system.svg)

---

## 1. What does it do, and why does it exist?

Without GEOM, a draw's primitives reach the rasterizer through the SIMT front
end ([`sw/gfx/gfx_frontend_k.h`](../../sw/gfx/gfx_frontend_k.h)): nine
CP-sequenced launches per pass (`setup_k` stages 0–2, `binning_k` stages 3–8; one fused `frontend_k` launch when the pass fits one CTA)
that set up every primitive into a `rast_prim_t` array and bin-sort them into a
tile buffer, which the raster engine then fetches back
([rasterizer §3.1–3.3](rasterizer_architecture.md#3-how-does-it-work)). The walk
starts only after the last launch.

GEOM does that work in the raster engine. It removes those launches, the
scratch arrays and the tile buffer, frees the cores for vertex and fragment
work, and starts walking as soon as the first record is set up.

Key concepts:

- **Pass:** the primitives one frame kick processes, at most
  `PIPE_PASS_MAX_PRIMS` = 21,845 ([§5](#5-what-are-its-limits)). A larger draw
  runs as several passes.
- **Setup job:** one triangle handed to the setup engine. A primitive makes
  0–3 jobs: 1–3 for a clipped triangle, 2 for a line's or a point's quad, 0 when
  culled.
- **Record:** what one kept job produces: a `rast_prim_t` and a `rast_vary_t`,
  indexed by **pid**, the record's number within the pass.
- **II (initiation interval):** cycles between two inputs of a modulo-scheduled
  engine. A **round** is one II; a **phase** is one cycle of a round.
- **Release window:** a record goes to the walk only once its own writes and
  those of the next `RELEASE_AHEAD` = 2 records are acknowledged.

Steps of the architecture diagram ([§3](#3-how-does-it-work)):

1. **① Fetch** reads the descriptor once, then each primitive's vertex records.
2. **② Preparation** clips the primitive and makes its setup jobs.
3. **③ Sequencer** computes the stipple start and issues the jobs in order.
4. **④ Setup** turns one job into edges, depth planes and a bounding box.
5. **⑤ Record assembly** builds the `rast_prim_t` and `rast_vary_t` words.
6. **⑥ Small-primitive cull** drops a record that covers no sample.
7. **⑦ Writer and release** numbers the record, writes it and releases it.
8. **⑧ Bin expander** hands the record to the walk once per bin this engine owns.

![Modulo-scheduled engines](../assets/img/geom_modulo_schedule.svg)

---

## 2. How do you use it?

**Build:** `VX_CFG_EXT_GEOM_ENABLE` (default off) requires
`VX_CFG_EXT_RASTER_ENABLE`; GEOM without RASTER is a build error
([`VX_define.vh`](../../hw/rtl/VX_define.vh), SimX `constants.h`). The device
reports it as misa bit 21, `VX_ISA_EXT_GEOM` = bit 32 + 21 of
`VX_CAPS_ISA_FLAGS` ([`vortex2.h`](../../sw/runtime/include/vortex2.h)).

**Per draw:** the driver uses GEOM only when the device reports both GEOM and
RASTER, and only for draws fed from vertex-shader output records
(`vsrec_addr` ≠ 0). `VORTEXPIPE_NO_GEOM=1` forces the SIMT front end.

| DCR | address | meaning |
|---|---|---|
| `VX_DCR_GEOM_ARG_LO` / `_HI` | 0x0B0 / 0x0B1 | device address of the pass's `pipe_arg_t`, HI written last. Non-zero at the frame kick: the frame takes its records from GEOM, not from `TBUF`/`PBUF`. 0 = off. Sticky, so every draw on a device with the unit writes it. |

The RASTER DCRs keep their meaning: `RASTER_SCISSOR_X/Y` narrow every record,
`RASTER_SAMPLES` selects 4× sample positions for the cull and the walk, and
`FRAG_ENTRY`/`FRAG_PARAM` launch the fragment shader
([rasterizer §2.1](rasterizer_architecture.md#21-dcr-state)).

**Pass descriptor** (`pipe_arg_t`,
[`gfx_frontend_abi.h`](../../sw/common/gfx_frontend_abi.h)): GEOM reads 62 of
its words, once per pass. The SIMT-only scratch addresses are ignored.

| group | fields |
|---|---|
| pass | `num_tris`, `prim_base` (first draw primitive of this pass), `num_tris_addr` (device-side count) |
| target | `width`, `height`, `bin_cols` |
| face | `cull_mode`, `front_face` |
| viewport | `vp_sx`…`vp_halfz`; `vp_table_addr`, `vp_count`, `vpi_off`, `layer_off`, `layer_max`, `view_rec_addr`, `view_rec_stride`, `view_by_id` |
| depth | `depth_bias` (5 words), `near_clip_off`, `cull_dist` |
| primitive | `prim_type`, `line_mode`, `poly_front`, `poly_back`, `provoke_last`, `psize_off`, `line_width`, `point_size`, `point_size_max`, `stipple_strip` |
| input | `vsrec_addr`, `vstride`, `inst_prims`, `inst_verts`, `ia_addr` (`gfx_ia_t`), `prim_index_addr`, `list_aux`, `adjacency` |
| output | `prim_addr`, `vary_addr`, `meta_addr` |

**Outputs** in device memory:

| structure | written | layout |
|---|---|---|
| `rast_prim_t[P]` at `prim_addr` | the fragment read set only (`GFX_FS_PRIM_READ_MASK`, 25 of 55 words); every word with `VX_CFG_GEOM_FULL_RECORD` | [rasterizer §2.3](rasterizer_architecture.md#23-primitive-record-rast_prim_t) |
| `rast_vary_t[P]` at `vary_addr` | every word (14) | [rasterizer §2.4](rasterizer_architecture.md#24-varying-record-rast_vary_t) |
| meta at `meta_addr` | word 0: P, the pass's record count; word 3: the stipple run for the next pass (stippled strips) | `PIPE_META_WORDS` |

The record head (rectangle, edges, depth plane) goes to the walk directly and is
not written. A **stipple run** is the line-stipple counter carried along a
stippled line strip; a pass with `prim_base` ≠ 0 reads it back from meta word 3.

---

## 3. How does it work?

![GEOM microarchitecture](../assets/img/geom_microarchitecture.svg)

| interface | signals | protocol |
|---|---|---|
| pass | `start` (frame kick with `GEOM_ARG` ≠ 0), `arg_addr`, `msaa`, draw rectangle | `busy` from `start` until every record is taken and every write acknowledged; it feeds the engine's busy, so the frame drain waits for it |
| memory | one `VX_CFG_L1_LINE_SIZE` request/response port; tag top bit marks a store | valid/ready; a load goes before a store; responses always accepted |
| records | `pid` (16 b), head (14 words), bbox (4 × 16 b) | valid/ready; only released records |

The datapath is in order with fixed latencies. What a primitive needs later
(viewport, scissor, ids at job issue; its own record words at setup's output)
waits in order in side FIFOs, 8 deep.

**Decision: modulo-scheduled IEEE binary32 engines.** Preparation and setup are
generated from the C source the SIMT kernel and SimX run
(`gfx_pipe::pipe_prim_setup`, `gfx_setup::setup_triangle`), operation by
operation in C order, built with `-ffp-contract=off`: every add, multiply,
divide and conversion is one binary32 operation, round to nearest even, with
subnormals; branches become selects. So GEOM's records are bit-identical to the
SIMT front end's, and one C source is the oracle for all three. Each operation
class gets ⌈operations / II⌉ units, each running one operation per phase; a
value read k rounds after it is made sits in a k-deep register chain. The
alternative, a fixed-point setup like the walk's, would give different records
from the SIMT path and SimX.

### 3.1 ① Fetch

Reads, once per pass, the descriptor (62 words), the input assembly's counts,
the device-side primitive count, the viewport table and the stipple run. Then
for each primitive: its vertex record indices (an indexed list, or the implicit
records of lists, adjacency groups, instances and polygons), the **strip head**
flag (the segment where a stipple run restarts), the three clip-space
positions, the point size, the viewport and layer, and the cull distances.

- Words come through an 8-entry LRU **line buffer**: one word per cycle within
  the line of the previous word, one extra cycle after a jump or a line edge,
  one line miss in flight.
- The divisions by the instance's primitive count and by 3 run once per pass on
  a 32-bit serial divider; per primitive the quotients step.
- A record address (`index × vstride`) takes a 3-cycle multiplier.
- Cost: 10 cycles per primitive plus one per word, plus the misses.
- A fetched primitive waits in the **look-ahead register** (the fetch's output
  register) while the next one is fetched.

### 3.2 ② Preparation

Turns one primitive into at most 3 setup jobs, each three clip-space
vertices, plus the planes that belong to the primitive rather than to a job:

| primitive | jobs | primitive planes |
|---|---|---|
| triangle | the triangle, or its clip against the near and far planes, fan-triangulated: 0–3 subtriangles | the source triangle's barycentric planes, shared by every subtriangle |
| line | a parallelogram a whole number of pixels across the minor axis, ends moved by the diamond-exit rule (a smooth line half a pixel larger all round): 2 triangles | stipple counter plane, smooth-line across/along planes, line-parameter barycentrics |
| point | a square of the point size: 2 triangles | point centre and size plane |
| polygon edge or vertex (line or point polygon mode) | as a line or a point, after a back-facing source triangle is dropped; depth bias from the source triangle | as a line or a point |

In fill polygon mode only the triangle's first primitive makes jobs. The C
source it is generated from is `pipe_prim_setup` in
[`gfx_prim_setup.h`](../../sw/common/gfx_prim_setup.h).

- II 64, latency 507 cycles (8 rounds); units FMA ×10, FDIV, FSQRT, FCVT.
- Generated at configure time into `<build>/hw/raster/VX_raster_geom_prep.sv`
  (≈0.5 MB, not kept in git).
- A primitive of type `SETUP_PRIM_POLYGON` is one primitive per edge or vertex,
  three per triangle; in fill mode only the first makes a job.
- Stalls, round counter included, while the sequencer cannot take its output.

### 3.3 ③ Sequencer

Takes prep's output (1 cycle), computes the stipple start as a float (FCVT then
FMA, 16 cycles), then issues the primitive's jobs to setup in order, one per
setup round. A primitive with J jobs holds it for at least 17 + J cycles, and
for (J − 1) × 64 more while setup takes them.

### 3.4 ④ Setup

One triangle per job: whether it is kept (face cull, zero area once snapped,
empty rectangle), its rectangle (viewport ∩ scissor ∩ bbox), three Q15.16 edge
equations, the Q7.24 and float depth planes with depth bias, and the bounding
box. II 64, latency 383 cycles (6 rounds); units FMA ×5, FDIV, FCVT, a 64-bit
IMUL for the snapped edges' exact products. Generated by `geom_setup_gen.py`
and checked in.

### 3.5 ⑤ Record assembly

A kept job's words: the head and depth planes from setup, plus the primitive's
own planes and facing, as `rast_prim_t`; and its `rast_vary_t` (barycentric
planes, three VS record indices, viewport and layer, primitive id). The
barycentric planes are those of the **source** triangle, so clipping never
changes a varying.

### 3.6 ⑥ Small-primitive cull

With `VX_CFG_GEOM_SMALL_CULL` = 1: a record whose rectangle, narrowed to the
draw's, is empty is dropped; one whose rectangle holds at most 4 pixels is
dropped when the walk would cover none of their samples. The test is the walk's
own (edges at the pixel centre in wrapping 32-bit arithmetic, top-left rule,
the 4× sample offsets under MSAA), so the cull is exact. One record at a time:
2 cycles for a large record, at most 12 for a small one.

### 3.7 ⑦ Writer and release

Each kept record gets the next pid. Its read-set words (25 of 55, 100 of 220
bytes; the walk takes the head from here) and its `rast_vary_t` are packed into
line writes with byte enables, one line per cycle, at most 6 per record, into a
4-line **store queue**. Every write asks for an acknowledgement from where it is
performed: the L2, or the memory port without one. The head and bbox wait in a
4-record **out FIFO**.

**Decision: release rule.** Record r goes to the walk once the writes of r, r+1
and r+2 are acknowledged, or once the pass has no more records and every write
is acknowledged. A fragment of r loads r's lines into its L1, and those lines
can hold bytes of the next two records; the window makes them final, so a later
fragment of r+1 never hits stale bytes. The alternative, a release on r's own
writes, fails `ctl-geomcoherent-release-ahead0`. The out FIFO must hold
`RELEASE_AHEAD` + 1 = 3 records, or its head is never released.

![Release window](../assets/img/geom_release_window.svg)

### 3.8 ⑧ Bin expander

A released record covers the bins its bbox touches. The expander walks them row
by row, one bin per cycle, and passes on bin `by · bin_cols + bx` only if
`bin mod N` equals this engine's index (N = `NUM_CLUSTERS × NUM_RASTER_CORES`).
The walk receives `{bin origin, rectangle ∩ draw rectangle, edges, depth plane,
pid}`, the same tuple the bin-list fetch delivers
([rasterizer §3.3](rasterizer_architecture.md#3-how-does-it-work)). It
takes the next record only when idle. Records leave in pid order and each
finishes its bins before the next starts, so every bin sees its primitives in
API order.

**Decision: every engine runs the whole pass.** Each of the N engines fetches,
sets up and writes every primitive of the pass, and walks only its own bins.
- *Gain:* no network between engines and no sort, since per-bin order is the
  stream order. Each engine writes the records through its own cluster's L2,
  the one its fragment cores miss to, so the release rule holds in every
  cluster.
- *Cost:* N copies of the work and the area; the device's setup rate is one
  engine's, whatever N is ([§4](#4-how-fast-and-how-big-is-it)).
- *Alternatives:* one shared front end broadcasting records would need a
  cross-cluster network and writes into every cluster's L2. Splitting
  primitives across engines would need records exchanged between engines and a
  reorder per bin, which is the SIMT path's sort.

---

## 4. How fast and how big is it?

**Throughput, per engine, from design numbers.** For J setup jobs per
primitive, cycles per primitive ≈ max(64, 64·J, fetch). A culled primitive
still takes one prep round.

| primitive | J | cycles per primitive |
|---|---|---|
| triangle, not clipped | 1 | 64 |
| triangle, clipped | 1–3 | 64–192 |
| line or point | 2 | 128 |
| polygon in line or point mode (per edge/vertex) | 2 | 128 |
| polygon in fill mode (three primitives per triangle) | 1, 0, 0 | 192 per triangle |

- **Fetch:** 10 cycles + one per word + misses. A triangle from VS records
  reads about 12 words on hits (≈25 cycles). Each line miss costs one L2 round
  trip, one at a time, so a primitive with k missing lines is fetch-bound when
  k × L2 latency + 25 > 64.
- **Never the bottleneck:** the sequencer (17 + J cycles), the cull (≤ 12), the
  writer (≤ 6 line writes), the memory port (≤ 6 writes per 64 cycles).
- **Bin expander:** one cycle per bbox bin, owned or not, plus one per record.
  Large primitives are bound by the walk.
- **First record:** about 2 × 62 + 110 (descriptor, divisions) + 25 + 507 +
  17 + 383 cycles ≈ 1,170 cycles after the kick, plus memory latency and the
  release window (2 more records, or the pass end).
- **Scaling:** the primitive rate does not grow with N
  ([§3.8](#3-how-does-it-work)); the walk does. Draws of many small primitives are
  bound by the 64-cycle round on any device.

**Counters:** none. GEOM has no MPM counters (its record and cull pulses are
not connected). Simulation prints per pass: the RTL
`[VXGEOM] pass done: geom_busy=… geom_records=… geom_small_culled=…`, SimX the
same fields plus `geom_prims` and `geom_jobs` with `VX_SIMX_LAUNCH_LOG=1`.

**Measured:** area and Fmax are gated by `logic_gate`, `fpga_gate` and
`asic_gate` under the key `geom` in
`ci/baselines/synthesis/{beacon,beacon_asic,xilinx,yosys}/graphics.json`. At
c4a8d1956, Vivado: 118,157 LUT, 74,619 FF, 54 DSP, 0 BRAM at 302.5 MHz (the
`raster` engine: 16,226 LUT); Yosys ASAP7: 72,649 µm² at 1,130 MHz. No
`perf_gate` entry runs GEOM (`ci/baselines/perf/graphics.json` has none).

---

## 5. What are its limits?

- **Draws:** only draws fed from VS records. A draw with `setup_vertex_t`
  vertices (`verts_addr`) keeps the SIMT front end.
- **Pass size:** pids are `VX_RASTER_PID_BITS` = 16 bits, so a pass holds at
  most 65,536 records. With up to 3 records per primitive, the host splits a
  draw into passes of at most `PIPE_PASS_MAX_PRIMS` = ⌊65,536 / 3⌋ = 21,845
  primitives, starting at `prim_base`. The RTL does not check: a larger
  descriptor wraps pids. SimX aborts.
- **Capacity:** 16 viewports; target coordinates 16 bits, and the walk's
  `VX_RASTER_DIM_BITS` = 15 bounds a target at 32,768 pixels per axis.
- **Bad descriptor:** not validated. A zero optional address means "absent".
  GEOM has no error status.
- **VM fault:** under `VX_CFG_VM_ENABLE` every address is a device virtual
  address, translated by the cluster unit MMU. A faulting load is answered with
  zeros and the fault is latched for the host
  ([virtual memory §1](virtual_memory_subsystem.md)).
- **Degenerate and huge coordinates:** handled as the C source does. A
  triangle with no area once snapped is dropped. One whose snapped vertices
  leave the Q15.16 edge range takes float edges instead (guard-band fallback).
  NaN and Inf inputs give the C source's bits.
- **Line size:** the release window is fixed at 2. The writer asserts it is
  enough only for 64-byte lines; with `VX_CFG_L1_LINE_SIZE` = 128 a line spans
  4 `rast_vary_t` and 2 is too small (SimX derives 3). No configuration in the
  tree uses another line size.
- **Throughput:** does not scale with the engine count ([§4](#4-how-fast-and-how-big-is-it)).

---

## 6. How is it checked and configured?

**SimX model** ([`raster_geom.cpp`](../../sim/simx/raster/raster_geom.cpp)).
Values: the same C source in binary32 with no contraction, through a
line-buffer accessor. Timing as the RTL is written:

- prep and setup accept on their round boundaries with the knobs' II and
  latency; each generated module asserts at elaboration that its II and latency
  equal the knobs, so SimX cannot time an engine the RTL does not build;
- sequencer: 17 cycles per primitive (1 take + 16 stipple start), then one job
  per setup round;
- fetch: serial, 10 cycles + one per word + one per jump, one miss in flight,
  one look-ahead register, the RTL's line-buffer victim (lowest free entry, else
  the largest 8-bit saturating age, highest index on ties);
- pass start: 2 × 62 descriptor cycles + the other words + 110 cycles (three
  32-bit serial divisions and set-up states).

It approximates the cull (1 cycle per record, 4 for a small one under MSAA;
the RTL takes 2–12) and the writer's line packing; neither bounds the rate.

**Tests:**

| level | cases |
|---|---|
| unit RTL vs C source | `make -C hw/unittest run-geom`: `raster_geom_setup` (bit-exact setup, incl. ±32K px, w ≈ 0, NaN/Inf), `raster_geom_fetch`, `raster_geom_core`, `raster_geom_cull`, `raster_geom_writer`, `raster_geom` (whole pass, out-of-order acknowledgements); each with a known-bad control |
| Vulkan, SimX and rtlsim | `ci/testcases/vulkan.yaml`: `gfx-geom-smallcull`, `gfx-geomorder`, `gfx-geomcoherent(-l2)`, `gfx-geom-guardband`, `gfx-iaasm-geom`, `gfx-blendorder-geom`, `gfx-manyprims-geom-nocull`, `gfx-cullmatrix-geom`, the `-rtl` variants, and `ctl-*` controls (swapped pairs, release window 0, 1× cull, no edge fallback) |
| model parity | `model_parity-geom-{cullmatrix,primitives,tess}` (`parity_geom`): records and small culls exact, busy cycles within tolerance, `-allfeat` variants; `ctl_model_parity-geom-cullmatrix_simx_ii256` must fail |
| area, timing | `logic_gate`, `fpga_gate`, `asic_gate` key `geom` |

**Knobs** ([`VX_config.toml`](../../VX_config.toml)):

| knob | default | meaning |
|---|---|---|
| `VX_CFG_EXT_GEOM_ENABLE` | false | build the unit (requires RASTER) |
| `VX_CFG_GEOM_SMALL_CULL` | 1 | small-primitive cull ([§3.6](#3-how-does-it-work)) |
| `VX_CFG_GEOM_FULL_RECORD` | 0 | write whole `rast_prim_t` records (parity, debug) |
| `VX_CFG_GEOM_LINE_BUF` | 8 | line-buffer entries |
| `VX_CFG_GEOM_OUT_FIFO` | 4 | released-or-waiting records (≥ 3) |
| `VX_CFG_GEOM_STORE_QUEUE` | 4 | queued line writes |
| `VX_CFG_GEOM_PREP_II` / `_PREP_LATENCY` | 64 / 507 | derived from the generated prep; asserted |
| `VX_CFG_GEOM_SETUP_II` / `_SETUP_LATENCY` | 64 / 383 | derived from the generated setup; asserted |

Known-bad controls, for tests only: `VX_DBG_GEOM_RELEASE_AHEAD`,
`VX_DBG_GEOM_SWAP_PAIRS`, `VX_DBG_GEOM_SMALL_CULL_1X`,
`VX_DBG_GEOM_NO_EDGE_FALLBACK` (SimX), `VX_DBG_GEOM_SIMX_II` (SimX),
`VX_DBG_GEOM_FETCH_STALE_HIT` (unit test). `VX_GEOM_TRACE=1` prints SimX's
per-primitive setup.

---

## Appendix

### A.1 Implementation detail

- **Generator flags.** `configure` builds prep with
  `geom_setup_gen.py --kernel prep --ii 64 --share --fast-int --oreg --fp-split --en-regs --ce-split`
  and regenerates it when the generator changes. `--share` shares value
  registers by lifetime (setup: 343 registers, 8,521 bits instead of 28,317).
  `--en-regs` registers write enables one cycle ahead, so no clock enable
  decodes the phase. `--ce-split` copies the stall clock enable, one per unit
  and per group of value registers, each driven by its own flop copy of the
  output slot, so no net carries the whole engine's enable.
- **Round end.** The round's last phase is a flop loaded with the decode of
  the phase before it. `in_ready` is that flop alone when the output slot falls
  on another phase, and ANDed with the clock enable when it does not (the
  checked-in setup).
- **Unit latencies** (generated headers): FCVT 7, FDIV 32, FMA 9, FSQRT 32,
  IMUL 3. Adds and multiplies use `VX_fma_unit_rtl` without fusion. Multipliers
  map to DSP48E2 under `VX_CFG_FPU_USE_DSP`, to Wallace trees otherwise.
- **Fetch timing.** A word that feeds a register or a comparison is captured
  raw and settled a cycle later; the FSM's word-selection tests are registered
  flags; the line-buffer victim is picked from registered ages a cycle ahead.
- **Cull datapath.** The edges at the rectangle's corner come from a Wallace
  tree over `a·l + b·t + c` (two cycles); each pixel is then tested in 2 cycles.
- **Memory tags.** Stores carry `{slot, sequence}` so acknowledgements return
  to their record's slot in the out FIFO.

### A.2 Rejected alternatives

- **Microcoded scalar engine** ([`geom_useq_gen.py`](../../hw/scripts/geom_useq_gen.py)):
  the same operation graph run one primitive at a time on a few shared units,
  with the same ports. It takes a primitive per program length rather than per
  II, so its rate is lower at any unit count the pipelined engine uses. It is
  kept as a tool; the build does not use it. No measured comparison at
  c4a8d1956.
- **Lower II.** Units scale as ⌈operations / II⌉, so II 32 roughly doubles
  prep's 10 FMAs and setup's 5 for twice the primitive rate. Rejected for area
  (area first, [principles](../guidelines/principles.md)); at II 64 prep and
  setup match, so neither waits on the other for an unclipped triangle.
- **Fixed-point setup, shared front end, primitive split across engines, no
  release window:** see the decisions in §3.
