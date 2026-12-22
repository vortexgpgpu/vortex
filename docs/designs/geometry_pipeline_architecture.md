# Geometry Front End (GEOM)

**Scope:** the fixed-function geometry front end, one per cluster beside the
cluster's raster engines. It reads a draw pass's descriptor, assembles, clips,
culls and sets up the pass's primitives, writes the records the fragment shader
reads, and hands each record to every raster engine's walk in primitive order.
Covers the RTL ([`hw/rtl/geom/VX_geom_*.sv`](../../hw/rtl/geom/), generators
[`hw/scripts/geom_setup_gen.py`](../../hw/scripts/geom_setup_gen.py) and
[`geom_prep_prog.py`](../../hw/scripts/geom_prep_prog.py)), the SimX model
([`sim/simx/geom/`](../../sim/simx/geom/): `geom_core.cpp`, the unit, and
`geom_frontend.cpp`, its pipeline) and
the C source both are built from
([`sw/common/gfx_prim_setup.h`](../../sw/common/gfx_prim_setup.h),
[`gfx_setup.h`](../../sw/common/gfx_setup.h),
[`gfx_frontend_abi.h`](../../sw/common/gfx_frontend_abi.h)). Hub:
[`graphics_hardware_stack.md`](graphics_hardware_stack.md). The walk it feeds and
the record layouts are in [`rasterizer_architecture.md`](rasterizer_architecture.md);
the driver that selects it is [`vortexpipe_architecture.md`](vortexpipe_architecture.md).

![GEOM microarchitecture in the device](../assets/img/geom_microarchitecture.svg)

---

## 1. What does it do, and why does it exist?

Without GEOM, a draw's primitives reach the rasterizer through the SIMT front
end ([`sw/gfx/gfx_frontend_k.h`](../../sw/gfx/gfx_frontend_k.h)): nine
CP-sequenced launches per pass (`setup_k` stages 0–2, `binning_k` stages 3–8; one fused `frontend_k` launch when the pass fits one CTA)
that set up every primitive into a `rast_prim_t` array and bin-sort them into a
tile buffer, which the raster engine then fetches back
([rasterizer §3.1–3.3](rasterizer_architecture.md#3-how-does-it-work)). The walk
starts only after the last launch.

GEOM does that work in fixed function, beside the raster engines. It removes
those launches, the scratch arrays and the tile buffer, frees the cores for
vertex and fragment work, and starts the walk as soon as the first record is
set up.

Key concepts:

- **Pass:** the primitives one frame kick processes, at most
  `PIPE_PASS_MAX_PRIMS` = 21,845 ([§5](#5-what-are-its-limits)). A larger draw
  runs as several passes.
- **Setup job:** one triangle handed to the setup engine. A primitive makes
  0–3 jobs: 1–3 for a clipped triangle, 2 for a line's or a point's quad, 0 when
  culled.
- **Record:** what one kept job produces: a `rast_prim_t` and a `rast_vary_t`,
  indexed by **pid**, the record's number within the pass.
- **Modulo-scheduled engine:** a pipeline whose arithmetic units each run a
  fixed operation of a fixed input in every cycle of a repeating schedule
  ([§4.1](#41-time-multiplexed-binary32-units)). **II** (initiation interval)
  is the cycles between two inputs; a **round** is one II; a **phase** is one
  cycle of a round.
- **Release window:** a record goes to the walk only once its own writes and
  those of the next `RELEASE_AHEAD` = 2 records are acknowledged.

---

## 2. How do you use it?

**Build:** `VX_CFG_EXT_GEOM_ENABLE` (default off) requires
`VX_CFG_EXT_RASTER_ENABLE`; GEOM without RASTER is a build error (a
`[[require]]` rule in [`VX_config.toml`](../../VX_config.toml)). The device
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
| `rast_prim_t[P]` at `prim_addr` | the fragment read set only (`GFX_FS_PRIM_READ_MASK`, 25 of 55 words) | [rasterizer §2.3](rasterizer_architecture.md#23-primitive-record-rast_prim_t) |
| `rast_vary_t[P]` at `vary_addr` | every word (14) | [rasterizer §2.4](rasterizer_architecture.md#24-varying-record-rast_vary_t) |
| meta at `meta_addr` | word 0: P, the pass's record count; word 3: the stipple run for the next pass (stippled strips) | `PIPE_META_WORDS` |

The record head (rectangle, edges, depth plane) goes to the walk directly and is
not written. A **stipple run** is the line-stipple counter carried along a
stippled line strip; a pass with `prim_base` ≠ 0 reads it back from meta word 3.

---

## 3. How does it work?

The figure at the top shows the front end in the device: the driver's kick,
the memory it reads and writes, the cluster unit's eight stages, and the walk and
fragment shaders it feeds. The steps below walk one primitive through it.

| interface | signals | protocol |
|---|---|---|
| pass | the frame kick (its own output of the KMU kick fork, taken while idle), `GEOM_ARG`, `RASTER_SAMPLES` and `RASTER_SCISSOR_X/Y` from the DCR bus | the pass starts the cycle after a kick with `GEOM_ARG` ≠ 0; `busy` until every record is taken and every write acknowledged; it feeds each engine's busy and the cluster's, so the frame drain waits for it |
| memory | one `VX_CFG_L2_WORD_SIZE` request/response port; tag top bit marks a store | valid/ready; a load goes before a store; responses always accepted |
| records | `VX_geom_rec_if`, one per raster engine: `pid` (16 b), head (14 words), bbox (4 × 16 b); levels `bin_cols`, `busy` | valid/ready; only released records, the same stream to every engine |

The datapath is in order with fixed latencies. What a primitive needs later
(viewport, scissor, ids at job issue; its own record words at setup's output)
waits in order in side FIFOs, 8 deep.

**Decision: modulo-scheduled IEEE binary32 engines.** Preparation and setup are
generated from the C source the SIMT kernel and SimX run
(`gfx_pipe::pipe_prim_setup`, `gfx_setup::setup_triangle`), operation by
operation in C order, built with `-ffp-contract=off`: every add, multiply,
divide and conversion is one binary32 operation, round to nearest even, with
subnormals; branches become selects. One C source is the oracle for the RTL,
SimX and the SIMT kernel. How the operations share units is in
[§4.1](#41-time-multiplexed-binary32-units). The alternative, a fixed-point
setup like the walk's, would give different records from the SIMT path and SimX.

**Decision: setup divides on the TFU's table reciprocal.** The setup engine
builds no divider. Its reciprocals (`1/w`, an edge's `1/max(|a|,|b|)`,
`1/det`, `1/area`) are [`VX_fp_rcp`](../hardware_library.md#vx_fp_rcp), the
TFU's `rcp` (within 0.834 ULP); a quotient is `a·rcp(b)`; the reference depth
`z/w` of the depth plane takes one Newton step with fused multiply-adds
(`q + (a − b·q)·r`), which lands on a representable quotient exactly, so a
primitive of constant depth keeps exactly its depth. The C source carries this
as a division policy (`setup_div_geom` in
[`gfx_setup.h`](../../sw/common/gfx_setup.h)): SimX's model and the unit tests
build with `GFX_SETUP_GEOM_DIV` and stay bit-exact with the RTL; the SIMT
kernel keeps the C operators. Preparation keeps IEEE division and square root,
so a primitive's setup jobs are the SIMT front end's bit for bit, and only the
setup record can differ. Its quotients and lengths feed exact ties (a line's
slope and the diamond-exit rule, a clip's `t`, the stipple length's ceiling),
which a table quotient moves; rebuilding them exactly from the tables costs
more than the divider and square root it removes
([A.2](#a2-rejected-alternatives)). On 200,000 random triangles of 1 to 300
pixels (2026-12-17): at w = 1 the coverage (kept, facing, rectangle, edges) is
identical and the float depth plane's gradients differ by at most 1 ULP in 23 %
of them; with w from 0.25 to 8.25, 270 (0.14 %) have an edge moved by one
sub-pixel step (a vertex snapped 1/256 pixel away; a shared vertex snaps the
same in both triangles, so the coverage stays watertight) and 4 slivers flip
facing. A depth difference is of the order of the plane's own rounding at the
screen origin (`kc`).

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
- The divisions by the instance's primitive count and by 3 run once per pass
  ([§4.4](#44-divisions-once-per-pass)).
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
- Generated at configure time into `<build>/hw/geom/VX_geom_prep.sv`
  (≈0.5 MB, not kept in git).
- A vertex the near plane cuts from an edge whose ends are on the same side of
  the far plane is clipped by the far plane as on that side, whatever side its
  rounded position gives, so the far plane crosses the polygon at most twice: at
  most 5 vertices, 3 jobs.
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
box. II 64, latency 369 cycles (6 rounds); units FMA ×5, a table reciprocal
(`VX_fp_rcp`), FCVT, a 64-bit IMUL for the snapped edges' exact products.
Generated by `geom_setup_gen.py` and checked in.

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

**Decision: one front end per cluster feeds all the cluster's engines.**
`VX_geom_core` is a cluster unit in `VX_graphics`, beside the K =
`VX_CFG_NUM_RASTER_CORES` raster engines. It fetches, sets up and writes every
primitive of the pass once and hands each released record to every engine
through a record fork; each engine walks only its own bins. Gain, cost and
alternatives: [§4.12](#412-one-front-end-per-cluster).

---

## 4. How is it made fast and efficient?

Gains marked "generator" come from `geom_setup_gen.py --stats` with the flags
`configure` uses ([A.1](#a1-implementation-detail)), at c4a8d1956 (setup's:
2026-12-17, with the table reciprocal).

### 4.1 Time-multiplexed binary32 units

![Modulo-scheduled engines](../assets/img/geom_modulo_schedule.svg)

- **Problem:** per primitive, ② Preparation runs 600 binary32 adds, subtracts
  and multiplies, 55 divides and 3 square roots; ④ Setup runs 304 adds,
  subtracts and multiplies, 2 fused multiply-adds and 9 reciprocals. A
  spatial pipeline needs one unit per operation: 900 FMA units.
- **Mechanism:** both engines are modulo-scheduled at II 64. Each operation
  class gets ⌈operations / 64⌉ units, and each unit runs one operation per
  phase, in a slot fixed when the engine is generated. Operands of commutative
  operations are put in a canonical order, so equal operations run once.
  Compares, selects and integer logic stay spatial, one cycle each.
- **Gain** (generator): 10 FMA units for prep, 5 for setup, busy in 94 % and
  96 % of their phases; one FCVT per engine, one FDIV and one FSQRT (prep), one
  reciprocal and one 64-bit IMUL (setup).
- **Cost:** one primitive per 64 cycles per engine ([§4.11](#411-performance-model)).
  Each unit input is a multiplexer over the values it reads in a round. The
  rate/area trade at another II is in [A.2](#a2-rejected-alternatives).

### 4.2 Value registers shared by lifetime

- **Problem:** a value made in round r and read in round r + k needs a k-deep
  register chain. One chain per value costs 28,918 flop bits in setup and
  61,935 in prep.
- **Mechanism:** the generator puts values whose lifetimes do not overlap into
  the same register (② and ④). A boolean register takes at most four values:
  its write multiplexer sits behind the compare that makes the value.
- **Gain** (generator): setup 358 registers, 8,492 bits (−71 %); prep 1,150
  registers, 24,255 bits (−61 %).
- **Cost:** a write multiplexer on each shared register: 20,900 extra
  multiplexer input bits in setup, 37,813 in prep.

### 4.3 Overlapped stages

- **Problem:** one primitive takes about 25 (①) + 507 (②) + 17 (③) + 369 (④)
  + 12 (⑥) + 6 (⑦) ≈ 940 cycles from fetch to record. One primitive at a time
  gives one record per ≈ 940 cycles.
- **Mechanism:** every step holds a different primitive. ① fetches the next
  primitive into the look-ahead register while ② works; ② holds up to 8
  primitives (507 / 64) and ④ up to 6 jobs (369 / 64); ③ issues one job per
  setup round. Both engines run at II 64, so neither waits on the other for an
  unclipped triangle. What a primitive needs later waits in 8-deep side FIFOs;
  the planes shared by a primitive's jobs are stored once per primitive, not
  per job.
- **Gain:** one unclipped triangle per 64 cycles instead of ≈ 940 (14.7×),
  from the design latencies.
- **Cost:** the side and context FIFOs (the context FIFO is 930 bits × 8) and
  the look-ahead register.

### 4.4 Divisions once per pass

- **Problem:** the implicit vertex records of instanced draws and polygons need
  the primitive index divided by the instance's primitive count and by 3. A
  32-bit serial divide takes 32 cycles; two per primitive would raise ①'s ≈ 25
  cycles per triangle above the 64-cycle round.
- **Mechanism:** ① divides once per pass and steps the quotients and
  remainders per primitive (an increment with wrap).
- **Gain:** fetch stays at ≈ 25 cycles per triangle; estimate from the
  divider's 32 cycles.
- **Cost:** 110 cycles at pass start (three divisions and set-up states).

### 4.5 Line buffer

- **Problem:** a triangle reads about 12 words from up to 4 lines (its index
  entries and three vertex records). Each read through the memory port is an
  L2 round trip, one in flight.
- **Mechanism:** ① reads through an 8-line LRU buffer: one word per cycle
  within a line, one extra cycle after a jump. Neighbouring primitives share
  vertices and index lines, so they hit.
- **Gain:** ≈ 25 cycles per triangle on hits, under the 64-cycle round. The
  hit rate is not measured.
- **Cost:** 8 × 64-byte lines plus a 16-bit sign flag per line (4.2 Kbit,
  LUTRAM); one miss in flight, so k misses add k L2 round trips
  ([§4.11](#411-performance-model)).

### 4.6 Read-set-only record writes

- **Problem:** a whole `rast_prim_t` is 55 words; with its `rast_vary_t`, a
  record is 276 bytes of writes.
- **Mechanism:** ⑦ writes only the words the fragment shader reads
  (`GFX_FS_PRIM_READ_MASK` in
  [`gfx_frontend_abi.h`](../../sw/common/gfx_frontend_abi.h), 25 words) and the
  `rast_vary_t`. The head goes to ⑧ by wire, so the walk never reads it back.
- **Gain:** 156 bytes per record instead of 276 (−43 %), at most 6 line
  writes; from the mask.
- **Cost:** the other 30 words in memory are not written.

### 4.7 Small-primitive cull

- **Problem:** a record that covers no sample still costs its 156 bytes of
  writes, a pid, its bins in ⑧ and the walk's visit.
- **Mechanism:** ⑥ drops a record whose rectangle is empty, or which has at
  most 4 pixels and no covered sample, with the walk's own test.
- **Gain:** not measured (no `sim_gate` entry runs GEOM). Per culled record:
  the costs above.
- **Cost:** 2–12 cycles per record, under the round; a two-cycle edge
  evaluator.

### 4.8 Release window

- **Problem:** a record goes to the walk only once its writes are final
  ([§3.7](#3-how-does-it-work)). Waiting for the whole pass would start the
  walk P × 64 cycles after the first record.
- **Mechanism:** ⑦ releases record r once the writes of r, r+1 and r+2 are
  acknowledged.
- **Gain:** the walk starts 2 records (≈ 128 cycles) after the first record is
  set up, whatever P; for P = 21,845 the wait would be 1.4 M cycles.
- **Cost:** an out FIFO of at least 3 records; the pass's last 2 records wait
  for the pass end.

### 4.9 Storage and arithmetic mapping

**Problem:** a BRAM18 holds 18 Kbit behind a registered read; GEOM's storage is
small and read in the cycle it is addressed. Multipliers built from LUTs cost
area and logic levels.

**Mechanism:**

| structure | size | FPGA | ASIC |
|---|---|---|---|
| ① line buffer, sign flags | 8 × (512 + 16) b | LUTRAM, asynchronous read | flops |
| ① viewport table | 16 × 288 b | LUTRAM | flops |
| side and context FIFOs, out FIFO, store queue | 8, 8, 4, 4 entries | LUTRAM or flops | flops |
| ② ④ value registers | 24,255 + 8,492 b, read every phase | flops | flops |
| 15 FMA mantissa products, 24 × 24 | one per unit | DSP48E2 | Wallace tree |
| ④ IMUL 24 × 34; ① four 32 × 32 address multipliers | 3 cycles with the operand register | DSP48E2 (A/B, M, P registers) | Wallace tree of 3:2 compressors, Kogge-Stone add |
| ② FDIV, FSQRT | SRT recurrence | no multiplier | no multiplier |
| ④ reciprocal (`VX_fp_rcp`) | 128 × 72 b coefficient ROM, quadratic interpolation | ROM in LUTs, 5 DSP48E2 | ROM in cells, Wallace tree |

Every RAM and FIFO has at most 16 entries; the library maps a FIFO to BRAM only
from 64 entries and 2 Kbit (`FORCE_BRAM` in [`VX_platform.vh`](../../hw/rtl/VX_platform.vh)).
`VX_CFG_FPU_USE_DSP` selects the DSP mapping (on for FPGA synthesis).

**Gain:** 0 BRAM, 1,676 LUTRAM and 54 DSP at c4a8d1956 (`fpga_gate` key
`geom`). The FMAs take about 30 of the DSPs: a 24 × 24 product needs two
27 × 18 slices. The per-instance split is not in the gate report. The setup
reciprocal takes 5 DSPs where the divider it replaced took none (Beacon `geom`).

**Cost:** LUTRAM and flops are the storage; on ASIC the sequential area is
26,222 of 72,649 µm² (`asic_gate` `geom`). The multipliers' 3-cycle latency is set by the
DSP's register stages.

### 4.10 Timing closure

**Problem:** one phase decode and one stall clock enable drive every unit and
value register of an engine (setup: 8 units, 358 registers); each unit's
operand multiplexer selects among the values it reads in a round. The fetch FSM
reads a word and branches on it in the same cycle.

**Mechanism:**

| step | technique |
|---|---|
| ② ④ | operands of every shared unit registered (`--oreg`, +1 cycle of unit latency); one SRT step per divider and square-root stage (`--fp-split`, latency 31); prefix adders for wide integer operations (`--fast-int`) |
| ② ④ | write enables registered a cycle ahead, so no clock enable decodes the phase (`--en-regs`); the stall clock enable copied per unit and per group of value registers, each from its own flop copy of the output slot (`--ce-split`); the round's last phase a flop loaded from the decode of the phase before |
| ① | the word address and the line buffer's read address come from registers; a compared word is captured raw and settled a cycle later; the FSM's word-selection tests are registered flags; the LRU victim is picked a cycle ahead; each word's sign is computed at the line fill; address multiplier operands are registered |
| ⑥ | the corner edges come from a Wallace tree over `a·l + b·t + c`, registered as sum and carry; every decision is registered and `in_ready` is the idle state |

**Gain:** Vivado 302.5 MHz at a 300 MHz target, Yosys ASAP7 1,130 MHz, at
c4a8d1956 (`fpga_gate`, `asic_gate` key `geom`). The gain of each technique is
not measured.

**Cost:** latency, not rate (generator): `--oreg` and `--fp-split` take prep
from 393 to 507 cycles. Setup, which has no divider, is 369 cycles with
`--oreg` and 422 without (the greedy modulo schedule places it differently).
The enable copies add flops.

### 4.11 Performance model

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
  17 + 369 cycles ≈ 1,150 cycles after the kick, plus memory latency and the
  release window (2 more records, or the pass end).
- **Scaling:** one front end per cluster, so the primitive rate does not grow
  with the cluster or engine count ([§4.12](#412-one-front-end-per-cluster));
  the walk does. Draws of many small primitives are bound by the 64-cycle
  round on any device. With K > 1 engines the fork's two-entry buffers let an
  engine busy with a large primitive fall up to two records behind the others
  before the writer waits. Two is the depth of the library's registered output
  (`VX_stream_fork` `OUT_BUF` 3), not a tuned value; deeper buffers do not
  help: at K = 4, 4 and 8 records per engine take +0.01 % and +0.13 % cycles
  against 2 (rtlsim, 2,048 random 6-pixel triangles).

**Counters:** none. GEOM has no MPM counters (its record and cull pulses are
not connected). Simulation prints per pass: the RTL
`[VXGEOM] pass done: geom_busy=… geom_records=… geom_small_culled=…`, SimX the
same fields plus `geom_prims` and `geom_jobs` with `VX_SIMX_LAUNCH_LOG=1`.

**Measured:** area and Fmax are gated by `logic_gate`, `fpga_gate` and
`asic_gate` under the key `geom` in
`ci/baselines/synthesis/{beacon,beacon_asic,xilinx,yosys}/graphics.json`. At
c4a8d1956, Vivado: 118,157 LUT, 74,619 FF, 54 DSP, 0 BRAM at 302.5 MHz (the
`raster` engine: 16,226 LUT); Yosys ASAP7: 72,649 µm² at 1,130 MHz. No
`sim_gate` entry runs GEOM (`ci/testcases/sim_graphics.yaml` has none).

### 4.12 One front end per cluster

`VX_geom_core` holds the pass (`VX_geom_pipe`), a registered request buffer on
its L2 line port (`VX_mem_bus_slice`; the response is the L2's registered
output), and the record fork (`VX_stream_fork`,
lockstep): one two-entry output buffer per engine (`VX_elastic_buffer`, SIZE 2,
registered output). A record leaves the writer once every engine's buffer has
room, so an engine runs at most two records ahead of the slowest. Every output
the unit drives (records, line requests, busy) comes from registers.

- *Gain:* K − 1 fewer copies of the unit than one front end per engine
  (rtx5080, K = 6: ≈ 603K LUT, 365K FF, 275 DSP, 3.9M ASIC cells, from the
  Beacon `geom` key), and one stream of record writes on the cluster's L2 port
  instead of K identical ones. No sort, since per-bin order is the stream
  order. The records are written through the cluster's L2, the one its
  fragment cores miss to, so the release rule
  ([§4.8](#48-release-window)) holds for every engine.
- *Cost:* the fork's buffers (K × 2 records of 528 bits) and one cycle of
  record latency, against a pass of thousands of cycles. The Beacon key
  `geom_core` gates the unit with K = 2: 121,501 LUT, 76,639 FF against the
  pipe's 120,198 LUT, 72,955 FF. Cycles at 1 and 2 engines stay within 0.7 %
  of one front end per engine (rtlsim: geomorder 8,956,066 against 8,962,008;
  geombench at 2 engines 5,972,598 against 5,936,420).
- *Forward progress:* the slowest engine's pop frees the writer; an engine's
  walk waits only on its own buffer, and a bin's records stay in one engine,
  so no engine waits on another. Stress case: geombench at four engines
  (2,048 random 6-pixel triangles), where the buffers fill and the writer
  stalls on the slowest engine.
- *Alternatives:* a front end per engine repeats the same reads, setup and
  writes K times for the same records. One front end for the device would need
  a cross-cluster network and writes into every cluster's L2; each cluster
  still runs the whole pass. Splitting primitives across engines would need
  records exchanged between engines and a reorder per bin, which is the SIMT
  path's sort.

NVIDIA's analogue: the per-SM PolyMorph engines fetch and transform primitives,
and the work distribution crossbar sends each one to the raster engine of the
GPC that owns its screen tiles. Here one unit per cluster plays the PolyMorph
role for the cluster's engines, and the broadcast plus each engine's bin filter
([§3.8](#38--bin-expander)) plays the crossbar's.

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
  enough only for 64-byte lines; with `VX_CFG_L2_WORD_SIZE` = 128 a line spans
  4 `rast_vary_t` and 2 is too small (SimX derives 3). No configuration in the
  tree uses another line size.
- **Throughput:** does not scale with the cluster or engine count ([§4.11](#411-performance-model)).

---

## 6. How is it checked and configured?

**SimX model** ([`geom_core.cpp`](../../sim/simx/geom/geom_core.cpp), the
cluster unit `GeomCore`, and
[`geom_frontend.cpp`](../../sim/simx/geom/geom_frontend.cpp), its pipeline).
`GeomCore` takes the KMU's kick, the DCR writes and the L2 port, and sends each
released record to `RasterCore::geom_rec_in` (latency 0, one record; a record
there keeps its out-FIFO slot until the walk takes it, as in the RTL with one
engine) and its busy level on a port. SimX models one raster engine per
cluster, so it is the K = 1 build. Values: the same C source in binary32 with
no contraction, through a line-buffer accessor. Timing as the RTL is written:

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
| unit RTL vs C source | `make -C hw/unittest run-geom`: `geom_setup` (bit-exact setup, incl. ±32K px, w ≈ 0, NaN/Inf), `geom_fetch`, `geom_engine`, `geom_cull`, `geom_writer`, `geom_pipe` (whole pass, out-of-order acknowledgements); each with a known-bad control |
| Vulkan, SimX and rtlsim | `ci/testcases/vulkan.yaml`: `gfx-geom-smallcull`, `gfx-geomorder`, `gfx-geomcoherent(-l2)`, `gfx-geom-guardband`, `gfx-iaasm-geom`, `gfx-blendorder-geom`, `gfx-manyprims-geom-nocull`, `gfx-cullmatrix-geom`, the `-rtl` variants (`gfx-geomcoherent-l2-rtl` with two raster engines fed by one front end), and `ctl-*` controls (swapped pairs, release window 0, 1× cull, no edge fallback) |
| model parity | `model_parity-geom-{cullmatrix,primitives,tess}` (`parity_geom`): records and small culls exact, busy cycles within tolerance, `-allfeat` variants; `ctl_model_parity-geom-cullmatrix_simx_ii256` must fail |
| area, timing | `logic_gate`, `fpga_gate`, `asic_gate` key `geom` |

**Knobs** ([`VX_config.toml`](../../VX_config.toml)):

| knob | default | meaning |
|---|---|---|
| `VX_CFG_EXT_GEOM_ENABLE` | false | build the unit (requires RASTER) |
| `VX_CFG_GEOM_SMALL_CULL` | 1 | small-primitive cull ([§3.6](#3-how-does-it-work)) |
| `VX_CFG_GEOM_LINE_BUF` | 8 | line-buffer entries |
| `VX_CFG_GEOM_OUT_FIFO` | 4 | released-or-waiting records (≥ 3) |
| `VX_CFG_GEOM_STORE_QUEUE` | 4 | queued line writes |

Known-bad controls, for tests only: `VX_DBG_GEOM_RELEASE_AHEAD`,
`VX_DBG_GEOM_SWAP_PAIRS`, `VX_DBG_GEOM_SMALL_CULL_1X`,
`VX_DBG_GEOM_NO_EDGE_FALLBACK` (SimX), `VX_DBG_GEOM_SIMX_II` (SimX).
`VX_GEOM_TRACE=1` prints SimX's per-primitive setup.

---

## Appendix

### A.1 Implementation detail

- **Generator flags.** `configure` builds prep with
  `geom_setup_gen.py --kernel prep --ii 64 --share --fast-int --oreg --fp-split --en-regs --ce-split`
  and regenerates it when the generator changes. The checked-in setup is the
  same command with `--kernel setup`. What each flag buys is in
  [§4.2](#42-value-registers-shared-by-lifetime) and
  [§4.10](#410-timing-closure).
- **Timing headers.** With each engine the generator writes
  `<module>_timing.vh` and `_timing.h` beside it: its II and latency
  (`VX_GEOM_{PREP,SETUP}_{II,LATENCY}`). The module asserts the first, SimX's
  `geom_frontend.cpp` times the engine by the second. Setup's are checked in
  with it (`hw/rtl/geom/`); prep's are generated with it (`<build>/hw/geom/`).
- **Unit latencies** (generated headers): FCVT 7, FDIV 32, FMA 9, FSQRT 32,
  IMUL 3, RCP 9, each including its operand register. Adds and multiplies use
  `VX_fma_unit_rtl` without fusion; setup's two fused multiply-adds (the Newton
  step) give their unit, alone, a third operand.
- **Round end.** `in_ready` is the round-end flop alone when the output slot
  falls on another phase, and ANDed with the clock enable when it does not (the
  checked-in setup).
- **Memory tags.** Stores carry `{slot, sequence}` so acknowledgements return
  to their record's slot in the out FIFO.

### A.2 Rejected alternatives

- **Microcoded scalar engine:** the same operation graph run one primitive at
  a time on a few shared units, with the same ports. It takes a primitive per
  program length rather than per II, so its rate is lower at any unit count
  the pipelined engine uses. The repository keeps no generator for it; no
  measured comparison was made.
- **Lower II.** Units scale as ⌈operations / II⌉: at II 32 setup needs 10 FMA
  units and 2 FCVT instead of 5 and 1, prep 19 FMA units and 2 FDIV (generator), for
  twice the primitive rate. Rejected for area
  (area first, [principles](../guidelines/principles.md)); at II 64 prep and
  setup match, so neither waits on the other for an unclipped triangle.
- **Preparation on the TFU's tables, exact:** a reciprocal as one Newton step
  on `rcp` (one ULP up when the divisor's mantissa is all ones), a quotient as
  Markstein's step on `a·rcp(b)`, a square root as a corrected `x·rsqrt(x)`.
  These equal the IEEE results for normal operands and quotients, so the ties
  hold. Against prep's IEEE units (Beacon `geom`, 2026-12-17): latency
  507 → 592 cycles, FMA units 10 → 13, prep's LUTs 61,634 → 81,597 (+32 %)
  and DSPs 20 → 36, the unit's ASIC cells +13 %. Table square roots alone
  still take prep to 520 cycles (generator). Rejected for area and latency.
- **Fixed-point setup, shared front end, primitive split across engines, no
  release window:** see the decisions in §3.
