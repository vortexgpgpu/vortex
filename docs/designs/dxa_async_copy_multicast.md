# DXA — Direct eXecution Accelerator (Async Copy + Multicast) — Design

**Scope:** the Vortex DXA engine — an NVIDIA-Hopper-TMA-style
asynchronous bulk-copy and multicast unit. Covers the RTL
([`hw/rtl/dxa/`](../../hw/rtl/dxa/)), the SimX model
([`sim/simx/dxa/`](../../sim/simx/dxa/)), and the SW surface
([`sw/kernel/include/vx_dxa.h`](../../sw/kernel/include/vx_dxa.h),
[`sw/runtime/include/dxa.h`](../../sw/runtime/include/dxa.h)).

DXA is a RISC-V ISA extension (`MISA` bit 10,
[`VX_config.toml:305`](../../VX_config.toml#L305)), gated by
`VX_CFG_EXT_DXA_ENABLE`.

---

## 1. What DXA is

A warp issues a single instruction that launches an asynchronous,
multi-cycle, tiled **global→shared (GMEM→LMEM) copy** described by a
pre-programmed descriptor. The issuing warp is freed immediately; a
barrier "transaction" (tx) is released to the LMEM-side completion logic
when the copy lands ([barrier unit](barrier_unit.md)). Operations:

- **Async tiled copy** GMEM→LMEM, ranks 1–5, with out-of-bounds clamp and
  constant fill (`cfill`).
- **Multicast** (`cta_mask` with >1 bit): read GMEM once, replay the LMEM
  writes to multiple co-resident CTAs
  (`dest[r] = issuer_smem + r·smem_stride`), releasing each receiver's
  barrier.
- **K-major transpose** (`dest_kmajor`, rank ≤ 2): scatter one element per
  beat, producing the K-major SMEM layout the tensor core (WGMMA)
  consumes directly — the primary DXA↔TCU tie-in (see `tensor_core_wgmma_engine.md`).

There is no software→global path; DXA is GMEM-read / LMEM-write only.

---

## 2. ISA, descriptor, and configuration

- **Opcode** `INST_SFU_DXA = 4'h9`
  ([`VX_gpu_pkg.sv:514`](../../hw/rtl/VX_gpu_pkg.sv#L514)), encoded as
  RISC-V `custom0` / `funct7=0x3`, decoded at
  [`VX_decode.sv:694-698`](../../hw/rtl/core/VX_decode.sv#L694). The issue
  intrinsic packs 4 lanes via `vx_wgather` (lane0 = smem addr, lane1 =
  `meta = (bar<<4)|desc_slot`, coords, lane3 = `cta_mask`). Lane 0 is the
  gather's source lane, which keeps its own value, so `vx_dxa.h` first writes
  it with a gather sourced from lane 1: any one lane may issue, lane 0 masked
  or not (`tests/regression/dxa_lane`).
- **Full-warp issue.** The DXA unit sends one request per execute beat, so it
  requires `NUM_SFU_LANES == NUM_THREADS` (hence `SIMD_WIDTH == NUM_THREADS`), as
  the RTU does: a narrower SFU or SIMD slice would issue one copy per packet.
- **Multicast group limit.** `cta_mask` is the low 32 bits of rs2 lane 3 at
  every XLEN, as `meta` and the coordinates are 32-bit fields: bit `r` names
  the CTA `r` slots above the issuer, so a group spans at most
  32 co-resident CTAs (`VX_DXA_MCAST_MAX_CTAS` in `vx_dxa.h`; CUDA's cluster limit is 16).
  The RTL reads `min(NUM_WARPS, 32)` bits and zero-extends them to its
  `NUM_WARPS`-wide receiver vector, so DXA builds and runs at any warp count,
  including `NUM_WARPS > XLEN`; SimX and `vx_dxa_group_mask()` read the same bits.
- **Descriptor** `dxa_desc_t`
  ([`VX_dxa_pkg.sv:54`](../../hw/rtl/dxa/VX_dxa_pkg.sv#L54)): `base_addr` +
  `meta` + packed tile sizes (`tile01/tile23/tile4`) + `cfill` +
  `size0..4` (OOB bounds) + `stride0..3` (byte row strides) +
  `smem_stride` (per-CTA LMEM stride for multicast: the host writes the
  kernel's per-CTA LMEM size, and the setup stage rounds it up to the CTA
  slot pitch, `LMEM_SLOT_ALIGN`, as the KMU rounds the slots). Programmed by the
  host over a DCR block `[dcr_dxa]` at 0x100, 16 descriptors
  ([`VX_types.toml:87-123`](../../VX_types.toml#L87)).
- **META subfields** `[dxa_desc_meta]`: `DIM` (3b), `ELEMSZ` (2b),
  `LAYOUT` (2b @5: row-major, K-major, Flat, BlockMajor), `SWIZZLE` (2b @7:
  none, or the WGMMA swizzled layout, §4.3). `INTERLEAVE`/`L2PROMO` are
  allocated but unwired
  ([`dxa_meta.h`](../../sw/common/dxa_meta.h)) — see §7.
- **Config** ([`VX_config.toml`](../../VX_config.toml) `[dxa]`):
  `VX_CFG_NUM_DXA_CORES = max(1, ceil(SOCKET_SIZE/8))` (workers per engine:
  one per 8 cores of the socket the engine serves, the same rule in every
  profile, §3),
  `VX_CFG_DXA_QUEUE_SIZE = 16`,
  `VX_CFG_DXA_CONTEXTS = 2` (transfers per worker, any count of at least 1;
  §4.1),
  `VX_DCR_DXA_DESC_COUNT = 16`.
- **Perf CSRs** `[csr_mpm_dxa]` 0xB03–0xB0C (transfers, gmem_reads,
  gmem_dedup, lmem_writes, gmem_latency, noslot_stalls, active,
  port_stalls, drain_stalls, outstanding),
  where gmem_latency sums each transfer's read span with one context and
  each transfer's lifetime, from start to completion, with several. The last
  four are summed over the workers, one per cycle: active, a transfer is
  running; port_stalls, a read is ready but its GMEM port refuses it (memory
  back-pressure); drain_stalls, a returned line waits for the LMEM writer;
  outstanding adds the GMEM reads in flight, so outstanding / active is the
  average a running worker keeps. 0xB0D–0xB12 count, per core, LSU passes,
  DXA row writes, TCU row reads and the cycles each waited for a bank port.
  The banks are single-ported and row reads and writes alternate
  when both are pending. With [Per-block row engines](lsu_pipeline_design.md#per-block-row-engines),
  several LSU passes can count in one cycle.
  The runtime sums these counters over the cores in
  `VX_DCR_MPM_CLASS_DXA = 16`
  ([`VX_types.toml:1250-1286`](../../VX_types.toml#L1250)).
- **Transaction barriers.** A copy completes on a local barrier that
  `expect_tx` (or `arrive.expect_tx`) has prepared; the operand fields are in
  [Barrier unit §2](barrier_unit.md#2-how-do-you-use-it).
- **Cluster dispatch** (multicast prerequisite):
  `VX_CSR_CTA_CLUSTER_SIZE = 0xCE0`,
  `VX_DCR_KMU_CLUSTER_DIM_{X,Y,Z}`
  ([`VX_types.toml:80-82,386`](../../VX_types.toml#L80)).

---

## 3. RTL module inventory

DXA is **socket-shared**: one `VX_dxa_core` per socket
([`VX_socket.sv:887`](../../hw/rtl/VX_socket.sv#L887)) fans a single
queue out to `NUM_DXA_CORES` workers, by default one per eight cores of the
socket. By default the workers share one GMEM port and each core's LMEM write port,
so a second worker on a one-core socket helps where K-major transfers
keep both busy (`sgemm_tcu_wg_dxa`, `h100`, 16 cores: 27% fewer cycles)
and slows others (the same app on the default profile at 1 core: 5.7%
more cycles).

**Independent reads.** With `VX_CFG_DXA_MEM_PORTS=P` (default 1), worker
`w` sends reads to port `w % P`. Each port arbitrates its own workers in
round-robin order. The response tag identifies the worker within that
port, so a blocked worker can hold up other responses on the same port.
The port count cannot exceed either the worker count or the socket's L1
port count. On additional ports, the data cache has priority over a new
DXA request. A direct port holds its selection until the request is
accepted. With grouped links the arbiter can select a new request once
the previous one has entered its output buffer. Port zero registers both
directions. The additional ports register requests and take responses
directly from the switch.

The DXA activity counters are shared by the cores of a socket. The
runtime samples one core per socket for those counters and every core
for the local-memory counters.

**Packed writes.** With `VX_CFG_DXA_LMEM_ROW=1`, the [LMEM
arbiter](../../hw/rtl/dxa/VX_dxa_lmem_arb.sv) can combine writes when one
bank row holds more than one memory block. Workers form fixed groups of
four neighbours. In each group a round-robin picks a lead beat, and the
first beat after it in the group that covers other parts and targets the
same core goes with it, so a write carries at most two beats; a
round-robin over the groups picks the write. When a row has more than two
parts (RV64 with 32 banks: four), a write therefore packs fewer beats than
one that filled every free part. Each part carries its own destination row
address. A beat completing a transfer goes alone, so a bank write releases
at most one barrier. Each worker puts its beats in a two-entry registered
buffer first ([VX_dxa_row_buf](../../hw/rtl/dxa/VX_dxa_row_buf.sv)), so the
choice starts at its registers, one two-way read select away, and the
arbiter's ready reaches back into a worker only to pop its buffer's head; a
beat reaches the LMEM one cycle later than without packing. The write is
selected as a tree, each group's parts over its own four inputs and then the
granted group's, so sixteen workers (h200s) cost a group select, not a
sixteen-way one. For every beat that could lead, the arbiter forms the
partner it would take and the beat that writes each part beside the
round-robins, from the inputs alone; the lead grant then only selects the
part writers (a binary select in the group), so the partner search drives
no wide select. The least-loaded dispatch takes turns over the workers,
so concurrent copies go to neighbours, which mostly share a group. The DXA
write counter counts worker beats before packing. The LMEM counter counts
the resulting bank-row writes.

**Row assembly.** The worker buffer also assembles rows, as a TMA unit
fills shared memory with whole rows. A beat to the same row and core as the
newest entry merges into it, its bytes replacing the entry's, unless that
entry is a lone head that may leave in the same cycle. Each entry keeps its
newest beat's row-end flag:
- A worker's row-major lines are contiguous in the local memory, so a beat
  that reaches its bank row's end is the last of that row from the worker,
  and one short of it has more of the row coming.
- Only tile rows narrower than a bank row wait for each other: the next tile
  rows of the transfer fill the rest of the bank row. A tile row as wide as
  a bank row or wider fills it alone, from lines that return in any order,
  so its beats end their rows. The transfer's setup takes this from the
  descriptor (tile row = dimension-0 tile × element size) into the
  context's metadata.
- A scatter (K-major or tiled) writes an element per beat, and a multicast
  replays each beat to rows apart. Their beats end their rows.

A lone head goes at once when its row ends, when a newer entry queues behind
it (the worker has moved on to other rows), when it fills the row (seen a
cycle later), or when it completes a transfer. Otherwise it waits up to
`DXA_ROW_HOLD` (64) cycles for the rest of its row. A held head can still
leave early, as the partner of a lead beat from another worker in its group
that writes other parts of a row of the same core: the arbiter sees each
buffer's head, going or held. A beat that merges into a head as it leaves
stays in the head's slot as a new entry, so the arbiter's ready does not
reach the merge. The entries stay in place, so a merge is the input under
byte enables. Two entries are the buffer's only depth: a beat merges only
while an entry is free, so the entry it merges into is a lone head, which
goes at once when it holds a completion; with a third entry a merging last
beat could write over an earlier transfer's completion.

A narrow tile row then costs a fraction of a bank cycle instead of a whole
one (SimX cycles, one SM; "row end" releases a head by its row-end flag and
the hold, "partner" also lets a held head go as a partner, "narrow only"
holds only heads of tile rows narrower than a bank row, the design):

| Case | Without assembly | Row end | Partner | Narrow only |
|---|---:|---:|---:|---:|
| h200s `sgemm_tcu_umma` 128x128x256, K-tile 16 fp16 (32-byte tile rows) | 28,370 | 25,658 | 24,314 | 24,314 |
| h200s `sgemm_tcu_umma` 256x256x256 | 99,666 | 88,784 | 88,057 | 88,057 |
| h200s `sgemm_tcu_umma` 128x128x1024 | 83,210 | 77,109 | 74,514 | 74,514 |
| h200s `sgemm_tcu_umma` 128x128x256, `KB=4` | 34,992 | 35,733 | 35,026 | 34,992 |
| h200s `sgemm_tcu_umma` 256x256x256, `KB=2` | 89,788 | 85,622 | 87,432 | 87,432 |
| h200s `sgemm2_dxa -n64 -t8 -m2` | 82,293 | 73,675 | 75,227 | 88,338 |
| fullgpu64 `sgemm_tcu_wg` 128x128x64, two DXA workers (`dxa-ports-noc`) | 19,769 | 19,451 | 19,615 | 19,765 |

The UMMA128 bank-row writes go from 14,602 to 11,785 (row end) and 10,955
(partner, narrow only). Without the row-end flag, a 64-cycle hold kept
every lone head waiting. That made the WGMMA case 8.7% slower than without
assembly. The WGMMA A tiles are 64 fp16, as wide as the 128-byte bank row:
holding their halves buys nothing, and in the RTL it costs 2.9% over no
assembly (19,895 against 19,343 fsim cycles). Holding only narrow rows
gives that case back its unassembled behaviour and keeps every UMMA gain.

`sgemm2_dxa` mixes 128-byte rows (32 fp32) with 32-byte ones (8 fp32) and
its total swings with the kernel's phase: the DXA is busy for about 72,000
cycles in every variant above, and "narrow only" has the DXA busy for fewer
cycles than without assembly (71,630 against 72,544) with fewer bank-row
writes (3,659 against 5,199), yet the kernel ends 6,000 cycles later.
Beacon (the `logic_gate` dxa entry with `DXA_LMEM_ROW=1`, 4 workers)
measures +2,521 LUTs and no more flip-flops for assembly, with the worker
buffer at 10 logic levels and the row arbiter at 9; the narrow-row compare
adds 28 LUTs and 12 flip-flops and no logic level. At the shape `h200s`
ships (16 workers, two ports, `VX_CFG_DXA_PREFER_IDLE`; the `logic_gate`
entry `dxa_h200s`) it measures +11,713 LUTs (+4.9%), the buffer and the
arbiter at 10 levels, and the same slowest register as without assembly
(the worker setup's, 9 levels). Forming the partner and the part writers
beside the round-robins, as above, takes 3,152 of those LUTs back and puts
the arbiter at 9 levels. There the buffer's merge compares the
newest entry's address with the beat's base and multicast offset without
adding them, and its count moves by a select.

The cycles above are one SM's, where the SM's shared-memory writes bound
the kernel. At the profile's 22 SMs the UMMA cases move by 0.1% and 0.5%
and `sgemm2_dxa` by -4.0% to +0.5%, although the bank-row writes fall by
47%: the gain is where one SM writes its shared memory at the port's
limit.

On one h200s SM (RV64, 16 workers, 128-byte rows, two read ports,
`VX_CFG_DXA_PREFER_IDLE=0`) the copy bandwidth benchmark `dxa_copy -d2`
takes 37,641 RTL cycles with packing and 46,894 without. The groups and
their arbiter are at most 10 logic levels.
Packing costs 13,144 LUTs and 33,315 flip-flops over the unpacked DXA unit
(fpga) and 71,501 cells (asic), mostly the worker buffers.

**Measured gain and cost (cycles 2026-12-25, Beacon 2026-12-23).** Each row turns one mechanism off
in the `h200s` profile reduced to one core (RV64, 64 warps of 32 threads,
16 workers, two ports, packing on, `VX_CFG_DXA_PREFER_IDLE=0`) and keeps
the rest. Cycles are whole-kernel RTL (fsim) counts, built / not built; a
negative change is a gain. Both sides retire the same instructions on every
input. `dxa_copy -d2` is the copy bandwidth benchmark (2-D tiles of whole
64-byte lines). Beacon measures `VX_dxa_core_top` with `GMEM_OUT_PORTS` set
to `VX_CFG_DXA_MEM_PORTS` instead of the wrapper's one port per worker, and
the `logic_gate` dxa entry switched to profile `h200s` with
`-DVX_CFG_NUM_CORES=1 -DVX_CFG_NUM_THREADS=32 -DVX_CFG_NUM_WARPS=64`
(levels / LUTs / flip-flops for the FPGA, stages / cells for ASAP7). The
Beacon columns were measured before master's UMMA changes of #878, which
moved the cycles of these `h200s` builds; the cycles are measured after it.

| Mechanism | `dxa_copy -d2` | `sgemm2_dxa -n64 -t8 -m1` | `dxa_copy -d2 -s1 64` | FPGA built / not | ASIC built / not |
|---|---:|---:|---:|---:|---:|
| Two read ports | 37,641 / 46,479 (-19.0%) | 74,594 / 75,495 (-1.2%) | 10,968 / 11,313 (-3.0%) | 17 / 228,929 / 179,706 vs 17 / 229,680 / 181,191 | 33 / 1,525,153 vs 33 / 1,528,127 |
| Idle preference | 37,582 / 37,641 (-0.2%) | 66,828 / 74,594 (-10.4%) | 11,080 / 10,968 (+1.0%) | 18 / 228,959 / 179,738 vs 17 / 228,929 / 179,706 | 33 / 1,525,324 vs 33 / 1,525,153 |
| Row packing | 37,641 / 46,894 (-19.7%) | 74,594 / 72,008 (+3.6%) | 10,968 / 11,344 (-3.3%) | 17 / 228,929 / 179,706 vs 17 / 215,785 / 146,391 | 33 / 1,525,153 vs 33 / 1,453,652 |

The second port saves a fifth of the cycles on the bandwidth benchmark and
adds no area to the unit: one arbiter per port over half the workers is
smaller than one over all 16. Row packing saves as much on that benchmark
for 13,144 LUTs (+6.1%) and 33,315 flip-flops (+22.8%) of worker buffers,
with no deeper path. Idle preference costs 30 LUTs and one FPGA level.

On `sgemm2_dxa -m1` over eight inputs (RTL cycles, idle preference off
unless the column turns it on; packing on unless the column turns it off):

| Input | Base | Idle preference on | Packing off |
|---|---:|---:|---:|
| `-n32 -t4` | 14,846 | 14,912 (+0.4%) | 15,603 (base -4.9%) |
| `-n32 -t8` | 13,259 | 13,542 (+2.1%) | 13,167 (base +0.7%) |
| `-n64 -t4` | 74,727 | 74,984 (+0.3%) | 78,975 (base -5.4%) |
| `-n64 -t8` | 74,594 | 66,828 (-10.4%) | 72,008 (base +3.6%) |
| `-n96 -t4` | 223,719 | 223,224 (-0.2%) | 235,924 (base -5.2%) |
| `-n96 -t8` | 202,280 | 201,360 (-0.5%) | 203,055 (base -0.4%) |
| `-n128 -t4` | 520,096 | 518,807 (-0.2%) | 537,152 (base -3.2%) |
| `-n128 -t8` | 421,096 | 417,885 (-0.8%) | 433,394 (base -2.8%) |

Idle preference moves these by -0.8% to +2.1% on seven inputs. On the
eighth, `-n64 -t8`, it is 10.4% faster here, 4.5% slower on master
`c2d024e83` (71,904 against 75,116 cycles) and 0.6% slower on master
`62f3310f6` (71,745 against 72,179): small changes elsewhere flip its sign
on that input. Packing is 2.8% to 5.4% faster on the `-t4` inputs and on
`-n128 -t8`, and between 0.4% faster and 3.6% slower on the other `-t8`
inputs.

| Module | Role |
|---|---|
| [`VX_dxa_pkg.sv`](../../hw/rtl/dxa/VX_dxa_pkg.sv) | Types/params: `dxa_req_data_t`, `dxa_launch_t`, `dxa_desc_t`, `dxa_setup_params_t` (incl. `dest_kmajor`, `per_lane_stride_bytes`, `elem_bytes`). |
| [`VX_dxa_core.sv`](../../hw/rtl/dxa/VX_dxa_core.sv) | Socket engine top: `req_arb` (N:1) → `req_queue` (16) → desc-table read → `dispatch` (1:N) → workers → `gmem_arb` + `lmem_arb`. |
| [`VX_dxa_unit.sv`](../../hw/rtl/dxa/VX_dxa_unit.sv) | Per-core SFU front end: decodes the 4-lane wgather, strips `VX_MEM_LMEM_BASE_ADDR`, builds `dxa_req_data_t`, frees the warp via SFU result. `expect_tx` is software (no HW txbar attach). |
| [`VX_dxa_dispatch.sv`](../../hw/rtl/dxa/VX_dxa_dispatch.sv) | Routes the request and descriptor to a free setup slot, optionally preferring a worker with no active transfer. |
| [`VX_dxa_desc_table.sv`](../../hw/rtl/dxa/VX_dxa_desc_table.sv) | DCR-written descriptor RAM, single read port. |
| [`VX_dxa_worker.sv`](../../hw/rtl/dxa/VX_dxa_worker.sv) | Structural wiring of the active pipeline + watchdog. |
| [`VX_dxa_setup.sv`](../../hw/rtl/dxa/VX_dxa_setup.sv) | Transfer contexts (active bits, per-context metadata, §4.1) + decoupled setup engine (overlaps setup with prior drain); 3 DSP multipliers compute rolling-cursor deltas, OOB limits, K-major params. |
| [`VX_dxa_addr_gen.sv`](../../hw/rtl/dxa/VX_dxa_addr_gen.sv) | Single rolling-cursor `gmem_cursor_r` + 4-level ripple odometer; one beat/cycle; tags each line, or each part of a line split at the array bound, with where it lands (§4.2). |
| [`VX_dxa_gmem_req.sv`](../../hw/rtl/dxa/VX_dxa_gmem_req.sv) | Issues GMEM reads tagless (§4.2): the tag carries where the line lands and its context, so nothing is kept per read and only the memory's backpressure bounds the reads in flight; out-of-bounds lines queue their tags; counts each context's lines. |
| [`VX_dxa_smem_wr.sv`](../../hw/rtl/dxa/VX_dxa_smem_wr.sv) | Barrel-shift drain → 1 LMEM word/beat; K-major per-element scatter; serial multicast replay; completion flag on last write. |
| [`VX_dxa_completion.sv`](../../hw/rtl/dxa/VX_dxa_completion.sv) | Instantiated **per core** in [`VX_mem_unit.sv:183`](../../hw/rtl/core/VX_mem_unit.sv#L183) (LMEM side): snoops bank writes, reads the completion attr, pushes `bar_addr` into a FIFO deep enough for the larger of a multicast burst (`NUM_WARPS`) and one completion per context of every worker → `txbar_bus_if`. |
| [`VX_dxa_watchdog.sv`](../../hw/rtl/dxa/VX_dxa_watchdog.sv) | `RUNTIME_ASSERT` on `STALL_TIMEOUT` cycles of no progress. |

---

## 4. Architecture as-built (end-to-end)

1. **Issue.** Kernel `vx_dxa_issue_*` → `vx_wgather` packs 4 lanes →
   `.insn r` (custom0/funct7=3) → `VX_decode.sv:698` → `INST_SFU_DXA`.
2. **Per-core front end.** `VX_sfu_unit` → `VX_dxa_unit`: decodes lanes,
   computes LMEM-relative `smem_addr`, emits `dxa_req_data_t`, frees the
   warp. `expect_tx` is software (`vx_barrier.h`); with
   `VX_CFG_BAR_ARRIVE_TX_ENABLE` one instruction can also arrive
   ([barrier unit §4.3](barrier_unit.md#43-arriveexpect_tx)).
3. **Socket engine.** A shared queue feeds a single descriptor read.
   By default the dispatcher sends the result to a ready setup slot, even
   when that worker is draining an earlier copy. With `VX_CFG_DXA_PREFER_IDLE=1`
   it sends it to the least-loaded worker: one with no active transfer, else
   one whose transfer is running. Workers equally loaded take turns, a
   round-robin from the last worker picked, so a stream of copies spreads
   over the workers instead of always starting on worker 0. The pick is made
   a cycle ahead from registered levels (the previous cycle's free slots and
   idle workers), excluding slots offered a request since, so the chosen
   worker is always ready when offered and the pick adds no logic to the
   queue's pop path.
4. **Setup.** `VX_dxa_setup` latches metadata, decodes rank/elem/LAYOUT,
   computes the initial GMEM base, row length, rolling-cursor deltas, OOB
   limits, and (LAYOUT=1, rank ≤ 2) `dest_kmajor` + `per_lane_stride_bytes`.
   Setup overlaps the previous transfer's drain (staged → active); the staged
   transfer takes a transfer context (§4.1).
5. **Address gen.** `VX_dxa_addr_gen` emits one
   `(cl_addr, tag, oob, last)` per cycle from the rolling cursor + ripple
   odometer, the tag saying where the line lands.
6. **GMEM read.** `VX_dxa_gmem_req` issues the read with that tag and its
   context (OOB lines read nothing and queue their tag), and turns each
   response's tag into its destination, offset and length (§4.2).
7. **SMEM write.** `VX_dxa_smem_wr` barrel-shift-aligns and drains one
   LMEM word/beat. The transfer's final write carries the completion flag:
   with one context the last cache line is deferred until it is alone, with
   several the line that empties its context carries it (§4.1). K-major mode scatters one element/beat at
   `+per_lane_stride_bytes`.
8. **Multicast fan-out.** If `popcount(cta_mask) > 1`: a priority-encoder
   walk replays each receiver's writes at `+r·smem_stride` — **serial**,
   `popcount(mask)` beats/word — and the last write per receiver sets
   `attr = {notify, bar_addr + (idx<<NB_BITS)}`.
9. **LMEM + completion.** Writes go to the LMEM's DMA row-write port; the
   TCU reads on the row-read port. `VX_dxa_completion` snoops
   the bank fire, reads the attr, and releases barriers via `txbar_bus_if`
   (shared with the tensor core's `WG_COMMIT` arrivals with `VX_CFG_TCU_TYPE_WGMMA`);
   software `arrive_and_wait` unblocks the consumer.

**Transaction barriers.** A copy names a local barrier; `expect_tx(N)`
adds N pending transactions to it and each copy's completion removes one (per
receiver, for a multicast), posted by `VX_dxa_completion` when the copy's last
LMEM write drains. A phase completes once every arrival has come and no
transaction is pending. The counting rules, `arrive.expect_tx` and why the
count is in transactions rather than bytes are in the
[barrier unit design](barrier_unit.md#43-arriveexpect_tx).

**K-major / TCU tie-in.** `dest_kmajor` produces the transposed SMEM
layout `smem[i0·tile1 + i1]` that the WGMMA B-tile path consumes directly
from LMEM (on the LMEM's DMA row-read port). K-major drains ~8×
slower (1 element/beat) but is amortized over many WGMMA micro-ops.

### 4.1 Transfer contexts

With one transfer at a time, a worker issues no read of the next transfer
until the last line of the current one is written: every transfer pays a
memory round trip with its reads draining. `VX_CFG_DXA_CONTEXTS` lets a
worker run several transfers at once, without a second address generator,
read path or write port:

![DXA transfer contexts](../assets/img/dxa_transfer_contexts.svg)

The staged transfer (①) takes a context (②) under the start rule below; the
address generator (③) issues the lines of one context at a time as reads
tagged with their context (④); lines drain in arrival order (⑤) while each context
counts its own (⑥); the write that empties a context completes it (⑦).

- **Start.** The one staged transfer starts in the lowest idle context, or in
  the one completing this cycle. It starts beside running transfers when the
  address generator has issued every line of the newest one and the staged and
  the running transfers are row-major unicast. Any other transfer (multicast,
  K-major, Flat, BlockMajor) starts on an idle worker and runs alone, so the
  replay and scatter state is not replicated.
- **Reads in flight** are shared by all contexts. Each read's tag names its
  line's context (§4.2).
- **Completion.** Each context counts its lines in flight and knows when all
  are issued; the write that finishes its only remaining line completes it.
  Lines therefore drain in arrival order and no line waits for being last; the
  register that held the last line becomes a second line register.
- **State per context:** core, uuid, barrier, notify and fill value
  (`dxa_ctx_meta_t`), an active bit, an issued bit and a line count. Contexts
  are compared by index, never decoded from address bits, so any count works.
- **Forward progress.** A context releases only after its last write, a read
  waits on the memory alone, never on another transfer's lines, and a multicast
  or scatter transfer
  starts once the running ones drain; no new transfer passes a staged one.
- **Write order.** Two transfers in flight to overlapping local memory have
  no defined order between their writes, as with PTX bulk copies: software
  waits on a transfer's barrier before it reuses or rewrites its buffer.

Contexts shorten the gap between transfers; the reads in flight of long
copies are bounded by the memory system alone (§4.2). A worker sets up one transfer at a time, so one core issuing short copies back
to back keeps about four in flight, and four cores sharing a worker about seven
(`dxa_overlap`, SimX, 2026-12-17); counts past 8 add area and no overlap.

**Default 2.** At 2 contexts no dxa perf_gate kernel gets slower on rtlsim
(2026-12-18, 8 reads in flight), for +1% DXA FFs (Beacon):

| case | 1 context | 2 contexts |
|---|---|---|
| perf_gate-wg-dxa-kmajor | 72127 | 62785 (-13.0%) |
| perf_gate-wgmma-sp-dxa | 46764 | 44947 (-3.9%) |
| perf_gate-wgmma-dxa-mcast-nt16 | 76194 | 73939 (-3.0%) |
| perf_gate-copy-nt16 | 1759 | 1747 (-0.7%) |
| perf_gate-wgmma-dxa | 27979 | 27931 (-0.2%) |
| perf_gate-wgmma-dxa-mcast-nt4 | 346415 | 346229 (-0.1%) |

Before the TCU kept a CTA's WGMMA micro-ops together, earlier DXA completions
changed which CTA reached the TCU next, and its shared B row was evicted more
often: perf_gate-wgmma-dxa ran 0.6% slower at 2 contexts. Asynchronous WGMMA
with the least-advanced B-row rule removed that loss.

### 4.2 Tagless reads

A read stores nothing per line: its tag says where its line lands, for every
layout (row-major of any rank, rows off line boundaries, out of bounds,
K-major, Flat, BlockMajor, multicast), so the DXA sets no bound on its reads
in flight; the memory system's backpressure does. There is no in-flight knob.

![DXA tagless reads](../assets/img/dxa_tagless_reads.svg)

The per-read slot table, its free-slot finder and `VX_CFG_DXA_MAX_INFLIGHT`
are gone (top). The address generator (①) emits each line's address with a
tag that holds its context and its placement; the read leaves through a
two-entry request buffer (②); an out-of-bounds line reads nothing and only
queues its tag (③); a returning line's tag is its placement, written to local
memory with no lookup (④); each context counts its lines, and the write of
its last line completes the transfer (⑤); memory backpressure alone stops the
address generator (⑥).

- **Tag** (`dxa_line_tag_t`, `LMEM_LOG_SIZE + 12` bits, under the transfer
  context): the line's LMEM byte address, and the offset and length of its
  bytes in the line (a whole line encoded as zero length). For Flat and
  BlockMajor the address field holds `{K-row, N}` instead, N the index of
  the line's first element, `lg_tcN + lg_nsteps` bits wide (such a row is a
  power of two of elements). With one context the context bit marks the
  transfer's last line.
- **Request side.** The address generator already walks each line's LMEM
  address, offset and length (the row-major address advances by the length,
  N by the length's elements), so the tag costs no arithmetic. The request
  leaves through a two-entry buffer of its address and tag only; the data,
  byte enables and attributes of a read are constants set past it.
- **Response side.** No arithmetic: the tag's fields are the line's
  placement, as the slot read it replaces. The SMEM writer splits a Flat or
  BlockMajor place into its K-row and N with the transfer's row width.
- **Out-of-bounds lines** read nothing: their tags wait in a two-entry queue
  for a cycle with no response. If a line crosses the innermost dimension
  (`size0`), the address generator emits two tags. The first copies the
  in-bounds bytes and the second fills the rest of the span with `cfill`.
  Both count toward completion.
- **Counts.** Each context counts its tags between issue and drain
  (`LMEM_LOG_SIZE + 1` bits: each tag writes a byte of the tile).
- **Width.** The DXA's read tag sets the socket's memory tag where it is
  the widest (`DXA_GMEM_TAG_WIDTH`), and every tag store below it widens with
  it: a 4-socket GPU with a 4-bank L2 spends about 3.1K LUTs and 6.3K FFs on
  the 19 extra bits, against 2.1K LUTs and 6.1K FFs the DXAs save; a DXA with
  more workers, or a deeper in-flight need, saves proportionally more.
- **Alignment.** The DXA API states no alignment for the base, the strides or
  the local memory address, and none is needed: a row's offset in its first
  line and its length place any byte. K-major keeps element-aligned lines.

### 4.3 Swizzled destination

With `VX_CFG_TCU_SWIZZLE_ENABLE`, a row-major transfer whose `SWIZZLE` field
is `Wgmma` lands in the layout a swizzled WGMMA or `tc.mma` descriptor reads
([tensor_core_wgmma_engine.md §2.4](tensor_core_wgmma_engine.md)): the byte at
row-major LMEM address `a` goes to `a ^ (((a / R) mod P) * S)`, `S` the WGMMA
K-slice, `R` the LMEM bank row and `P = R / S` (1 when a slice is narrower
than a bank word, where the layout is the row-major one).
The [swizzle figure](../assets/img/tcu_swizzle_gather.svg) shows the
permutation (⑤, ⑥) beside the layout and the gather it serves.

- **Where.** The SMEM writer permutes a word's `P` slices of data and byte
  enables by the word's bank-row index (`c -> c ^ (row mod P)`), on the
  registered word it already drives to the LMEM arbiter: a mux level on that
  path, no stage, nothing on the response path. A row-major beat is one
  bank row, so the permutation never crosses words.
- **Per context.** The flag rides in the transfer context's meta beside
  the other placement fields, so two contexts of a worker may stage a
  swizzled and a row-major operand at once.
- **Multicast.** The receivers' slots are a multiple of `P` bank rows apart
  (`LMEM_SLOT_ALIGN` counts the swizzle period), so every receiver sees the
  same permutation.
- **Errors.** A `Wgmma` swizzle on a K-major, Flat or BlockMajor transfer, or
  any swizzle without the knob, is a descriptor error (RTL assertion, SimX
  check).

---

## 5. SimX model

[`sim/simx/dxa/dxa_unit.{h,cpp}`](../../sim/simx/dxa/dxa_unit.cpp) is a
plain `DxaUnit` helper owned by `SfuUnit`; it lane-decodes a `DxaType`
trace into `DxaReq`s on its output port with no functional read/write.
[`dxa_core.{h,cpp}`](../../sim/simx/dxa/dxa_core.cpp) is the `DxaCore`
unit: NoC-only (GMEM via `MemReq`/`MemRsp`, LMEM via real `MemReq`
with `mem_block_t` payload and `flags.dxa_notify_done`/`dxa_notify_bar_id`),
with K-major and serial multicast replay modeled. The SimX worker is a
**flat two-step** engine over a pre-enumerated `work_list`
([`enumerate_work_list`, `dxa_core.cpp:332`](../../sim/simx/dxa/dxa_core.cpp#L332)),
not the RTL's per-stage objects — it matches RTL behavior and the three
SimX design rules, but not module-by-module structure (see §7). Its dispatch
follows §3 step 3 in either mode: a queued request is offered, with its
descriptor, from the cycle after it reaches the queue head, one offer at a
time, and a setup slot can take one in the cycle its staged transfer starts.
Its transfer
contexts follow §4.1, including the two-cycle handover of the address
generator to a transfer that starts beside running ones, and its reads follow
§4.2: no bound on the reads in flight, and out-of-bounds lines through a
two-entry queue from the cycle after their issue. A work item is one read per
tile row and cache line, as the RTL's read tag, and its drain writes one LMEM
bank row per cycle from that line alone, as `VX_dxa_smem_wr` does: a 64-byte
line takes four beats into a 16-byte row (4 threads). The workers share one
LMEM write port. Round-robin arbitration selects a lead beat and, when row
packing is enabled, other workers may supply disjoint parts as described in §3. A transfer completes when its last row is
written to the banks, as `VX_dxa_completion` sees it: the core's `LocalMem`
releases the barrier the row's `dxa_notify_bar_id` names, not the DXA when it
sends the row.

---

## 6. SW surface

[`sw/kernel/include/vx_dxa.h`](../../sw/kernel/include/vx_dxa.h): issue
intrinsics `vx_dxa_issue_{1..5}d_wg` and `..._multicast_wg`, plus the C++
`vortex::dxa_multicast_{1..5}d` helper classes
([`:321-468`](../../sw/kernel/include/vx_dxa.h#L321)) that bundle
`expect_tx` + mask + `group_barrier` rendezvous and issue from
`get_cluster_rank()==0`. The rendezvous must count one cluster only: when
clusters share a core, each passes its rank-0 slot as the barrier's
`cta_slot`
([cta_dispatch_architecture.md §4.5](cta_dispatch_architecture.md#45-what-actually-keeps-a-cluster-on-one-core)).
`vortex::barrier::arrive_expect_tx` registers a stage's copies and arrives
([barrier unit §2](barrier_unit.md#2-how-do-you-use-it));
`sgemm_tcu_wg`'s DXA producer warp (`USE_DXA=1`) arrives on each stage's full barrier this way.
[`sw/runtime/include/dxa.h`](../../sw/runtime/include/dxa.h): host
descriptor programming `vortex::dxa::program_{1..5}d`,
`vortex::dxa::set_multicast`, and
`vortex::dxa::set_layout` (`Layout::RowMajor` / `Layout::KMajor`, and
`Swizzle::Wgmma` for §4.3,
[`:71-71`](../../sw/runtime/include/dxa.h#L71),
[`:263-273`](../../sw/runtime/include/dxa.h#L263)).

---

## 7. Proposed but not yet implemented

1. **Per-socket DXA relocation** (the single biggest unbuilt item).
   Move `VX_dxa_core` into
   `VX_socket.sv` with a `dxa_dcache_arb` (dcache > DXA priority) and
   delete the cluster-scoped DXA fabric, with a matching `Socket`-owned
   `DxaCore` in SimX. Motivated by measured GMEM latency growth with core
   count. DXA is currently cluster-scoped in both RTL and SimX. The
   planned `VX_cta_table_if.sv` per-slot LMEM-base table was abandoned in
   favor of the shipped "Path A" stride-arithmetic + cluster-contiguous
   LMEM placement ([`VX_mem_unit.sv:144-152`](../../hw/rtl/core/VX_mem_unit.sv#L144)).
2. **Multicast LMEM-arbiter hoist**:
   collapse M-way multicast from `popcount(mask)` beats/word to one via a
   bank-broadcast / side-band `cta_mask` + `smem_stride` in the LMEM
   arbiter, removing `replay_remaining_r` and the per-beat priority
   encoder. Multicast is serial today in both RTL and SimX.
3. **SimX 5-stage worker objectification**:
   replace the flat `work_list` engine with Setup/AddrGen/GmemReq/RspBuf/
   SmemWr sub-objects for true RTL module-correspondence and on-demand
   address generation.
4. **Reserved META extension fields** `INTERLEAVE`/`L2PROMO`
   ([`dxa_meta.h`](../../sw/common/dxa_meta.h)) — allocated but wired
   nowhere; placeholders for L2 prefetch promotion.
5. **Cross-issuer multicast** (`dxa_multicast_from(rank)`) and the
   Hopper-style cross-core DSMEM path, plus a
   zero-arg `dxa_multicast` overload now feasible against the
   `get_cluster_size()` CSR.

**Superseded directions** (recorded to avoid revival): the original
5-stage `setup→addr_gen→gmem_req→rsp_buf→smem_wr` worker with separate
allocator/inflight-FIFO (replaced by the 4-active-stage direct-drain
pipeline with `slot_table` credit model); the `VX_cta_table_if.sv`
per-slot LMEM-base table (replaced by Path-A stride arithmetic); and the
`_mw`/`_mc` test naming (actual tests use `_mcast`, plus `dxa_kmajor_check`).
