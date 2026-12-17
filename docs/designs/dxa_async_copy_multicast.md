# DXA — Asynchronous Tensor Copy and Multicast

**Scope.** The DXA engine: an asynchronous bulk tensor copy unit in the role
of Hopper's Tensor Memory Accelerator (TMA). One instruction starts a tiled
copy from global memory into local (shared) memory, and the copy completes on
a barrier. This doc covers the RTL ([`hw/rtl/dxa/`](../../hw/rtl/dxa/), the
DXA hooks in [`VX_socket.sv`](../../hw/rtl/VX_socket.sv),
[`VX_mem_unit.sv`](../../hw/rtl/core/VX_mem_unit.sv) and
[`VX_sfu_block.sv`](../../hw/rtl/core/VX_sfu_block.sv)), the SimX model
([`sim/simx/dxa/`](../../sim/simx/dxa/)) and the software surface
([`vx_dxa.h`](../../sw/kernel/include/vx_dxa.h),
[`vx_cluster.h`](../../sw/kernel/include/vx_cluster.h),
[`sw/runtime/include/dxa.h`](../../sw/runtime/include/dxa.h)). The local
memory it writes is described in
[lsu_pipeline_design.md](lsu_pipeline_design.md#52-local-path), the tensor
core that reads the copied tiles in
[tensor_core_wgmma_engine.md](tensor_core_wgmma_engine.md), and the opcode
map in [custom_accelerator_isa_extensions.md](custom_accelerator_isa_extensions.md).

![DXA architecture](../assets/img/dxa_architecture.svg)

---

## 1. What does it do, and why does it exist?

A warpgroup GEMM keeps the tensor core busy only if the next tiles of A and B
are in local memory before it needs them. Loading them with the warps' own
loads costs issue slots, registers and the LSU. The DXA moves that work out of
the warps: a warp issues one instruction per tile, the instruction leaves the
warp at once, and the DXA reads the tile from global memory and writes it into
local memory in the layout the tensor core reads. When the tile has landed,
the DXA posts one transaction event on a barrier, and the consumer warps that
wait on that barrier go on.

Operations:

- **Tiled copy**, global to local memory, ranks 1 to 5, with out-of-bounds
  rows and columns written with a constant (`cfill`).
- **Multicast**: one global read, written into several co-resident CTAs, each
  of which gets its own transaction event. The mask names absolute cluster
  ranks, as NVIDIA's `ctaMask`.
- **K-major transpose** (rank ≤ 2): one element a beat, into the K-major
  layout the WGMMA B path reads.
- **128-byte swizzle** (`VX_CFG_TCU_SWIZZLE_ENABLE`): a row-major copy writes
  the 16-byte-chunk swizzle the WGMMA tile buffers gather from.
- **Tensor store** (`VX_CFG_EXT_DXA_S2G_ENABLE`, off in every profile): local
  to global memory, §7.

Key terms:

| Term | Meaning |
|---|---|
| copy | one DXA instruction's transfer: a box of a tensor described by a descriptor and coordinates |
| worker | one copy pipeline (`VX_dxa_worker`); an engine has `NUM_DXA_CORES` of them |
| context | a worker's slot for one copy in flight; a worker holds `DXA_CONTEXTS` of them |
| line | 64 bytes of global memory (one L1 line request of the DXA) |
| LMEM row | one row of all local-memory banks: 16 banks × 8 B = 128 B at XLEN 64 |
| half row | 8 banks, 64 B: the low (banks 0–7) or high (banks 8–15) half of an LMEM row |
| dense copy | a row-major copy whose global base, row length, every outer-dimension step and LMEM base are whole lines, so line n lands at LMEM base + 64·n |
| channel | one 64-byte-a-cycle path of a worker: request buffer, socket memory port, response stream, write register |

---

## 2. How do you use it?

### 2.1 Instructions

All forms are R-type on custom-0 (`0x0B`), `funct7` 3 (`INST_SFU_DXA`),
decoded in [`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv) and executed by
the SFU's DXA unit.

| `funct3` | Form | Operands | Knob |
|---|---|---|---|
| 0 | copy (any rank, unicast or multicast) | a 4-lane gather (`vx_wgather`): lane 0 the LMEM address, lane 1 `meta = (rank << 27) \| (barrier << 4) \| desc_slot`, lanes 2–3 the coordinates (lane 3 holds `cta_mask` for a multicast) | `VX_CFG_EXT_DXA_ENABLE` |
| 1 | tensor store (§7) | as funct3 0 | `VX_CFG_EXT_DXA_S2G_ENABLE` |
| 2 | 2D unicast copy | the lowest active lane's `rs1 = {meta, LMEM address}`, `rs2 = {coord1, coord0}` | `VX_CFG_DXA_COMPACT` (XLEN 64) |
| 3 | form 2, plus expect_tx 1 on the copy's barrier | as form 2 | `VX_CFG_DXA_COMPACT` |
| 4 | form 3, plus one arrival on the barrier | as form 2 | `VX_CFG_DXA_COMPACT` |

- **Full-warp issue.** The DXA unit sends one request per execute beat, so it
  needs `NUM_SFU_LANES == NUM_THREADS` (hence `SIMD_WIDTH == NUM_THREADS`).
- **Gather lane 0.** The gather's source lane keeps its own value, so
  `vx_dxa.h` first writes lane 0 with a gather sourced from lane 1: any one
  lane may issue (`tests/regression/dxa_lane`).
- **Multicast mask.** `cta_mask` is the low 32 bits of lane 3. Bit `r` names
  cluster rank `r`; `meta[31:27]` holds the issuer's rank `q`
  (`vx_dxa_mc_bar()`), so receiver `r` is the CTA `r − q` slots from the
  issuer. A group spans at most 32 co-resident CTAs (`VX_DXA_MCAST_MAX_CTAS`);
  the RTL reads `min(NUM_WARPS, 32)` bits.
- **Barrier side.** `vx_barrier_expect_tx(bar, n)` adds `n` pending events;
  each completed copy posts one event (one per receiver for a multicast). With
  `VX_CFG_BAR_ARRIVE_TX`, `vx_barrier_arrive_expect_tx(bar, n)` adds the
  events and arrives once in one instruction (`rs2[30]`), as PTX
  `mbarrier.arrive.expect_tx`, on a barrier that completes on one arrival.

### 2.2 Descriptor and metadata

| Structure | Defined in | Fields |
|---|---|---|
| `dxa_desc_t` | [`VX_dxa_pkg.sv`](../../hw/rtl/dxa/VX_dxa_pkg.sv) | `base_addr`, `meta`, packed tile sizes `tile01`/`tile23`/`tile4`, `cfill`, `size0..4` (bounds), `stride0..3` (byte row strides), `smem_stride` (per-CTA LMEM stride of a multicast) |
| `[dcr_dxa]` | [`VX_types.toml`](../../VX_types.toml) | 16 descriptors, written by the host over DCRs from 0x100 |
| `[dxa_desc_meta]` | [`VX_types.toml`](../../VX_types.toml) | `DIM` (3 b), `ELEMSZ` (2 b), `LAYOUT` (row-major, K-major), `SWIZZLE` (128 B mode under `VX_CFG_TCU_SWIZZLE_ENABLE`), `INTERLEAVE`/`L2PROMO` (allocated, not wired) |
| `[csr_mpm_dxa]` | [`VX_types.toml`](../../VX_types.toml) | 0xB03–0xB09: transfers, gmem_reads, gmem_dedup, lmem_writes, gmem_latency, noslot_stalls, half_conflicts; MPM class 16 |

The host programs descriptors with `vortex::dxa::program_{1..5}d`,
`vortex::dxa::set_multicast` and `vortex::dxa::set_layout` (`RowMajor`,
`KMajor`, and the row-major swizzle). The setup stage rounds `smem_stride` up
to the CTA slot pitch (`LMEM_SLOT_ALIGN`), as the KMU rounds the slots.

### 2.3 Kernel API

| API | Header | Use |
|---|---|---|
| `vx_dxa_issue_{1..5}d_wg`, `..._multicast_wg` | [`vx_dxa.h`](../../sw/kernel/include/vx_dxa.h) | funct3 0 issue |
| `VX_DXA_ISSUE_2D_C(form, desc, bar, smem, c0, c1)` | [`vx_dxa.h`](../../sw/kernel/include/vx_dxa.h) | forms 2–4 |
| `vortex::dxa_multicast_{1..5}d` | [`vx_dxa.h`](../../sw/kernel/include/vx_dxa.h) | expect_tx, mask and group rendezvous, issued from rank 0 |
| `multicast_2d`, `arrive_remote` | [`vx_cluster.h`](../../sw/kernel/include/vx_cluster.h) | cluster multicast (spread clusters, one CTA per core); a remote transaction event carried by a multicast of a wholly out-of-bounds box |
| `vx_barrier_expect_tx`, `vx_barrier_arrive_expect_tx` | [`vx_intrinsics.h`](../../sw/kernel/include/vx_intrinsics.h) | the barrier side |

`tests/regression/sgemm_tcu_wg_pp` is the reference user: a producer warp
issues each stage's A and B copies, and the consumer warpgroups wait on the
stage's full barrier. `-DDXAF=3` issues NVIDIA's stage sequence, one
arrive.expect_tx and two one-instruction copies.

---

## 3. How does it work?

The figure follows one copy. Each socket builds one engine,
[`VX_dxa_core`](../../hw/rtl/dxa/VX_dxa_core.sv), with `NUM_DXA_CORES`
workers; the h100 profile keeps one core per socket and one worker, so one
DXA worker per SM. The rates below are the h100 configuration's: XLEN 64,
16 LMEM banks, 4 contexts, tagless reads, two channels and the fill path.

### 3.1 ① Issue

[`VX_dxa_unit`](../../hw/rtl/dxa/VX_dxa_unit.sv), behind dispatch in the
SFU, decodes the operands (the gather, or one lane's two registers), strips
`VX_MEM_LMEM_BASE_ADDR` from the LMEM address and sends a copy request
(`dxa_req_data_t`: descriptor slot, LMEM address, coordinates, mask,
barrier) to the socket's engine. The warp's SFU result returns at once.
Forms 3 and 4 also post one barrier request (expect_tx 1, and for form 4 an
arrival) on the warp-control barrier port, through a round-robin 2:1 with
[`VX_wctl_unit`](../../hw/rtl/core/VX_wctl_unit.sv) in `VX_sfu_block`. The
copy leaves the unit only after its barrier request has left, so the barrier
counts the event before the copy can complete it.

### 3.2 ② Queue and dispatch

`VX_dxa_core` arbitrates the cores' requests (N:1), queues them
(`DXA_QUEUE_SIZE`, 16), reads the descriptor table
([`VX_dxa_desc_table`](../../hw/rtl/dxa/VX_dxa_desc_table.sv), one read port)
and dispatches request and descriptor to the first worker whose set-up stage
is free ([`VX_dxa_dispatch`](../../hw/rtl/dxa/VX_dxa_dispatch.sv)). With
`DXA_IDLE_FIRST` it prefers a worker with no copy running. On the way out,
`gmem_arb` grants one worker all its channels (channel l on output l), and
`lmem_arb` routes each LMEM write to its core by the core id in the tag.

### 3.3 ③ Setup and contexts

[`VX_dxa_setup`](../../hw/rtl/dxa/VX_dxa_setup.sv) decodes rank, element
size and layout and computes the global base, row length, rolling-cursor
deltas, out-of-bounds limits and, for K-major, the per-lane LMEM stride. Its
three DSP multipliers take 4 (rank 1–2) to 10 (rank 5) cycles, overlapped
with the running copy: the result waits in a staged register.

A worker keeps up to `DXA_CONTEXTS` copies in flight (4 on h100). A staged
row-major unicast copy takes a free context once every line of the running
copy is issued, while that copy's last lines still drain. A copy that is not
row-major unicast (K-major, tiled, multicast, store) takes a context only in
an idle worker, so the shared scatter and replay state is never used by two
copies. Each context holds its core, barrier, swizzle and fill metadata
(`dxa_ctx_meta_t`), its LMEM base line, its dense flag, its count of lines in
flight and whether all its lines are issued.

### 3.4 ④ Address generation

[`VX_dxa_addr_gen`](../../hw/rtl/dxa/VX_dxa_addr_gen.sv) walks the box with
one rolling cursor and a ripple odometer and produces one line a cycle:
global line address, LMEM byte address, byte offset, valid length,
out-of-bounds flag and last flag. It serves the newest context. At copy start
it computes the dense flag (`out_dense`). With two channels it also presents
the next line (`out1_*`) when that line is the other half of the current
line's 128-byte LMEM row in the same tensor row (`out_mate_next`), so a dense
row of two lines leaves in one cycle.

### 3.5 ⑤ Read issue

[`VX_dxa_gmem_req`](../../hw/rtl/dxa/VX_dxa_gmem_req.sv) turns lines into
reads (figure 2, left).

- **Dense line** (`VX_CFG_DXA_TAGLESS`). It takes no table entry. Its read
  tag is `{context, line index}`: `log2(CONTEXTS)` + 8 bits, 10 at 4
  contexts. `DXA_MAX_INFLIGHT` is a counter of the worker's lines in flight
  (512 on h100); a line issues while the counter has room. The index wraps
  every 256 lines: the line after a wrap waits until its context has no line
  in flight, and the context's base line then moves on by 256.
- **Other lines** (unaligned rows, partial lines, K-major, tiled and
  multicast destinations) take one of `DXA_TL_TABLE` = 4 table entries,
  tagged `{context, entry}`. A context's lines are all of one kind, which
  its dense flag records. Without `TAGLESS` every line takes one of
  `DXA_MAX_INFLIGHT` table entries.
- **Out-of-bounds lines** are not read. A dense one waits in a 2-entry
  `{context, index}` queue; a table one marks its entry.
- **Rows to channels.** With two channels, a row's one or two reads enter
  the next channel's request buffer (two rows deep) in one cycle, tags
  `{ctx, n}` and `{ctx, n + 1}`; successive rows alternate between the
  channels. A pair issues only if the copy is dense, both lines are in
  bounds, the counter has room for two and the second index stays below the
  wrap. Any other line issues alone.

A register slice per channel terminates the address-generator cone at the
module boundary.

### 3.6 ⑥ Line reads (⑥a, ⑥b)

Each channel sends its row's reads back to back, one 64-byte line a cycle,
on its own socket memory port.

- ⑥a: channel 0 keeps socket memory port 0, on the L1 arbiter with the
  icache, the dcache's bank 0 and the socket's other units, the DXA last.
- ⑥b: channel 1 shares port 1 with dcache bank 1 through a fixed-priority
  2:1 with no buffer (`VX_socket` `g_dxa_lane`): a dcache request passes in
  the cycle it comes, as without the channel, and the channel takes the cycles
  the bank leaves free. The response returns by the arbiter's tag bit.

Under VM the two channels share the DXA's one unit-MMU request port. The
2:1 merge is the DXA's existing output arbiter (`VX_dxa_core` `gmem_arb`,
round robin, registered before the MMU's lookup as with one channel); it puts
the channel in the tag's low bit. After the MMU, `VX_socket`
`dxa_lane_switch` sends a request to its channel's memory port by that bit and
merges the two ports' responses back round robin, with no buffer either way:
one read a cycle for both channels under VM. The socket memory tag widens to the `{context, index}`
tag only when it is wider than the existing tag (`DXA_MEM_TAG_WIDTH` in
[`VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv)).

### 3.7 ⑦ Response (per channel)

Responses return in any order, on either channel. Each channel rebuilds its
line's metadata from the tag: for a dense line, the LMEM address is the
context's base line plus the index (a `CONTEXTS`:1 mux and one adder), the
line is whole and in bounds; for a table line, the entry holds it. A channel
with no response this cycle takes an out-of-bounds line instead (a queued
dense line only on channel 0). Per context, the count of lines in flight
steps down by up to two a cycle.

### 3.8 ⑧ Half-row write and drain

[`VX_dxa_half_wr`](../../hw/rtl/dxa/VX_dxa_half_wr.sv) (two channels, figure
2 right) holds two line registers per channel: a capture register and a write
register. An aligned, full, row-major unicast line moves to the write
register a cycle after its capture, placed at its half of the LMEM row. The
128-byte swizzle keeps a line in one half: it flips the half bit (address
bit 6) only together with bit 9, for every 16-byte chunk of the line. Each
cycle the older write register writes its half row; the other writes its half
row in the same row-write request when it needs the other half, at its own
row (the request's attr carries the high half's row). On the same half it
waits a cycle (`half_conflicts`). The second line also waits when it is for
another core, or when both lines are the last lines of two different
contexts (one completion a cycle).

Every other line leaves its capture register for the pend path of
[`VX_dxa_smem_wr`](../../hw/rtl/dxa/VX_dxa_smem_wr.sv), whose beats take the
LMEM port first:

- **Drain.** A barrel shift aligns the line, and one LMEM word a beat is
  written; out-of-bounds bytes take `cfill`.
- **K-major.** One element a beat, at `+per_lane_stride_bytes`, about 8×
  slower than a row-major line, amortized over the WGMMA micro-ops that read
  it.
- **Multicast replay.** If `cta_mask` names any CTA but the issuer, a
  priority-encoder walk replays each receiver's writes at
  `+(r − q)·smem_stride`, `popcount(mask)` beats a word, and each receiver's
  last write sets `{notify, barrier}` for slot `issuer + r − q`. With
  `VX_CFG_DXA_MCAST_XSM` the receivers are the socket's cores instead: rank
  `r` is core `issuer + r − q`, written at the issuer's LMEM offset with its
  barrier id; the replay names a different core per receiver through the
  write's tag. Such a cluster is spread one CTA per core over consecutive
  cores of one socket (`vx_cluster.h`).

With one channel there is no half-row writer: every line takes the pend
path, and the second line register of a multi-context worker captures a
response that arrives while the first is taken.

### 3.9 ⑨ LMEM write

The row write enters [`VX_lmem_unit`](../../hw/rtl/mem/VX_lmem_unit.sv) on its
DMA row-write port. With two channels (`WR_HALVES`) banks 8–15 take the
attr's row and banks 0–7 the request's row, so one request writes two half
rows of two different rows.

With `VX_CFG_LMEM_FILL_PORT_ENABLE` (h100), a row write does not take a turn
from the LSU passes and the tensor core's row reads. Each half row enters its
bank group's fill buffer (`VX_lmem_fill_buf`, `LMEM_FILL_BUF` entries), one
row write a cycle while each group it writes has a free entry. Each bank is two single-port
SRAMs of half depth (even and odd rows), and writes its oldest buffered word
whose sub-bank the read side leaves free that cycle. A read of a buffered word
takes the buffer's bytes; a store or atomic write-back drops the buffered
bytes it overwrites. A row write that finds its group full takes the banks
for a cycle, at most every other cycle. The full mechanism is in
[lsu_pipeline_design.md](lsu_pipeline_design.md#52-local-path). Without the
knob, a row write takes the banks in a DMA turn, as the tensor core's row
reads do.

### 3.10 ⑩ Completion

A copy completes on the write that leaves its context with no line in flight
once all its lines are issued; that write carries `{notify, barrier}` in its
attr. [`VX_dxa_completion`](../../hw/rtl/dxa/VX_dxa_completion.sv), one per
core in `VX_mem_unit`, snoops the accepted row writes, and for each one with
notify set pushes the barrier id into a FIFO of depth `NUM_WARPS` (a multicast
can post one event per receiver on consecutive cycles). The FIFO drains onto
`txbar_bus_if` to the scheduler's warp-shared unit, which applies the event to
the barrier (`VX_bar_unit`) in a cycle with no warp barrier request. Copies
complete in any order: the barrier counts events.

### 3.11 ⑪ Barrier phase

The barrier's phase flips when its arrivals and its pending events are both
met. The consumer warps waiting on it resume, and the tensor core reads the
stage's rows on the banks' read side; with the fill path a read of a word
still in a fill buffer takes the buffer's bytes, so the event never waits for
the buffer to drain.

---

## 4. How is it made fast and efficient?

Snapshot numbers are SimX, h100 profile, `sgemm_tcu_wg_pp` 256×256×1024
fp16→fp32, megapage heap, 2026-12-15; area is Beacon (xcu55c, XLEN 64).
"Full DXA stack" numbers turn one mechanism off in the h100 DXA
configuration on a tree that also carries core-latency and cache-geometry
changes outside this doc; they show that mechanism's own effect.

### 4.1 Transfer contexts

- **Problem.** With one copy per worker, the address generator idles while a
  copy's last lines drain, and a stage's A and B copies serialize.
- **Mechanism.** ③ keeps up to 4 copies in flight per worker, each completing
  on its own count, in any order.
- **Gain.** 1 → 2 contexts: 248,657 → 120,332 cycles at 1 SM (−51.6%). 2 → 4
  contexts on the full DXA stack (fill path, two channels, 512 lines): 89,864 →
  70,188 at 1 SM (−21.9%), 8,826 / 7,825 → 7,015 / 6,577 at 16 SMs (cold /
  warm).
- **Cost.** +56 LUT, +224 FF for 4 against 2 (dxa DUT); one more tag bit.

### 4.2 Tagless reads

- **Problem.** A copy keeps the GEMM's tensor core fed only with about
  bandwidth × latency bytes in flight: 107.6 B/clk (H100 TMA, measured) over a
  round trip of about 365 cycles is about 39 KB. A read table that stores
  each line's destination grows by one entry per line: 128 → 256 entries cost
  +7.5K LUT and two levels (dxa DUT, 4 contexts: 21,829 LUT / 20 levels →
  29,367 / 22).
- **Mechanism.** ⑤ and ⑦: a dense line's tag is its destination, rebuilt on
  return from the context's base line. Capacity is a counter.
- **Gain.** Equal cycles to a table of equal capacity, at 7.3K fewer LUT and 4
  fewer levels at 128 lines (dxa DUT, 2 contexts: 21,801 LUT / 20 levels →
  14,530 / 16); 512 lines cost 14,707 LUT, 5 more than 256. At 1 SM with a
  single-port LMEM: 121,410 cycles (2 contexts, 128-entry table) → 98,127
  (4 contexts, 512 lines).
- **Cost.** Non-dense copies have 4 lines in flight. The line after an index
  wrap waits for its context to drain; no GEMM copy reaches 256 lines.

### 4.3 Two channels

- **Problem.** One channel issues 64 B a cycle, below the part's 107.6 B/clk
  per SM and the LMEM row's 128 B.
- **Mechanism.** ④ pairs a row's two lines; ⑤ issues them in one cycle into
  one channel; ⑥ gives channel 1 the second socket memory port behind dcache
  bank 1 (no buffer, dcache first); under VM both channels share one unit-MMU
  port.
- **Gain.** 1 SM, without the fill path: 98,127 → 93,197 cycles (−5.0%).
  With the fill path the LMEM takes more than 128 B a cycle of reads and
  writes together, and a second channel is what brings copy writes above
  64 B a cycle.
- **Cost.** Socket arbiter +246 LUT, no added latency. A second unit-MMU
  port (+3,682 LUT, +4,001 FF) measured no gain (SimX, VM, 1 SM pp 84,558
  vs 84,232 shared, async 280,108 vs 279,937, 128×128×256 10,447 vs 10,471)
  and was left out.

### 4.4 Direct half-row writes

- **Problem.** Two channels deliver two lines a cycle, but the pend path
  writes one LMEM word a beat, and a line written alone fills one half row: two
  channels behind it reach no more than one (64.0 against 63.9 B/clk).
- **Mechanism.** ⑧ writes each aligned line straight from its write register;
  ⑨ gives the high half its own row, so two lines of different rows write in
  one cycle with no staging or pairing buffer.
- **Gain.** Two lines a cycle into the LMEM. Same-half conflicts cost about
  19K stall cycles at 1 SM (`half_conflicts`), the price of steering rows,
  not halves, to channels (§5).
- **Cost.** Two line registers per channel and one row-address mux per
  bank half.

### 4.5 Single-port fill path

- **Problem.** A GEMM moves 8 MiB through the LMEM at 1 SM (4 MiB of copy
  writes, 4 MiB of tensor-core row reads, 16 FLOP/B). On one shared 128 B/clk
  side that is at least 65,536 cycles; H100 takes 56,894. H100's shared
  memory takes TMA writes beside its 128 B/clk read port (163 B/clk of reads
  and writes together, measured).
- **Mechanism.** ⑨: fill buffers and row-parity sub-banks, single-port SRAMs
  only (`VX_sp_ram`). A buffered write goes beside a read of the other
  sub-bank; successive copy and tensor-core rows alternate parity.
- **Gain.** On the full DXA stack, 1 SM: strict schedule 86,201 → 70,188
  cycles, interleaved 79,643 → 57,553; 16 SMs 8,265 / 7,767 → 7,015 /
  6,577 (cold / warm). It keeps 97–106% of what a two-port bank RAM saves with
  two channels.
- **Cost.** lmem DUT, against no fill path: +13.2K to +13.5K LUT, +6.0K FF,
  depth unchanged (12), predicted Fmax about 335 → 300 MHz. SRAM bits are
  unchanged, but each bank is two half-depth macros: on the FPGA flow a
  small LMEM doubles its BRAM count (16 → 32 in the `lmem` gate entry,
  each sub-bank half-filling a BRAM), while the h100 LMEM (228 KB) keeps
  it (64).

### 4.6 Compact copy forms and arrive.expect_tx

- **Problem.** A 2D copy through the gather takes several instructions per
  copy, and the producer's stage needs an arrive and an expect_tx besides.
- **Mechanism.** ① forms 2–4 take a copy from one lane's two registers and
  post the barrier request themselves; `BAR_ARRIVE_TX` arrives and expects in
  one instruction.
- **Gain.** 1 SM, against the gather issue: −287 instructions and −437
  cycles with NVIDIA's sequence (one arrive.expect_tx and two form-2 copies);
  −801 instructions and −1,906 cycles with forms 3 and 4, whose copies post
  the barrier requests themselves.
- **Cost.** core +720 LUT, +319 FF; warp-control and barrier paths stay under
  the core's 19 levels.

### 4.7 Performance model

| Stage | Rate per worker |
|---|---|
| ② dispatch | one copy a cycle into a free set-up stage |
| ④ address generation | one LMEM row (two lines) a cycle |
| ⑤⑥ reads | 2 × 64 B a cycle; 512 lines (32 KiB) in flight |
| ⑧ write | two half rows a cycle (dense lines); one LMEM word a beat (pend path) |
| ⑨ LMEM | one row write a cycle into the fill buffers; each bank one buffered write a cycle beside the read side |

The DXA is not the bound at 16 SMs: the per-SM copy rate there is 53.3
B/clk, set by the L2 path (2026-12-15). Counters: `noslot_stalls` (a read
waited for the counter or a table entry), `half_conflicts`, `gmem_latency`
(sum; average = latency / reads). Gates: `perf_gate` DXA and WGMMA
categories, Beacon `dxa`, `core`, `gpu_h100`.

---

## 5. What are its limits?

- Non-dense copies have at most 4 lines in flight (the table), and a
  K-major or multicast copy writes one element or one receiver a beat.
- A tagless context's line index wraps every 256 lines (16 KiB); the line
  after a wrap waits for the context to drain.
- Two channels need `TAGLESS`, `DXA_CONTEXTS` > 1, two socket memory ports and
  an LMEM row of two lines (XLEN 64 with 16 banks).
- Rows, not halves, are steered to channels, so two lines for one bank half
  serialize (`half_conflicts`).
- A copy that is not row-major unicast runs only in an idle worker.
- Multicast is serial: `popcount(mask)` beats a word.
- The compact forms are 2D unicast only and exist at XLEN 64.
- One engine per socket; receivers in other sockets (cluster-scope cross-SM
  multicast) and DSMEM are not built (A.2).

---

## 6. How is it checked and configured?

### 6.1 SimX model

[`dxa_unit`](../../sim/simx/dxa/dxa_unit.cpp) is a helper owned by
`SfuUnit`: it decodes a `DxaType` trace into `DxaReq`s on its output port,
with the compact forms' barrier request on the warp-control path.
[`dxa_core`](../../sim/simx/dxa/dxa_core.cpp) is the socket-owned
`DxaCore` unit: global memory through `MemReq`/`MemRsp` on one port per
channel, LMEM through `MemReq` with an `mem_block_t` payload and
`flags.dxa_notify_done`/`dxa_notify_bar_id`. Its worker is a flat two-step
engine over a pre-enumerated `work_list`, not the RTL's per-stage objects; it
models the same contexts, the tagless counter, tags, out-of-bounds queue,
table and wrap (and asserts that the rebuilt LMEM address equals the
enumerated one), the per-channel request buffers, the capture and write
registers, the age order and conflicts of the half-row writes, and the
completion rule. [`local_mem`](../../sim/simx/mem/local_mem.cpp) models the
fill buffers and sub-banks.

### 6.2 Tests

| Case | Covers |
|---|---|
| `hw-dxa-tagless`, `-ctx1`, `-ch2`; `-ch2-neg1`, `-ch2-neg5..7` (negative controls) | tag layout and rebuild, counter bounds, context reuse, out-of-order completion, OOB queue, wrap, two channels |
| `hw-dxa-half-wr`, `-neg1`, `-neg2`, `hw-dxa-half-wr-fp` | half-row writer on single-port banks and on the fill path |
| `hw-dxa-lane-arb` | the socket's 2:1 channel arbiter |
| `hw-lmem-fill` (`MUT=1..4` negative controls) | fill buffer forwarding, store kill, sub-bank check, forced drain |
| `dxa:dxa_copy-lanes2` | copies on two channels |
| `dxa:model_parity-wgmma-pp-dxa-tagless`, `-wide`, `-wide-2w`, `-wide-vm` | SimX vs rtlsim, tagless and two channels, two workers, VM |
| `dxa:dxa_s2g_bench-1`, `dxa:sgemm_tcu_wg_pp-s2g`, `dxa:model_parity-dxa-s2g` | tensor store (§7) |
| `tests/regression/dxa_*`, `dxa_kmajor_check`, `*_mcast` | ranks, K-major, multicast, lane issue |

### 6.3 Knobs

| Knob | Default | h100 | Effect |
|---|---|---|---|
| `VX_CFG_EXT_DXA_ENABLE` | off | on | builds the DXA |
| `VX_CFG_NUM_DXA_CORES` | `max(1, NUM_CORES / 8)` | 1 | workers per engine |
| `VX_CFG_DXA_QUEUE_SIZE` | 16 | 16 | engine request queue |
| `VX_CFG_DXA_IDLE_FIRST` | 0 | 0 | dispatch to an idle worker first (inert with one worker per engine) |
| `VX_CFG_DXA_CONTEXTS` | 1 | 4 | copies in flight per worker (1, 2 or 4) |
| `VX_CFG_DXA_MAX_INFLIGHT` | 8 | 512 | lines in flight per worker (table entries without `TAGLESS`) |
| `VX_CFG_DXA_TAGLESS` | 0 | 1 | tagless reads for dense copies |
| `VX_CFG_DXA_TL_TABLE` | 4 | 32 | read-table entries for the lines of copies that are not dense (`TAGLESS`) |
| `VX_CFG_DXA_ISSUE_WIDTH` | 1 | 2 | channels per worker |
| `VX_CFG_DXA_COMPACT` | 0 | 1 | copy forms 2–4 |
| `VX_CFG_BAR_ARRIVE_TX` | 0 | 1 | one-instruction arrive.expect_tx |
| `VX_CFG_LMEM_FILL_PORT_ENABLE` | off | on | fill buffers and sub-banks |
| `VX_CFG_LMEM_FILL_BUF` | 4 | 4 | fill buffer entries per bank group |
| `VX_CFG_DXA_MCAST_XSM` | 0 | 0 | socket-scope multicast receivers |
| `VX_CFG_EXT_DXA_S2G_ENABLE` | off | off | tensor store |
| `VX_CFG_TCU_SWIZZLE_ENABLE` | off | on | 128 B swizzle of row-major copies |

Every knob's text is in [configuration_reference.md](../configuration_reference.md).

---

## 7. Tensor store (S2G) and memory ordering

Status: built in RTL and SimX behind `VX_CFG_EXT_DXA_S2G_ENABLE`, default
off, on hold (no profile turns it on). This section states what the landed
code enforces and what is left to software.

**Operation.** funct3 1 of the DXA opcode, with a load's operands
(`vx_dxa_store_{1..5}d_wg`, `cp.async.bulk.tensor.Nd.global.shared::cta`).
The worker's address generator walks the source tile row-major, one global
line per beat; [`VX_dxa_s2g`](../../hw/rtl/dxa/VX_dxa_s2g.sv) reads each
LMEM row on the worker's LMEM port (row reads on the row-write port,
`VX_lmem_unit` `DMA_WR_READS`, answered on the row-read response path),
takes each line's chunks through the descriptor's swizzle and writes one
masked line on the worker's channel 0. Columns past the tensor's dim 0 are
not written. A tile row's source and global addresses must agree modulo
`VX_CFG_L1_LINE_SIZE`. A store runs alone in its worker. SimX models the same
row and line queues (`DxaCore` `tick_s2g`).

**Completion.** One transaction event on the store's barrier once the
whole source tile has been read (read completion,
`cp.async.bulk.wait_group.read`); the global writes are posted.
`vortex::dxa_store_groups<G>` gives commit / `wait_read<N>` groups for the
issuing warp. There is no write-completion wait.

| Rule | Ordering | Guarantee | Enforced by |
|---|---|---|---|
| O1 | generic LMEM stores → S2G source read | Read by the store when every writer passed a barrier and the issuing thread then calls `vx_dxa_fence_smem()` (a load whose result the store's address depends on; local memory retires in order), as `fence.proxy.async.shared::cta` | Software. No hardware drain or address compare is built. |
| O2 | DXA op ↔ DXA op | No ordering, even from one warp; overlapping ranges without a synchronization between them are undefined | Specification |
| O3 | S2G destination → later reads in the same kernel | Not guaranteed (posted writes; a fence does not wait for them) | Specification |
| O4 | G2S destination → generic LMEM reads | Visible after the barrier phase that counted the load's transaction | Hardware (completion rides the last LMEM write; a buffered write forwards) |
| O5 | kernel completion | A kernel is not complete while a store owes memory writes | Hardware: `dxa_busy` in the socket `busy` (`VX_socket`); SimX `DxaCore::busy()` in `Socket` |
| C1 | generic stores → S2G destination, write-back dcache (`VX_CFG_DCACHE_WRITEBACK`) | Dirty L1 lines could overwrite the store's data; the issuing core runs `vx_fence()` before a store to a destination it wrote through the LSU | Software |
| L1 | source lifetime | A CTA waits for read completion of all its stores before it exits (its LMEM slot goes to the next CTA) | Software |
| L2 | multicast destinations | Receivers arm `expect_tx` before the issue; a CTA does not exit while a peer may write its LMEM | Software (the multicast helpers' group barrier) |

**Before the knob can default on** (not built): the SimX ordering checker
(`VORTEX_DXA_CHECK`: overlapping in-flight DXA ranges, reads of an S2G
destination in the same kernel, a CTA slot retiring with store reads or a
multicast in flight), one directed test per rule above (`dxa_order_*`),
a write-completion wait, which would lift O3, and a store context that runs
beside load contexts (a store now waits for its worker to drain).

---

## Appendix

### A.1 Implementation detail

| Module | Role |
|---|---|
| [`VX_dxa_pkg.sv`](../../hw/rtl/dxa/VX_dxa_pkg.sv) | types and parameters: `dxa_req_data_t`, `dxa_desc_t`, `dxa_setup_params_t`, `dxa_ctx_meta_t`, `DXA_TL_TABLE` |
| [`VX_dxa_core.sv`](../../hw/rtl/dxa/VX_dxa_core.sv) | engine top, one per socket: `req_arb` → `req_queue` → descriptor read → `dispatch` → workers → `gmem_arb` (whole channel groups) + `lmem_arb` |
| [`VX_dxa_unit.sv`](../../hw/rtl/dxa/VX_dxa_unit.sv) | per-core SFU front end (①) |
| [`VX_dxa_dispatch.sv`](../../hw/rtl/dxa/VX_dxa_dispatch.sv) | worker selection, `IDLE_FIRST` (②) |
| [`VX_dxa_desc_table.sv`](../../hw/rtl/dxa/VX_dxa_desc_table.sv) | DCR-written descriptor RAM, one read port |
| [`VX_dxa_worker.sv`](../../hw/rtl/dxa/VX_dxa_worker.sv) | wiring of one worker, one global-memory port per channel; watchdog |
| [`VX_dxa_setup.sv`](../../hw/rtl/dxa/VX_dxa_setup.sv) | copy lifecycle, staged setup, contexts (③) |
| [`VX_dxa_addr_gen.sv`](../../hw/rtl/dxa/VX_dxa_addr_gen.sv) | rolling cursor, odometer, dense flag, row mate (④) |
| [`VX_dxa_gmem_req.sv`](../../hw/rtl/dxa/VX_dxa_gmem_req.sv) | counter or table, tags, OOB queue, channel request buffers, response rebuild (⑤ ⑦) |
| [`VX_dxa_half_wr.sv`](../../hw/rtl/dxa/VX_dxa_half_wr.sv) | half-row writer (⑧, two channels) |
| [`VX_dxa_smem_wr.sv`](../../hw/rtl/dxa/VX_dxa_smem_wr.sv) | pend path: drain, K-major, multicast replay, completion attr (⑧) |
| [`VX_dxa_s2g.sv`](../../hw/rtl/dxa/VX_dxa_s2g.sv) | tensor store (§7) |
| [`VX_dxa_completion.sv`](../../hw/rtl/dxa/VX_dxa_completion.sv) | per-core completion snoop and event FIFO (⑩) |
| [`VX_dxa_watchdog.sv`](../../hw/rtl/dxa/VX_dxa_watchdog.sv) | `RUNTIME_ASSERT` after `STALL_TIMEOUT` cycles with no progress |
| [`VX_lmem_fill_buf.sv`](../../hw/rtl/mem/VX_lmem_fill_buf.sv) | fill buffer of one LMEM bank group (⑨) |

Encodings: dense tag `{ctx[log2(CONTEXTS)-1:0], index[7:0]}` (`DXA_TL_IDX_W`);
table tag `{ctx, entry[1:0]}`; the row-write attr is
`{high half's row (two channels), notify, barrier address}`
(`DXA_LMEM_ATTR_W`).

### A.2 Not built

1. **Multicast in one beat a word**: a bank broadcast with a side-band
   `cta_mask` and `smem_stride` in the LMEM arbiter instead of the serial
   replay.
2. **SimX worker objects**: Setup / AddrGen / GmemReq / SmemWr sub-objects in
   place of the flat `work_list` engine, for module correspondence and
   on-demand address generation.
3. **`INTERLEAVE` / `L2PROMO`** metadata fields: allocated, wired nowhere.
4. **Cluster-scope cross-SM multicast** (receivers in other sockets) through
   the L2 crossbar, and a Hopper-style DSMEM path. Both edit the L2 / cluster
   interconnect, a shared unit (V-ISO-6).
5. **Half-steered channels**: a line goes to the channel of its LMEM half, so
   two channels never conflict on a half (§5).
6. **One translation per context page**: a context keeps its page's
   translation and asks the unit MMU only on a page crossing, which would
   let the two channels issue two reads a cycle under VM without a second
   unit-MMU port.

### A.3 Rejected alternatives

| Alternative | Why not |
|---|---|
| A larger read table (256 entries) or two lines per entry (row slots) | Same cycles as the tagless counter of equal capacity, at +9.5K to +19.8K LUT and +6 levels on the dxa DUT |
| Pairing two lines into a full-row write (row merge, pair drain, four line registers per channel) | Needed only by full-row writes; +5.1K LUT and a 26-level path; the half-row writer is within 0.2% on the strict schedule and faster at 16 SMs |
| A two-port (1W + 1R) bank RAM for the fill path | A two-port macro costs 1.5–2× a single-port one on ASIC; the sub-bank fill path keeps 97–106% of its gain with two channels |
| An issue-rate throttle per worker | Measured against achieved rates, not imposed ones; +2.8K LUT |
| A non-stalling barrier arrive (SimX only) | 1,046 cycles at 1 SM, none at 16 SMs; its RTL needs a per-warp count of LSU instructions in flight in every core organization |
| Two channels with no direct writer (lines through the pend path) | 64.0 against 63.9 B/clk: the pend path writes one half row at a time |
| 128-byte lines | The L1 sector ≤ L2 word ≤ 64 B chain; the 64 B L2 word matches two 64 B channels |
| A channel phase offset | No effect: the issue phase does not survive the L2 |
| The original five-stage worker with an allocator and in-flight FIFO, and a per-slot LMEM-base table | Replaced by the direct-drain worker and stride arithmetic with cluster-contiguous LMEM placement |
