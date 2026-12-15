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
when the copy lands. Operations:

- **Async tiled copy** GMEM→LMEM, ranks 1–5, with out-of-bounds clamp and
  constant fill (`cfill`).
- **Multicast** (`cta_mask` naming any CTA but the issuer): read GMEM once,
  replay the LMEM writes to multiple co-resident CTAs, releasing each
  receiver's barrier. The mask names **absolute cluster ranks** (NVIDIA
  `ctaMask`): bit `r` is rank `r`, and the issuer's own rank `q` rides in the
  operand, so `dest[r] = issuer_smem + (r − q)·smem_stride` and the release
  goes to the issuer's barrier id in slot `issuer + r − q`. Any rank may issue
  to any subset, with or without itself.
- **K-major transpose** (`dest_kmajor`, rank ≤ 2): scatter one element per
  beat, producing the K-major SMEM layout the tensor core (WGMMA)
  consumes directly — the primary DXA↔TCU tie-in (see `tensor_core_wgmma_engine.md`).

By default DXA is GMEM-read / LMEM-write only. The tensor store (shared to
global, `VX_CFG_EXT_DXA_S2G_ENABLE`, off by default and in every profile) is
§8.

---

## 2. ISA, descriptor, and configuration

- **Opcode** `INST_SFU_DXA = 4'h9`
  ([`VX_gpu_pkg.sv:514`](../../hw/rtl/VX_gpu_pkg.sv#L514)), encoded as
  RISC-V `custom0` / `funct7=0x3`, decoded at
  [`VX_decode.sv:694-698`](../../hw/rtl/core/VX_decode.sv#L694). The issue
  intrinsic packs 4 lanes via `vx_wgather` (lane0 = smem addr, lane1 =
  `meta = (rank<<27)|(bar<<4)|desc_slot`, coords, lane3 = `cta_mask`). Lane 0 is the
  gather's source lane, which keeps its own value, so `vx_dxa.h` first writes
  it with a gather sourced from lane 1: any one lane may issue, lane 0 masked
  or not (`tests/regression/dxa_lane`).
- **Full-warp issue.** The DXA unit sends one request per execute beat, so it
  requires `NUM_SFU_LANES == NUM_THREADS` (hence `SIMD_WIDTH == NUM_THREADS`), as
  the RTU does: a narrower SFU or SIMD slice would issue one copy per packet.
- **Multicast group limit.** `cta_mask` is the low 32 bits of rs2 lane 3 at
  every XLEN, as `meta` and the coordinates are 32-bit fields. It holds
  absolute cluster ranks (NVIDIA `ctaMask`): bit `r` names rank `r`, and
  `meta[31:27]` holds the issuer's own rank `q` (`vx_dxa_mc_bar()`), so receiver
  `r` is the CTA `r−q` slots from the issuer and any rank may issue to any
  subset, itself included or not. A plain `(1<<n)−1` with `q = 0` is rank 0
  issuing to ranks 0..n−1. A group spans at most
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
  `LAYOUT` (1b @5, row-major vs K-major). `SWIZZLE` is wired under
  `VX_CFG_TCU_SWIZZLE_ENABLE`: a row-major transfer with `SWIZZLE` = 3 writes
  the 128-byte shared-memory swizzle the WGMMA tile buffers gather from
  (`VX_dxa_smem_wr` XOR-permutes the 16-byte chunks of each 128-byte beat by
  the beat's LMEM row; [tensor_core_wgmma_engine.md §6.1](tensor_core_wgmma_engine.md#61-the-descriptor)).
  Without the knob it is ignored. `INTERLEAVE`/`L2PROMO` are allocated but
  unwired ([`VX_types.toml:278-291`](../../VX_types.toml#L278)) — see §7.
- **Config** ([`VX_config.toml:40-58`](../../VX_config.toml#L40)):
  `VX_CFG_NUM_DXA_UNITS = max(1, ceil(NUM_CORES/8))`,
  `VX_CFG_DXA_QUEUE_SIZE = 16`, `VX_CFG_DXA_MAX_INFLIGHT = 8`,
  `VX_DCR_DXA_DESC_COUNT = 16`.
- **Perf CSRs** `[csr_mpm_dxa]` 0xB03–0xB08 (transfers, gmem_reads,
  gmem_dedup, lmem_writes, gmem_latency, noslot_stalls),
  `VX_DCR_MPM_CLASS_DXA = 16`
  ([`VX_types.toml:767-780`](../../VX_types.toml#L767)).
- **Cluster dispatch** (multicast prerequisite):
  `VX_CSR_CTA_CLUSTER_SIZE = 0xCE0`,
  `VX_DCR_KMU_CLUSTER_DIM_{X,Y,Z}`
  ([`VX_types.toml:80-82,386`](../../VX_types.toml#L80)).

---

## 3. RTL module inventory

DXA is **cluster-shared**: one `VX_dxa_core` per cluster
([`VX_cluster.sv:241`](../../hw/rtl/VX_cluster.sv#L241)) fans a single
queue out to `NUM_DXA_UNITS` workers.

| Module | Role |
|---|---|
| [`VX_dxa_pkg.sv`](../../hw/rtl/dxa/VX_dxa_pkg.sv) | Types/params: `dxa_req_data_t`, `dxa_launch_t`, `dxa_desc_t`, `dxa_setup_params_t` (incl. `dest_kmajor`, `per_lane_stride_bytes`, `elem_bytes`). |
| [`VX_dxa_core.sv`](../../hw/rtl/dxa/VX_dxa_core.sv) | Cluster engine top: `req_arb` (N:1) → `req_queue` (16) → desc-table read → `dispatch` (1:N) → workers → `gmem_arb` + `lmem_arb`. |
| [`VX_dxa_unit.sv`](../../hw/rtl/dxa/VX_dxa_unit.sv) | Per-core SFU front end: decodes the 4-lane wgather (or, with `VX_CFG_DXA_COMPACT`, one lane's two registers), strips `VX_MEM_LMEM_BASE_ADDR`, builds `dxa_req_data_t`, frees the warp via SFU result. `expect_tx` is software, except the compact forms 3 and 4, which post it on the warp-control barrier port. |
| [`VX_dxa_dispatch.sv`](../../hw/rtl/dxa/VX_dxa_dispatch.sv) | `VX_stream_dispatch` routing req+desc to the first worker whose set-up stage is free; with `VX_CFG_DXA_IDLE_FIRST`, to one with no transfer running first. |
| [`VX_dxa_desc_table.sv`](../../hw/rtl/dxa/VX_dxa_desc_table.sv) | DCR-written descriptor RAM, single read port. |
| [`VX_dxa_worker.sv`](../../hw/rtl/dxa/VX_dxa_worker.sv) | Structural wiring of the active pipeline + watchdog. |
| [`VX_dxa_setup.sv`](../../hw/rtl/dxa/VX_dxa_setup.sv) | Transfer-lifecycle FSM + decoupled setup engine (overlaps setup with prior drain); 3 DSP multipliers compute rolling-cursor deltas, OOB limits, K-major params. |
| [`VX_dxa_addr_gen.sv`](../../hw/rtl/dxa/VX_dxa_addr_gen.sv) | Single rolling-cursor `gmem_cursor_r` + 4-level ripple odometer; one beat/cycle. |
| [`VX_dxa_gmem_req.sv`](../../hw/rtl/dxa/VX_dxa_gmem_req.sv) | Issues GMEM reads; `slot_table_r[MAX_OUTSTANDING]` per-tag credit model (≤8 inflight); direct-drains responses to smem_wr. |
| [`VX_dxa_smem_wr.sv`](../../hw/rtl/dxa/VX_dxa_smem_wr.sv) | Barrel-shift drain → 1 LMEM word/beat; K-major per-element scatter; serial multicast replay; completion flag on last write. |
| [`VX_dxa_half_wr.sv`](../../hw/rtl/dxa/VX_dxa_half_wr.sv) | `VX_CFG_DXA_ISSUE_WIDTH=2`: per channel a capture and a write register; two half-row writes a cycle on disjoint bank halves, the older first. |
| [`VX_dxa_completion.sv`](../../hw/rtl/dxa/VX_dxa_completion.sv) | Instantiated **per core** in [`VX_mem_unit.sv:183`](../../hw/rtl/core/VX_mem_unit.sv#L183) (LMEM side): snoops bank writes, reads the completion attr, pushes `bar_addr` into a depth-`NUM_WARPS` FIFO → `txbar_bus_if`. |
| [`VX_dxa_watchdog.sv`](../../hw/rtl/dxa/VX_dxa_watchdog.sv) | `RUNTIME_ASSERT` on `STALL_TIMEOUT` cycles of no progress. |

---

## 4. Architecture as-built (end-to-end)

1. **Issue.** Kernel `vx_dxa_issue_*` → `vx_wgather` packs 4 lanes →
   `.insn r` (custom0/funct7=3) → `VX_decode.sv:698` → `INST_SFU_DXA`.
2. **Per-core front end.** `VX_sfu_unit` → `VX_dxa_unit`: decodes lanes,
   computes LMEM-relative `smem_addr`, emits `dxa_req_data_t`, frees the
   warp. `expect_tx` is software (`vx_barrier.h`).
3. **Cluster engine.** `VX_dxa_core`: `req_arb` (N cores:1) → `req_queue`
   (16) → desc-table read by `meta[desc_slot]` → `dispatch` to the first
   worker whose set-up stage is free. With `VX_CFG_DXA_IDLE_FIRST=1` it
   prefers a worker with no transfer running, so a stage's A and B copies
   run on two workers side by side instead of one queuing its set-up behind
   the other's transfer.
4. **Setup.** `VX_dxa_setup` latches metadata, decodes rank/elem/LAYOUT,
   computes the initial GMEM base, row length, rolling-cursor deltas, OOB
   limits, and (LAYOUT=1, rank ≤ 2) `dest_kmajor` + `per_lane_stride_bytes`.
   Setup overlaps the previous transfer's drain (staged → active).
5. **Address gen.** `VX_dxa_addr_gen` emits one
   `(cl_addr, smem_byte_addr, byte_offset, valid_length, oob, last)` per
   cycle from the rolling cursor + ripple odometer.
6. **GMEM read.** `VX_dxa_gmem_req` allocates a `slot_table_r` tag
   (≤ `DXA_MAX_INFLIGHT=8`) and issues the read (OOB lines synthesize
   immediate arrival, no bus traffic), direct-draining the response.
7. **SMEM write.** `VX_dxa_smem_wr` barrel-shift-aligns and drains one
   LMEM word/beat; the last cache line is deferred so it drains last
   carrying the completion flag. K-major mode scatters one element/beat at
   `+per_lane_stride_bytes`.
8. **Multicast fan-out.** If `cta_mask & ~(1<<q)` is non-zero: a
   priority-encoder walk replays each receiver's writes at
   `+(r−q)·smem_stride` (r = the bit index, so a sparse mask writes the CTA
   it signals) — **serial**, `popcount(mask)` beats/word — and the last write
   per receiver sets `attr = {notify, bar_addr + ((r−q)<<NB_BITS)}`.
   With `VX_CFG_DXA_MCAST_XSM=1` the receivers are cores instead: rank `r`
   is the socket core `issuer core + r − q`, written at the issuer's LMEM
   offset with the issuer's barrier id. The socket's DXA already owns one
   LMEM DMA port per core, routed by the core id in the write's tag, and each
   core's `VX_dxa_completion` snoops its own LMEM, so the replay only names a
   different core per receiver; a beat writes one core. The cluster must be
   spread one CTA per core over `K` consecutive cores of one socket
   (`vx_cluster.h`), so every CTA is in slot 0 of its core.
9. **LMEM + completion.** Writes go to the LMEM's DMA row-write port; the
   TCU reads on the row-read port. `VX_dxa_completion` snoops
   the bank fire, reads the attr, and releases barriers via `txbar_bus_if`;
   software `arrive_and_wait` unblocks the consumer.

**K-major / TCU tie-in.** `dest_kmajor` produces the transposed SMEM
layout `smem[i0·tile1 + i1]` that the WGMMA B-tile path consumes directly
from LMEM (on the LMEM's DMA row-read port). K-major drains ~8×
slower (1 element/beat) but is amortized over many WGMMA micro-ops.

**Drain throughput: transfer contexts.** A worker's line capture is one
line register (`pend`) feeding the drain buffer, and `pend` frees one cycle
after its hand-off, so a worker takes at most one line every two cycles.
`VX_CFG_DXA_CONTEXTS=2` (default 1, which builds the logic above unchanged)
raises that bound: a worker keeps two transfers in flight. The set-up
stage promotes a staged transfer into a free context; while the other
context still drains, it promotes only when the address generator is idle
and both transfers are row-major unicast copies, so the AGU, the slot pool
and the drain stay shared and serve one transfer's lines at a time in
issue order. Each line carries its context bit through the slot table;
`VX_dxa_gmem_req` counts each context's outstanding lines, and a transfer
completes on the write that leaves its context with none
issued-but-unwritten, so no last line is deferred. The deferred register
becomes a second line register: a response arriving while `pend` is taken
is captured into it, and the older of the two loads the drain buffer
first. Each context keeps its own core, barrier, swizzle and fill metadata
(`dxa_ctx_meta_t`), and the write's metadata follows the drained line's
context.

**Tagless reads** (`VX_CFG_DXA_TAGLESS=1`, off). The address generator flags
a dense copy at start (`out_dense`): row-major, and the global base, the row
length, every outer-dimension step and the LMEM base are whole 64-byte lines,
so line n lands at the LMEM base + 64 n, whole and in bounds unless its row is
out of bounds. Such a line takes no table entry: its read is tagged `{context,
line index}` (`DXA_TL_IDX_W` = 8 index bits), and `gmem_req` rebuilds its
metadata from the tag on return, the LMEM address as the context's base line +
index (one adder after a `CONTEXTS`:1 mux). `MAX_INFLIGHT` becomes a counter
of the lines in flight. An out-of-bounds dense line waits in a 2-entry
`{context, index}` queue for a cycle with no response. The index wraps every
256 lines: the line after a wrap waits until its context has no line in
flight, then the context's base moves on 256 lines. Lines of other copies
(unaligned rows, partial lines, K-major and tiled destinations, multicast)
take one of `DXA_TL_TABLE` = 4 table entries, tagged `{context, entry}`; a
context's lines are all of one kind, which its dense flag records. Completion
is the per-context count as above (the barrier counts the transaction bytes,
in any order). The tag takes `log2(CONTEXTS)` + 8 bits under the engine's
worker and channel select; the socket memory tag widens to it when needed
(`DXA_MEM_TAG_WIDTH` in `VX_gpu_pkg`). The capacity follows Little's law: the h100 profile's
512 lines (32 KiB) stay under the part's bytes in flight, 107.6 B/clk over a
round trip of about 365 cycles (about 39 KB).

**Two channels** (`VX_CFG_DXA_ISSUE_WIDTH=2`, off; needs `TAGLESS`,
`DXA_CONTEXTS` > 1 and two socket memory ports). A worker reads and writes up
to 128 B a cycle as two 64 B channels:

1. The address generator also presents the next line (`out1_*`) when it is
   the other half of the current line's 128-byte LMEM row in the same tensor
   row (`out_mate_next`). `gmem_req` takes both in one cycle when the copy is
   dense, the pair is in bounds, the counter has room for two and the second
   index stays below the wrap; tags `{context, n}` and `{context, n + 1}`. Any
   other line issues alone, one a cycle.
2. Each row (one or two reads) goes to the next channel's two-row request
   buffer (`g_slice2`); the channel sends a row's reads back to back on its
   socket port, and the rows alternate between the channels. Channel 0 keeps
   socket memory port 0; channel 1 shares port 1 with the dcache bank there
   through a 2:1 fixed-priority arbiter with no buffers (`VX_socket`
   `g_dxa_lane`, the dcache first, no added latency, tested by
   `hw/unittest/dxa_lane_arb`). Under VM each channel has its own unit-MMU
   port (`UMMU_NUM_REQS` counts `DXA_LANES`).
3. Each channel presents its own responses, the line rebuilt from its tag;
   channel 0 also takes a queued out-of-bounds dense line, and a table line's
   out-of-bounds slot goes to a channel with no response.
4. `VX_dxa_half_wr` holds two line registers per channel: a capture register
   and a write register. An aligned full row-major unicast line moves to the
   write register a cycle after its capture, placed at its half of the 128 B
   row; the 128 B swizzle moves a whole line to one half, since it flips the
   half bit (address bit 6) only with bit 9, for every chunk of the line.
5. Each cycle the older write register writes its half-row; the other writes
   beside it in the same row-write request when it needs the other bank half
   (the request's attr carries the high half's row address). On the same half
   it waits a cycle (`half_conflicts`, MPM 0xB09). Any other line leaves on the
   generic pend path, whose beats take the port first.
6. The LMEM row write (`VX_lmem_unit` `WR_HALVES`, in a DMA turn of the
   single-port banks) writes banks 8-15 at the high half's row and banks 0-7
   at the request's row, so one cycle writes two half rows of two different
   rows. The per-context counts step by up to two a cycle; two lines of
   different contexts both completing their transfers write in two cycles
   (one completion a cycle).

**Compact copy forms** (`VX_CFG_DXA_COMPACT`, XLEN 64): `funct3` 2-4 take a
2D unicast copy from the lowest active lane, `rs1 = {meta, LMEM address}`,
`rs2 = {coord1, coord0}` (`VX_DXA_ISSUE_2D_C`), no gather. Forms 3 and 4 also
post one barrier request (expect_tx 1, form 4 also an arrival) on the
warp-control barrier port, through a round-robin 2:1 with `VX_wctl_unit` in
`VX_sfu_block`; the copy leaves the unit only after that request has left, so
the barrier counts the transaction before the copy can complete it. With
`VX_CFG_BAR_ARRIVE_TX` an expect_tx with `rs2[30]` set also arrives once on its
one-arrival barrier (`vx_barrier_arrive_expect_tx`, PTX
`mbarrier.arrive.expect_tx`), so a stage's producer issues NVIDIA's sequence:
one arrive.expect_tx and two one-instruction copies.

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
SimX design rules, but not module-by-module structure (see §7). The
worker's `xfer[]` array holds the transfer contexts, following the RTL
rules in §4. With `TAGLESS` (`tl_issue`, `issue_direct`) a dense copy's line
takes one of `MAX_INFLIGHT` slots, the RTL's count, and its read carries the
RTL's `{context, index}` tag; on return the model rebuilds the LMEM address
from the tag and asserts it equals the enumerated line's, and the 2-entry
out-of-bounds queue, the 4-entry table and the index-wrap drain follow §4.
With two channels it models the per-channel request buffers, the line
registers, the age order of the half-row writes and the completion rule.

---

## 6. SW surface

[`sw/kernel/include/vx_dxa.h`](../../sw/kernel/include/vx_dxa.h): issue
intrinsics `vx_dxa_issue_{1..5}d_wg` and `..._multicast_wg`, plus the C++
`vortex::dxa_multicast_{1..5}d` helper classes
([`:321-468`](../../sw/kernel/include/vx_dxa.h#L321)) that bundle
`expect_tx` + mask + `group_barrier` rendezvous and issue from
`get_cluster_rank()==0`.
[`sw/kernel/include/vx_cluster.h`](../../sw/kernel/include/vx_cluster.h):
spread clusters (one CTA per core, rank = core index in the group), the
cluster multicast `multicast_2d` (NVIDIA `ctaMask` semantics), and
`arrive_remote`, a transaction event on a peer CTA's barrier carried by a
multicast of a wholly out-of-bounds box (no memory read, the fill value is
written to a scratch word). `tests/regression/sgemm_tcu_wg_cluster` is the
CUTLASS-style user: each CTA of a `CLUSTER_M`×1 cluster multicasts its part
of the shared B tile, and a stage is refilled once the local consumers
(`empty`) and every peer's (`rempty`, remote arrives) have released it.
[`sw/runtime/include/dxa.h`](../../sw/runtime/include/dxa.h): host
descriptor programming `vortex::dxa::program_{1..5}d`,
`vortex::dxa::set_multicast`, and
`vortex::dxa::set_layout` (`Layout::RowMajor` / `Layout::KMajor`, and the
row-major `swizzle` mode,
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
   ([`VX_types.toml:282-291`](../../VX_types.toml#L282)) — allocated but
   wired nowhere; placeholders for L2 prefetch promotion. `SWIZZLE` is wired
   for the 128-byte mode only (`VX_CFG_TCU_SWIZZLE_ENABLE`).
5. **Cluster-scope cross-SM multicast** (receivers in other sockets),
   through the L2 crossbar: an L2 response delivered to several sockets
   (fork) or a socket-to-socket push turned around in the crossbar. Both
   edit the L2 / cluster memory interconnect (a shared unit, V-ISO-6), and
   the receiver needs the LMEM row, barrier and completion flag, which the
   response tag does not carry. Socket scope (`VX_CFG_DXA_MCAST_XSM`) and
   any-rank issue (absolute `cta_mask`) are built. The Hopper-style DSMEM
   path is not.

**Superseded directions** (recorded to avoid revival): the original
5-stage `setup→addr_gen→gmem_req→rsp_buf→smem_wr` worker with separate
allocator/inflight-FIFO (replaced by the 4-active-stage direct-drain
pipeline with `slot_table` credit model); the `VX_cta_table_if.sv`
per-slot LMEM-base table (replaced by Path-A stride arithmetic); and the
`_mw`/`_mc` test naming (actual tests use `_mcast`, plus `dxa_kmajor_check`).

---

## 8. Tensor store (S2G) and memory ordering

Status: built in RTL and SimX behind `VX_CFG_EXT_DXA_S2G_ENABLE`, default
off, on hold (no profile turns it on). This section replaces the S0
ordering specification (DXA store plan): it states what the landed code
enforces and what is left to software.

**Operation.** funct3 1 of the DXA opcode, with a load's operands
(`vx_dxa_store_{1..5}d_wg`, `cp.async.bulk.tensor.Nd.global.shared::cta`).
The worker's address generator walks the source tile row-major, one global
line per beat; [`VX_dxa_s2g`](../../hw/rtl/dxa/VX_dxa_s2g.sv) reads each
LMEM row on the worker's LMEM port (row reads on the row-write port,
`VX_lmem_unit` `DMA_WR_READS`, answered on the row-read response path),
takes each line's chunks through the descriptor's swizzle and writes one
masked line on the worker's GMEM port. Columns past the tensor's dim 0 are
not written. A tile row's source and global addresses must agree modulo
`VX_CFG_L1_LINE_SIZE`. SimX models the same row and line queues
(`DxaCore` `tick_s2g`).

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
| O4 | G2S destination → generic LMEM reads | Visible after the barrier phase that counted the load's transaction | Hardware (completion rides the last LMEM write) |
| O5 | kernel completion | A kernel is not complete while a store owes memory writes | Hardware: `dxa_busy` in the socket `busy` (`VX_socket`); SimX `DxaCore::busy()` in `Socket` |
| C1 | generic stores → S2G destination, write-back dcache (`VX_CFG_DCACHE_WRITEBACK`) | Dirty L1 lines could overwrite the store's data; the issuing core runs `vx_fence()` before a store to a destination it wrote through the LSU | Software |
| L1 | source lifetime | A CTA waits for read completion of all its stores before it exits (its LMEM slot goes to the next CTA) | Software |
| L2 | multicast destinations | Receivers arm `expect_tx` before the issue; a CTA does not exit while a peer may write its LMEM | Software (the multicast helpers' group barrier) |

**Coverage.** `dxa:dxa_s2g_bench-1` (a group of stores from a swizzled
tile, clipped columns, loads issued between them on the same worker and
port), `dxa:sgemm_tcu_wg_pp-s2g` (the ping-pong GEMM's store epilogue) and
`dxa:model_parity-dxa-s2g`.

**Before the knob can default on** (not built): the SimX ordering checker
(`VORTEX_DXA_CHECK`: overlapping in-flight DXA ranges, reads of an S2G
destination in the same kernel, a CTA slot retiring with store reads or a
multicast in flight), one directed test per rule above (`dxa_order_*`),
and a write-completion wait, which would lift O3.
