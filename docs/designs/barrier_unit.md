# Barrier Unit

**Scope:** the per-core unit that makes warps wait for each other, for
asynchronous copies and for tensor-core commits, and the device-wide unit that
does the same for cores. RTL:
[`VX_bar_unit.sv`](../../hw/rtl/core/VX_bar_unit.sv), its front end
[`VX_warp_shared_unit.sv`](../../hw/rtl/core/VX_warp_shared_unit.sv), the
decode in [`VX_wctl_unit.sv`](../../hw/rtl/core/VX_wctl_unit.sv), the posted
update arbiter [`VX_txbar_arb.sv`](../../hw/rtl/core/VX_txbar_arb.sv), and the
global path [`VX_gbar_arb.sv`](../../hw/rtl/mem/VX_gbar_arb.sv) and
[`VX_gbar_unit.sv`](../../hw/rtl/mem/VX_gbar_unit.sv). Types: `barrier_t` and
`txbar_t` in [`VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv). SimX:
[`barrier_unit.cpp`](../../sim/simx/barrier_unit.cpp) and
[`gbar_unit.h`](../../sim/simx/gbar_unit.h). Software:
[`vx_barrier.h`](../../sw/kernel/include/vx_barrier.h) and the barrier
intrinsics of [`vx_intrinsics.h`](../../sw/kernel/include/vx_intrinsics.h).
Hub: [Microarchitecture](microarchitecture.md). The units that update barriers
without an instruction: [DXA](dxa_async_copy_multicast.md), whose copy
completions remove transactions, and the tensor core, which posts an arrival
for [WGMMA](tensor_core_wgmma_engine.md) or [UMMA](tensor_memory.md).

![Barrier unit architecture](../assets/img/bar_unit_architecture.svg)

## 1. What does it do

A barrier holds warps until a set of events has happened: a number of warps
(or cores) have arrived, and every asynchronous operation registered on it has
completed. A waiting warp leaves the scheduler, so it spends no issue slot; a
software barrier would poll a shared-memory counter, one instruction and one
memory access per poll.

Terms:

- **Barrier entry:** the state of one barrier. Each core holds
  `NUM_WARPS × NUM_BARRIERS` entries, addressed `{CTA slot, id}`: every CTA
  slot of the core (a core holds at most `NUM_WARPS` CTAs) has its own
  `NUM_BARRIERS` barriers.
- **Generation:** one use of a barrier. A generation completes once its
  arrivals are in and no transaction is pending; the entry's counts then start
  the next generation at 0.
- **Phase:** one bit per entry that flips when a generation completes. An
  arrive returns the phase read before it; a wait given that phase holds the
  warp until the phase differs.
- **Arrival count:** the arrivals a generation takes. Each arrive carries it,
  so no instruction initializes a barrier.
- **Transaction:** an asynchronous operation registered on a barrier with
  `expect_tx`, and completed by another unit (a DXA copy). The entry counts the
  transactions pending (`events`).
- **Local barrier:** the warps of one core, usually of one CTA.
  **Global barrier:** every core of the device; a core counts as arrived once
  all of its active warps have arrived.

## 2. How do you use it

### 2.1 Instructions

All barrier instructions are custom-0 (`0x0B`), `funct7 = 0`, R-type:

| Instruction | `funct3` | `rd` | `rs2` | Effect |
|---|---|---|---|---|
| `bar` (`vx_barrier`) | 4 | `x0` | arrival count | arrive, then wait for the generation |
| arrive (`vx_barrier_arrive`) | 6 | not `x0` | `rs2[31] = 0`; arrival count | arrive; `rd` = the phase before the arrival |
| wait (`vx_barrier_wait`) | 6 | `x0` | `rs2[0]` = phase | wait until the barrier's phase differs |
| expect_tx (`vx_barrier_expect_tx`) | 6 | not `x0` | `rs2[31] = 1`; N | add N pending transactions; `rd` is not meaningful |
| arrive.expect_tx (`vx_barrier_arrive_expect_tx`, `VX_CFG_BAR_ARRIVE_TX_ENABLE`) | 6 | not `x0` | `rs2[31:30] = 11`; `rs2[29:16]` = arrival count; N | add N pending transactions, then arrive; `rd` = the phase before the arrival |

`rs1` names the barrier: `rs1[NW_BITS−1:0]` is the CTA slot,
`rs1[8 +: NB_BITS]` the id and `rs1[31]` marks a global barrier. The arrival
count and N sit in the low `BAR_SIZE_W` bits of `rs2`
(`BAR_SIZE_W = max(BAR_LOCAL_W, core id width, clog2(MAX_BAR_EVENTS))`, where
`BAR_LOCAL_W` is the warp id width, or `clog2(NUM_WARPS + 1)` with UMMA; the
intrinsics pass `rs2[15:0]`). N is 1 to `VX_CFG_MAX_BAR_EVENTS`, which SimX
asserts. A local arrival count, and a `tc.commit`'s, is 1 to `2^BAR_SIZE_W`;
an `arrive.expect_tx`'s is 1 to `2^BAR_LOCAL_W`: the fields that keep the
count − 1. The count is of arrivals, not warps: a warp may arrive more than
once in a generation, and a `tc.commit` is one arrival, so a CTA of
`NUM_WARPS` warps that waits on a commit takes `NUM_WARPS + 1` (with UMMA,
`BAR_LOCAL_W` holds it). A global arrival count is 1 to the device's cores,
`NUM_CORES × NUM_CLUSTERS`: a core arrives once, with the last of its active
warps. SimX and the RTL stop on any other count; a count above its field
would complete the generation early in the RTL and never in SimX, and a global
count above the cores would never complete. A count that the generation's
arrivals do not reach hangs the barrier on both models, as on any GPU.
Decode tells an arrive from a wait by `rd ≠ x0`, so `expect_tx` writes a
register it does not use.

Every barrier instruction is also a workgroup-scope memory barrier: it issues
once the warp's earlier instructions have issued, its loads and stores have
left the LSU for the L1 or been taken by local memory, and the MMU holds none
of them. With a tensor unit that reads local memory, the DXA or row engines,
local stores and atomics must also have issued their last bank pass, since
those agents reach the banks around the LSU's queue
([LSU pipeline §5.2](lsu_pipeline_design.md#52-local-path)). The LSU part waits only on the LSU blocks that serve the warp: the
block of its issue slot, and block 0 when the TCU blocks share that block's
port. A barrier that waited on every block would hold its SFU block's queue,
and the warps of its issue slot behind it, while other slots keep their own
blocks busy. The tensor core's `WG_WAIT` is a wait without this drain
([tensor core §3.12](tensor_core_wgmma_engine.md#312--vx_wctl_unit)).

#### Waiting for requests or responses

Two warps can use the same LSU block even when they belong to different
workgroups. By default a barrier waits for that block to return every load
response. A cache miss from one workgroup can therefore delay a barrier in
another.

![A blocking barrier issues before another warp receives its load response](../assets/img/bar_drain_scope.svg)

With `VX_CFG_BAR_DRAIN_SCOPE=1`, a blocking barrier waits for the issuing
warp's earlier instructions to retire. The LSU blocks that serve the warp
must have sent all their requests, including any still being coalesced.
At that point any remaining load responses belong to other warps. Those
responses can return after the barrier. Unsent requests from other warps
in the same blocks can still delay it.

A store can leave the LSU before it reaches memory. A local-memory row
engine must finish the last bank pass of the store. With virtual memory,
both modes also wait until no request of the core waits at its D-cache
ports and its data request path has drained, so a load on another lane
cannot overtake a stalled store; other warps of the core can delay the
release for as long as they keep sending. Without virtual memory, both
modes wait for the warp's LSU blocks only. With a pipelined L1 link,
they wait until those blocks' links hold none of their requests and
responses, loads included. When cores share a D-cache, or share the
uncached path when the D-cache is off, they wait until none of the
blocks' stores waits at their ports or in the per-lane input arbiters,
even with zero link latency. Other cores need not be idle. A D-cache
with more than four ports takes a store into a port's request stage,
where a later request on another port can still reach the bank first;
there both modes wait until the bank has taken the stores of the warp's
LSU blocks, whether or not cores share the D-cache. Requests of other
blocks never delay these waits; the LSU's own drain is as before.
Nonblocking arrivals and `expect_tx` still wait for responses. Issuing the
barrier earlier does not change how many participants must arrive before
it completes.

### 2.2 Posted updates

Two units update a barrier without an instruction, through a posted
`txbar_t` ([`VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv)):

| Field | DXA completion | `WG_COMMIT` or `tc.commit` arrival |
|---|---|---|
| `addr` | the barrier entry `{CTA slot, id}` | the barrier entry `{CTA slot, id}` |
| `is_arrive` | 0 | 1 |
| `is_done` | 1: removes one transaction | 0 |
| `phase` | unused | expected phase for WGMMA, unused for UMMA |
| `size_m1` | unused | arrival count − 1 |

For `tc.commit`, the [UMMA engine](tensor_memory.md) queues the barrier
address and arrival count minus one. It posts one arrival when all blocks
have written back the required steps and earlier copies have finished.
The program supplies no phase for this instruction.

For the other two sources, see [DXA §4](dxa_async_copy_multicast.md#4-architecture-as-built-end-to-end)
and [tensor core §3.10](tensor_core_wgmma_engine.md#310--vx_tcu_wg_bar).

### 2.3 Kernel API

[`vx_barrier.h`](../../sw/kernel/include/vx_barrier.h):

| Class | Barrier | `rs1` | Calls |
|---|---|---|---|
| `vortex::barrier(id, num_warps)` | the caller's CTA | `(id << 8) + get_local_group_id()` | `arrive`, `wait`, `arrive_and_wait`, `expect_tx`, `arrive_expect_tx`, `id` |
| `vortex::group_barrier(id, num_peers, cta_slot)` | the CTAs of one core, on slot `cta_slot` (default 0) | `(id << 8) + cta_slot` | `arrive`, `wait`, `arrive_and_wait` |
| `vortex::gbarrier(id, num_cores)` | every core | `(id << 8) \| 0x80000000` | `arrive`, `wait`, `arrive_and_wait`, `expect_tx` |

`__syncthreads()` is `vx_barrier` on id 0 of the caller's CTA slot. A global
barrier keeps its per-core state in the entry of local barrier `id` of CTA
slot 0, so a kernel uses distinct ids for the two, and one that calls
`__syncthreads()` starts its global ids at 1.

## 3. How does it work

The figure at the top follows one request: a barrier instruction (①a) or a
posted update (①b) enters the shared unit (②), which reads the entry (③),
updates it (④), and releases the waiting warps when a generation completes
(⑤); a global barrier completes across the device (⑥).

### 3.1 ①a VX_wctl_unit

The SFU's warp-control unit turns the instruction into a `barrier_t`
request and the entry address `{rs1[NW_BITS−1:0], rs1[8 +: NB_BITS]}`:

| Instruction | `is_arrive` | `is_sync` | `is_event` | `phase` | `size_m1` |
|---|---|---|---|---|---|
| `bar` | 1 | 1 | 0 | – | arrival count − 1 |
| arrive | 1 | 0 | 0 | – | arrival count − 1 |
| wait | 0 | 0 | 0 | `rs2[0]` | – |
| expect_tx | 0 | 0 | 1 | 1 | N − 1 |
| arrive.expect_tx | 1 | 0 | 1 | 1 | N − 1, and `arrive_m1` = arrival count − 1 |

It holds the instruction until the warp's memory operations have drained
(§2.1), then sends the request to the shared unit. The warp was stalled at
decode: a `bar` or a wait stays stalled until the barrier unit releases it
(⑤); an arrive or expect_tx resumes the warp once the request is served, an
arrive with the phase in `rd`.

### 3.2 ①b VX_txbar_arb

The core's `VX_txbar_arb` merges the posted updates into one stream, at fixed
priority. DXA completions come first, then tensor-core arrivals.
For WGMMA, `VX_tcu_shared` merges arrivals from the individual blocks.
For UMMA, the engine supplies a single stream from its commit queue, and
the arbiter's output is registered (a full-rate two-entry buffer), so the
store's read address never comes from the engine's step counters in the
same cycle.
`VX_dxa_completion` queues at most `NUM_WARPS` completions.
Posted updates exist when DXA, WGMMA or UMMA is built
(`VX_TXBAR_ENABLE`).

### 3.3 ② VX_warp_shared_unit

The shared unit serves the core's warp-wide requests (barriers, `wspawn`,
warp exit) one per cycle, round-robin over the SFU blocks. A barrier request
from a warp has priority: a posted update is taken only in a cycle with none,
registered, and converted to a `barrier_t` (a completion becomes an event
with phase 0, an arrival an ordinary arrive). A `WG_COMMIT` whose phase
differs from the barrier's is a simulation error: the program reused the
barrier early, or lost or added an arrival.

The entry's address goes to the store one cycle ahead of the request: the
request applies in the cycle after it is taken, against the entry read in the
cycle it was taken. Requests from warps and posted updates are taken in
different cycles, so at most one applies per cycle.

### 3.4 ③ State read

Each entry holds `{arrived, mask, count, events}`:

| Field | Width | Meaning |
|---|---|---|
| `arrived` | 1 | the arrivals are in, the generation waits for transactions |
| `mask` | `NUM_WARPS` | warps waiting on the generation (global: warps arrived) |
| `count` | `BAR_SIZE_W` | arrivals so far (global: the core count) |
| `events` | `clog2(MAX_BAR_EVENTS + 1)` | transactions pending |

The state store is a LUTRAM with an output register, read every cycle at the
address ② sends; a phase-bit store sits beside it. An entry not yet written
since reset reads as zero. The store is read, updated and written back for
every request (§4.1).

### 3.5 ④ Update

A local barrier's request updates the entry:

| Request | Update | Generation completes when |
|---|---|---|
| arrive (`bar` or arrive) | `count + 1`; a `bar` adds its warp to `mask` | it is the last arrival (`count = size_m1`) and `events = 0` |
| arrive, last arrival with transactions pending | `count = 0`, `arrived = 1` | a later completion empties `events` |
| wait | the warp joins `mask`, unless the phase already differs, which releases it at once | – |
| expect_tx | `events + N` | – |
| arrive.expect_tx | `events + N`, then as an arrive; the last arrival sets `arrived` | never by itself: its own N are pending |
| completion | `events − 1` | `events` was 1 and `arrived` is set |

A global barrier's arrival stores the core count in `count` and adds its warp
to `mask`. The core is done with the generation when `mask` covers every
active warp and no transaction is pending: a warp that arrived and exited
leaves the barrier to the warps still active. The core then hands the
barrier to ⑥, or on a single-core device completes it at once.

### 3.6 ⑤ Release

When a generation completes the phase flips, `mask` and `arrived` clear, and
the waiting warps' mask (with the arriving warp, for a `bar`) leaves through
a register to the warp scheduler, which resumes those warps. The scheduler
sees the mask two cycles after the shared unit takes the last request.

### 3.7 ⑥ Global completion

A core's completed global barrier enters a request queue of `NUM_BARRIERS`
entries, which sends one request a cycle: the barrier id, the core count and
the issuing core id, all stored together in the queue.
The requests cross `VX_gbar_arb` in the socket, the cluster and the device to
the device's single [`VX_gbar_unit`](../../hw/rtl/mem/VX_gbar_unit.sv). It
counts the requests per barrier id, and when the count reaches the core count
it broadcasts the id back through the arbiters to every core. Each core
flips the barrier's phase and releases the warps waiting on it; it takes the
response in a cycle with no request in ④. The device-wide design is in
[MLP optimizations](mlp_optimizations.md#device-wide-global-barrier).

## 4. How is it made fast and efficient

### 4.1 Barrier state in LUTRAM, read a cycle ahead

- **Problem:** every request reads, updates and writes back one entry. In
  flip-flops, `NUM_WARPS × NUM_BARRIERS` entries need a wide read mux; in a
  block RAM the update would start from the RAM's clock-to-out.
- **Mechanism:** the state is a distributed RAM with an output register,
  read at an address sent one cycle ahead (②, ③), so ④ starts from a
  register. A request is written back in the cycle it applies, and a read of
  the entry being written takes the new value.
- **Gain:** at the default configuration, 32 entries of 13 bits in LUTRAM
  instead of 416 flip-flops and their read mux.
- **Cost:** a request applies one cycle after the shared unit takes it.

### 4.2 Posted updates

- **Problem:** a copy completion or a `WG_COMMIT` arrival that needed an
  instruction, or a response, would take an issue slot or a warp.
- **Mechanism:** the units post a `txbar_t` (①b), which takes a free cycle of
  the shared unit (②) and needs no answer.
- **Gain:** no instruction per completion or commit; a `WG_COMMIT` reaches the
  barrier 3 cycles after the array takes it
  ([tensor core §3.11](tensor_core_wgmma_engine.md#311--wg_commit-arrivals)).
- **Cost:** a posted update waits while warps' barrier requests take every
  cycle.

### 4.3 arrive.expect_tx

![Transaction barrier phase](../assets/img/bar_arrive_expect_tx.svg)

- **Problem:** a producer that stages a ring of buffers registers each
  stage's copies with `expect_tx` (Ⓐ in the figure) and arrives with a second
  instruction (Ⓑ). Each is a barrier instruction, so each drains the warp's
  memory operations first and takes a warp-control round trip.
- **Mechanism:** with `VX_CFG_BAR_ARRIVE_TX_ENABLE` (off by default; built
  only with DXA), an expect_tx with `rs2[30]` set also arrives, after adding
  its transactions (Ⓒ): PTX's `mbarrier.arrive.expect_tx` in one instruction.
  It carries the barrier's arrival count, so the barrier may take several
  arrivals, as a plain arrive's. The transactions it adds are pending when the
  arrival applies, so the arrival never completes the phase itself; the last
  copy does (Ⓓ, Ⓔ).
- **Gain:** measured on a two-stage full/empty ring SGEMM, a measurement
  kernel not kept in the tree (X-EV-9), with its staging moved out of line, so
  the consumer loop is the same code with and without the knob: `-n32 -t4 -c4`
  runs in 499,987 cycles instead of 507,908 (−1.56%; −0.95% with `-c8`;
  rtlsim), and every SimX point from `-n32 -c2` to `-n128 -c8` is faster
  (−0.4% to −1.8%). In the kernel's natural inline form the saving is within
  the variation that register allocation causes, because the Vortex LLVM
  backend does not allocate registers by GPR bank: removing one producer
  instruction reshuffles the consumer loop's registers and can put two of its
  operands in one bank. Knob off to on, cycles (SimX, `-t4`, 2026-12-17):

  | point | raw intrinsics | `vortex::barrier` | raw, K loop unrolled by 2 |
  |---|---|---|---|
  | `-n32 -c2` | −1.52% | −0.44% | −1.60% |
  | `-n32 -c4` | −1.00% | −0.22% (rtlsim +0.46%) | −0.24% |
  | `-n32 -c8` | −0.45% | −2.25% | +0.07% |
  | `-n64 -c4` | −0.25% | −0.34% | −0.73% |
  | `-n64 -c8` | +0.29% | −0.35% | −0.95% |
  | `-n64 -c16` | +0.74% | −2.17% (rtlsim −1.03%) | −0.54% |
  | `-n128 -c8` | +0.01% | −0.51% | +0.09% |

  Bank-aware register allocation in the Vortex LLVM backend would remove that
  variation.
- **Cost:** 4 LUTs and 8 flip-flops with no deeper path (Beacon `core` with
  DXA; `beacon_asic`: 51 cells, same Fmax; 2026-12-17). Global barriers are
  excluded: copy completions release local barriers only, and the RTL and
  SimX assert it.

### 4.4 Transactions, not bytes

- **Problem:** NVIDIA's `mbarrier` counts bytes, because a TMA copy can
  complete in parts.
- **Mechanism:** a Vortex copy completes as a whole: `VX_dxa_completion`
  signals once, when the copy's last LMEM write drains, so the barrier counts
  copies.
- **Gain:** a byte count would add nothing the issuer does not know (it
  issues the copies), and would cost a byte field on every completion and a
  byte counter in each entry (17 bits for 64 KiB, against
  `clog2(VX_CFG_MAX_BAR_EVENTS + 1)` = 6 by default), in the store's
  read-modify-write loop: the counter alone costs 48 LUTs, 11 flip-flops and
  25 LUTRAMs (Beacon `core` with `VX_CFG_MAX_BAR_EVENTS` 65536, 2026-12-17).
- **Cost:** a port of CUDA code turns each `cp.async.bulk.tensor` into one
  transaction.

### 4.5 Performance model

One barrier request applies per cycle per core, a warp's or a posted one. A
local generation's waiting warps reach the scheduler two cycles after the
shared unit takes the request that completes it (③ to ⑤); a global one adds
the request queue, the arbiters of the socket, cluster and device, and the
broadcast back.

## 5. What are its limits

- `NUM_BARRIERS` barriers per CTA slot; a global barrier shares the entry of
  CTA slot 0's local barrier with the same id.
- At most `VX_CFG_MAX_BAR_EVENTS` transactions pending per barrier; more is a
  simulation error.
- One generation at a time: an arrival on a barrier whose last generation
  still waits for transactions is a simulation error, and so is a completion
  the barrier does not expect.
- The phase is one bit: a warp that waits without arriving must wait before
  the barrier completes a second generation.
- Transaction completions and arrive.expect_tx take local barriers only.
- A barrier is not reset between CTAs: an arrival that comes after its CTA has
  exited counts for the slot's next CTA, so a program waits for every
  generation it opened before it exits.

## 6. How is it checked and configured

SimX's `BarrierUnit` applies the same rules to the same state, at the RTL's
lags: warp requests from the SFU, posted arrivals in a cycle with no
warp-control request, DXA completions through the core, and global requests
one per cycle to the device-level `GbarUnit`. The RTL asserts a completion
the barrier does not expect, an event-count overflow, an arrival on a
generation that still waits for transactions, arrive.expect_tx on a global
barrier, a duplicate global generation and a `WG_COMMIT` in the wrong phase.

Tests, in [`ci/testcases/`](../../ci/testcases/):

| App | Checks |
|---|---|
| `bar_slot_phase` | a count-1 arrival advances its own slot's phase, with another slot busy |
| `bar_vis` | a barrier orders the stores before it ahead of the loads after it, across LSU blocks and local memory |
| `parity-bar-vis-control`, `parity-bar-vis-bar-warp` | warps exchange global and local words while other workgroups stream reads |
| `parity-bar-vis-split-load` | a barrier waits for a missed first packet even when later packets of the same load hit |
| `parity-bar-vis-lsu-drain` | one workgroup drains all four packets of each load with scoped draining off |
| `parity-bar-vis-lanes` | warps exchange words with different ALU, FPU and LSU widths |
| `parity-vm-bar-vis-bar-warp` | warps exchange words under virtual memory while other workgroups stream reads |
| `vm-bar-arrive-scoped` | nonblocking arrivals advance the correct slot's phase under virtual memory with scoped draining on |
| `bar-vis-warp-scope-shared-dcache` | one core exchanges a word across ports while another keeps the shared bank busy |
| `bar-vis-warp-scope-port-stage` | one core with sixteen D-cache ports exchanges a word while its other warps keep the bank busy, so stores wait in a port's request stage or the crossbar's slices |
| `bar-vis-warp-scope-shared-uncached` | the same exchange with the D-cache off, while the other core keeps the one memory channel busy |
| `bar-vis-port-stage` | a warp loads words stored on ports held behind a stalled D-cache bank, at eight D-cache ports |
| `bar-vis-warp-scope-shared-two-dcaches` | eight cores share two D-caches, two CTAs per core, four waves of CTAs |
| `bar-vis-shared-two-dcaches-fair` | eight cores share two D-caches at the memory latency where a core waited at the cluster's arbiter until the watchdog stopped the run |
| `bar-vis-warp-scope-bank-stress-link`, `bar-vis-warp-scope-link-order` | stores and loads contend for one bank across an eight-cycle L1 link |
| `parity-lmem-wr-row-scoped`, `parity-lmem-rd-row-scoped`, `parity-lmem-row-column-scoped` | a neighboring warp reads the final word of a multi-pass store |
| `sgemm_tcu_wg-column-store`, `sgemm_tcu_wg-column-store-2blk` | a WGMMA after a barrier, and after a release fence and a flag, reads a stage whose last store passed one lane at a time |
| `bar_fence_scope` | a barrier under VM drains only its own core's requests, with other cores' MMU traffic busy |
| `lmem-access-amo-sfu4` | a barrier drains only its own slot's LSU block, with other slots' LR/SC loops busy, at one SFU block per slot |
| `async_barrier` | arrive, wait and expect_tx with DXA copies; `async_barrier-arrive-tx` with arrive.expect_tx; `async_barrier-umma-arrive-tx` with four warps and a `tc.commit` on a barrier of four events, so both arrival counts hold five |
| `async_gbarrier`, `gbar_phase`, `gbar_retire` | global barriers across cores and clusters, phase advance, a warp that exits after arriving |
| `bar-vis-multi-arrival`, `umma_ops-two-commits` | more arrivals than warps: three arrivals per warp, or two `tc.commit`s beside every warp |
| `bar-vis-count-overflow`, `umma-commit-count-overflow`, `async-gbarrier-count-overflow` | negative controls: a count above its field, or above the device's cores, stops both models |
| `sim_simt:async_gbarrier` | global barriers on the one-core sim_gate image, where the core completes them itself (`USE_GBAR` is 0): SimX against RTL cycles, and RTL cycles against their baseline |
| `sim_parts:v100-async_gbarrier` | global barriers across the v100 profile's four SMs, through the device's global-barrier unit (`USE_GBAR` is 1): SimX against RTL cycles, and RTL cycles against their baseline. It gates nothing until the nightly `sim_parts` workflow runs (`SIM_PARTS_RUNNER`) |
| `parity-vm-bar-vis*` | a barrier under VM waits for its core's requests in the dMMU lanes and across the L1 link (rtlsim) |
| `sim_variants:bar-vis-scoped` | scoped draining on, in the sim_gate image: SimX against RTL cycles, and RTL cycles against their baseline |

| Knob | Default | Effect |
|---|---|---|
| `VX_CFG_NUM_BARRIERS` | 8 | barriers per CTA slot |
| `VX_CFG_MAX_BAR_EVENTS` | 32 | transactions a barrier holds pending; sets the `events` width |
| `VX_CFG_BAR_DRAIN_SCOPE` | 0 | set to 1 to let a blocking barrier proceed with other warps' load responses outstanding (§2.1) |
| `VX_CFG_BAR_ARRIVE_TX_ENABLE` | off | arrive.expect_tx (§4.3); built only with DXA |
