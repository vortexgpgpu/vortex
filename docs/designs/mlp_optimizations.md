# Memory-Level Parallelism Optimizations

**Scope:** the features that keep more memory requests in flight, from the
lanes of one warp through the caches and the command processor's DMA to the
DRAM channels: the front end, cache organization, miss handling, request
merging, coherence and ordering, local memory, the load/store unit, DMA, GPU
shape and the FPGA memory interface. RTL is under
[`hw/rtl/`](../../hw/rtl/) (`core/`, `cache/`, `mem/`, `afu/`), SimX under
[`sim/simx/`](../../sim/simx/). The units themselves are documented in
[cache_subsystem.md](cache_subsystem.md),
[lsu_pipeline_design.md](lsu_pipeline_design.md),
[command_processor.md](command_processor.md),
[fpga_afu_shell.md](fpga_afu_shell.md) and
[atomic_memory_operations.md](atomic_memory_operations.md); this document
holds each feature's problem, mechanism, gain and cost. Hub:
[docs/index.md](../index.md#design-documents).

![Where each MLP feature sits](../assets/img/mlp_system.svg)

A GPU hides memory latency by keeping many requests in flight: by Little's law, a level delivers its peak bandwidth only when bandwidth × latency bytes are outstanding. Each feature here removes a point where requests serialize or wait, or a cost (flushes, refetches, front-end slots) that limits how many can be outstanding. The figure places each feature on the path of a load that misses to DRAM.

**Reading the numbers.** A gain is the change in total kernel cycles against
the same configuration with the feature off (−10% = 10% faster), on rtlsim
unless marked SimX or xrtsim. Gains and area figures are snapshots taken when
each feature was measured and not re-measured since: before commit 5d10a15af
(2026-12-06), unless the section dates its own; the
cycle figures CI holds are the perf baselines in
[`ci/baselines/perf/`](../../ci/baselines/perf/), and area and timing are
held by the `fpga_gate`/`asic_gate` entries. GPU shapes (`a100`, `h100`,
`rtx5080`, ...) are hardware profiles ([simulation.md](../simulation.md#hardware-profiles)).
No feature needs compiler support.

## Summary

| Feature | What it does | Knob | Default | Gain (snapshot) | Cost (snapshot) |
|---|---|---|---|---|---|
| [Per-slice fetch](#per-slice-fetch) | `FETCH_WIDTH` fetch slices, each with scheduler, fetch, decode and icache port (or fetch L0) | `VX_CFG_FETCH_WIDTH` | lowest set bit of the issue width | sgemm IW4 −31.6%; SimX profiles −29.7% / −40.7% | n/m |
| [Fetch L0](#fetch-l0) | A 32-line two-way instruction cache per fetch slice in front of one shared icache port; one icache bank | `VX_CFG_ICACHE_L0_ENABLE`, `VX_CFG_ICACHE_L0_LINES` | on, 32 lines | SimX geomean −17.6% (4 warps × 4 threads), −17.5% (16 warps, issue width 4); rtlsim perf_gate geomean −15.8% (2026-12-09) | Beacon core LUT +0.6%, FF +0.9%, BRAM 39 → 40; `core:sgemv-nt16` +1.0% (2026-12-09) |
| [Fetch groups](#fetch-groups) | A fetch L0 hit hands decode the aligned pair of instructions, one a cycle | `VX_CFG_ICACHE_L0_FETCH_GROUP` | 1 (off) | SimX geomean at 2: −6.5% (2 warps), −2.8% (4 warps), −0.6% (8 warps) (2026-12-17) | mixed from 8 warps per slice up: sgemm at 8 warps up to +2.9%; Beacon `top_vortex` LUT +0.1%, FF +0.1% |
| [Sectored L2/L3](#sectored-l2-and-l3-caches) | One tag per two bus granules, a valid bit per sector | `VX_CFG_{L2,L3}_SECTOR_SIZE` | one bus granule | LLC tags halved | — |
| [Dcache banking](#dcache-banks-follow-the-request-count) | Banks follow the dcache request count | `VX_CFG_DCACHE_NUM_BANKS`, `VX_CFG_DCACHE_WORD_SIZE` | derived | banks scale with LSU lanes and blocks | n/m |
| [Hashed bank select](#hashed-bank-select) | Bank = low line bits XOR an IPOLY fold of the upper bits | `VX_CFG_DCACHE_BANK_HASH`, `VX_CFG_L2_BANK_HASH` | L2 on; dcache on at ≥ 4 banks | sgemv −32.8%, fp16 tensor −13.8%, WGMMA+DXA −13.5% | cache DUT 281.4 vs 278.8 MHz |
| [Hashed set index](#hashed-set-index) | Set = raw set bits XOR an XOR fold of the tag | `VX_CFG_DCACHE_SET_HASH` | dcache on | sgemv 512–2048 −20% to −24%, mxfp8 −4.8% | +8 LUT per dcache |
| [Non-power-of-two way count](#non-power-of-two-way-count) | Exact cache capacities of the profiled parts | `VX_CFG_*_NUM_WAYS` | 4 (L1s), 8 (L2, L3) | capacity fidelity | none at power-of-two counts |
| [Fill forwarding](#fill-forwarding) | Reads at the head of an MSHR chain take the fill data directly | — | on | sgemv −5.0% | n/m |
| [Back-to-back fills](#back-to-back-fills) | Fills enter a bank on consecutive cycles | — | on | rtx5080 stream −6.2% | cache DUT 300.4 → 309.6 MHz |
| [Lazy fetch](#write-allocate-without-fetch-lazy-fetch) | A store miss installs the sector with a dirty-byte mask, no fill | `VX_CFG_{DCACHE,L2,L3}_LAZY_FETCH` | on in a write-back LLC | DRAM reads −33% (cycles flat) | 1.4k LUT below per-way dirty-byte RAMs |
| [Full-sector refetch skip](#full-sector-refetch-skip) | A fully written partial sector loops back as a data-less fill | follows `*_LAZY_FETCH` | with lazy fetch | SimX rtx5080 sgemm −43.5% with L2 lazy | n/m |
| [Miss tracking by Little's law](#miss-tracking-sized-by-littles-law) | MSHRs and the LSU pending pool sized from bandwidth × latency | `VX_CFG_{DCACHE,L2,L3}_MSHR_SIZE`, `VX_CFG_LSU_PENDING_LIMIT` | derived | a100 L2 MSHR 16 → 64; cycles n/m | only where the platform needs it |
| [Victim advance on a new line](#victim-advance-on-a-new-line-only) | FIFO and random replacement step only on a new line | — | on | 8 same-set lines: 25 → 9 memory reads | 0 LUT |
| [Request skids](#request-skids-at-the-l2-and-mmu-inputs) | Registered ready at the L2 core-request and MMU inputs | — | on | 0 cycles; tensor 240.6 → 251.6 MHz | +0.03% to +0.2% LUT |
| [Dcache read merge](#dcache-read-merge) | Same-word reads of one LSU block share one bank access | `VX_CFG_DCACHE_READ_MERGE` | on | sgemm −6.5% to −17.2% | n/m |
| [Icache same-line merge](#icache-same-line-merge) | Same-line fetches of different slices share one bank access | `VX_CFG_ICACHE_READ_MERGE` | on (acts only with the fetch L0 off and more than one slice) | IW4 sgemm −12.1%; rtx5080 sgemm −25.8% | n/m |
| [Broadcast flush, per-port tokens](#broadcast-flush-and-per-port-flush-tokens) | One flush DCR starts every core; a token down every memory port | — | on | flush per launch 2.76M → 16.5k cycles | n/m |
| [Device-scope launch flush](#device-scope-flush-between-launches) | The shared LLC answers a launch's device-scope token without a walk | — (topology) | on | chained launches −11% | n/m |
| [Launch argument slots](#launch-argument-slots) | Arguments and descriptors go to clean pooled slots | — | on | multikernel −7.5% | n/m |
| [Targeted fences](#targeted-fences) | Device-scope token for memory fences; I/O fences drain without a walk | — | on | printf 13.6×, fence −55% | n/m |
| [Acquire/release fences](#acquire-and-release-fences) | Fence pred/succ picks invalidate, drain or both; `.aq`/`.rl` AMOs ordered | — | on | correctness | n/m |
| [Atomics at the LLC](#atomics-at-the-last-level-cache) | A-extension RMW at the last-level cache | `VX_CFG_EXT_A_ENABLE` | off | correctness | n/m |
| [Write-through ordering](#write-through-ordering) | A draining write-through store stays a hazard for same-word loads | — | on | correctness | n/m |
| [Device-wide global barrier](#device-wide-global-barrier) | One gbar unit counts every core across clusters | — | on | correctness at > 1 cluster | n/m |
| [Warp-wide local-memory unit](#warp-wide-local-memory-unit) | Whole-warp requests in bank passes; same-word reads ride along | — | on | SimX rtx5080 sgemm2 1.93× | lmem depth 18 → 9 levels |
| [CP DMA through the LLC](#command-processor-dma-through-the-llc) | The command processor's DMA is a client of the shared LLC | `VX_CFG_CP_LLC_CLIENT` | on (acts with one shared LLC) | multikernel −42.7%, dogfood −30% | n/m |
| [LMEM DMA round-robin](#local-memory-dma-round-robin) | DXA writes and TCU reads alternate on the banks' port | — | on | WGMMA+DXA −10.2% | 1 bit |
| [Per-block LSU memory paths](#per-block-lsu-memory-paths) | Each LSU block owns its memory path | — | on | cycle-identical | n/m |
| [Lane-gather writeback merge](#lane-gather-writeback-merge) | Partial lane passes write back as one beat | — | on | sgemm −9.7% (16T) / −20.6% (32T) | −2,428 LUT per gather |
| [Stack interleave by lines](#stack-interleave-by-whole-lines) | The per-warp stack skew steps by dcache lines | `VX_CFG_LSU_STACK_INTERLEAVE_ENABLE` | on | raycast −0.3% | one narrow XOR |
| [TCU_LD in LSU-lane passes](#tcu-loads-in-lsu-lane-passes) | TCU loads issue in LSU-width passes | — | on | enables narrow-LSU sparse and MX shapes | default unchanged |
| [Wide loads and stores](#wide-loads-and-stores) | `vx_flw.d/.q`, `vx_fsw.d/.q`: 2 or 4 words, one fetched instruction | `VX_CFG_EXT_LDST_WIDE_ENABLE` | **off** (on in the NVIDIA and AMD profiles) | SimX sgemm family −5.4% to −13.8% | +1,315 / +1,460 LUT (32 / 64-bit core) |
| [Matrix fragment loads and stores](#matrix-fragment-loads-and-stores) | `vx_ldm`, `vx_stm`: a fragment in one macro-op | `VX_CFG_EXT_LDST_MATRIX_ENABLE` | **off** | TCU kernels −3.4% to −10.1% | +407 LUT (core with TCU) |
| [Non-power-of-two shapes](#non-power-of-two-gpu-shapes) | %, / and * instead of bit slices | — | on | 48-warp and 84/108/132-SM shapes | none at powers of two |
| [Many AXI transactions in flight](#many-axi-transactions-in-flight) | Responses routed by AXI ID | — | on | xrtsim 4-core sgemv 1.30× | n/m |
| [Memory ports follow the GPU](#memory-ports-follow-the-gpu-and-write-fall-through) | One AXI port per GPU memory port; W leaves with AW | — | on | single-beat writes 2× | n/m |

## Derived defaults

Knobs are in [`VX_config.toml`](../../VX_config.toml) (see
[build_configuration_system.md](build_configuration_system.md)); the
features with "—" in the summary are always on. The derived defaults:

- `FETCH_WIDTH` is the lowest set bit of `ISSUE_WIDTH` (the issue width when
  it is a power of two); `ICACHE_NUM_BANKS` is 1 with the [fetch L0](#fetch-l0) (on by
  default), else `FETCH_WIDTH` rounded up to a power of two.
- `DCACHE_WORD_SIZE` = min(L1 sector, XLEN/8 · 2^⌊(log2(LSU lanes) + 1)/2⌋);
  `DCACHE_NUM_BANKS` = the dcache request count, capped at 16 and rounded up
  to a power of two; `DCACHE_BANK_HASH` is on at 4 or more banks.
  `L2_BANK_HASH` is 1; the L3 has no bank hash; only the dcache has a set hash.
- `{DCACHE,L2,L3}_LAZY_FETCH` (and the dirty-byte masks `*_DIRTYBYTES`) are on
  in the cache that is a write-back LLC: the dcache with no L2 on a
  single-core device, the L2 with no L3 in a single cluster, or the L3.
- `{DCACHE,L2,L3}_MSHR_SIZE` and `LSU_PENDING_LIMIT` follow §[Miss tracking](#miss-tracking-sized-by-littles-law);
  with no platform memory latency set they resolve to 16 and 32.
- `CP_LLC_CLIENT` takes effect only when one LLC serves every core.
- The device-scope launch flush and the fence shortcuts apply whenever a
  single LLC is the point of coherence.
- `DISPATCH_ALU_CREDITS` and `DISPATCH_FPU_CREDITS` are 8 with 8 or more
  warps per issue slice, else the dispatch queue depth. Above the depth, the
  ALU and FPU issue past their queue to cover the operand read; the other
  units keep one credit per entry ([mechanism](microarchitecture.md#vortex-pipelinedatapath)).
  The LSU keeps the one-entry guard band of the registered credit count on
  purpose. Stopping at its exact count (the ad8778f8e variant) measured −0.1%
  geomean at 16 warps and +0.7% at 8 warps in SimX, 18 kernels; one more LSU op
  in flight let warps drift apart and the dcache thrash (sgemm-nt16 at 8 warps
  +13.9%: hit rate 75% → 66%, DRAM reads +82%).
- The FPGA shell's memory port count follows the GPU's memory ports.

---

## Front end

### Per-slice fetch

![Per-slice fetch](../assets/img/mlp_fetch_slices.svg)

**Problem.** With an issue width above one and a single front end, every issue slice is fed by one warp scheduler, one fetch and decode path and one icache port: one instruction per cycle for the whole core. Warps on different slices wait for the front end, not for their operands, so a wider core issues little more than a narrow one.

**Mechanism:**
- The front end is split into `VX_CFG_FETCH_WIDTH` (FW) slices (`VX_frontend_slice`). Each has its own warp scheduler, fetch and decode, and serves the warps with `wid % FW == f`. Each has its own icache port, or with the [fetch L0](#fetch-l0) (the default) its own L0 in front of one icache port that the slices share.
- CTA dispatch (one launch lane per slice), barriers, wspawn and warp retirement stay core-wide in `VX_scheduler`.
- The core takes one of three structures from FW, the issue width and the per-unit block counts, with no switch of its own:
  - some unit has fewer blocks than issue slices: the front-end slices feed stage-sliced issue, execute and commit through the `VX_frontend_xbar` crossbar;
  - one block of every unit per issue slice, FW below the issue width: the crossbar feeds one `VX_backend_slice` (issue, one block of every unit, commit) per issue slice;
  - FW equal to the issue width as well: each `VX_compute_slice` joins a front-end slice directly to its back-end slice, with no crossbar. This is the processing-block organization of NVIDIA SMs.
- With the fetch L0 off, the icache has one bank per fetch slice (`VX_CFG_ICACHE_NUM_BANKS`), and the [icache same-line merge](#icache-same-line-merge) keeps the slices from queuing on the same line. With the L0 it has one port and one bank.
- FW is a power of two that divides the issue width. It defaults to the lowest set bit of the issue width (the issue width itself when that is a power of two), so a one-wide core keeps one slice.
- SimX has the same structure: per-slice fetch and decode latches, L0s or icache ports and banks, and CTA launch lanes.

**Gain** (no fetch L0):
- rtlsim, issue width 4, 16 warps × 16 threads, FW 1 → 2: sgemm 103,793 → 70,957 cycles (−31.6%), raycast 307,307 → 299,006 (−2.7%).
- SimX, 4 cores, FW 4 against FW 1: sgemm −29.7% on the rtx5080 profile (-n192) and −40.7% on the a100 profile (-n128).

**Cost.** A warp scheduler and a fetch and decode path per slice; with the fetch L0 off, an icache port and an icache bank per slice, and with it an L0 per slice ([Fetch L0](#fetch-l0)). Area not measured. At issue width 1 the split structure moves rtlsim by at most +132 cycles (printf).

### Fetch L0

![Fetch L0](../assets/img/mlp_fetch_l0.svg)

**Problem.** A warp fetches again only after its instruction is decoded, so each warp waits out the icache round trip (fetch's request register, the icache's two-stage bank, the response) between two instructions. With few warps per fetch slice nothing hides it, and the round trip, not the operands, bounds issue. Kernels that use many registers per thread leave few warps resident, so they are hit hardest. With many warps the round trip is hidden, but each fetch slice then needs its own icache port and bank.

**Mechanism:**
- [`VX_icache_l0`](../../hw/rtl/cache/VX_icache_l0.sv) sits in each `VX_frontend_slice`, between the slice's fetch and its icache port; `VX_core` merges the slices' misses onto its one icache port. It keeps `VX_CFG_ICACHE_L0_LINES` (32) icache lines in two-way sets, with a least-recently-used bit per set and a valid bit per 8-byte beat: 2 KB per slice at the default 64-byte line. The data is one block RAM per slice (256 × 64 bits).
- It takes the fetch from `VX_fetch`'s request register and answers a hit the next cycle from the block RAM's registered read. The shared fetch stage is unchanged.
- A miss requests the fetch's own beat first, which answers the fetch as it arrives. A sequencer then requests the line's other seven beats, one a cycle, wrapping around the line, and the slice's next miss waits for it. A fetch hits on any beat already in. A miss replaces its set's least recently used way, or the other way while that one has beats in flight; with both in flight it waits.
- Nothing is fetched outside a line a warp asked for, so under virtual memory no fetch reaches a page the kernel does not run on.
- With the L0 the icache word is one beat, so the icache's response path and the socket's fetch buses stay two instructions wide.
- The slices' L0s share one icache port, round-robin, and the icache has one bank (`VX_CFG_ICACHE_NUM_BANKS`). The [icache same-line merge](#icache-same-line-merge) then has nothing to merge.
- The icache flush invalidates the L0s; a beat that returns after the flush is not installed.
- The `ifetches` and `ifetch_latency` counters count at the slices, ahead of the L0s.
- SimX models the L0 in [`sim/simx/icache_l0.cpp`](../../sim/simx/icache_l0.cpp), with the same beats, sequencer and timing. The `parity-l0-*` cases in [`ci/testcases/core.yaml`](../../ci/testcases/core.yaml) hold SimX to rtlsim at two warps, two and four fetch slices, four lines and the knob off.

**Gain** (2026-12-09, against the L0 off):

| Run | Shape | Gain |
|---|---|---|
| SimX geomean: vecadd, sgemm, softmax, sgemv, sgemmx, stencil3d, raycast (the `core` perf kernels) | 4 warps × 4 threads (default) | −17.6% (sgemmx −11.4% to stencil3d −25.6%) |
| SimX geomean: sgemm, softmax, sgemv, stencil3d, raycast | 16 warps, issue width 4, 4 fetch slices, 16 threads | −17.5% (sgemv −0.4% to softmax −34.4%) |
| rtlsim perf_gate, 53 entries against the master baselines | each entry's | geomean −15.8%, from −31.4% (`dxa:perf_gate-sgemm2-dxa-mcast-nt4`) to +1.0% (`core:sgemv-nt16`) |

Each mechanism, built and measured on 2026-12-09 unless dated otherwise (SimX geomean over the same kernels at the default shape unless noted):
- two-way sets against direct-mapped, at the same 32 lines (2026-12-11): printf's 2.7 KB of hot code puts three lines in one direct-mapped set, and the warps thrashed it into one of two regimes, so a cycle of memory latency moved SimX printf from 212.7k to 220k–223k cycles (rtlsim 224.4k). Two ways run it in 196.1k–197.4k cycles at every memory latency from 0 to 3, for Beacon `core` LUT +72, FF +53, deepest path 14 → 14 levels;
- not kept: dropping fetch's request register in front of the L0 would gain another 3.0% (4.0% at 16 warps), but SimX cannot yet model a unit that takes the scheduler's request in the same cycle, and its approximation missed rtlsim by 5.2% to 7.5% on `dxa:perf_gate-sgemm2-dxa-mcast-nt4`, `-nt16` and `dxa:perf_gate-wgmma-dxa-mcast-nt4`;
- the ibuffer kept at four entries: with two, rtlsim `tensor:perf_gate-sgemm_tcu-ldm` and `core:sgemv-nt16` ran 6.1% and 2.3% over their baselines;
- the data array in block RAM: one block RAM per slice (`core` BRAM 39 → 40) in place of LUTRAM, which left Beacon `top_vortex` LUTRAM +7.8% over the L0 off;
- measured with a two-entry ibuffer: 8-byte beats against whole-line fills cost +0.9% cycles (raycast +2.3%, softmax +4.1%, the rest equal) for Beacon `top_vortex` LUT −4.8%, FF −5.1%, LUTRAM −20.6%; 16-byte beats leave `top_vortex` LUTRAM +6.5% over the L0 off, and 32-byte beats deepen it from 11 to 12 levels;
- measured with a two-entry ibuffer: 32 lines against 16 gain 4.7% at the default shape and 8.0% at 16 warps (raycast 17% and 32%);
- measured with 16-byte beats and a next-line prefetch: one icache bank behind the shared port runs within 0.1% of four banks with private ports at 16 warps and issue width 4 (without the L0, one bank costs +9.2% there);
- measured with whole-line fills: the L0 ran 0.4% faster without a next-line prefetch (softmax 1.9%), so it does not prefetch.

**Cost** (2026-12-09, against the L0 off, direct-mapped; the two ways add Beacon `core` LUT +72 and FF +53 on 2026-12-11): rtlsim `core:sgemv-nt16` +1.0% and `core:sgemm-mc-nt4` +0.7% over their baselines, the only perf_gate entries that slow down, and the 8-byte beats' +0.9% above. Beacon `core` (16 warps × 16 threads) LUT 128,713 → 129,471 (+0.6%), FF 145,055 → 146,308 (+0.9%), LUTRAM 7,185 → 7,185, BRAM 39 → 40, deepest path 14 → 14 levels; `top_vortex` LUT +1.6%, FF +2.1%, LUTRAM +2.3%, BRAM 81 → 83, 11 → 11 levels. ASIC `core` cells +0.6%, FF +1.2%, SRAM macros 13 → 14; ASIC `top` cells +1.0%, FF +2.2%, SRAM macros 88 → 74.

### Fetch groups

![Fetch groups](../assets/img/mlp_fetch_groups.svg)

**Problem.** A fetch L0 hit reads an 8-byte row, two instructions, and hands `VX_fetch` one. The warp then waits for decode to release it, is scheduled again and reads the same row for the other.

**Mechanism** (`VX_CFG_ICACHE_L0_FETCH_GROUP` = 2):
- The L0 returns the aligned pair around the fetched PC. The PC's instruction goes to decode with the response, as with the knob at 1. [`VX_fetch`](../../hw/rtl/core/VX_fetch.sv) keeps the second one for a cycle.
- `VX_decode` asks for the second instruction (`fetch_if.group_next`, registered) when the first is the low word of its pair, does not stall the warp (as a branch, a warp control or an `mstatus` access does) and the warp's instruction buffer has room for one more. Decode takes it the next cycle, one instruction a cycle as before, and the slice's next response waits for that cycle. Otherwise the warp is released after the first, with no cycle lost.
- The warp stays stalled from its schedule to the last instruction decoded, so nothing else moves its PC, thread mask or fetch entry. The scheduler steps the PC and counts the buffer slot of the second instruction when decode reports it.
- The room is read from a registered count that already holds the first instruction, and only the stalled warp can add to it, so the second instruction always finds its slot and nothing waits on it.
- A fetch into the high word of a pair (a branch target, or after a pair cut short) returns one instruction.
- It needs the fetch L0 and no C extension; the configuration step refuses other builds.
- Trace ids count a warp's instructions whatever the pairing, so RTL and SimX traces, and traces at 1 and 2, line up.
- Group utilization is instructions over `ifetches` (`--perf`'s memory line): 1.0 with no pair used, 2.0 with every one.

**Gain** (2026-12-17, against the knob at 1; the same build otherwise):

| Run | Shape | Cycles, geomean | Best to worst | Slower points |
|---|---|---|---|---|
| SimX | 1 warp × 4 threads | −5.7% | softmax −12.6% to bfs −1.7% | 0 of 10 |
| SimX | 2 warps × 4 threads | −6.5% | stencil3d −14.8% to bfs −1.7% | 0 of 11 |
| SimX | 4 warps × 4 threads (default) | −2.8% | softmax −5.1% to sgemm −1.7% | 0 of 15 |
| SimX | 8 warps × 4 threads | −0.6% | softmax −8.6% to sgemm **+2.9%** | 7 of 15 |
| SimX | 16 warps × 4 threads | −1.5% | softmax −10.3% to sgemm **+0.9%** | 6 of 10 |
| SimX | `a100` profile, 1 SM | −0.2% | conv3 −3.1% to conv3 **+2.7%** | 18 of 33 |
| SimX | `h100` profile, 1 SM | −0.1% | conv3 −10.2% to sgemv **+4.5%** | 17 of 33 |
| SimX | `a100` profile, 16 SMs | −0.7% | jacobi −2.6% to pathfinder **+1.6%** | 3 of 12 |
| SimX | `h100` profile, 16 SMs | −0.8% | bfs −5.4% to conv3 **+2.6%** | 3 of 10 |
| rtlsim, `core` perf_gate but `raycast-nt4` | 4 warps, 4 and 16 threads | −2.4% | softmax −4.4% to sgemmx −0.1% | 0 of 14 |
| rtlsim `sgemm-mc` | 2 cores × 8 warps | +0.3% | 16 threads −0.2% to 4 threads **+0.9%** | 1 of 2 |

The points are vecadd, sgemm, sgemmx, sgemv, softmax, raycast, conv3, stencil3d and bfs, with sgemm or vecadd at several sizes; the profiles add sgemm2, jacobi and pathfinder, and repeat conv3, sgemm2, vecadd, stencil3d and bfs over sizes. Group utilization is 1.3 to 1.9.

**Where it loses.** With few warps the round trip to the next instruction bounds issue, and a group saves it for every second one. At 8 warps it no longer bounds issue: sgemm is slower at each of seven sizes, by 0.6% to 2.9%. Its SimX traces (`-n56`) show more warps ready with groups, yet 13.6% of cycles without an issue against 11.9%; nearly all of the increase is cycles in which every ready warp wants the LSU, where the pairs bunch the warps. At 16 warps softmax and sgemmx carry the average, and sgemm, bfs, raycast, conv3 and stencil3d lose up to 0.9%. The `a100` and `h100` profiles, with 16 warps behind each fetch slice, lose on more than half of their one-SM points and gain little on average; they run with the knob at 1. The knob helps up to 4 warps per fetch slice; from 8 up, measure the workload first.

Measured in SimX and not kept, each against that loss: taking the second instruction only below two or three buffered ones (sgemm at 8 warps still +2.5%), only when no other warp of the slice could be fetched (+0.8%, but vecadd at 4 warps goes from −2.5% to +0.2%), or under both conditions (+0.3%, and vecadd +0.35%).

**The isolated alternative.** The groups need hooks in the shared fetch, decode and scheduler stages. The design without them, a per-warp row buffer in the L0 that answers the pair's second fetch in its request cycle, saves one cycle of the round trip and leaves the rest:

| 2026-12-17 | Knob at 1 | Row buffer in the L0 | Fetch group of 2 |
|---|---|---|---|
| rtlsim sgemm `-n64`, 2 warps | 1,020,840 | 999,892 (−2.1%) | 956,619 (−6.3%) |
| rtlsim softmax `-n16`, issue and fetch width 2 | 232,886 | 222,529 (−4.4%) | 206,724 (−11.2%) |
| rtlsim softmax `-n64`, 4 warps × 16 threads | 984,656 | 962,252 (−2.3%) | 943,205 (−4.2%) |
| rtlsim sgemm `-n128`, 4 warps × 16 threads | 1,386,228 | 1,385,089 (−0.08%) | 1,381,381 (−0.35%) |
| Beacon `top_vortex` LUT | 129,987 | 130,326 | 130,090 |
| Beacon `top_vortex` FF | 152,306 | 152,502 | 152,444 |
| Beacon `top_vortex` LUTRAM | 10,802 | 10,942 | 10,802 |
| Beacon `top_vortex` deepest path | 11 levels | 12 levels | 11 levels |

**Cost.** LUTRAM, BRAM and macros do not change.

| 2026-12-17, knob at 1 to 2 | LUT or cells | FF | Deepest path | Predicted Fmax |
|---|---|---|---|---|
| Beacon `core` without the C extension | 127,322 to 127,388 (+0.05%) | 145,052 to 145,123 | 13 to 13 levels | 282 MHz, unchanged |
| Beacon `top_vortex`, 2 cores | 129,987 to 130,090 (+0.08%) | 152,306 to 152,444 | 11 to 11 levels | 290 MHz, unchanged |
| Beacon ASIC core without the C extension | 744,579 to 744,946 (+0.05%) | 100,853 to 100,923 | 29 to 29 stages | 1,079 MHz, unchanged |
| Beacon ASIC `top` | 1,364,374 to 1,365,044 (+0.05%) | 257,028 to 257,166 | 44 to 44 stages | 777 MHz, unchanged |

Paths behind the L0 response get deeper at 2: in `core`, response to decode to instruction buffer goes from 7 to 9 levels at its buffer RAM and from 8 to 9 at its output register and at the scheduler's buffer count; in `top_vortex`, 59 buffer output bits go from 10 to 11 levels, the depth of the design's deepest path. At 1 the hardware is the one without the knob: LUT, FF, LUTRAM, BRAM and depth are equal in Beacon `core` and `top_vortex`, and so are the ASIC flow's flip-flops, macros and stages.

**Tests.** The `parity-l0-fg2-*` cases in [`ci/testcases/core.yaml`](../../ci/testcases/core.yaml) hold SimX to rtlsim within 3% (at most 2.0% on 2026-12-17) at two warps, at two fetch slices with four lines, and at one warp with a two-entry buffer; the `l0-fg2-*` cases in [`ci/testcases/regression.yaml`](../../ci/testcases/regression.yaml) run traps, branches, splits and joins at XLEN 32 and 64.

### Fetch L0

**Problem.** A warp fetches again only after its instruction is decoded, so each warp waits out the icache round trip (request buffer, icache, response) between two instructions. With few warps per fetch slice nothing hides it, and the round trip, not the operands, bounds issue. Kernels that use many registers per thread leave few warps resident, so they are hit hardest. With many warps the round trip is hidden, but each fetch slice then needs its own icache bank, with its tags, MSHRs and data SRAM, and each warp a four-entry ibuffer to ride out the round trip.

**How it works:**
- Each fetch slice keeps `VX_CFG_ICACHE_L0_LINES` (32; 64 with register windows) icache lines, direct-mapped, in an SRAM with a tag register per set. A line fills one icache word (beat) at a time, `VX_CFG_ICACHE_L0_FILL_BEATS` (4) of them, the missing fetch's own beat first, so the icache word is a quarter line.
- Decode reads only a two-entry registered output buffer, so every handshake into it is registered.
- Once an instruction is delivered, the L0 delivers the warp's next instruction behind it (a run), into the next line too when the L0 holds it, up to 16. The warp stays locked until the run's last instruction is decoded. Decode drops the instruction behind a stalling one, and the run gives its ibuffer slot back.
- Each slice's sequencer requests the other beats of a missed line and, in cycles no fetch misses, the beats of the next line. A set whose beats are in flight is not replaced.
- The slices share one icache port, round-robin. With the L0 the icache has one bank (`VX_CFG_ICACHE_NUM_BANKS`) and the ibuffer two entries per warp (`VX_CFG_IBUF_SIZE`; four with register windows): an L0 hit refills a warp's ibuffer in about two cycles instead of the icache round trip.
- The icache flush invalidates the L0.
- SimX models the same structure in `fetch_l0()`.

**With register windows** the L0 is on by default with 64 lines, and two things serve window code, which writes a window every two or three instructions and runs few warps per slice:
- A `vx_rwin` or `vx_rpfx` fuses with the next word of its line when that word's beat is in the L0, not only within its own beat. A beat's last word takes the next beat's first word from a small RAM of beat heads. Fusion within the beat alone left about 23% of window writes unfused, each taking a fetch slot and a decode cycle.
- The ibuffer keeps four entries per warp: a run stops when its warp's ibuffer is full, and with two warps per slice a two-entry ibuffer stopped it often.

**Gain** (SimX, 1 core, 32 threads; L0 with its one icache bank and two-entry ibuffer against the default; geomean cycle change over mixfu -n256, softmax -n64, stencil3d -n32, conv3 -n256, raycast, sgemv -m512 -n512 and vecadd -n262144, then without softmax, which at -n64 keeps about two warps busy at every shape and so gains as a low-occupancy kernel does):

| warps | issue width 1 | issue width 2 | issue width 4 |
|---|---|---|---|
| 4 | −27.1% / −24.6% | −33.5% / −31.7% | −36.6% / −34.4% |
| 8 | −12.5% / −6.9% | −26.7% / −23.5% | −36.6% / −34.4% |
| 16 | −7.3% / −0.3% | −11.2% / −4.4% | −28.5% / −24.6% |
| 32 | −7.3% / −0.4% | −10.0% / −2.8% | −12.9% / −5.0% |
| 64 | −8.6% / −1.9% | −7.9% / −0.2% | −9.5% / −0.8% |

At 16 warps and issue width 1 the L0 with a two-entry ibuffer roughly matches the default's four (softmax aside); with a four-entry ibuffer it would gain 3%. rtlsim agrees: sgemm -n32 at 4 warps × 4 threads, 113,789 → 75,012 cycles (SimX 113,777 → 75,150).

**Cost** (Beacon ASIC, ASAP7, 2 cores × 4 threads; SRAM macro area from `hw/syn/yosys/sram_cost.py` over the netlist's RAMs):

| warps / issue width | cells | flip-flops | SRAM macros | macro area |
|---|---|---|---|---|
| 16 / 1 | 1,562,946 → 1,567,930 (+0.32%) | 292,752 → 291,216 (−0.5%) | 90 → 68 | 73,850 → 75,512 µm² (+2.3%) |
| 16 / 4 | 4,734,320 → 4,473,804 (−5.5%) | 848,282 → 764,300 (−9.9%) | 300 → 190 | 215,854 → 188,452 µm² (−12.7%) |
| 64 / 4 | 5,613,188 → 5,260,100 (−6.3%) | 1,008,732 → 886,070 (−12.2%) | 302 → 192 | 226,203 → 198,802 µm² (−12.1%) |

At issue width 4 the three icache banks the L0 removes outweigh it; at issue width 1 the halved ibuffer nearly pays for it.

---

## Cache organization

### Sectored L2 and L3 caches

![L2/L3 sectoring](../assets/img/mlp_sectoring.svg)

**Problem.** An LLC line as small as the memory bus granule needs one tag per 64 bytes. At GPU LLC sizes (megabytes), that is a large tag array.

**Mechanism.** L2 and L3 lines are twice the bus granule. One tag covers the line, and the line is split into two sectors of one bus granule each, with a valid bit per sector. Fills and evictions move one sector at a time, so memory traffic stays at bus granularity, while the tag array is half the size. Sector size is set with `VX_CFG_{L2,L3}_SECTOR_SIZE`.

**Gain.** The LLC tag area is halved at the same capacity and the same memory traffic.

**Cost.** A valid bit per sector; no cycle measurement is recorded.

### Dcache banks follow the request count

![Dcache banks follow the request count](../assets/img/mlp_dcache_banks.svg)

**Problem.** A dcache with a fixed bank count serializes a warp's requests
once the LSU sends more per cycle than it has banks.

**Mechanism.** The dcache word (`VX_CFG_DCACHE_WORD_SIZE`) grows with the
LSU lane count, up to the line and bus granule; the request count is the LSU
blocks times the requests each block's lanes need at that word size; and
`VX_CFG_DCACHE_NUM_BANKS` is that count, capped at 16 and rounded up to a
power of two.

**Gain.** Dcache parallelism tracks the LSU width and block count, so wide
warps are not throttled by a fixed bank count; no cycle measurement is
recorded.

**Cost.** More, smaller banks and a wider request crossbar as the LSU grows; area not measured.

### Hashed bank select

![Hashed bank select](../assets/img/mlp_hashed_banks.svg)

**Problem.** A cache picks its bank from the lowest line-address bits. GPU kernels walk arrays with power-of-two strides: matrix rows, tiles, per-thread blocks. Every request in such a stride has the same low bits, so all of them queue on one bank while the others sit idle.

**Mechanism.** The bank index is the low line-address bits XORed with a hash of the higher bits. The hash is an IPOLY polynomial: IPOLY(5) for 16 banks, IPOLY(37) for 32, and an XOR fold for other counts. Strided requests spread over all banks. Each line still has exactly one bank, so the rest of the cache is unchanged. It is controlled by `VX_CFG_{DCACHE,L2}_BANK_HASH`: on for the L2, and on for a dcache with 4 or more banks. Below 4 banks, the extra queuing outweighs the spreading.

**Gain (rtlsim):**
- sgemv 512×512 at 16 threads: −32.8%
- fp16 tensor sgemm on 2 cores + L2: −13.8%
- WGMMA with DXA: −13.5%
- multi-core sgemm: −8.2%
- SimX, rtx5080, N=256: −34%

**Cost.** An XOR tree on the bank-select path. The cache DUT closes at 281.4 MHz with the hash against 278.8 MHz without (U55C, 300 MHz target); LUTs not measured.

### Hashed set index

![Hashed set index](../assets/img/mlp_set_hash.svg)

**Problem.** A cache takes its set index from the address bits above the bank field. A power-of-two stride of `NUM_BANKS × LINE × 2^k` or more keeps the low set bits fixed, so the stream piles into `NUM_SETS / 2^k` sets while the rest of the cache sits empty. The default dcache (16 KB, 4-way, 2 banks of 32 sets) maps the 16 rows that sgemv 512×512 keeps live, 2 KB apart, into 2 sets. Without the hash the run flips between a thrashing and an escaping state on a one-cycle timing change. The bank hash does not help: it moves only the bank bit.

**Mechanism.** The set index is the raw set bits XORed with an XOR fold of the tag's low 32 bits, in chunks of the set-index width (`cache_set_hash` in `VX_gpu_pkg.sv`). In the figure, the 16 rows differ only in set bit 4 and in the tag's low bits, so the fold spreads them over 16 sets. The tag is stored unchanged, so the same XOR restores the raw set: tags, MSHR, sectors, replacement and the flush walk are untouched. `VX_cache` applies it to the request's line address ahead of the request crossbar, and undoes it where a bank's memory address is rebuilt. SimX applies the same function (`set_xor` in the cache model). Each set bit is a 5-input XOR at the default geometry. Controlled by `VX_CFG_DCACHE_SET_HASH`, on by default.

High associativity is how current NVIDIA L1s avoid these conflicts (Accel-Sim models the Volta L1 as 64-way with a linear index). Fermi's L1 hashed its set index instead. For a 4-way cache, the hash is the cheap stand-in for associativity it cannot afford.

**Gain (rtlsim):**
- sgemv 512×512: −20.1% at 4 threads, −23.9% at 16; read hit rate 29% → 85%, and the two-state behaviour is gone (2.1% spread over L1 latency +0..+3, against 29% without the hash)
- sgemv 512×1024 and 512×2048: −23.2% and −23.8%
- mxfp8 tensor: −4.8%; fp16 tensor: −3.7%; fp16 tensor at issue width 4: −3.5%
- perf_gate geomean over 49 cases: −1.1%

**Cost.** +8 LUT per dcache and no deeper register (Beacon). Any hash moves which lines conflict. Two TCU tile layouts lose a little, averaged over L1 latency +0..+3: fp16 on 2 cores at 16 threads +1.8% (misses +39%), sgemm2 fp16 +1.1% (misses +21%). XORing only the low tag bits is no better (+3.4% on the first), so the cost belongs to set hashing for those layouts, not to the fold. The L2 and L3 get no set hash: in every measured case their working sets fit without conflicts, so the hash changed nothing.

### Non-power-of-two way count

![Non-power-of-two way count](../assets/img/mlp_way_count.svg)

**Problem.** The profiled GPUs have caches with 6 to 25 ways: a 6-way L1 on the a100, a 20-way L2 on the a100, a 25-way L2 on the h100. With power-of-two ways over power-of-two sets, a profile must round its capacity down (the a100's 40 MB L2 to 32 MB, its 192 KB L1 to 128 KB), which changes hit rates.

**Mechanism.** The way count is any number; the sets per bank stay a power of two and fill the size (`VX_cache` asserts both). The way code keeps its power-of-two width, and the codes past the last way are never used:
- FIFO wraps from the last way to way 0.
- Random folds a pick past the last way back onto a real way (pick − `NUM_WAYS`).
- PLRU keeps a tree over the next power of two of ways, and folds a leaf past the last way down by the number of unused leaves.
- The flush walk stops at the last real way.

These are in `VX_cache_repl` and `VX_cache_flush`. SimX's cache model takes the size in bytes and the way count instead of their log2. At a power-of-two way count the unused-code logic is not generated. The way count is set per cache with `VX_CFG_*_NUM_WAYS`.

**Gain:** the profiles get their parts' exact cache capacities, for example a100 L2 40 MB (20 ways) and L1 192 KB (6 ways), h100 L2 50 MB (25 ways), v100 L2 6 MB (24 ways). Beacon shows the default cache unchanged in depth (16 levels) and area. No cycle measurement is recorded.

**Cost.** None at a power-of-two way count, where the unused-code logic is not generated; at other counts, the wrap and fold logic in `VX_cache_repl` and `VX_cache_flush`, with the default cache unchanged in depth and area (Beacon).

---

## Miss handling

### Fill forwarding

![Fill forwarding](../assets/img/mlp_fill_forward.svg)

**Problem.** When a miss returns, every request waiting on that line (the MSHR chain) replays through the bank pipeline one at a time unless the fill feeds it directly. Each replay is a full pipeline pass, and new requests are blocked while the chain drains.

**Mechanism.** The reads at the head of the chain take their data straight from the staged fill sector, which is fill-buffer forwarding, standard in GPU L1s. The first write or atomic in the chain, and everything after it, still replays, so same-line accesses keep program order. The input arbiter stays open to new requests while the chain completes. Always on.

**Gain (rtlsim):** sgemm −2.7%, sgemv −5.0%, multi-core sgemm −2.2%.

**Cost.** A path from the staged fill sector to the response, and a chain walk that stops at the first write or atomic; area not measured.

### Back-to-back fills

![Back-to-back fills](../assets/img/mlp_fill_staging.svg)

**Problem.** Under heavy miss traffic fills arrive in bursts. A bank that cannot take a fill in the cycle right after another accepts only one every other cycle.

**Mechanism.** Fills follow each other into the bank pipeline back to back. Each staged fill keeps its own sector until it installs, so consecutive fills don't conflict.

**Gain:**
- rtx5080 profile, 4 MiB stream: −6.2%
- the stock configuration (shallow L2): within ±0.5%
- cache DUT Fmax 300.4 → 309.6 MHz (+3%)

**Cost.** Each in-flight fill holds its own staged sector until it installs; area not measured.

### Write-allocate without fetch (lazy fetch)

![Write-allocate without fetch](../assets/img/mlp_write_validate.svg)

**Problem.** A write-back cache that misses on a store normally reads the whole line from memory, then overwrites part or all of it. Streaming writes therefore cost a read for every line they write.

**Mechanism:**
- A store miss allocates its MSHR entry as usual, but instead of a memory request it pushes the entry into a small loopback queue. The data-less fill from that queue installs the sector with a cleared dirty-byte mask and a *partial* bit, and the store writes its bytes. Memory is not read.
- Stores may hit a partial sector. A load or atomic misses on it: its fill refetches the sector and merges memory data only under the bytes that were never written. A chain of waiting requests that meets a partial sector parks at its head, issues the refetch, and retries.
- An eviction or flush writes back only the dirty bytes. A refill of one sector keeps the dirty bytes of the line's other sectors.
- The dirty-byte mask is one way-folded RAM, read and written only at the bank's commit stage as a whole-line read-modify-write.
- SimX models the same partial sectors, data-less fills and parked chains.

Controlled by `VX_CFG_{DCACHE,L2,L3}_LAZY_FETCH`. It is on in whichever cache is a write-back LLC (the dcache with no L2, the L2 with no L3, or the L3), the only place it is legal, and it turns on that cache's dirty-byte masks (`VX_CFG_*_DIRTYBYTES`). This is the write-validate policy NVIDIA's L2 uses for partial writes. A sector that the stores write in full skips its refetch: see the [full-sector refetch skip](#full-sector-refetch-skip).

**Gain:**
- 1-core vecadd: DRAM reads −33% and memory requests −25%. Cycles are unchanged because that kernel is latency-bound; the DRAM traffic it removes counts even where cycles are flat.
- The 49 rtlsim perf cases, on against off: five run 2% to 9% faster (wgmma-dxa, wgmma-sp-dxa, wgmma-dxa-mcast-nt16, fp16-isw4, fp16-mc-nt16), the rest within 2%.
- Cache DUT on the U55C at a 300 MHz target: 288.3 MHz with the feature on, against 276.9 MHz with per-way dual-port dirty-byte RAMs, and 1.4k fewer LUTs.

**Cost.** A dirty-byte mask RAM and a loopback queue in the write-back LLC, and a refetch for a load or atomic that meets a partial sector. The single way-folded mask RAM is 1.4k LUTs smaller than per-way dual-port mask RAMs (cache DUT, U55C).

### Full-sector refetch skip

![Full-sector refetch skip](../assets/img/mlp_lazy_fetch.svg)

**Problem.** With lazy fetch, once stores have written every byte of a sector, the partial bit still triggers a refetch on the next load. The cache would read memory only to merge it under zero unwritten bytes; on L2-heavy kernels these reads make lazy fetch slower than leaving it off.

**Mechanism.** When the refetch commits, the bank checks the byte mask. If the mask is full, the refetch loops back through the bank as a fill with no data, clears the partial bit, and reads nothing from memory. If the loopback queue has no room, the refetch goes to memory.

**Gain:**
- DRAM reads: 145 → 17 at the dcache and 539 → 27 at the L2, on a fully written stream.
- SimX, rtx5080 profile, 4 cores, sgemm -n192 with L2 lazy fetch: 285,006 → 161,121 cycles (−43.5%). With the skip, lazy fetch is slightly faster than having it off.

**Cost.** A full-mask check at commit and a slot in the loopback queue; when the queue is full the refetch goes to memory. Area not measured.

### Miss tracking sized by Little's law

![Miss tracking sized by Little's law](../assets/img/mlp_mshr_sizing.svg)

**Problem.** To reach a memory system's peak bandwidth, bandwidth × latency bytes must be in flight. A fixed miss-tracking depth (16 MSHR entries per dcache, L2 and L3 bank, and an LSU pending pool capped at 32) holds the same number of misses on every platform. A high-bandwidth, high-latency platform cannot keep enough misses outstanding, and its bandwidth idles while new misses wait for an entry.

**Mechanism.** The configuration (`VX_config.toml`) computes the bytes the platform must keep in flight: peak bandwidth ÷ clock rate × latency, from `VX_CFG_PLATFORM_MEMORY_PEAK_BW`, `VX_CFG_PLATFORM_CLOCK_RATE` and `VX_CFG_PLATFORM_MEMORY_LATENCY`. For the dcache the latency adds the round trip of the link to the L2 (`VX_CFG_L2_LINK_LATENCY`), and for the LSU also that of the link to the dcache (`VX_CFG_L1_LINK_LATENCY`).
- Each cache level divides that by its bank count across the device and its sector size, and rounds up to a power of two: `VX_CFG_{DCACHE,L2,L3}_MSHR_SIZE`, at least 16, at most 256 (64 for the dcache).
- `VX_CFG_LSU_PENDING_LIMIT` is an LSU block's share in full LSU packets, a power of two from 32 to 256. It bounds the LSU's pending pool (`VX_CFG_LSU_PENDING_SIZE`), which is otherwise sized from the warp count.
- Every RTL width derived from these sizes follows them (the LSU tag, the packet slots, the MSHR index), and SimX uses the same capacities.
- A profile that sets a value keeps it.

**Gain:** the default platform has no memory latency set, so the stock shapes resolve to the floors: 16 MSHR entries and an LSU limit of 32. The a100 profile gets a 64-entry L2 MSHR. No cycle measurement is recorded.

**Cost.** Larger MSHRs and LSU pending pools, and the widths derived from them, only on platforms whose bandwidth × latency needs them; area not measured.

### Victim advance on a new line only

![Victim advance on a new line only](../assets/img/mlp_victim_advance.svg)

**Problem.** With sectored lines, a line arrives in several fills: the first installs the line, the others are sector refills into a line already present. A replacement state that steps on every fill moves the FIFO pointer once per sector. A stream reading both sectors of each 2-sector line then steps twice per line, so only every other way is ever chosen as a victim, and a new line is evicted while older lines in the skipped ways stay. The random policy steps its generator on refills too.

**Mechanism.** `VX_cache_bank` drives the replacement update (`VX_cache_repl`) only on a fill that brings in a new line: not on a sector refill, a refetch, or a pass-through fill. FIFO then steps once per line, and every way takes its turn. PLRU, which updates on hits, is unaffected. SimX's cache model applies the same rule.

**Gain:** one thread filling a set to its way count, re-reading it and adding one more line: 8 same-set lines cost 25 memory reads with the update on every fill and 9 with it on new lines only, the same as a spread-out control (simx and rtlsim).

**Cost.** None measurable: the cache DUT stays at 28,750 LUT, the sectored one goes from 31,604 to 31,607 LUT, and nothing is deeper (Beacon).

### Request skids at the L2 and MMU inputs

![Request skids at the L2 and MMU inputs](../assets/img/mlp_request_skid.svg)

**Problem.** An L2 bank decides whether to accept a request in the same cycle as its tag lookup, and an MMU lane in the same cycle as its TLB lookup. That ready signal feeds back into the sender's output register, across a module boundary and over a wide data path: lookup → pipeline stall → ready → the sender's register enable. Without a skid, the two loops are the slowest paths of the tensor build (the L2 input, 240.6 MHz) and the full-GPU build (the socket MMU lanes, 243.0 MHz).

**Mechanism.**
- A zero-latency skid register (`VX_bypass_buffer`) sits at each L2 bank's core-request input, behind an unbuffered request crossbar (`VX_cache` `CORE_REQ_SKID`). Each lane of the socket's dMMU and iMMU (`VX_mmu`) takes its requests into a 2-entry input stage whose ready is a register; the TLB tag compare runs as a request enters it, at one cycle of latency.
- The sender sees a registered ready: the skid accepts whenever it is empty. An empty skid passes the request straight through, so a request the bank accepts at once loses no cycle. A refused request waits in the skid, and the skid refuses the next one until it drains.
- A request held in a skid has left the cache's input but not reached the bank, so a flush (`VX_cache_init`) waits until every skid is empty; a write held there cannot land after the walk that should cover it. The MMU's drain status counts its input stages too.
- SimX models both: the cache's port arbiter catches a refused offer in the bank's skid and offers that bank nothing while it holds a request, and the flush drains a held request first. The MMU input takes its input stage as one more registered-ready slot.

There is no knob; a crossbar with an output buffer already registers the ready, and gets no skid.

**Gain:** cycles unchanged (perf_gate identical). Vivado, U55C: tensor 240.6 → 251.6 MHz and full GPU 243.0 → 256.1 MHz.

**Cost.** +0.2% LUT (tensor) and +0.03% LUT (full GPU). The skid's bypass multiplexer adds one logic level on paths inside the MMU, and a flush waits until every skid is empty.

---

## Request merging

### Dcache read merge

![Dcache read merge](../assets/img/mlp_read_merge.svg)

**Problem.** Uniform loads make every lane of a warp read the same word in the same cycle. Kernel arguments and the shared operand of a matrix multiply are typical. Without the merge each LSU port sends its own request to the same bank, and the bank serves them one per cycle.

**Mechanism.** Plain reads of the same word from the ports of one LSU block in the same cycle are served by one bank access, and the reply goes to every port that asked. Each port's order into the bank is unchanged, so loads stay ordered against stores. The merge compares request tags in the same form on every port, so it doesn't depend on how wide the tag is. Controlled by `VX_CFG_DCACHE_READ_MERGE`.

**Pair realignment.** After the LSU each channel has its own FIFO path. A contiguous load or store sends a pair's two channels to the same bank with different words, the bank serves them a cycle apart, and from then on the first-served channel runs a cycle ahead, so the pair's later uniform reads miss the merge. In a group of 2 ports, a port that moves past a same-line part it shared with its partner waits until the partner has moved past it too; if both ports waited in the last cycle, both go. vecadd-wide on 4 LSU blocks: −11.3% in rtlsim; its SimX/RTL gap over 7 sizes is 1.8% (1.0% to 2.9%) with realignment and 3.9% (−0.9% to 7.2%) without. Groups of 4 ports don't realign: the first port would wait up to 3 cycles and lose the overlap of its next request on other banks.

**Shared-socket pairs.** Cores that share a socket's dcache reach each of its ports through an arbiter. With one round-robin arbiter per port, the two ports of a pair can pass two cores' parts in opposite orders, and realignment can't bring such a pair back together. In a group of 2 ports the pair shares one arbiter that gives one core a turn at a time: the core's part passes on each port, and a port with no part gives up the turn. It first waits one cycle for a late part if the other port's part is a plain read, the only kind that merges, and the core's last turn with a plain read passed two; a core that sends single parts, as ray tracing's node fetches do, costs no wait. A core that sends its pairs a cycle apart is not left without the wait: when the late part shows up the cycle after a turn that ended without waiting, the core waits again, from its turn after the one that passes the late part. A part that comes later than the wait does not bring the wait back, since one cycle would not catch it. vecadd-wide on 2 cores of one socket (`parity-vm-vecadd-wide-socket2`): −4.3% in rtlsim (16,270 to 15,565 cycles), SimX/RTL gap 0.5%.

**Gain (rtlsim sgemm -n128):**
- 16 threads with an 8-byte dcache word: −17.2%
- 2 banks: −9.8%
- 32 threads: −7.9%
- 16 threads: −6.5%
- 4 cores + L2: −6.5%

At 16 threads, dcache reads fall 25% and bank stalls 55%.

**Cost.** Same-word comparators across the ports of an LSU block; pair realignment can hold a port a cycle for its partner. Area not measured.

### Icache same-line merge

![Icache same-line merge](../assets/img/mlp_icache_merge.svg)

**Problem.** With several fetch slices, the front end fetches up to one instruction per slice per cycle. A dense kernel's inner loop often spans only a few cache lines (sgemm: 3). So the slices keep requesting the same line and take turns at its bank, losing 1 to 2 of 4 fetch slots every cycle even with a 100% hit rate. A warp has only one fetch in flight, so each cycle of waiting lowers its fetch rate directly.

**Mechanism.** Reads of the same icache line from different fetch slices in the same cycle become one bank access. The bank returns each slice the word it asked for. This differs from the dcache merge: the slices want different words of one line, not the same word. Controlled by `VX_CFG_ICACHE_READ_MERGE`. It acts only with the [fetch L0](#fetch-l0) off and more than one fetch slice: with the L0 the slices share one icache port, so no two fetches reach the icache in the same cycle.

**Gain (rtlsim / SimX, fetch L0 off):**

| Shape | sgemm | vecadd | conv3 | raycast |
|---|---|---|---|---|
| Issue and fetch width 4 | −12.1% / −12.4% | | | −4.7% / −4.7% |
| rtx5080 core | −25.8% / −20.2% | −15.7% / −20.1% | −3.4% / −4.6% | |

With the merge, 16 icache banks run as fast as 4.

**Cost.** Same-line comparators across the fetch slices and a per-slice word select on the response; area not measured.

---

## Coherence and ordering

### Broadcast flush and per-port flush tokens

![Broadcast flush and per-port tokens](../assets/img/mlp_flush_tokens.svg)

**Problem:**
- Flushing the cores one after another makes a launch boundary cost the sum of every core's flush.
- A cache that forwards its flush token on one memory port only lets a write still queued on another port reach the next level after that level has finished its walk, where it stays dirty.

**Mechanism:**
- One broadcast `CACHE_FLUSH` write starts every core's flush at once. The command processor then collects the completions, so the flushes overlap.
- A cache walks its banks and sends a flush token down **every** memory port. It answers only once all ports have answered.
- Every independently buffered write path carries its own token.
- Read-only caches (icache, texture, ray-tracing caches) do not forward flushes at all.

**Gain:** flush cost per launch 2.76M → 16.5k cycles on the measured shape, and no write is left behind a finished walk.

**Cost.** A flush token per memory port and per buffered write path, and a completion collector in the command processor; area not measured.

### Device-scope flush between launches

![Device-scope launch flush](../assets/img/mlp_launch_flush.svg)

**Problem.** A launch flush of the whole hierarchy walks the LLC, and back-to-back launches pay for it each time.

**Mechanism.** When a single LLC serves every memory client, it is the point of coherence: launches only need the L1s cleaned. The launch flush becomes a device-scope (`ACQ|REL`) token, which the shared LLC answers without walking. LLCs that are replicated per core or per cluster, and LLCs with peer clients beside them (texture, ray tracing, raster, output merger, DXA), still walk. A dcache counts as the LLC only when it is the single dcache of a single socket with no other memory client. The runtime posts flushes lazily and flushes fully before any device-memory transfer that needs it. The device reports busy until every core write, including uncached I/O stores, is visible in memory.

**Gain:** flush cycles per launch 422 → 152 at 1 core and 2,750 → 180 at 4 cores + L2. Chained launches at 4 cores + L2: −11%.

**Cost.** The topology check, and the runtime's tracking of when a full flush is still needed; LLCs with peer clients still walk. Not measured.

### Launch argument slots

![Launch argument slots](../assets/img/mlp_arg_slots.svg)

**Problem.** Each launch uploads its arguments and launch descriptors to device memory. An upload into ordinary device memory dirties the LLC, so the next launch needs a full flush, and workloads that launch many small kernels lose the device-scope flush.

**Mechanism.** Arguments and descriptors go into a pool of slots. A slot is reused only if no kernel has read it since the last full flush, so no cache can hold a stale copy and the upload needs no flush. This is the same dirty tracking AMD's driver does for its argument buffers.

**Gain:** multikernel at 4 cores + L2: −7.5% on rtlsim, −8.5% on SimX. A workload that reads results back after every launch still needs the full flush and is unchanged.

**Cost.** A pool of argument slots in device memory and the runtime's per-slot flush epoch; a slot read since the last full flush is not reused until the next one.

### Targeted fences

![Targeted fences](../assets/img/mlp_fences.svg)

**Problem.** A memory fence that flushes the whole hierarchy makes every level walk all of its lines and write dirty data to DRAM. `printf` fences after every device write, so printf-heavy kernels spend most of their time walking caches.

**Mechanism.**
- A memory fence sends a device-scope token. The L1s write their dirty lines back to the shared LLC, and the LLC answers without walking. DRAM is not touched.
- A fence that orders only device (I/O) accesses sends an `IO` token. Every level drains its in-flight writes to its memory ports, with no walk anywhere.

**Gain (rtlsim):**
- printf at 2 cores + L2: 4,006,822 → 295,165 cycles (13.6×)
- printf at the default configuration: −42.9%
- fence test at 2 cores + L2: −55%
- async global barrier: −13.3%

**Cost.** Every cache level handles the device-scope and `IO` token kinds besides the full walk; area not measured.

### Acquire and release fences

![Acquire and release fences](../assets/img/mlp_fence_split.svg)

**Problem.** A fence that always does both halves of a full barrier overpays when the program asks for one, and atomics marked acquire or release (`.aq`/`.rl`) need ordering of their own.

**Mechanism.** The fence's predecessor and successor sets choose the action:
- **Acquire** (`fence r,rw`, `amo.aq`): invalidates clean L1 lines after the operation. Nothing written back.
- **Release** (`fence rw,w`, `amo.rl`): drains pending writes before the operation, without a walk. Nothing invalidated.
- **Full** (`fence rw,rw`, `amo.aqrl`): does both.

Atomics with `.aq`/`.rl` get these steps around them. All of it is skipped when the dcache is itself the point of coherence.

**Gain:** correct acquire/release ordering for atomics, at the minimum cost the memory model allows. Fences, printf, global barriers and sgemm are unchanged; their kernels use full fences.

**Cost.** An invalidate, a drain or both around each `.aq`/`.rl` atomic; a test that makes every atomic sequentially consistent pays for that ordering.

### Atomics at the last-level cache

![Atomics at the LLC](../assets/img/mlp_llc_atomics.svg)

**Problem.** The private L1s have no coherence protocol: they stay consistent only through write-through and flushes. A read-modify-write performed in an L1 would update that core's copy alone. Two cores' atomics on one word would each read the old value, and one update would be lost.

**Mechanism.** RISC-V `A`-extension atomics run once, as a read-modify-write at the last-level cache: the dcache with no L2, the L2 with no L3, or the L3. Only that level executes them (`VX_cache_amo`, `VX_amo_unit`) and holds the `LR`/`SC` reservation table. Each private L1 an atomic passes through forwards it and drops its own copy of the line, so the next load of that word from any core misses and sees the new value. Above the LLC an atomic never joins another request's MSHR chain: each needs its own round trip. At the LLC, atomics chain in arrival order like any other request. SimX executes atomics at the same level. Controlled by `VX_CFG_EXT_A_ENABLE`, off by default.

**Gain:** correctness. Atomics from every core and cluster act on one copy of each word, with no coherence traffic between the L1s.

**Cost.** One LLC round trip per atomic, with no MSHR merging above the LLC; no measurement is recorded.

### Write-through ordering

![Write-through ordering](../assets/img/mlp_wt_order.svg)

**Problem.** In a write-through L1 (every configuration with more than one core, or with an L2 or L3), a store can be waiting in the MSHR behind an earlier read miss to the same line. A load of the same word arriving then would hit the cache and return the value the store overwrites.

**Mechanism.** A waiting store counts as a hazard. A later access to the same word links behind it in the MSHR chain and sees the stored value. The same rule keeps a newer write from overtaking an older one.

**Gain:** correctness. The ordering test fails without the rule and passes with it.

**Cost.** A later access to the same word waits in the MSHR chain behind the store instead of hitting; not measured.

### Device-wide global barrier

![Device-wide global barrier](../assets/img/mlp_gbar.svg)

**Problem.** A global barrier waits for every core of the device (`vx_num_cores()` counts cores × clusters). A barrier unit per cluster sees only its own cores, with core ids and counts one cluster wide: its count never reaches the device total, or it releases each cluster after its own arrivals and gives no ordering between clusters.

**Mechanism:**
- One `VX_gbar_unit` in `Vortex.sv` serves the device. Arrivals cross the socket's and the cluster's `VX_gbar_arb`, then a device-level arbiter, which has an output buffer when there are several clusters.
- The unit keeps one arrival counter per barrier, compared at full width with the barrier's size. A core arrives once per barrier generation, so the count alone identifies the release. The release goes back through the arbiters' response forks to every core.
- A core arrives once all of its active warps have arrived. A warp that arrives without waiting and exits leaves the barrier to the warps still active.
- The request carries the device-global core id, and the global path is built whenever the device has more than one core.
- In each core, global barrier `id` keeps its state in the barrier-unit entry of local barrier `id` of CTA slot 0, so a kernel uses distinct ids for the two ([`vx_barrier.h`](../../sw/kernel/include/vx_barrier.h)).
- SimX has the matching device-level `GbarUnit`. A single cluster's arrivals take the same arbiter lags as in the RTL.

**Gain:** correct global barriers at any cluster count. async_gbarrier and gbar_phase pass on rtlsim and SimX at 2 clusters × 1 core, 2 clusters × 2 cores with L2 and L3, 2 clusters with L2, and 4 clusters with L3; with a unit per cluster SimX hangs on every one. One-cluster sgemm, raycast and gbar_phase are cycle-identical.

**Cost.** A device-level arbiter on the arrival path, with an output buffer when there are several clusters; one-cluster runs are cycle-identical.

---

## Local memory

### Warp-wide local-memory unit

![Warp-wide local-memory unit](../assets/img/mlp_lmem_unit.svg)

**Problem.** A local memory that serves LSU requests lane by lane through a request crossbar gives each lane that reads the same word (a tile row every thread of a warp reads) its own bank access, so a warp-uniform read is serialized at its bank. That crossbar is also an 18-level logic path that limits the core's clock.

**Mechanism:**
- `VX_lmem_unit` takes a whole warp request per cycle by default and serves it in passes (`VX_lmem_engine`). In each pass every bank goes to the lowest pending lane that maps to it, and every pending read lane of the same word rides along. Lanes left over replay in the next pass.
- On RV64, `VX_CFG_LMEM_STORE_MERGE_ENABLE` (off by default) lets store lanes writing the two halves of one bank word share a pass ([LSU pipeline](lsu_pipeline_design.md#52-local-path)).
- By default, one engine serves every LSU block and retires each request before starting the next. [Per-block row engines](lsu_pipeline_design.md#per-block-row-engines) can issue passes to disjoint banks in parallel.
- Each block's response leaves from its own register; the response queue is bypassed when it is empty, so no latency is added.
- Two DMA ports, one for row writes (DXA) and one for row reads (TCU), take whole bank rows, in the cycle after the request is seen. By default, the two alternate on single-ported banks (`VX_sp_ram`). An optional TCU read port lets a read proceed alongside a write to another row.
- SimX (`LocalMem`) models the same passes, engine and response registers.

**Gain:**
- Same-word ride-along, SimX, rtx5080 profile (4 cores × 32 warps × 32 threads), on vs off: sgemm2 -t16 -n128 352,650 → 182,847 cycles (1.93×); geomean over 8 local-memory kernels 2.72×; a kernel without local memory is unchanged.
- Warp-wide unit against the per-lane crossbar with the same ride-along, SimX, sgemm2 at 16 threads × 16 warps, -t16: −0.4% at -n128 (1,065,573 → 1,060,979) and −0.5% at -n256.
- Timing: the local memory's deepest path goes from 18 to 9 logic levels (Beacon), and registers at 8 or more levels from 789 to 337.

**Cost.** In the default configuration, a request retires before the next starts, and lanes that conflict on a bank take one pass each. The lmem DUT is 26,822 LUT (Vivado).

---

## DMA

### Command-processor DMA through the LLC

![CP DMA through the LLC](../assets/img/mlp_cp_dma_llc.svg)

**Problem.** A command processor that copies host data straight into DRAM, beside the L2, leaves stale copies of those lines in the L2, so every host transfer needs a full flush and invalidate of the LLC, paid by every launch with uploads between.

**Mechanism:**
- When one LLC serves every core, the command processor's DMA becomes a client of it on its own slot. A page-table walker attaches the same way.
- Host data flows through the LLC and keeps it coherent, so a transfer needs only a device-scope flush.
- Transfers of at least half the LLC write around it, so they don't evict the working set.
- A launch issued after DMA writes waits for a device-scope flush token sent on the DMA's slot.
- The runtime detects the feature through the `DMA_LLC_CLIENT` capability.
- Controlled by `VX_CFG_CP_LLC_CLIENT`: on by default.

**Gain (rtlsim):**

| Shape | dogfood | multikernel | sgemm -n32 |
|---|---|---|---|
| 2 clusters + L2 + L3 | −30.0% | −42.7% | −14.1% |
| 4 cores + L2 | −9.1% | −23.4% | |
| 8 MB L3 | −64% | | |

**Virtual memory.** Both command processors translate DMA addresses before they enter the LLC, so a client of the LLC sees physical addresses with virtual memory on.

**Cost.** An LLC slot for the command processor's DMA, and a launch after DMA writes waits for a device-scope flush token; area not measured.

### Local-memory DMA round-robin

![LMEM DMA round-robin](../assets/img/mlp_lmem_round_robin.svg)

**Problem.** Two clients share the local-memory banks: the DXA engine, which writes tiles into shared memory, and the tensor core, which reads WGMMA operands from it. With fixed DXA priority, one tiled-scatter transfer holds the port for about 540 cycles and a tensor-core batch caught behind it stalls for about 510; that stall delays the warpgroup barrier, and the barrier delays the next DXA request.

**Mechanism.** The two share the banks' one port, which grants round-robin, so a tensor-core read waits at most one DXA write.

**Gain (rtlsim):** WGMMA with DXA −10.2%, sparse WGMMA with DXA −11.6%.

**Cost.** One bit of state; a single-client configuration is unchanged.

---

## Load/store unit

### Per-block LSU memory paths

![Per-block LSU memory paths](../assets/img/mlp_lsu_paths.svg)

**Problem.** With several LSU blocks per core (one per issue slice), one shared core memory path limits both bandwidth and floorplanning.

**Mechanism.** Each LSU block owns its path to its own dcache ports, along with its own status signals. The tensor-core blocks also get their own metadata ports into their slice's LSU. This is the processing-block organization of NVIDIA SMs: each partition has its own load/store path.

**Gain:** cycle-identical at today's shapes. It is the structure that lets memory bandwidth scale with the number of LSU blocks, and it shortens the wires in the core.

**Cost.** One memory path and set of status signals per LSU block; area not measured.

### Lane-gather writeback merge

![Lane-gather writeback merge](../assets/img/mlp_lane_gather.svg)

**Problem.** When the ALU or FPU has fewer lanes than the warp has threads, an instruction executes in several partial passes. If each pass takes a whole beat of the issue slice's single writeback port, a 32-thread instruction on 8 lanes takes 4 beats, and a narrow-lane core (16 ALU/FPU lanes for 32 threads, the V100/A100 mix) is writeback-bound on mixed integer and FP code.

**Mechanism:**
- `VX_lane_gather` tags each pass entering its output buffer as completing the instruction (end of packet, or the last lane position) and as continuing the held instruction (same warp, PC, destination and byte select).
- A pass that does not complete parks in a hold of (SIMD width − lanes) × XLEN bits plus mask and header, without using the port. The completing pass commits with the hold in one beat.
- A hold that the head of the buffer does not continue commits alone first, and the head takes its place in the same cycle, so results stay in order with no bubble.
- The scoreboard still releases the destination on the last pass only. Units as wide as the issue slice keep the plain path.
- SimX models the same hold per issue slice.

**Gain (rtlsim):**
- 16 threads, 8 ALU/FPU lanes: mixfu −8.7%, sgemm −9.7%.
- 32 threads, 16 ALU/FPU lanes, 8 LSU lanes: mixfu −9.1%, sgemm −20.6%.
- Units as wide as the issue slice: unchanged.

**Cost.** A hold of (SIMD width − lanes) × XLEN bits plus mask and header per narrow gather: +366 FF, and −2,428 LUT from the per-lane demultiplexer it replaces; no unit deeper (Beacon).

### Stack interleave by whole lines

![Stack interleave by whole lines](../assets/img/mlp_stack_interleave.svg)

**Problem.** Each thread's stack is laid out so that one frame slot across a warp's threads is contiguous: a slot row of one word per thread. The stack interleave XORs a slot's word index with the warp index, so the same slot of different warps lands in different cache sets. When a slot row is narrower than a dcache line (16 B against a 64 B line at 4 threads and XLEN 32), a skew of one row moves the slot within the same line, so up to line ÷ row warps share one set.

**Mechanism.** The warp index is shifted left by log2(line ÷ row) before the XOR, so the skew steps by whole lines. It stays a bit permutation plus one narrow XOR, and nothing changes when a row is a line or wider (16 or more threads at XLEN 32). The mapping depends on the address alone, so any thread can dereference another thread's stack pointer. `VX_lsu_agu` applies it in the RTL, and SimX uses the same map (`StackInterleave`). The I/O, local-memory and OM windows are decoded from the address before the interleave, which maps the stack window onto itself, so the interleave stays off the request-attribute path. Controlled by `VX_CFG_LSU_STACK_INTERLEAVE_ENABLE`, on by default.

**Gain:** raycast at the default configuration, instructions identical: SimX 21,168,900 → 21,101,531 cycles (−0.32%), rtlsim 21,166,952 → 21,109,296 (−0.27%). Decoding the windows before the interleave shortens the LSU request path from 20 to 15 logic levels (Beacon).

**Cost.** One narrow XOR and a bit permutation in `VX_lsu_agu`; nothing when a slot row is a line or wider.

### TCU loads in LSU-lane passes

![TCU loads in LSU-lane passes](../assets/img/mlp_tcu_ld_passes.svg)

**Problem.** A sparse or MX tensor core loads its metadata (sparsity masks, MX scales) with `TCU_LD`. Sent as one request as wide as the warp, it needs as many LSU lanes as TCU lanes, so a sparse or MX shape with fewer LSU lanes than threads cannot be built.

**Mechanism.** `VX_tcu_agu` issues a `TCU_LD` in TCU lanes ÷ LSU lanes passes of consecutive words, one per cycle, like the LSU's own packets. The address advances by one LSU width per pass, and each request carries its pass number in its tag, so responses may return in any order. Each response writes only its pass's lanes into the block's metadata RAM, and the load completes on the last pass's response. With one pass none of this logic is generated. Where several issue slices share one LSU block, the shared port puts the block index in the tag's low bits and the pass number above it. SimX splits the load into the same passes.

**Gain:** sparse and MX shapes with a narrower LSU build and run tensor kernels (CI: 8 threads on 4 LSU lanes, and 16 threads on 4 lanes with two issue slices sharing one LSU block). The default configuration is unchanged: Beacon shows identical depth, LUT, FF, BRAM and DSP on the tcu and tensor DUTs, and the sparse fp16, mxfp8 and sparse WGMMA perf_gate cases give the same cycles.

**Cost.** A pass counter and pass bits in the tag, generated only when a load takes more than one pass.

### Wide loads and stores

![Wide loads](../assets/img/mlp_ldst_wide_load.svg)

![Wide stores](../assets/img/mlp_ldst_wide.svg)

**Problem.** A thread that reads consecutive words, such as a row of a matrix tile, fetches and decodes one load per word. At one fetched instruction per cycle, those loads take front-end slots the arithmetic needs.

**Mechanism:**
- `vx_flw.d` and `vx_flw.q` load 2 or 4 consecutive words into an aligned group of FP registers; `vx_fsw.d` and `vx_fsw.q` store them. Word k goes between address + 4k and register + k, in any memory space, as its `flw`/`fsw` would.
- The register must be even (`.d`) or a multiple of 4 (`.q`), and the immediate a multiple of 8 or 16, so a store's uop k ORs k into the register and into the offset's word bits, with no adder. Decode traps any other register or immediate as an illegal instruction.
- A wide store is a macro-op. Decode marks it, and the micro-op sequencer (`VX_uop_packld` in `VX_uop_sequencer`) expands it into its 2 or 4 `fsw` micro-ops, each storing the low 32 bits of its register with the 4-byte alignment of `fsw`. They issue like scalar stores, so dispatch, the LSU, memory and commit see nothing new. The operand collector reads three registers, and a quad store would need five. SimX expands it the same way (`LsuUopGen`).
- Every uop of a wide store but its last continues its sequence unlocked: it carries neither `fu_lock` nor `fu_unlock`, the code a locked sequence's middle uops carry. When a warp issues one while the FU lock is open and another requesting warp also holds one, the scoreboard leaves it out of the next cycle's arbitration, so the warps' wide stores interleave as their scalar stores do instead of reaching the LSU as one burst per warp.
- A wide load is one LSU instruction at every XLEN, as NVIDIA's `LDS.64`/`LDS.128` and AMD's `DS_READ_B64`/`DS_READ_B128` are. No path gets wider: the LSU, local memory, the D-cache, the lane gather and the commit port keep their XLEN-bit lanes.
  - **Slots.** The LSU reads the load as XLEN-bit slots, S per thread: a `.q` has 16 / XLENB slots (4 on the 32-bit core, 2 on the 64-bit core), a `.d` 8 / XLENB (2 or 1). The warp's slots are laid out thread-major, slot s of thread t at index f = t·S + s, and lane l of pass j serves index f = j·L + l, for L LSU lanes: it reads its thread's address + s·XLENB, the slot offset entering the address unit's third adder input. A pass's lanes thus read consecutive words of L / S threads, a unit-stride access to the coalescer and the local-memory banks. A packet goes out in up to S passes and ends with its last pass that has an active thread. An empty pass before that costs one bubble cycle, because the pass counter is a register and the address select stays off any priority chain; empty passes after it cost nothing. The passes form at the LSU block's input, ahead of the registered address sum: each pass enters the address stage with its pass index, mask and first/last flags, and the input takes the next packet with the last active pass. Each slot's address goes through the stack interleave on its own, so a pair or quad in a thread's stack frame reads that thread's words.
  - **Phases.** Each pass's response is one result phase. The packet id and a phase field above the group field in the byte select say which part of the warp it completes, so the lane gather and the commit keep their width and their key, and see a phase as one more result.
  - **Writeback.** Each phase writes registers rd .. rd+N−1 of its threads: GPR bank b of thread u takes the word with index u·N + (b mod N), from the lane and the phase that index falls in, NaN-boxed on the 64-bit core. Register rd + k sits in GPR bank rd + k, so this needs 4 GPR banks (a static assertion; 4 is the default and no profile changes it).
  - **Scoreboard.** Decode puts the log2 register count (1 or 2) in a group field above the byte select (`bytesel_grp`). The scoreboard reserves the aligned group at issue, its hazard checks compare a register with the group, and the last phase releases it.
  - **Alignment.** Each slot is an XLEN-bit access: 4-byte alignment on the 32-bit core, as `flw`'s, and 8 on the 64-bit core. A misaligned slot asserts as any misaligned access does.
  - SimX models the same slots, passes, bubbles, phases and group, cycle for cycle (`LsuUnit`).
- Controlled by `VX_CFG_EXT_LDST_WIDE_ENABLE`, **off by default**; it needs F. The NVIDIA and AMD profiles enable it. Without it the encodings are not decoded.
- Kernels use it through the `vx_flw_d/q<FD, OFF>()` and `vx_fsw_d/q<FD, OFF>()` intrinsics in `vx_intrinsics.h`, defined only when the knob is set. The FP register group is a template argument, so two groups can be live at once. They are `.insn` encodings and need no compiler support. LLVM can also emit the instructions under its `xvortexldstwide` extension, which is off unless passed.
- The device reports the extension in its ISA flags (`VX_ISA_EXT_LDST_WIDE`).

**Gain:** the comparison is against a scalar loop unrolled the same way (both step their K loop by 4), so it measures only the instruction. SimX cycles, default core (one fetch per cycle, 4 threads), knob off → on:

| Kernel | Args | 32-bit: off → on | Change | 64-bit: off → on | Change |
|---|---|---|---|---|---|
| sgemm | -n32 / -n64 | 113,803 / 787,621 → 103,151 / 715,045 | −9.4% / −9.2% | 113,155 / 787,356 → 109,766 / 776,441 | −3.0% / −1.4% |
| sgemm_v1 | -n32 / -n64 | 131,334 / 896,925 → 116,735 / 786,542 | −11.1% / −12.3% | 129,529 / 881,037 → 118,747 / 798,044 | −8.3% / −9.4% |
| sgemm2 | -n32 -t4 / -n64 -t4 | 202,426 / 1,386,188 → 184,409 / 1,241,928 | −8.9% / −10.4% | 250,940 / 1,745,576 → 216,722 / 1,505,270 | −13.6% / −13.8% |
| sgemm2_dxa | -n32 -t4 / -n64 -t4 | 220,865 / 1,327,015 → 206,825 / 1,231,975 | −6.4% / −7.2% | 242,835 / 1,445,362 → 222,237 / 1,320,095 | −8.5% / −8.7% |
| sgemm2_dxa_mcast | default / -n64 | 32,217 / 1,363,177 → 30,475 / 1,258,475 | −5.4% / −7.7% | 34,622 / 1,381,992 → 33,120 / 1,309,239 | −4.3% / −5.3% |
| sgemmx | -n128 | 3,978,894 → 3,565,843 | −10.4% | 4,816,634 → 4,463,395 | −7.3% |
| sgemm2_v1 | -n32 / -n64 | 703,967 / 5,180,489 → 626,718 / 4,542,145 | −11.0% / −12.3% | 694,708 / 5,088,566 → 684,026 / 5,006,181 | −1.5% / −1.6% |

A wide load retires as one instruction, so retired instructions fall by 7% to 17% with the knob on; the gain comes from fetch and issue. SimX and rtlsim agree within the model-parity tolerance (ldst_wide x64: 0.37%).

Load order matters where a warp's lanes conflict on local-memory banks. In sgemm2_dxa and sgemm2_v1 at 4 threads each thread reads a different local-memory row, so each A load conflicts 4 ways. The compiler cannot move a load across the intrinsic's `asm volatile`, so these kernels write out the order it gives the scalar loads: B0 and B1, then the quad, then B2 and B3. From 8 threads up the local memory has enough banks that the quad does not conflict, and sgemm2_v1 issues only B0 ahead of it.

**Cost.** Area (Beacon, the `core` logic-gate build: 16 threads, 16 warps), knob off → on: +1,236 LUT and +641 FF on the 32-bit core, +1,452 LUT and +565 FF on the 64-bit core; the deepest path does not grow (14 and 19 levels). The passes ride the registered address stages with their requests, so those stages carry the pass index, mask and first/last flags. Breakdown, as first measured with the passes formed behind a combinational address sum (+1,315 / +1,460 LUT, +593 / +468 FF): the operand collector's writeback routing +847 / +1,052 LUT, the LSU's pass counter, slot select and per-packet completion bit +932 / +944 LUT and +257 / +218 FF, the instruction buffer's group and phase bits and the store expander +252 / +200 LUT; the scoreboard with the group reservation 805 / 814 LUT smaller and 88 / 70 FF larger. With the knob off the core is the same hardware. The two alternatives measured against this design are in the [appendix](#appendix-rejected-alternatives).

### Matrix fragment loads and stores

![Matrix fragment loads and stores](../assets/img/mlp_ldst_matrix.svg)

**Problem.** A tensor kernel loads each matrix fragment with one `flw` per register, plus the per-lane address arithmetic: 4 or 8 fetched loads per fragment and K step. In the K loop those loads take front-end slots the tensor instructions need.

**Mechanism:**
- `vx_ldm` and `vx_stm` move a whole fragment. The immediate's low 3 bits name the fragment shape (A, B, C, sparse A, symmetric sparse B, WGMMA C), and its upper bits are a byte offset in 8-byte steps, so every K tile of an unrolled loop folds into it.
- The micro-op sequencer (`VX_uop_packld`) expands the instruction into one `flw` or `fsw` per register, 4 or 8 per fragment, in closed form: each uop's row group and column come from the micro-op counter, column by column, the order the MMA's K-outer steps read them, and its register from the TCU's register permutation. A uop takes its address from register rs1 | its row group and ORs its column into the immediate. The uops issue like scalar loads, each with its own register in the scoreboard; every uop but the last may yield the next issue cycle to another warp holding one, so the warps' fragment accesses interleave as their scalar loads do.
- Any kernel can use it: it does not depend on the TCU. The fragment geometry and shape table live in `VX_gpu_pkg`, and SimX's `fragment_layout.h` is shared by the LSU and the TCU model. An elaboration check in `VX_uop_packld` walks every shape and uop through the TCU's register permutation and asserts each uop lands on the register of its element, a distinct one per uop.
- Every shape is valid whenever the knob is on, except that the symmetric sparse B shape needs a square TCU block (a thread count that is an even power of two, such as 4 or 16). Asymmetric sparse B and sparse MX fragments have no shape and use scalar loads.
- Kernels pass one address register per fragment row group. `ldm_group` in `vx_tensor_wmma.h` derives the B fragment's groups, and the A fragment's in sparse and MX kernels, from one live base with adds the compiler cannot turn into induction variables, so the K loop does not run out of registers; the base goes into the group uncopied, and unrolled K tiles share the adds. A dense A pair stays hoisted.
- Controlled by `VX_CFG_EXT_LDST_MATRIX_ENABLE`, **off by default**; it needs F. Kernels use it through the `vx_ldm`/`vx_stm` intrinsics in `vx_intrinsics.h` (`.insn` encodings, no compiler support needed); `vx_tensor.h` calls them when a context is built with `ldst_matrix`. The device reports it in its ISA flags (`VX_ISA_EXT_LDST_MATRIX`).

**Gain:**
- rtlsim: dense, MX and sparse TCU kernels −3.4% to −10.1%, with bit-identical results.
- SimX, knob off → on: sgemm_tcu 64³ / 128³ / 256³ −9.4% / −1.0% / −11.6%; sgemm_tcu_mx 32³ / 64³ / 128³ −8.1% / −7.2% / −5.8%, and −5.4% at its CI shape; sgemm_tcu_sp −6.5% / −5.2% / −4.8%; sgemm2_tcu 64³ / 128³ / 256³ −0.01% / −0.51% / −0.42%; sgemm_tcu_wg_dxa −0.2% to −0.8%.
- Five WGMMA points stay within +0.18% of the scalar loads (`sgemm_tcu_wg` 64³ and 256³, `sgemm_tcu_wg_mx` 128³, `sgemm_tcu_wg_sp` 64³, `sgemm_tcu_wg_sp_dxa` 256³), from CTA composition and code layout that shift with the epilogue.
- The rtlsim and per-kernel SimX points above use a row-major uop order without the issue yield. With the column-major order and the yield, the SimX A/B over 114 knob-off/knob-on pairs has a geomean of −1.3%, with 57 pairs slower with the knob on (−0.3% and 87 pairs without them).

**Cost.** +407 LUT on the core with TCU, nothing deeper (Beacon, knob off → on).

---

## GPU shape

### Non-power-of-two GPU shapes

![Non-power-of-two GPU shapes](../assets/img/mlp_npot_shapes.svg)

**Problem.** Indices taken as bit slices force warp, core, socket and cluster counts to powers of two. The profiled GPUs are not: an RTX 5080 SM holds 48 warps (12 per issue slice), and the parts have 84, 108 or 132 SMs. With bit-slice indices at 12 warps per slice, warps 3, 7 and 11 select an operand collector that does not exist and the slice deadlocks, and the IPDOM stack addresses past the end of its store.

**Mechanism.** Every such index is constant arithmetic (%, / and *), which reduces to bit selects for powers of two:
- Operand collector `wis % NUM_OPCS`, register slot `wis / NUM_OPCS` (`VX_operands`, `VX_opc_unit`).
- IPDOM stack entry `ptr * NUM_WARPS + wid` (`VX_ipdom_stack`).
- A dense `mhartid`: `(core * NUM_WARPS + wid) * NUM_THREADS + tid`. The active-warps CSR holds warps 0 to XLEN − 1.
- KMU fragment routing picks each hop with `(dest / DEST_DIV) % N`; the DXA local-memory core select takes `% SOCKET_SIZE`; the atomics' hart id carries the global core id, so cores of different clusters don't alias in the reservation table.
- `NUM_CORES` needs only to be a multiple of `SOCKET_SIZE`. The command processor reports the exact socket size in a capability word (`GPU_DEV_CAPS_EXT`, offset `0x00C`).
- SimX computes the same indices.

**Gain:** the profiles run at their real shapes. sgemm, vecadd, async_gbarrier, dogfood and printf pass at 3 cores, 6 cores and 3 clusters × 2 cores on rtlsim and SimX with matching instruction counts; sgemm at 3 cores + L2 takes 1,951,807 cycles on rtlsim and 1,972,907 on SimX (+1.08%). Power-of-two shapes are unchanged: default sgemm stays at 5,943,507 cycles.

**Cost.** None at powers of two, where the arithmetic reduces to bit selects; at other counts, constant division and modulo logic on the indices. Area not measured.

---

## FPGA memory interface

### Many AXI transactions in flight

![Many AXI transactions in flight](../assets/img/mlp_afu_inflight.svg)

**Problem.** A shell that allows few outstanding transactions per AXI memory port starves it. By Little's law, a port's throughput is the number of requests in flight divided by latency. One request in flight at 100 cycles of latency delivers one line per 100 cycles, however much bandwidth the HBM has.

**Mechanism.** Requests are arbitrated with their AXI IDs, and responses are routed back by ID, so many transactions overlap their latency. A grant is held while a request is being offered, which keeps the AXI rule that a valid request stays stable.

**Gain (xrtsim):**

| Case | Speedup |
|---|---|
| One port, 100-cycle latency | 1.25–1.27× |
| 4-core sgemv | 1.30× |
| Several ports | 1.06–1.08× |
| Default timing | 1.00–1.13× |

**Cost.** An ID-indexed tag buffer per port to route responses ([fpga_afu_shell.md](fpga_afu_shell.md)); area not measured.

### Memory ports follow the GPU, and write fall-through

![Memory ports and write fall-through](../assets/img/mlp_afu_ports.svg)

**Problem.**
- A port count fixed per board, not set by the GPU configuration, keeps a larger GPU from using more HBM channels and leaves channels unmapped on some boards.
- A write's data that waits a cycle behind its address halves single-beat write throughput.

**Mechanism.**
- The shell gets one AXI port per GPU memory port, rounded up to a power of two and capped at `PLATFORM_MEMORY_NUM_BANKS` ([fpga_afu_shell.md](fpga_afu_shell.md)).
- Each port owns a contiguous part of memory, mapped to its own HBM channel group, and the board connectivity is generated from the port count.
- A write's data leaves in the same cycle as its address. Data stays in address order through a small queue.
- Reset waits for any write already in progress, so it never splits a burst.

**Gain:**
- Single-beat writes: twice the throughput (1,000 writes in 1,000 cycles instead of 2,000).
- Small GPUs (1–4 cores) are not port-bound and see within ±1.2%. The port scaling is what lets larger GPUs use the HBM.

**Cost.** One AXI port and HBM channel group per GPU memory port, and a small queue that keeps write data in address order; area not measured.

---

## How the gains were measured

- **DRAM model.** rtlsim, SimX and the FPGA host simulators share one DRAM model ([`sim/common/dram_sim.cpp`](../../sim/common/dram_sim.cpp)): Ramulator by default, or the bank model ([`dram_bank_model.h`](../../sim/common/dram_bank_model.h)) with `VORTEX_DRAM_MODEL=bank`. It models independent channels, open-page bank interleave, HBM2, HBM3 and GDDR6 timing from data-sheet values, and per-channel response queues. Neither models refresh by default; `VORTEX_DRAM_REFRESH=bank|all` turns it on in the bank model. The A100 profile's idle latency (216/257 core cycles open-row/conflict, snapshot) is close to GPGPU-Sim's SM80 model (about 215/255).
- **Model agreement.** SimX models every feature here with the same structure as the RTL, and the `model_parity` cases check SimX against rtlsim on each feature's shapes, so SimX gains at full GPU scale carry to the RTL. Each feature has a test that fails when it is broken or turned off.

---

## Appendix: rejected alternatives

**Wide loads as a macro-op or a widened path.** Two other wide-load designs were measured against the one above (SimX cycles, change of the chosen design against each):
- a macro-op of 2 or 4 `flw` uops on the 32-bit core: it fetches once but issues 2 or 4 uops, each with its own LSU request. The chosen design is up to 11% faster and costs +1,209 LUT and +577 FF more; its deepest path is 14 levels against 15.
- one 64- or 128-bit access per lane through widened LSU, local-memory and D-cache paths on the 64-bit core: the chosen design takes two LSU passes for a `.q` where this took one, and runs within 0.1% of it except on sgemm (−1.4%), because the local-memory banks and the fetch limit the kernels, not the LSU. It is 10,783 LUT and 13,947 FF smaller (LSU −6,992 LUT, local memory −2,661, lane gather and commit −1,377), at the same 28-level deepest path.

| Kernel | Args | 32-bit vs macro-op | 64-bit vs widened path |
|---|---|---|---|
| sgemm | -n32 / -n64 | +0.3% / −0.5% | −1.3% / −1.4% |
| sgemm_v1 | -n32 / -n64 | 0.0% / −0.1% | 0.0% / 0.0% |
| sgemm2 | -n32 -t4 / -n64 -t4 | −2.7% / −3.2% | 0.0% / 0.0% |
| sgemm2_dxa | -n32 -t4 / -n64 -t4 | −8.9% / −11.0% | 0.0% / 0.0% |
| sgemm2_dxa_mcast | default / -n64 | 0.0% / +0.1% | 0.0% / 0.0% |
| sgemmx | -n128 | −9.6% | −0.1% |
| sgemm2_v1 | -n32 / -n64 | −2.2% / −2.5% | 0.0% / 0.0% |

