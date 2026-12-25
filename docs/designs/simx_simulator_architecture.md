# SimX Cycle-Approximate Simulator

**Scope:** SimX, the C++ cycle-approximate model of the Vortex GPU
([`sim/simx/`](../../sim/simx/)), and its SST and gem5 wrappers
([`sim/simx/sst/`](../../sim/simx/sst/), [`sim/simx/gem5/`](../../sim/simx/gem5/)).
Models are written on the SimObject framework: the usage guide is
[simobject.md](../simobject.md) and its design is
[simobject_framework_architecture.md](simobject_framework_architecture.md);
running SimX is in
[simulation.md](../simulation.md). Memory units have their own docs:
[cache_subsystem.md](cache_subsystem.md),
[atomic_memory_operations.md](atomic_memory_operations.md),
[virtual_memory_subsystem.md](virtual_memory_subsystem.md). Hub:
[docs/index.md](../index.md#design-documents).

![SimX core pipeline and memory leg](../assets/img/simx_architecture.svg)

## 1. What does it do

SimX runs Vortex kernels and reports cycles and performance counters. It
models each RTL block as one C++ unit that holds both the block's ISA
semantics and its timing: there is no separate functional emulator. ALU and
FPU execute in their own unit, the SFU routes to its sub-units, warp, CTA and
barrier state live in `Scheduler`, register files live in `OpcUnit`, and
caches and DRAM carry the real line data. CI uses SimX as the timing
reference for the RTL (§6).

## 2. How do you use it

| Entry point | Built by | Use |
|---|---|---|
| runtime backend `libvortex-simx.so` | `sw/runtime/simx` | `VORTEX_DRIVER=simx` (the default) under any host program; the host commands run through the functional command-processor model [`sim/common/cmd_processor`](../../sim/common/cmd_processor.h) |
| standalone `simx` | `sim/simx` | `simx [-s] [-d [-p port]] <program>`: loads a `.vxbin`/ELF, programs the KMU by DCR writes, ticks until no core runs; `-s` prints stats, `-d` attaches a JTAG debug module (`dtm/`) over remote bitbang (port 9823) |
| launch replay | `sim/simx` | `simx -C <dir> -L <index>` replays one saved launch (§6, Diagnostics) |
| SST element | `make USE_SST=1` | SST clocks `Processor::cycle()` per tick |
| gem5 device | `make USE_GEM5=1` | `libvortex-gem5.so` behind the gem5 `VortexGPGPU` SimObject |

`USE_SST` and `USE_GEM5` are mutually exclusive. Build-time options and
environment variables are in §6.

## 3. How does it work

The figure at the top shows a launch entering the model and one instruction passing through a core's pipeline and its memory leg; the steps below walk it.

`Processor` ([`processor.cpp`](../../sim/simx/processor.cpp)) owns the KMU,
the clusters, the global barrier unit, the L3, the CP LLC port and `Memory`.
`SimPlatform` ticks every awake unit once per cycle, one execution domain per
socket plus one for the uncore (§4.1, §4.2). Within a core, `Core::Impl::tick`
([`core.cpp`](../../sim/simx/core.cpp)) runs the stages in reverse order
(commit, issue, decode, fetch, schedule), so each stage sees the state the
next stage left in the previous cycle, as registers would.

### 3.1 ① Schedule

`Scheduler` ([`scheduler.cpp`](../../sim/simx/scheduler.cpp)) holds per-warp
PC, thread mask, IPDOM stack, trap CSRs and barrier state, and owns the
`CtaDispatcher` that maps KMU CTAs to warps. Each fetch slice picks one ready
warp among its own (warp `w` belongs to slice `w mod FETCH_WIDTH`) whose
instruction buffer is not full.

### 3.2 ② Fetch

The slice sends the PC to the icache, through its `IcacheL0`
([`icache_l0.cpp`](../../sim/simx/icache_l0.cpp)) when the
[fetch L0](mlp_optimizations.md#fetch-l0) is on. The L0 ticks after its
core and, as `VX_icache_l0` does, holds a fetch its lookup cannot take in a
one-entry bypass buffer and answers through one response register. The latch
from the scheduler frees a slot a cycle late, as the registered ready of
`VX_warp_sched`'s request buffer does. With a
[fetch group](mlp_optimizations.md#fetch-groups) of two, the response carries the
instruction after the PC too, and decode takes it the next cycle, ahead of the
slice's next response. With the C extension, the per-slice
`Decompressor` times the fetch as `VX_decompressor` does: the per-warp
half-word buffer, the stage-1 register of the slow path, and the follow fetch of
an instruction that straddles a word.

### 3.3 ③ Decode

`Decoder` ([`decode.cpp`](../../sim/simx/decode.cpp)) turns the word into an
`Instr` (RVC expands here) and places it in the warp's instruction buffer.

### 3.4 ④ Issue

The per-warp `Sequencer` ([`sequencer.cpp`](../../sim/simx/sequencer.cpp))
expands macro-ops into uops: LSU packed, wide and matrix-fragment accesses
(`LsuUopGen`; the fragment geometry is `frag::ldm_uop` in
[`fragment_layout.h`](../../sim/simx/fragment_layout.h), shared with the TCU),
TCU WMMA/WGMMA (`TcuUopGen`), and the multi-beat RTU and OM SFU operations.
Other instructions pass through. `Scoreboard` blocks an
instruction until its source and destination registers have no write in
flight.

### 3.5 ⑤ Operands

`Operands` routes each issue slot to its `OpcUnit`, which owns the per-warp
register files and reads the operands (the model of `VX_opc_unit.sv`).

### 3.6 ⑥ Dispatch

`Dispatcher` maps the `ISSUE_WIDTH` issue slots onto each functional unit's
blocks and lanes, with per-unit credits. The ALU and FPU may hold more credits
than queue entries (`VX_CFG_DISPATCH_ALU_CREDITS`, `VX_CFG_DISPATCH_FPU_CREDITS`):
an op whose queue is full then waits in its slice's one collector output
register, and the slice's later ops wait behind it, as in the RTL
([mechanism](microarchitecture.md#vortex-pipelinedatapath)). A full-bandwidth
ALU or FPU takes its ops straight off the queue, so the op it holds at its
input (behind a busy divider, say) is the queue's head, one of its
`VX_CFG_DISPATCH_QUEUE_SIZE` entries, as in `VX_dispatcher`'s elastic buffer.

### 3.7 ⑦ Execute

Each functional unit ([`func_unit.h`](../../sim/simx/func_unit.h)) computes
the result and posts it on its output port after its latency: ALU, FPU, LSU,
TCU (`tcu/`), and the SFU with its sub-units WCTL, CSR, TFU, DXA (`dxa/`), TEX
(`tex/`), RASTER (`raster/`), OM (`om/`) and RTU (`rtu/`), each present when
its extension is built.

**⑦a LSU and the memory leg.** The LSU ([`lsu_unit.cpp`](../../sim/simx/lsu_unit.cpp))
issues one request per uop. Requests pass the per-block `MemCoalescer`, the local-memory switch, the L1
`Cache` (tags, MSHRs, replacement, line data, the AMO unit of `amo/`), the
shared `CacheCluster` L2 and L3, and reach `Memory`
([`mem/memory.cpp`](../../sim/simx/mem/memory.cpp)): one DRAM channel per
platform memory bank, timed by [`sim/common/dram_sim`](../../sim/common/dram_sim.h)
(Ramulator, or the bank model with `VORTEX_DRAM_MODEL=bank`), with data in the
attached `RAM`. `MemReq`/`MemRsp` ([`types.h`](../../sim/simx/types.h)) carry
a shared line buffer and byte enables; a load response must carry its line.

### 3.8 ⑧ Commit

Results enter per-issue-slot commit queues; an arbiter picks one per slot,
`OpcUnit` writes the register file and the scoreboard releases the
registers. Resolved branches and warp-control operations reach the
scheduler through event links one cycle later.

## 4. How is it made fast and efficient

SimX's optimizations are host-speed ones: they make a simulated cycle cheaper
without changing the cycle count. The framework mechanisms and their measured
gains are in [simobject_framework_architecture.md §4](simobject_framework_architecture.md#4-how-is-it-made-fast-and-efficient);
here is how SimX uses them.

### 4.1 Idle units sleep

**Problem.** Ticking every unit of every core each cycle costs host time
proportional to the GPU's size, even when most units are idle (a stalled
warp's pipeline, an empty cache bank).

**Mechanism.** SimX units define `busy()`, so the framework's
activity-driven scan runs a unit only when a port holds a packet for it, an
output it found full frees a slot, or another unit wakes it. This applies at
every step, ① to ⑧.

**Gain.** Host time follows active units, not built units; the framework
snapshot (1 core, 14 apps, 1.53× geomean wall time, 2026-11-27) measures this
together with the other kernel optimizations.

**Cost.** Each unit must state when it is busy; a missed wake-up stalls the
model, which the parity cases catch (§6).

### 4.2 Socket domains on parallel workers

**Problem.** A many-core model ticked on one host thread uses one host core.

**Mechanism.** With `SIMX_MT=<T>`, each socket's units form an execution
domain and run on T workers in cycle lockstep; every port that crosses domains
passes a `RegSlice`, so a domain only reads values its neighbours wrote in an
earlier cycle ([simobject.md §7](../simobject.md#7-execution-domains-host-loops-and-launches);
threads and barriers in the framework design §3.8).

**Gain.** Up to one worker per socket, with results identical to a serial run
(`simx_mt-1` in [`debug.yaml`](../../ci/testcases/debug.yaml)); the framework
snapshot records 2.01× (sgemmx) and 2.93× (raycast) at 16 cores with
`SIMX_MT=16`, 2026-11-27.

**Cost.** A barrier per cycle; an unsliced cross-domain port makes the run
fall back to one worker (§5).

### 4.3 Functional kernel

**Problem.** Architectural runs (conformance suites, ISA bring-up) do not
need timing but pay for it.

**Mechanism.** `-DSIMX_FUNCTIONAL` makes every latency 1 and ports never fill,
and `SIMX_QUANTUM=<Q>` lets domains synchronize every Q cycles instead of
every cycle ([simobject.md §8](../simobject.md#8-functional-builds)).

**Gain.** Fewer host events per instruction and Q times fewer barriers. Not
measured.

**Cost.** No cycle counts; a separate build.

### 4.4 Shared line buffers

**Problem.** Copying a line's data at every hop of the memory leg (⑦a)
costs one line copy per hop and per lane.

**Mechanism.** `MemReq` and `MemRsp` carry `shared_ptr` line buffers
([`types.h`](../../sim/simx/types.h)); a hop passes the pointer.

**Gain.** One allocation per line access instead of one copy per hop. Not
measured.

**Cost.** Reference counting on every packet.

### 4.5 Stages ticked in reverse

**Problem.** Modelling pipeline registers by double-buffering every latch
costs a copy per latch per cycle.

**Mechanism.** `Core::Impl::tick` runs commit, issue, decode, fetch and
schedule in that order (§3), so each stage reads what the next stage left
in the previous cycle.

**Gain.** No latch copies. Not measured.

**Cost.** The order is a rule every stage must keep.

### 4.6 Performance model

- **Accuracy.** Each `sim_gate` case in
  [`ci/testcases/core.yaml`](../../ci/testcases/core.yaml) requires the same
  retired-instruction count as rtlsim and cycles within the case tolerance
  (default 5%). Each `sim_gate` case also checks SimX against the same
  rtlsim run; the rtlsim baselines are in
  [`ci/baselines/sim_gate/`](../../ci/baselines/sim_gate/).
- **Host speed.** Scales with active units (§4.1) and up to one worker per
  socket (§4.2). No gate tracks host speed.

## 5. What are its limits

- Cycle-approximate: parity tolerances above are the bound, not exact cycles.
- SST is a one-way timing mirror; a data-routed SST memory peer does not
  exist.
- No cache coherence protocol; coherence is by explicit flushes (see
  [cache_subsystem.md](cache_subsystem.md)).
- A launch checkpoint carries no cache contents.
- `SIMX_QUANTUM > 1` is accepted only by the functional kernel.
- Every port that crosses an execution domain must pass a `RegSlice`;
  otherwise `SimPlatform` falls back to one worker and reports the edge.

## 6. How is it checked and configured

| Knob | Where | Default | Effect |
|---|---|---|---|
| `SIMX_MT` | build `CONFIGS` | 0 (serial) | worker threads for the socket domains |
| `SIMX_FUNCTIONAL` | build `CONFIGS` | off | functional kernel, no timing |
| `SIMX_QUANTUM` | build `CONFIGS` | 1 | functional-kernel sync interval in cycles |
| `DEBUG=<level>` | `make` | off | `-O0 -g` build with trace level |
| `USE_SST`, `USE_GEM5` | `make` | 0 | build the SST or gem5 library |
| `VORTEX_DRAM_MODEL` | env | Ramulator | `bank` selects the bank model |
| `SIMX_PCPROF` | env | off | PC profile directory |
| `SIMX_CKPT`, `SIMX_CKPT_FROM`, `SIMX_CKPT_TO` | env | off | launch checkpoint directory and range |

All hardware knobs come from `VX_config.toml`, shared with the RTL (see
[configuration_reference.md](../configuration_reference.md)).

| Check | Where |
|---|---|
| SimX vs rtlsim instructions and cycles | `sim_gate` cases in [`ci/testcases/core.yaml`](../../ci/testcases/core.yaml) |
| serial vs `SIMX_MT`, functional kernel, quantum | `simx_mt-1`, `simx_functional-{1,2,3}` in [`ci/testcases/debug.yaml`](../../ci/testcases/debug.yaml) |
| no threading code in model units | [`ci/check_simx_mt_boundary.sh`](../../ci/check_simx_mt_boundary.sh) (precheck and `ci.yml`) |
| SST build and run | `sst` in [`ci/testcases/integration/sst.yaml`](../../ci/testcases/integration/sst.yaml) (nightly) |
| gem5 | [`ci/testcases/integration/gem5.yaml`](../../ci/testcases/integration/gem5.yaml) |
| framework | [`sim/common/tests/simobject/`](../../sim/common/tests/simobject/) |

### Diagnostics

Both observe a run without changing it.

- **PC profile** ([`pc_prof.h`](../../sim/simx/pc_prof.h), `SIMX_PCPROF=<dir>`):
  per core and launch, the committed instructions, active threads and warp
  residence cycles per PC. Each core writes its own table; at the end of each
  launch the processor merges them and appends them, with each PC's
  instruction word, to `<dir>/pcprof.<pid>.txt`.
- **Launch checkpoints** ([`launch_ckpt.h`](../../sim/simx/launch_ckpt.h),
  `SIMX_CKPT=<dir>`, `SIMX_CKPT_FROM`, `SIMX_CKPT_TO`): at the start of each
  launch in range, after a system-scope cache flush, the simx runtime saves
  the DCR writes since reset (`dcr.log`) and every allocated page
  (deduplicated in `pages.dat`, indexed by `L<index>.idx`). `simx -C -L`
  allocates the same pages, replays the DCR writes and runs. Caches start
  empty. Launch indices match the PC profile's.

## Appendix: SST and gem5 wrappers

[`sst/vortex_gpgpu.cpp`](../../sim/simx/sst/vortex_gpgpu.cpp) is an
`SST::Component` that owns a `Processor` and a `RAM`
([`sst/vortex_simulator.cpp`](../../sim/simx/sst/vortex_simulator.cpp)) and
calls `cycle()` per SST clock. `Memory::set_pre_send_hook` mirrors each
accepted `MemReq` to SST `memHierarchy` as a block-aligned, byte-masked
`StandardMem` read or write. SST responses are discarded: SST timing does not
feed back, and the local `RAM` holds the data. The gem5 wrapper exposes the
same `Processor` through a C ABI to the gem5 SimObject in `gem5/`.

## Appendix: source map

| Area | Files |
|---|---|
| top | `main.cpp`, `processor.*`, `processor_impl.h`, `cluster.*`, `socket.*`, `core.*` |
| front end | `scheduler.*`, `cta_dispatcher.*`, `barrier_unit.*`, `gbar_unit.*`, `decompressor.*`, `decode.*`, `sequencer.*`, `scoreboard.*` |
| back end | `operands.*`, `opc_unit.*`, `dispatcher.*`, `func_unit.h`, `alu_unit.*`, `fpu_unit.*`, `lsu_unit.*`, `sfu_unit.*`, `csr_unit.*`, `wctl_unit.*`, `tfu_unit.*` |
| extensions | `tcu/`, `dxa/`, `tex/`, `raster/`, `om/`, `rtu/` |
| memory | `mem/` (cache, cache_cluster, local_mem, coalescer, memory, mmu, ptw, tlb), `amo/`, `cp_llc_port.h` |
| launch | `kmu/` |
| debug | `dtm/`, `pc_prof.h`, `launch_ckpt.h` |
