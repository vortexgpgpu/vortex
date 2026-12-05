# SimX — Cycle-Approximate Simulator — Design

**Scope:** the architecture of SimX, the Vortex cycle-approximate C++
simulator ([`sim/simx/`](../../sim/simx/)), and its SST integration
([`sim/simx/sst/`](../../sim/simx/sst/)).

This document is architectural. The unit/port framework mechanics are in
[`docs/simobject.md`](../simobject.md) and usage is in
[`docs/simulation.md`](../simulation.md); this doc covers the v3 model —
how functional and timing meet, the module decomposition, and the SST
boundary — without repeating those.

---

## 1. The v3 model: functional + timing in one place

The defining property of SimX v3: there is **no central `Emulator`**. ISA
semantics live in the same module that models the timing of the
corresponding hardware block. ALU and FPU own private `execute()`
methods; the SFU routes to its sub-units; CSR/WCTL semantics live in their
sub-unit classes; warp/CTA/barrier state lives in `Scheduler`; register
files live in `OpcUnit`; decode lives in `Decoder`. Data flows through the
memory hierarchy as real payload — caches and DRAM carry line data, and
there is no `core->mem_read/mem_write` back door (those names survive only
as perf-counter labels).

This makes SimX a faithful, module-by-module twin of the RTL, which is why
it serves as the RTL oracle for cycle-parity debugging.

---

## 2. Framework

[`sim/common/simobject.h`](../../sim/common/simobject.h) provides:

- **`SimObject<U>`** — a hardware block. It reacts either through handler
  ports (`bool handler(T&)` per input) or through `on_tick()`, every cycle
  unless the unit defines `busy()`; then the kernel runs it only on cycles
  where it has work: a visible packet, a freed output slot, `busy()`, or
  `tick_wake()`.
- **`SimPortIn<T>` / `SimPortOut<T>`** — typed, back-pressured ports, owned by
  the unit that reads or writes them. `out.bind(&in, latency)` sets the
  link latency; `full()`/`send()` follow RTL valid/ready, and a port's
  capacity counts packets in flight. **The port is the pipeline**: latency
  is on the link and occupancy is the reader's capacity, and a unit's
  internal stage is its own port (`in.push(pkt, latency)`), so pipelined
  units need no stage deque.
- **`SimPlatform`** — the singleton cycle engine: each cycle it visits the
  awake units and handler ports of every execution domain in creation
  order. With `SIMX_MT > 1` (a build define set via `CONFIGS`) it runs the
  execution domains (one per socket, uncore = domain 0) on parallel workers
  in cycle lockstep, with results bit-identical to serial execution. The
  functional kernel can instead synchronize every `SIMX_QUANTUM` cycles
  (see [simobject.md](../simobject.md)).
- **`SimEventLink<Msg>`** — a one-way, typed control-plane link (barrier
  arrive/resume, draw kicks, doorbells): both ends are declared members,
  the receiver binds a member-function handler, elaboration wires
  sender→receiver with `bind()`. `send(msg, delay >= 1)` is non-refusable
  and invokes the handler in the receiving unit's domain, in canonical
  order.
- **`RegSlice<T>`** ([`sim/common/simobject_lib.h`](../../sim/common/simobject_lib.h),
  with the buffers, arbiters and crossbars) — a credit-gated registered
  stage owned by the sending domain; every port that crosses an
  execution-domain boundary must pass through one. `SimPlatform` validates
  this at the first reset and caps execution at one thread (with a report)
  if an edge is unregistered.

### Communication contract

A unit mutates only its own state and talks to other units exclusively
through its own ports and event links — never by calling a method on, or
reading occupancy of, anything across a domain boundary. Quiescence is
`SimPlatform::idle()`; host code (driver calls between ticks, when all
workers are parked) may read any unit's state and mutate only through
unit APIs (`reset`, `start`, `dcr_write`). Model code carries no threading vocabulary — no
atomics, threads, locks, or deferred-call plumbing — enforced by
`ci/check_simx_mt_boundary.sh`.

---

## 3. Component inventory

**Orchestration**
- [`main.cpp`](../../sim/simx/main.cpp) — the standalone `simx` CLI driver.
- [`processor.{h,cpp}`](../../sim/simx/processor.cpp) — `Processor`: owns
  clusters + the single `Memory` (DRAM), aggregates perf, exposes
  `cycle()` (single-cycle step) and `any_running()`.
- `cluster.{cpp,h}` → `socket.{cpp,h}` → `core.{cpp,h}` — the GPU
  hierarchy; `Core` wires the per-core pipeline.

**Per-core pipeline** (each a `SimObject`)
- `scheduler.{cpp,h}` — per-warp lifecycle: PC/tmask/fcsr/IPDOM stack,
  barriers, trap state; owns the `CtaDispatcher` and a `BarrierUnit`.
- `cta_dispatcher.{cpp,h}` — CTA → warp (block/grid) mapping.
- `barrier_unit.{cpp,h}` — barrier arrival/release tracking.
- `sequencer.{cpp,h}` — per-warp micro-op expander (multi-uop TCU
  WMMA/WGMMA; simple instructions pass through).
- `decode.{cpp,h}` — `Decoder`: RISC-V decode into `Instr`.
- `decompressor.{cpp,h}` — RVC fetch decompressor.
- `scoreboard.{cpp,h}` — register hazard tracking / in-order completion.
- `operands.{cpp,h}` + `opc_unit.{cpp,h}` — `Operands` routes to per-lane
  `OpcUnit`s, which own the per-warp register files and do writeback
  (mirrors RTL `VX_opc_unit.sv`).
- `dispatcher.{cpp,h}` — aggregates `ISSUE_WIDTH` issue ports onto per-FU
  execution lanes.
- `func_unit.h` — `FuncUnit<U, NUM_BLOCKS>` base; each FU owns `inputs`/`outputs`
  port arrays.

**Functional units**
- `alu_unit`, `fpu_unit` — own private `execute()` (ISA semantics).
- `lsu_unit` — loads/stores/AMO; `LsuUopGen` for packed loads, wide stores and
  matrix fragment loads/stores (`vx_ldm`/`vx_stm`, whose geometry and register order
  `frag::ldm_uop` in `fragment_layout.h` derives from the fragment register
  permutations the TCU's WMMA expansion also reads with); serves a wide load
  as one instruction of XLEN-bit slots in passes and result phases; pulls load
  data from `MemRsp::data`.
- `sfu_unit` — special-function dispatcher routing to sub-units: WCTL,
  CSR, TEX, RASTER, DXA, OM.
- `csr_unit`, `wctl_unit` — SFU sub-units (CSR/FCSR/MPM; warp control →
  `Scheduler`).
- optional `tcu_unit.*` plus graphics `tex/`, `raster/`, `om/`, `dxa/`.

**Memory** ([`sim/simx/mem/`](../../sim/simx/mem/) + `amo/`)
- `mem_coalescer` — per-LSU-block coalescer.
- `cache.{cpp,h}` — `Cache`: tags + MSHRs + replacement **and line data**;
  embeds the AMO unit.
- `cache_cluster` — shared L2/L3 wrapper.
- `memory.{cpp,h}` — `Memory`: bottom-of-hierarchy DRAM, one channel per
  platform memory bank timed by `sim/common/dram_sim` (ramulator2, shared with
  rtlsim/opaesim/xrtsim; see [Configuring the DRAM Model](../simulation.md#configuring-the-dram-model));
  `attach_ram(RAM*)` owns the image; carries data in `MemRsp`; exposes
  `set_pre_send_hook` for SST mirroring.
- `amo/amo_unit.{cpp,h}` — AMO RMW in the cache hierarchy (see
  [`atomic_memory_operations.md`](atomic_memory_operations.md)).
- `local_mem*`, `lsu_mem_adapter`, `mmu*` (see [`virtual_memory_subsystem.md`](virtual_memory_subsystem.md)).

`MemReq`/`MemRsp` ([`sim/simx/types.h`](../../sim/simx/types.h), ~L1185)
carry `shared_ptr<mem_block_t> data` + `byteen`; a LOAD response must
carry a line payload.

---

## 4. Pipeline flow

Fetch (via `Scheduler` PC + I-cache) → Decompress (RVC) → Decode →
Sequence (uop expand) → I-buffer → Scoreboard issue gate → Operands /
`OpcUnit` register read → Dispatcher → FuncUnit lanes (ALU / FPU / LSU /
SFU{WCTL,CSR,TEX,RASTER,DXA,OM} / TCU) → commit arbiters → `OpcUnit`
writeback. Memory: LSU → coalescer → L1 `Cache` → L2/L3 `cache_cluster` →
`Memory`. Standalone, `main.cpp` loads an image into `RAM`, programs the
KMU via DCR writes, and ticks `SimPlatform` until `!any_running()`.

### 4.1 Diagnostics: PC profile and launch checkpoints

Two opt-in diagnostics observe a run without changing simulated behaviour:

- **Per-launch PC profile** ([`pc_prof.h`](../../sim/simx/pc_prof.h),
  `SIMX_PCPROF=<dir>`). Each core counts per PC the committed instructions, the
  threads they ran for and the cycles its warp spent since its previous commit
  (warp residence; a warp's first commit in a launch counts one cycle). Each
  core owns its table and alone writes it, from its own execution domain; at
  the end of each launch the processor merges the tables in host context, with
  no lock, and appends them with each PC's instruction word, as the core
  fetched it, to `<dir>/pcprof.<pid>.txt`. It only reads commit events.
- **Launch checkpoints** ([`launch_ckpt.h`](../../sim/simx/launch_ckpt.h)). With
  `SIMX_CKPT=<dir>` (and `SIMX_CKPT_FROM` / `SIMX_CKPT_TO`) the simx runtime
  saves, at the start of each launch in range, the DCR writes the device took
  since reset (`<dir>/dcr.log`) and every allocated device page (content
  deduplicated across launches in `<dir>/pages.dat`, indexed by
  `<dir>/L<index>.idx`), after a system-scope cache flush so memory holds what
  the command processor's DMA left in the last-level cache. `simx -C <dir>
  -L <index>` replays that launch on any SimX build: it allocates exactly
  those pages, replays the DCR writes in order and runs. A checkpoint carries
  no cache contents, so the replayed launch starts with empty caches. Launch
  indices are the PC profile's.

---

## 5. SST integration

SST mode is a compile-time opt-in where SST is the clock driver.
[`sst/vortex_gpgpu.{cpp,h}`](../../sim/simx/sst/vortex_gpgpu.cpp) is a
`SST::Component` that owns a `VortexSimulator`
([`sst/vortex_simulator.{cpp,h}`](../../sim/simx/sst/vortex_simulator.cpp),
a v3 `Processor` + `RAM`) and calls `sim_->cycle()` per SST clock tick.

The memory boundary is a **one-way timing mirror**, not a polymorphic
peer: `Memory::set_pre_send_hook` mirrors every accepted `MemReq` to SST's
`memHierarchy` as a block-aligned, byteen-masked `StandardMem::Read/Write`.
SST responses are acknowledged and discarded; the local `RAM` remains the
single source of truth for data. This keeps one boundary and a single
source of truth via a hook, without a polymorphic `MemorySST` subclass.

---

## 6. Proposed but not yet implemented

1. **Documentation lock-in**: a promoted
   `docs/simx_architecture.md` reference, a `simx_extension_guide.md` with
   a worked "add a FuncUnit" example, and an optional CI lint rejecting
   new cross-module method calls — none exist yet (this design doc is a
   first step).
2. **SST data-routed memory peer**: a full
   `MemorySST` with an `outstanding_` tag→sink map that completes `MemRsp`
   from SST's response is not built — today SST is a one-way mirror. If
   SST-driven memory *timing* should feed back into SimX, this is the
   unbuilt piece (with its leak/timeout, tag-routing, and clock-starvation
   risks).
3. **SST CI/apptainer breadth**: a host-CPU-driven SST integration
   (`ci/sst_run_app.py`), the `sst` apptainer matrix entry, and DXA/KMU-
   under-SST verification are deferred (per-test SST scripts were
   consolidated into one hostless runner).
4. **Memory-model headroom** the design deliberately left open: cache
   coherency (MESI/MOESI) is now an additive change since lines carry
   data + dirty state.

**Superseded directions** (recorded to avoid revival): the central
`Emulator` god-object and `MemBackend`/`core->mem_read` data path (deleted
— semantics now live on the units, data lives in the hierarchy); a public
`execute()` on every FuncUnit (reverted to private); an `isa::` namespace
and SystemC (never adopted); and the `MemorySST` polymorphic-subclass SST
boundary (replaced by the `set_pre_send_hook` mirror).

---

> **Upstream divergence note.** The upstream `vortexgpgpu/vortex` PR #298
> SST integration is **intentionally absent** on this `simx_v3` line — the
> SST boundary here is the `set_pre_send_hook` mirror described in §5, not
> the upstream SST path. Future SST users should not expect the upstream
> PR #298 wiring.
