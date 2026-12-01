# Ray-Tracing Architecture (RTU) — Design

**Scope:** the complete Vortex hardware ray-tracing subsystem — the `vx_rt_*`
ISA surface and its SIMT-pipeline integration, the hit-window ABI, the
asynchronous BVH-traversal microarchitecture (staging → slot pool → context
scheduler → geometry PEs → record write-back), the candidate-return shader
model, the CW-BVH acceleration structure and its host builder, the RTCache
memory interface, and the parallelism/scaling model. Covers the RTL
([`hw/rtl/rtu/`](../../hw/rtl/rtu/)), the SIMT-side hookup
([`VX_sfu_unit.sv`](../../hw/rtl/core/VX_sfu_unit.sv),
[`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv),
[`VX_gfx_uops.sv`](../../hw/rtl/core/VX_gfx_uops.sv)), the socket integration
([`VX_socket.sv`](../../hw/rtl/VX_socket.sv)), the SimX model
([`sim/simx/rtu/`](../../sim/simx/rtu/)), and the software contract
([`vx_raytrace.h`](../../sw/kernel/include/vx_raytrace.h),
[`sw/common/rtu_cfg.h`](../../sw/common/rtu_cfg.h),
[`sw/runtime/include/raytrace.h`](../../sw/runtime/include/raytrace.h)).

The wider graphics stack is in
[`graphics_hardware_stack.md`](graphics_hardware_stack.md); the companion FF
deep-dives are [`rasterizer_architecture.md`](rasterizer_architecture.md),
[`output_merger_architecture.md`](output_merger_architecture.md) and
[`texture_sampler_architecture.md`](texture_sampler_architecture.md). The driver
/ Vulkan ray-query path (NIR `rayQueryEXT` → RTU-op lowering, AS transcode,
residency) is in [`vortexpipe_architecture.md`](vortexpipe_architecture.md).

The RTU is a RISC-V ISA extension under `custom1` (`INST_EXT2 = 0x2B`), sharing
the opcode with the graphics FF units; it is gated by `VX_CFG_EXT_RTU_ENABLE` and
advertised as misa extension bit 11 (`VX_ISA_EXT_RTU`).

![Ray-tracing unit microarchitecture](../assets/img/rtu_microarchitecture.svg)

---

## 1. Overview

The RTU is an **asynchronous, SIMT-dispatched** ray-tracing accelerator. A warp
issues a trace, the RTU traverses the BVH off to the side while the warp does
independent work, and results retire through a **scoreboarded hit window**. It is
a **socket-resident** engine: each SIMT core carries a thin per-core front end
(`VX_tex`-style SFU processing element, `VX_rtu_unit`) that owns the core's hit
window; the socket hosts the shared traversal cores (`VX_rtu_core`) and a private,
read-only BVH/scene cache (**RTCache**). No traversal ever runs on the SIMT cores.

A trace is a three-phase register-to-register transaction:

1. **Trace.** `vx_rt_wtrace` streams the per-lane ray (`origin`, `dir`, `t_min`,
   `t_max`) and the warp-uniform config (scene pointer, ray flags, cull mask,
   payload pointer) into the traversal datapath, and returns an async handle.
2. **Traverse.** The socket core walks the acceleration structure on its own PEs
   — box tests, triangle tests, instance transforms, reciprocals — barrel-
   scheduling many lane-contexts through one shared front end so a context that
   parks on a memory fetch never idles the datapath.
3. **Wait / proceed.** `vx_rt_wait` blocks on the handle and reads the hit
   attributes back into registers. If traversal needs a programmable any-hit or
   intersection decision, it returns a **candidate** to the issuing warp; the
   warp shades it inline and resumes with `vx_rt_continue` — the Vulkan/DXR
   `rayQueryProceedEXT` loop, 1:1 with the hardware, **no trap and no
   dispatcher**.

The RTU consumes a **CW-BVH** (compressed-wide BVH, width 4 or 6) built host-side
and made resident. Traversal, instance transforms, and intersection all run in
FP32 on the RTU's own PEs, which reuse the ISA FPU's hardened FMA/divide cores.

---

## 2. ISA surface and SIMT integration

### 2.1 The op set

Every RTU op is `custom1` (0x2B / EXT2), decoded by funct3/funct2 in
[`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv) to `EX_SFU` / `INST_SFU_RTUW`,
and mapped to one of five `RTUW_OP_*` selectors in
[`VX_rtu_pkg.sv`](../../hw/rtl/rtu/VX_rtu_pkg.sv):

| Op | Encoding (f3, f2) | Kind | Purpose |
|---|---|---|---|
| `vx_rt_wtrace` (TRACE) | 7, 0 | 4-uop burst, `fu_lock` | issue one ray; `rd` = async handle |
| `vx_rt_wait` (WAIT) | 7, 1 | parked block | block on a handle; `rd` = terminal/candidate status |
| `vx_rt_continue` / `vx_rt_cb_ret` (CB_RET) | 6, 0 | R4, posted | resume an open candidate with `{action, t, attr}` |
| `vx_rt_get_attr` … (GETW) | 6, 3 | windowed read | read `count` contiguous **integer** hit slots (ids/flags) |
| `vx_rt_get_objray` … (GETWF) | 6, 2 | windowed read | read `count` contiguous **FP** hit slots (t, barycentrics, object ray) |

The hit window is **read-only to the shader**: there is no window-write op. Every
value a shader hands back to the RTU — an intersection shader's hit distance and
`hitAttribute` — rides the *operands* of the `vx_rt_continue` that hands it back,
so a trace is self-contained. GETWF (an FP destination) and CB_RET (an FP `t`
operand) name FP registers, so under the F extension they are FP instructions for
the `mstatus.FS` check: illegal while FS = Off, like the F/D instructions.
(Earlier revisions carried a `SETW` window-write and
a `GETWS` slot-indexed read; both are retired. The v1 windowed-quad `vx_tex4`-era
form and funct3=5 are also gone — funct3=5 is now TEX.)

### 2.2 The per-core SFU PE — `VX_rtu_unit`

[`VX_rtu_unit.sv`](../../hw/rtl/rtu/VX_rtu_unit.sv) occupies the `PE_IDX_RTUW`
slot of [`VX_sfu_unit`](../../hw/rtl/core/VX_sfu_unit.sv). It is deliberately
small — "a slot RAM, a beat streamer, and the core's trace handles":

- **The hit window** is a plain 1W1R BRAM (one per SFU block: the block's
  warps × `VX_RT_SLOT_COUNT` rows, lane-packed, addressed `{warp, slot}` with
  the block-local warp id). It holds **results only**: the
  RTU is its sole writer, the shader its sole reader, and the RTU never reads it
  back — so no arbiter, no mirror, no read port facing the RTU. The RTU traces a
  whole warp at once, so the address is a bare `{warp, slot}` with no SIMD-group
  field. A static assert requires `NUM_SFU_LANES == NUM_THREADS` for exactly this
  reason.
- **The ray never lands in the window.** A TRACE burst streams it straight to the
  traversal datapath over the socket RTU bus (§4.1): the CFG uop rings the *arm
  doorbell* with the warp-uniform half, and ORIGIN/DIR/ARM stream the per-lane
  half out of their own FP register operands as RAY beats. A **TRACE.PL**
  (funct2 = 2, R4-type) carries each lane's own flags|cull (rs2) and scene (rs3);
  its CFG uop streams them as more RAY beats -- flags|cull (8) and the scene's
  XLEN/32 words (9, and 10 on RV64, the high word) -- and only the payload
  pointer stays warp-uniform. The driver emits it when NIR divergence analysis
  cannot prove the configuration uniform.
- **Trace handles.** A warp may hold `TRACE_DEPTH` (D) open traces (§7), each in
  a staging entry of its own (handle = `j × NUM_WARPS + wid`, `j < D`). The
  CFG uop takes the warp's first free entry and, with none free, holds execute
  until one frees. Only the warp's own parked WAITs or a flush the RTU core
  completes by itself free one, so nothing queued behind the TRACE in the SFU
  is needed for that. Entries are never
  shared between warps: a pool shared by the core would let a warp that holds no
  slot take the last entry while the warp holding the slots waits for it, and
  the two would wait on each other. The CFG uop writes the
  handle to rd; WAIT names it in rs1, CONTINUE in `rs1[15:8]`
  (`VX_RT_CB_HANDLE_SHIFT`). A handle is released once every lane of its
  trace has read its terminal status: lanes of one trace may do so in
  different WAITs, and the unit tracks which have.
- **One record per warp.** The window holds whichever of the warp's records the
  RTU wrote last. Per warp the unit keeps which handle's record that is and
  whether it is unconsumed; per handle, whether a record of its current step has
  reached the window and whether it is a candidate awaiting a CONTINUE. Every
  WAIT sends a one-beat WAIT request naming its handle: FETCH (the record has not
  arrived), REFETCH (it arrived and a later record overwrote it) or CONSUME (it is
  in the window now). The handle a WAIT or CONTINUE names is warp-uniform: it
  is read from the first active lane through a priority tree over the lanes,
  and each lane's handle lookups (candidate, spilled, held CONTINUE) are picked
  by the same tree, so no lane index is decoded. The two side beats (the spill
  acknowledgement and a held CONTINUE's replay) go out on the req channel
  when no burst is streaming; whether one is owed is a register loaded off the
  next state of its terms.
- **The parked WAIT.** A WAIT retires from the in-order execute port *immediately*
  and parks in a per-warp table; its writeback fires when the record lands. This
  is load-bearing: a WAIT that sat at execute would head-of-line-block every other
  warp's TRACE burst — the very ops that feed the RTU its next ray — and starve
  the engine. (Measured on `rt_raycast`, the RTU sat idle-with-no-work 44% of
  cycles; idle-with-a-ray-in-hand only 117 cycles total.) A warp parks one WAIT at
  a time, so one park entry per warp is exact; it completes once the window holds
  the record of the handle it names.

### 2.3 The TRACE burst and the issue lock

[`VX_gfx_uops.sv`](../../hw/rtl/core/VX_gfx_uops.sv) expands TRACE into exactly
four uops under `fu_lock`/`fu_unlock` — CFG (arm), ORIGIN (f0..f2), DIR (f3..f5),
ARM (f6..f7) — so one warp's beats stay together on the issue port. The lock is
safe because the RTU *always* accepts an arm: it stages a ray per `{src, handle}`,
and the CFG uop arms only once its warp holds a free staging entry (the
registered free-entry bit in `VX_rtu_unit`; the uop waits at execute until
then), so the entry is free by construction. `arm_ready` is a hard constant 1; a
TRACE burst can therefore never stall inside the SFU while holding the issue
lock. Both TRACE and WAIT release their warp through `sched_unlock_if`,
registered at `VX_rtu_unit`'s output — TRACE on the ARM uop's last beat, WAIT
when its record lands — never on a traversal event, so the unlock can never race
the stall it clears.

### 2.4 The candidate-return (proceed) loop

The programmable-shader path is an **inline loop on the issuing warp**, not an
async trap. `vx_rt_wait` returns a per-lane status; while it is a yield code the
warp shades the candidate and calls `vx_rt_continue`:

```c
uint32_t sts = vx_rt_wait(h, &hit);
while (vx_rt_sts_is_yield(sts)) {
    uint32_t action = /* any-hit / intersection decision from hit */;
    sts = vx_rt_continue(h, action, t, attr, &hit);   // ACCEPT / IGNORE / TERMINATE
}
```

A candidate record is written once every lane's walk has ended. It reports
`YIELD_ANYHIT` / `YIELD_PROC` for the lanes that hold a candidate, and a lane that
has finished with nothing left to decide reads its **terminal** status and hit in
that same record, so it leaves the loop at once — a ray query must never see an
iteration without a candidate. `vx_rt_continue`'s `t`/`attr` ride the CONTINUE
operands, so the shader never writes RTU state.

A CONTINUE answers only for the lanes that execute it. A ray query belongs to
each invocation, and the compiler may run one trace's lanes through different
copies of the loop, so its lanes may answer in different CONTINUEs: an answered
lane resumes its walk at once, and a candidate no CONTINUE has answered yet is
returned again with the trace's next record. A WAIT likewise completes for the
lanes executing it; lanes of the trace that WAIT later read the record again.
Every record writes the status word (`VX_RT_STATUS`, its last word) and the
words common to the trace for each lane of its trace and no other.

The Vulkan driver issues a query's trace where the query is initialized, not
at its first proceed: the lanes initializing it are together there, while each
may make its first proceed elsewhere, and a trace per such point would exceed
what the warp may hold. A WAIT or CONTINUE whose handle differs across lanes
(a query initialized on both sides of a divergent branch) runs once per
distinct handle.

The verdicts: `IGNORE` drops the candidate and resumes the walk above it;
`ACCEPT` commits it (an intersection candidate at the shader's `t`, when nearer
than the committed hit) and resumes; `TERMINATE` commits it and ends the ray; and
`DONE`, on an any-hit or intersection candidate, ends the ray **without**
committing it (`VX_RT_CB_ABORT`, `rayQueryTerminateEXT`): the terminal record is
the hit committed so far. On a closest-hit or miss yield `DONE` means the shader
has finished.

> A trap-style dispatcher (`VX_RT_CALLBACK_ENTRY` + `vx_mret`) also exists in the
> ISA header for a future DXR `traceRays`+SBT pipeline with recursion; it shares
> the CB_RET encoding. The **shipping ray-query path is the inline loop above** —
> the RTL traversal core has no trap machinery.

![RTU trace lifecycle](../assets/img/rtu_trace_lifecycle.svg)

---

## 3. The hit-window ABI

The window is a per-`(warp, lane)` file of 32-bit named slots
(`VX_RT_SLOT_COUNT = 32`, [`VX_types.toml`](../../VX_types.toml) `[rtu_slots]` is
the source of truth). The layout is **contiguity-ordered**: the RTU moves ray
state as base+count bursts, so each span's members must abut.

| slots | span | direction |
|---|---|---|
| 0..2 / 3..5 / 6 / 7 | ray `origin` / `dir` / `t_min` / `t_max` | streamed *in* at trace (not stored) |
| 8 / 9 | ray `flags` / `cull_mask` | warp-uniform, ride the arm doorbell |
| 10..16 | hit `t`, bary `u`,`v`, `primitive_id`, `instance_id`, `geometry_index`, `instance_custom` | RTU writes |
| 17..22 | object-space ray `origin`/`dir` (staged on an AHS/IS yield) | RTU writes |
| 23 / 24 / 25 | candidate `cb_type` / `sbt_idx` / `cb_handle` | RTU writes |
| 26 | **STATUS** (`VX_RT_STS_*`) | RTU writes **last** |
| 27 (+28 on RV64) / 29 | payload pointer (low / high word) / user `hitAttribute` | RTU writes (payload with every record; attr on commit) |

**STATUS is deliberately last.** A parked WAIT completes on the address-match
write to slot 26, so every other result word must already be in the window when
it lands — moving STATUS earlier would race the warp against its own hit metadata.

Status codes ([`rtu_status`](../../VX_types.toml)): terminal `DONE_HIT`(0) /
`DONE_MISS`(1) end the lane's loop; `YIELD_ANYHIT`(2) / `YIELD_PROC`(3) keep it
proceeding. Ray flags mirror `SpvRayFlags*` (opaque / no-
opaque / terminate-on-first-hit / skip-closest-hit / cull-back / cull-front /
cull-opaque / cull-no-opaque / skip-triangles / skip-aabbs / enable-CHS /
enable-MISS). Callback actions: `IGNORE`(0) / `ACCEPT`(1) / `TERMINATE`(2) /
`DONE`·`ABORT`(3).

The `HIT_GEOMETRY_INDEX` word carries the geometry index in bits 0..27 and four
flags ([`rtu_hit_bits`](../../VX_types.toml)): `BACK_FACING` (31); on a terminal
record `COMMITTED_CB` (30, the hit was accepted by a shader verdict rather than
committed by the RTU as an opaque triangle) and `COMMITTED_PROC` (29, it is a
procedural primitive at the shader's `t`); on a candidate `OPAQUE` (28, the
candidate is opaque after the geometry, instance and ray overrides — a procedural
box, which still runs its intersection shader but skips any-hit). A procedural
leaf is opacity-classified like a triangle: `CULL_OPAQUE` / `CULL_NO_OPAQUE` and
`SKIP_AABBS` drop it before it yields.

`vx_rt_wait` marshals the window into `vx_hit_t` field-by-field (via a GETWF FP
read for `t`/`u`/`v` and a GETW GP read for the four ids), each chained on the
status word so the read issues only after the terminal staged the hit — the
scoreboard dependency *is* the completion fence. The `vx_hit_t` field order is
intentionally **not** the slot order, so the window is never bulk-copied; static
asserts pin both layouts.

### 3.1 Per-dispatch DCRs (0x0A0–0x0A8)

Programmed host-side by `vortex::raytrace::program()`
([`raytrace.h`](../../sw/runtime/include/raytrace.h)); the per-ray ISA carries no
texture-style state:

| addr | name | meaning |
|---|---|---|
| 0x0A0 | `RTU_CONFIG` | `scene_kind[3:0]` \| `bvh_width[7:4]` \| `cull_defaults[15:8]` |
| 0x0A1/0x0A2 | `RTU_TLAS_ROOT_LO/HI` | resident TLAS root address |
| 0x0A3/0x0A4 | `RTU_CB_ENTRY_LO/HI` | callback-dispatcher entry (trap-path builds only) |
| 0x0A5 | `RTU_REFORM_THRESH` | reformation batching threshold |
| 0x0A6 | `RTU_STATS_RESET` | perf-counter reset strobe |
| 0x0A7/0x0A8 | `RTU_SPILL_BASE_LO/HI` | the lazy-eviction spill region, one record per `{core, handle}` (§4.2), allocated by the runtime at device open |

The **per-trace** scene pointer rides the arm doorbell (lane-packed via an
implicit `vx_wgather`: lane1 = scene, lane2 = payload, lane3 = flags\|cull), and
the walker reads the scene *root* from the scene-buffer header, so the traversal
core does not depend on the TLAS-root DCR — those DCRs serve the runtime and the
SimX/trap-dispatcher paths.

---

## 4. Traversal microarchitecture (`VX_rtu_core` + `VX_rtu_scheduler`)

One socket `VX_rtu_core` serves `CORES_PER_RTU = SOCKET_SIZE / NUM_RTU_CORES`
cores. It is the sole writer of the hit window and owns three structures.

### 4.1 Staging — the incoming-ray home

One entry per `{src, handle}`: D for each warp of every core this RTU serves. An arm and its RAY beats land
**unconditionally** (the entry is free by construction), which is what keeps
`arm_ready` a constant 1; each beat carries its index, so the arm and the beats
may arrive in either order. The staging RAM (16 rows per entry: 8 ray beats,
then a TRACE.PL's config beats) is the *single* home of a ray; on ASIC, and on
FPGA once the ray rows reach 1,024 words, the ray beats and the config beats
sit in two RAMs, each only as deep as its beats. A traversal slot holds a **pointer** to its entry, never a copy,
and a record's object-ray and `t_max` words are read straight back from these
rows at write-back. Two cores' or two warps' bursts may interleave freely on the
shared bus without corrupting each other. An entry is released when its
terminal record has been consumed: written to a WAIT already parked on it, or
consumed later (a CONSUME, or the arm that reuses the handle).

The socket bus ([`VX_rtu_bus_if.sv`](../../hw/rtl/rtu/VX_rtu_bus_if.sv)) has three
channels, sized so none can head-of-line-block another: **arm** (warp-uniform ray
half + identity + handle; always taken), **req** (RAY beats, the CONTINUE and the
WAIT — everything the RTU is *waiting for*, so it is always ready and never
stalls, and one unit's beats stay in order), and **win** (one masked slot write
per beat carrying the record's handle, STATUS last). The arbiter
([`VX_rtu_bus_arb.sv`](../../hw/rtl/rtu/VX_rtu_bus_arb.sv)) binds cores to RTUs
**statically** in contiguous groups: a dynamic binding could send a warp's TRACE
to one RTU and its later CONTINUE to another, orphaning the parked traversal.

### 4.2 The slot pool and fill engine

`RTU_NUM_SLOTS` traversals run concurrently, P per core served (one by
default); a slot owns `NUM_LANES` scheduler contexts
(`NUM_CTX = NUM_SLOTS × NUM_LANES`).
The **fill engine** claims a free slot of the trace's core for a fully-staged ray
and streams the per-lane rays into the scheduler's ray store lane by lane, each
with its config (the arm's, or the lane's own for a TRACE.PL) into the
per-context config RAM — *each lane's ray-store write is that lane's launch*, so
early lanes start traversing while later lanes are still streaming in. A slot is
a small descriptor (staging pointer, warp id, handle, the warp-uniform payload, a
record-walk FSM). The fill pick over the staging entries is registered: a launch
takes the lowest ready entry the encoder chose the cycle before, if it is still
ready, with its core and handle taken from the entry index, and each core's
lowest free slot is picked beside it. The notice pick (SPILLED / FLUSHED) is
registered the same way.

**The reservation rule.** A warp may hold D open traces (`TRACE_DEPTH`), and
its traces can claim min(D, P) of its core's slots. A staged trace whose warp
already holds k slots may claim one only while its core has at least
min(D, P) − k free, which keeps traces without nesting to one traversal per
core — the configuration that measures fastest. The slots are the only shared
resource a trace waits for: the staging entries are per warp (§2.2).

**Lazy eviction.** A slot is not held for a trace that waits on its warp: with
one slot per core, a nested trace (a ray query inside an any-hit or
intersection decision, or open queries side by side) finds the slot holding its
warp's parked trace, and a workgroup barrier with traces open across it leaves
the slots to warps waiting on warps that cannot trace. A parked trace (record
held, candidate awaiting its CONTINUE, terminal delivered) keeps its slot; only when a staged trace of a core is held
back while *every* occupied slot of that core holds a parked trace -- none is
traversing, filling, writing its record or resuming, so none frees a slot by
itself -- is the lowest such trace evicted. The core sends a
SPILLED notice, writes the slot's 24 rows (`VX_RT_SPILL_ROWS`: hit and candidate
spans, SBT, bound hitAttribute, object ray, candidate key, lane flags) to the
trace's spill record through the RTCache, and frees the slot once the unit has
acknowledged the notice (behind every CONTINUE it had already sent, so none can
reach a spilled trace; one that reached the trace in time calls the eviction
off). The spill region is allocated by the runtime at device open
(`VX_DCR_RTU_SPILL_BASE_LO/HI`, one record per `{core, handle}`). A WAIT that
needs the record, or the unit's RESTORE for a CONTINUE it holds, brings the
trace back under the same rule: the fill engine reloads its rays from staging
without starting them, its rows come back from memory, each candidate lane's
walk state reloads, and the trace parks as it was, pinned until served.

**Leaked traces.** A warp that starts a new program with a trace still open (a
lane left without reading its terminal) flushes it: a FLUSH beat per open
handle; the core lets the trace go as soon as nothing of it is in flight, with
no record written, and answers FLUSHED; the warp traces again once all are back.

### 4.3 The context-pool scheduler

[`VX_rtu_scheduler.sv`](../../hw/rtl/rtu/VX_rtu_scheduler.sv) is one walker for
both scene formats — the CW-BVH walk (`RTU_BVH_WIDTH > 0`) and the flat triangle-
list walk (`WIDTH = 0`, a degenerate one-leaf scene through the same loops). Its
core idea: **per-context state is an address, not a mux.** All of it lives in a
context-indexed RAM (the *context store*; distributed RAM below 64 contexts,
where a block RAM would leave most of its words unused, block RAM above), walked
by a three-stage pipeline:

- **SELECT** — a round-robin arbiter picks a ready context (one whose wake bit is
  set) and issues every context-indexed RAM read for it. The arbiter actually
  runs one cycle *ahead*, on the next-cycle wake vector, and its grant is
  registered — so every context-indexed RAM's address pins are driven from
  flops, with round-robin order and pipeline latency unchanged. Selection is
  slot-major: a registered round-robin slot pick, made the cycle before among
  the slots that will still hold a ready context, chooses which slot's
  `NUM_LANES` contexts the arbiter sees, so the arbiter is one slot wide; a
  context woken in another slot is seen a cycle later. Wake events fold
  into that vector: the long-latency ones (memory response, tri/xform/reciprocal
  results, a ray landing) join combinationally, while the two deep sources — an
  EXEC self-wake and a box-collection completion — are registered first.
- **ALIGN** — capture the RAM outputs into the stage snapshot; precompute the
  absolute structure address. The snapshot also samples the context's box-
  collector head (proc-hit flag, nearest `t`, entry count), so EXEC reads
  registers instead of re-muxing the collector file through the context word.
- **EXEC** — byte-align and decode the fetched line image, advance the context
  FSM (~30 states: setup → header → node fetch → box feed/collect → stack push/pop
  → leaf triangle/instance/proc loops → done), drive the PEs and the memory port,
  and write the whole context word back.

The stages overlap across **different** contexts, so the walker retires one micro-
step per cycle. A context's wake bit is cleared at SELECT and can only be re-armed
by its own EXEC or by the one event it parked on, so a context never occupies two
stages at once and every RAM is a plain write-first RAM with no bypass network.
Contexts talk to the shared units through **events** tagged with the context id: a
memory response, a box/tri/xform/reciprocal result, or a ray landing at launch
sets the target's wake bit (and writes any data into a context-indexed result
RAM). A structural conflict (memory port busy, full queue) simply re-arms the wake
bit and retries — there is **no stall network**.

Two work products leave the scheduler:

- **The commit engine** serializes hit commits and candidate stagings into the
  *window store* (a `{slot, word}` row RAM, one field-row across all lanes per
  word), one row per cycle.
- **The barrier walker** runs the per-slot whole-record operations one row at a
  time: *finalise* (stage CHS on hit lanes / zeroed attributes on MISS lanes when
  those shaders are enabled) and *resume* (commit accepted candidates, merge the
  returned `hitAttribute`).

Robustness details worth naming: a short-stack of depth `RTU_STACK_DEPTH` bounds
per-context node stack RAM, and an overflow never loses a hit. The walk visits
nodes in rank-path order (each level's child rank in the t-sorted list, an
instance's index in its leaf); a child that does not fit is dropped and the walk
records it, then only descends until it would pop, and instead **restarts** from
the root along the dropped child's rank path, held in a small per-context path
RAM. Everything before that child has been visited, a tightened `best_t` only
culls a suffix of a node's sorted children (so ranks stay valid), and each
restart starts strictly further along, so the walk is exact and terminates on
any tree up to 63 levels deep. A deep tree costs restarts, not hits.

**Pruning against the held candidate.** A walk offers the first candidate above
its floor in `(t, key)` order, so it cannot hand back the candidate it holds
until it has seen every box that might hold one that comes first; bounding the
box tests by the committed hit alone made it visit everything up to `t_max`
first (work per ray growing with the depth of the scene along the ray, e.g.
`dEQP-VK.ray_query.stress`). A node's child boxes are therefore tested against
`min(best_t, Y)`, `Y >= yld_t + S`: the held candidate's `t` raised by a slack
`S`, the larger of `2^-12·yld_t` and 16x the box test's absolute rounding
(`2^(box_s − 271)`, `box_s` the largest `max(E(origin), E(ro)) + E(inv_d)` over
the axes with a real reciprocal, taken per node in `CS_DISPATCH`). Without the
slack a nearer candidate whose computed box entry rounds past the held one
would be pruned, then fall below the floor once the held one is decided. `Y` is
formed on the bit pattern (exact, always normal) in ALIGN (`box_tmax_q`), bit
for bit as SimX `box_cull_t`. An unheld or stale `yld_t` is never nearer than
`best_t`, and every resume walks again from the root with no candidate held, so
a box pruned for a candidate the shader turns down is visited by the walk after
it. The bound only tightens within a walk, so the restart's rank paths stay
valid. Known-bad controls: `VX_DBG_RTU_NO_PRUNE`, `VX_DBG_RTU_NAIVE_PRUNE`
(a resumed walk keeps the decided candidate as its bound), and
`VX_DBG_RTU_NO_PRUNE_RTL` (the RTL alone; the
`model_parity-rt_prune` counters must then disagree).

A 16-entry
box collector insertion-sorts a node's child hits t-ascending so descent is
nearest-first. The insertion slot is decoded from the **admit thermometer**: the
collected list is sorted and its count mask is a prefix, so the "entries at or
below the incoming `t`" bits are a prefix of ones and the insertion slot is the
first zero — a neighbouring-bit decode, with no popcount and no index compare on
the ordering-write path. The collector row itself is pre-selected a cycle early
from the tag the box PE presents one stage ahead of its result
(`tag_out_pre`), so the row mux never lands on the result cycle.

### 4.4 The geometry PEs

All FP32, all fixed-latency. The FMAs, divides and compares reuse the ISA FPU's
cores (`VX_fma_unit`, `VX_fdiv_unit`, `VX_fncp_unit`); `VX_CFG_RTU_USE_DSP` maps
them onto the hardened vendor FP IP on FPGA synthesis (soft cores in sim/ASIC,
subnormals flushed either way), and `VX_CFG_FMA_LATENCY` /
`VX_CFG_RTU_FDIV_LATENCY` track the active backend — the barrel scheduler hides
whatever depth results:

- **`VX_rtu_box_pe`** — pipelined ray/AABB slab test, one child box per cycle,
  emitting `{hit, t_near}`. Mirrors SimX `box_rel` + `ray_box` bit for bit:
  corners relative to the ray, `q·2^exp + (origin − ro)` (the product exact),
  slabs `rel·inv_d`, culled against the ray interval `[t_min, t_max]`. For a
  node's children `t_max` is the **pruning bound**: the committed hit, or the
  held candidate's `t` plus a rounding slack when that is nearer (below); for a
  procedural AABB it is the committed hit. `inv_d` is `FLT_MAX` for a zero direction
  component, so no slab is ever `0·inf`. Also handles raw/procedural boxes
  (`origin = +0`).
- **`VX_rtu_tri_pe`** — pipelined watertight triangle test (Woop, Benthin, Wald,
  JCGT 2013), all F32: shear, edge functions as rounded products and a rounded
  difference (so a shared edge evaluates to exactly negated weights in its two
  triangles), `det = (w0 + w1) + w2`, `T` as an FMA chain, one `1/det` scaling
  `t`, `u`, `v`. Accepts `t_min < t < t_max` (Vulkan's open triangle interval),
  with `t_max` the committed hit, one triangle per cycle, emitting
  `{hit, t, u, v, back_facing}`; bit-exact against SimX `ray_triangle`.
- **`VX_rtu_xform`** — TLAS world→object transform. The instance record holds
  the world→object matrix, so no inverse is taken; each object-ray component is
  three dependent FMAs (`fma(z, m2, fma(y, m1, fma(x, m0, t)))`, the direction
  seeded with `x·m0`), 18 FMA units, `3·FMA` deep. Always built:
  the CW-BVH walker descends `LEAF_INST` natively; only the flat walker's
  (`WIDTH = 0`) instancing loop is gated by `VX_CFG_RTU_TLAS_ENABLE`.
- **`VX_rtu_recip`** — F32 reciprocal for `inv_d`, either a portable LUT+Newton
  `VX_fdiv_unit` (0 DSP, default; `VX_CFG_RTU_FDIV_LATENCY` deep) or a BRAM-seed
  + DSP Newton-Raphson variant (`VX_CFG_RTU_RECIP_DSP_SEED`, ~9e-8 error, trades
  ~2K LUT onto idle BRAM/DSP; 9 stages, each 32 × 32 product registered in the
  DSP before its `2 − p` step). The toml selects the DSP seed on every Vivado
  build (the products and the U55C gate DUTs) and the LUT form elsewhere.

### 4.5 The record write-back

When a slot's traversal finishes (terminal) or parks with a candidate, its record
is ready. It is written at once if its warp holds no other open trace and the
window's last record was its own trace's, or if a WAIT has asked for it;
otherwise it is **held** in its slot until a WAIT names it — the window holds
one record per warp, and writing it early could overwrite a record of another
of the warp's traces the shader has not read, or is still reading after the
WAIT that delivered it. The descriptor
FSM walks the window store one word per step and emits a masked window write per
word: the hit/candidate spans from the window-store rows, the object-ray and
`t_max` words from the staging RAM, the flags from hot flops. STATUS goes out
last — its arrival is what completes the warp's parked WAIT. A terminal written
to a parked WAIT releases the trace when that WAIT's lanes are the last of the
trace to read their terminal status (the WAIT says so); one written ahead of its
WAIT, or read by only some of the trace's lanes, stays **delivered** in its
slot, so it can be written again (REFETCH) for a later WAIT. A candidate keeps the slot live for the CONTINUE.

---

## 5. Memory interface — the RTCache

Per socket, a write-through `VX_cache_cluster` (`WRITE_ENABLE = 1`, no
write-back, no write-allocate: its only writes are eviction spill rows, tagged
above the contexts' tags; the AS itself is immutable within a dispatch): 8 KB, 1 bank, 2 ways, 16
MSHRs by default, `VX_CFG_NUM_RTCACHES = max(1, ⌈NUM_RTU_CORES/4⌉)` instances.
The traversal core issues **one line read per context per fetch**, tagged with the
context id; a CW-BVH4 node is exactly one 64-byte cache line, so a node fetch is a
single aligned read and the outstanding count is bounded by the RTCache's own
MSHRs (`RTU_MERGE_DEPTH = 0` — this core does not merge duplicate node fetches; a
build that set it > 0 is rejected by a static assert). Nodes/leaves are packed at
arbitrary byte offsets, so a structure may straddle lines; the scheduler fetches
`RTU_NODE_LINES` lines and byte-aligns the assembled image before decode. Port 0
carries the DCR-triggered **flush** path (`VX_dcr_flush`) for AS re-uploads. Miss
traffic merges into the socket's memory arbiter alongside icache/dcache/tcache.

---

## 6. Acceleration structure — CW-BVH

A **compressed-wide BVH** of width 4 or 6, byte-layout shared host↔device
([`rtu_cfg.h`](../../sw/common/rtu_cfg.h) ↔
[`VX_rtu_pkg.sv`](../../hw/rtl/rtu/VX_rtu_pkg.sv), byte-for-byte):

- **Internal node** (CW-BVH4 = 64 B = one line; CW-BVH6 = 96 B): `kind`+child-count
  word, a common `origin[3]` (fp32) and per-axis `exp[3]` (int8) quantization
  frame, `W` child-offset words (bit 31 = leaf flag), and `W×3` int8 quantized
  child min/max corners.
- **Leaves** hold ONE triangle (16 B header + 40 B triangle record: `v0`,`v1`,`v2`,
  flags). One tri per leaf makes `gl_PrimitiveID = prim_base + index` exact under
  SAH partitioning; multi-tri leaves need a primitive-ID remap field (a documented
  format follow-up). Leaf kinds: `LEAF_TRI`, `LEAF_INST` (a TLAS instance record —
  3×4 affine + the BLAS's device address (bits 47..32 in the cull word's top
  half) + custom/instance id + cull mask + `VkGeometryInstanceFlagBits`; a BLAS
  is a scene of its own, its root at `RTU_BVH_BLAS_ROOT_OFF`),
  `LEAF_PROC` (a procedural AABB → intersection-shader yield).
- **Per-triangle flags** carry OPAQUE / PROCEDURAL bits and an SBT index; the
  walker's classifier composes them with ray flags and instance flags (force-
  opaque/no-opaque, face-cull-disable, flip-facing) to decide commit vs any-hit/
  IS yield vs cull.

**Host builder:** `vortex::raytrace::BvhBuilder` / `build_bvh_scene` /
`build_tlas_scene` ([`raytrace.h`](../../sw/runtime/include/raytrace.h)) — top-down
binned-SAH partitioning into a real internal-node tree with quantized child AABBs,
two-level TLAS→BLAS with instance transforms; `relocate_tlas_scene` binds a
TLAS image's records to the device address it is loaded at. Scenes are capped
at `RTU_BVH_MAX_SCENE_BYTES = 16 KB` (the per-lane pre-fetch budget). The Vulkan
driver encodes this layout on the device when a `VkAccelerationStructure` is
built (`as_k`, [`gfx_as_k.h`](../../sw/gfx/gfx_as_k.h)), into the driver region
of the structure's own memory, and a launch traces it where it lives.

---

## 7. Parallelism and scaling

| axis | mechanism | knob |
|---|---|---|
| concurrent traces | slot pool: `NUM_SLOTS` traversals, P per core; a trace claims a slot while `free ≥ min(D, P) − k`; a quiet partition evicts a parked trace | `VX_CFG_RTU_NUM_SLOTS` (= `SOCKET_SIZE / NUM_RTU_CORES`, one per core) |
| traces per warp | D staging entries of the warp's own | `VX_CFG_RTU_TRACE_DEPTH` (D = 4) |
| lanes per trace | context per thread of the traced warp | `NUM_CTX = NUM_SLOTS × NUM_THREADS` |
| barrel depth | contexts hide memory/PE latency in the 3-stage walker | `VX_CFG_RTU_NUM_CTX` |
| cores per RTU | static `VX_rtu_bus_arb` binding | `VX_CFG_SOCKET_SIZE / VX_CFG_NUM_RTU_CORES` |
| traversal cores | independent `VX_rtu_core` engines per socket | `VX_CFG_NUM_RTU_CORES` (= `⌈SOCKET_SIZE/4⌉`) |
| node bandwidth | RTCache banks × instances | `VX_CFG_RTCACHE_NUM_BANKS`, `NUM_RTCACHES` |
| BVH width | 4-ary vs 6-ary descent | `VX_CFG_RTU_BVH_WIDTH` |

**Structural properties.** The walker is *latency-hiding by construction*: a
context that parks on a fetch clears its wake bit and yields the pipeline to any
of the other `NUM_CTX` contexts, so memory latency never idles the datapath as
long as enough rays are resident. Every serialization point is a knob (slots,
contexts, cores, cache banks), and the ray-delivery path is deadlock-free by the
three-channel bus split rather than by any global gate. Different warps' traces
interleave freely — traversal is side-effect-free until the record write-back, and
that write is per-`{warp}` addressed, so nothing depends on cross-trace order.

The engine services **many warps concurrently**, and a warp may hold up to D
traces at once: an async batch issued before any wait, a nested trace (a ray
query inside an any-hit or intersection decision, or a closest-hit that traces
again), or several ray queries open side by side. Lazy eviction (§4.2) keeps
every such pattern deadlock-free; a shader that could hold more than D
open at once is refused by the driver (`VX_CAPS_RTU_TRACE_DEPTH`).

---

## 8. SimX model and performance counters

[`sim/simx/rtu/`](../../sim/simx/rtu/) mirrors the RTL shape:

- **`rtu_unit.cpp`** — the per-core PE: TRACE/WAIT window ABI, macro-op → uop
  generation, the trace handles and their claim by the TRACE's CFG uop (the uop
  holds the SFU input until its warp has a free entry, which only that warp's
  parked WAITs or a flush free), and the WAIT protocol against a one-record-per-warp window — the same
  admission and delivery rules as the RTL.
- **`rtu_core.cpp`** — the traversal model: staging per `{src, handle}`, P slots
  per core under the reservation rule, lazy eviction, contexts owned by their
  slot, the fill engine's lane-by-lane launch, held / delivered records, the slot-major front
  end, multi-AS / TLAS with instance transforms, the object-ray slots, all four
  candidate types (AHS / IS / CHS / MISS) with same-trace reformation by
  `sbt_idx`, and real `MemReq`/`MemRsp` RTCache traffic for cycle parity.
- **`rtu_walker.cpp` / `rtu_isect.cpp` / `rtu_classifier.cpp`** — the CW-BVH/flat
  walk under a demand-fetch replay model (a read of a line the context does not
  hold unwinds the walk; the sequence of misses *is* the hardware's node-fetch
  sequence), the ray/AABB + triangle math (shared FP helpers with the host
  reference), and the stateless hit-policy classifier (ray flags × per-triangle
  opacity × instance flags).
- **`rtu_memory.cpp`** — the node-fetch engine: round-robin context select, one
  MSHR entry and exactly one load per fetch. Duplicate fetches are not coalesced
  (a static assert refuses `RTU_MERGE_DEPTH != 0`, matching the RTL's).

SimX's exploration counters (context occupancy, fetch merging, walker cycle
accounting) stay in `PerfStats` and the `VX_RTU_STATS=1` teardown dump; the
architectural set below is what both models expose.

### 8.1 Performance counters (MPM class 15)

`--perf=15` (`VORTEX_PROFILING=15`, or `vx_device_mpm_query` with
`VX_DCR_MPM_CLASS_RTU`) reads the RTU counters on every driver. They are
**socket-scoped**: a socket sums its RTU cores and hands the result to each of its
cores' CSR file, so every core of a socket reads the same values. The runtime
queries one core per socket, prints a per-socket line when there is more than one
socket, and always prints the device total.

The set is kept to quantities every BVH ray-tracing unit has, whatever its
internal organization, so the counters stay meaningful as the RTU evolves.
Microarchitecture-specific measures (slots, short-stack restarts, front-end steps)
are left to `PerfStats`, except the four lazy-eviction and multi-trace counters,
which a test or a tuning run reads to see that eviction happened; the class's
CSR window (B03–B1F) leaves room for future counters.

| CSR | Counter | Definition |
|---|---|---|
| B03 | `RTU_RAYS` | rays traced: the active lanes of the trace instructions |
| B04 | `RTU_HITS` | rays whose final result is a hit (misses = rays − hits) |
| B05 | `RTU_BOX_TESTS` | ray/box intersection tests (node children and procedural boxes) |
| B06 | `RTU_TRI_TESTS` | ray/triangle intersection tests |
| B07 | `RTU_CALLBACKS` | any-hit and intersection candidates returned to the shader (one per ray per candidate) |
| B08 | `RTU_BUSY` | cycles with at least one ray in flight |
| B09 | `RTCACHE_READS` | RTU memory requests (RTCache reads) |
| B0A | `RTCACHE_MISS_R` | RTCache read misses |
| B0B | `RTU_EVICTS` | parked traces spilled to their record to make room (§4.2) |
| B0C | `RTU_RESTORES` | spilled traces brought back for their WAIT or CONTINUE |
| B0D | `RTU_REFETCHES` | records written again for a later WAIT, from the slot or after a spill |
| B0E | `RTU_LEAKS` | open traces flushed when their warp started over |

Box and triangle tests include the re-descents of restarted walks: SimX runs the
same `VX_CFG_RTU_STACK_DEPTH` short stack and trail restart as the RTL, so both
models do the same intersection work. Invariants: `RTU_HITS ≤ RTU_RAYS`,
`RTU_BUSY ≤ cycles`.

The runtime prints the four eviction counters on the device-total line as
`evictions=…, restores=…, refetches=…, leaks=…`.

The `model_parity-rt_raycast` case requires rays, hits, box tests, triangle tests
and callbacks to match SimX exactly. `RTU_BUSY` and the RTCache counters are
timing and memory-system measures and are not gated: SimX keeps a ray's fetched
lines where the RTL refetches per structure access.

The runtime also derives the hit rate, box and triangle tests per ray, memory
requests per ray, RTU utilization and the RTCache hit rate. In RTL the counters
exist only in `PERF_ENABLE` builds.

---

## 9. Configuration

| knob | default | meaning |
|---|---|---|
| `VX_CFG_EXT_RTU_ENABLE` | false | build the RTU at all |
| `VX_CFG_NUM_RTU_CORES` | `⌈SOCKET_SIZE/4⌉` | traversal cores per socket |
| `VX_CFG_RTU_BVH_WIDTH` | 4 | 0 = flat list, 4 = CW-BVH4, 6 = CW-BVH6 |
| `VX_CFG_RTU_NUM_SLOTS` | `SOCKET_SIZE / NUM_RTU_CORES` | traversal slots, one per core served |
| `VX_CFG_RTU_TRACE_DEPTH` | 4 | open traces a warp may hold (its own staging entries) |
| `VX_CFG_RTU_NUM_CTX` | `NUM_SLOTS × NUM_THREADS` | traversal contexts (derived) |
| `VX_CFG_RTU_STACK_DEPTH` | 16 | short-stack depth per context |
| `VX_CFG_RTU_MERGE_DEPTH` | 0 | node-fetch MSHR merge — **unimplemented**: any non-zero value fails elaboration (RTL and SimX static asserts) |
| `VX_CFG_NUM_RTU_BLOCKS` | 2 | RTCache input lanes per core in the SimX crossbar; the RTL core drives one request port |
| `VX_CFG_RTU_TLAS_ENABLE` | false | flat-walker (`WIDTH = 0`) instancing/TLAS path — the CW-BVH walker descends `LEAF_INST` natively |
| `VX_CFG_RTU_USE_DSP` | FPGA synth 1, sim/ASIC 0 | geometry-PE FMA/FDIV on hardened vendor FP IP (mirrors `VX_CFG_FPU_USE_DSP`) |
| `VX_CFG_RTU_RECIP_DSP_SEED` | Vivado 1, else 0 | `inv_d` reciprocal backend (0 = LUT-NR, 1 = BRAM-seed + DSP) |
| `VX_CFG_RTU_FDIV_LATENCY` | vendor 28 / altera 15 / soft 17 | RTU divide depth (backend-keyed) |
| `VX_CFG_RTCACHE_SIZE / NUM_BANKS / NUM_WAYS / MSHR_SIZE` | 8 KB / 1 / 2 / 16 | RTCache geometry |
| `VX_CFG_NUM_RTCACHES` | `max(1, ⌈NUM_RTU_CORES/4⌉)` | RTCache instances per socket |

The RTL is XLEN-clean and builds at any warp count (a handle's warp is the
handle mod `NUM_WARPS`). Static asserts require `NUM_SFU_LANES == NUM_THREADS`
(the window is read a whole warp at once) and, where the ALU is narrower than
the warp, `NUM_ALU_LANES` a multiple of 4: the arm's configuration is packed by
`vx_wgather`, which gathers within groups of 4 lanes. A slot owning its contexts (`NUM_SLOTS` and `NUM_CTX` both
derived) is enforced by static assert — they used to be free knobs, and the
"extra idle contexts" configuration that allowed was a machine the core is not.

---

## 10. State of the implementation

Grades: ✅ done · ⚠️ partial · ❌ pending.

| Area | State | Note |
|---|:--:|---|
| Flat + CW-BVH4/6 traversal, context pool, short stack + restart | ✅ | RTL + SimX |
| Box PE (quantized + raw/proc), triangle PE, reciprocal | ✅ | reuse ISA FMA/divide |
| TLAS + instance `VX_rtu_xform` (FMA-only) | ✅ | `VX_CFG_RTU_TLAS_ENABLE` |
| Candidate-return proceed loop (WAIT/CONTINUE), inline — no trap | ✅ | AHS / IS(proc) / CHS / MISS / SBT |
| Per-triangle AHS classifier in the CW-BVH walker | ✅ | opacity/face-cull/force-opaque, terminate-on-first-hit |
| Read-only hit window (RTU sole writer; no `SETW`; overlap with graphics removed) | ✅ | window is the RTU's alone |
| Multi-warp concurrent traversal (`NUM_SLOTS` traces) | ✅ | P slots per core, reservation rule, lazy eviction |
| Per-lane ray configuration (TRACE.PL) | ✅ | RTL + SimX (`rt_perlane`); driver picks it by divergence |
| Several traces per warp (async batch, nesting, interleaved queries) | ✅ | RTL + SimX (`rt_nested`, `rt_smoke_async_batch`, `rt_smoke_recursive`) |
| Reformation — single-group, divergent-SBT multi-group, multi-warp | ✅ | RTL + SimX (partial candidate batches; finished lanes report terminal) |
| Record provenance (`COMMITTED_CB`/`_PROC`), candidate opacity, `ABORT`, `SKIP_AABBS` | ✅ | RTL + SimX (`rt_smoke_abort`, `rt_smoke_proc_flags`) |
| Host CW-BVH / TLAS builder | ✅ | `vortex::raytrace` |
| **AS + module residency** | ❌ | BVH rebuilt per dispatch (driver) |

**Tests:** [`tests/raytracing/`](../../tests/raytracing/) run on both simx and
rtlsim and are the RTU regression gate; `model_parity` covers `rt_raycast`,
`rt_smoke_abort`, `rt_smoke_proc_flags`, `rt_perlane`, `rt_nested` and
`rt_smoke_async_batch`. `rt_smoke_ahs_bvh` (a non-opaque triangle in a CW-BVH4
leaf, IGNORE → MISS) is the CW-BVH any-hit gate; `rt_raycast` and
`rt_bvh_multinode` (full framebuffer + 36-node BVH, one trace/warp) run on
rtlsim. The Vulkan ray-query tests (`tests/vulkan/rtquery*`) run the *query* on
the RTU but set `STRICT=0` because the lavapipe **AS-build** shaders fall back to
llvmpipe — a driver gap, not an RTU gap.

---

## 11. Remaining work

Full `dEQP-VK.ray_query.*` conformance (ray queries inside graphics/compute
shaders) depends on: (a) AS + module residency (stop the per-dispatch rebuild) and
plumbing the resident AS pointer into a fragment shader's arg block; and (b) fixing
the `rtquery` llvmpipe fallback so RT runs under `STRICT=1`. `dEQP-VK.ray_tracing_pipeline.*`
(traceRays + SBT, recursion) is a larger, separate track.

**Superseded / rejected directions** (recorded to avoid revival): RTU ISA v1
(funct3=5 windowed-quad, retired for the v2 window ABI); a shader-writable window
(`SETW`) and slot-indexed read (`GETWS`) — replaced by the operand-carried
CONTINUE and the read-only window; SIMT-software traversal on the cores (replaced
by the FF RTU); a dedicated per-context stack SRAM instead of the short-stack +
restart; and free-standing `NUM_SLOTS`/`NUM_CTX` knobs (now derived — a slot owns
its contexts).
