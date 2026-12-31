# Ray-Tracing Unit (RTU) — Design

**Scope:** the hardware ray-tracing unit: the `vx_rt_*` instructions and their
hit-window ABI, the per-core front end, the socket traversal core, the RTCache,
the CW-BVH acceleration-structure format, and the SimX model. Covers the RTL
([`hw/rtl/rtu/`](../../hw/rtl/rtu/), the SFU hookup in
[`VX_sfu_unit.sv`](../../hw/rtl/core/VX_sfu_unit.sv),
[`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv) and
[`VX_gfx_uops.sv`](../../hw/rtl/core/VX_gfx_uops.sv), the socket wiring in
[`VX_socket.sv`](../../hw/rtl/VX_socket.sv)), SimX
([`sim/simx/rtu/`](../../sim/simx/rtu/)) and the software contract
([`vx_raytrace.h`](../../sw/kernel/include/vx_raytrace.h),
[`rtu_cfg.h`](../../sw/common/rtu_cfg.h),
[`raytrace.h`](../../sw/runtime/include/raytrace.h)). Hubs:
[`graphics_hardware_stack.md`](graphics_hardware_stack.md) (hardware) and
[`graphics_software_stack.md`](graphics_software_stack.md) (software). The
Vulkan ray-query and ray-tracing-pipeline lowering onto these instructions is in
[`vortexpipe_architecture.md`](vortexpipe_architecture.md). Sibling units:
[`rasterizer_architecture.md`](rasterizer_architecture.md),
[`texture_sampler_architecture.md`](texture_sampler_architecture.md),
[`output_merger_architecture.md`](output_merger_architecture.md).

![Vortex RTU: one trace, issue to wait](../assets/img/rtu_microarchitecture.svg)

---

## 1. What does it do, and why does it exist?

The RTU walks a bounding-volume hierarchy (BVH) and intersects rays with boxes
and triangles, beside the SIMT cores. A warp issues a trace, keeps executing
independent instructions, and later reads the result from registers. No
traversal step runs on a SIMT core: a walk is a data-dependent pointer chase
that would serialize divergent lanes, and the RTU instead interleaves many
lanes' walks on one pipeline.

It is a RISC-V extension under `custom1` (opcode `0x2B`), built with
`VX_CFG_EXT_RTU_ENABLE` and advertised as misa extension bit 11
(`VX_ISA_EXT_RTU`).

**Key concepts.**

| Term | Meaning |
|---|---|
| trace | one `vx_rt_wtrace`: a ray per active lane of a warp, named by a **handle** |
| hit window | a per-core RAM of 32 named 32-bit slots per (warp, lane) that the RTU writes and the shader reads |
| record | the slots the RTU writes for one trace step; the window holds one record per warp |
| terminal / candidate | a record that ends the lane's walk (`DONE_HIT`, `DONE_MISS`) or hands a hit to the shader for a decision (`YIELD_ANYHIT`, `YIELD_PROC`) |
| proceed loop | the shader's `vx_rt_wait` / `vx_rt_continue` loop over candidates, the Vulkan `rayQueryProceedEXT` loop |
| staging entry | the RTU-side home of one trace's ray; `TRACE_DEPTH` (D) per warp |
| slot | a traversal in progress; owns one **context** per lane, or with `RTU_CTX_POOL_ENABLE` takes them from a shared pool |
| context | one lane's walk state, an address in context-indexed RAMs |
| CW-BVH | compressed-wide BVH, 4 or 6 children per node, child boxes quantized to 8 bits |
| RTCache | the socket's private cache for BVH reads and spill writes |

---

## 2. How do you use it?

### 2.1 Instructions

All decode to `EX_SFU` / `INST_SFU_RTUW` ([`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv));
the selectors are `RTUW_OP_*` in [`VX_rtu_pkg.sv`](../../hw/rtl/rtu/VX_rtu_pkg.sv);
the intrinsics are in [`vx_raytrace.h`](../../sw/kernel/include/vx_raytrace.h).

| Intrinsic | funct3, funct2 | Operands | Behaviour |
|---|---|---|---|
| `vx_rt_wtrace` (TRACE) | 7, 0 | `rs1` = config packed across lanes 1–3 (scene, payload, flags\|cull); ray in `a0..a7` (`x10..x17`); `rd` = handle | 4-uop burst; non-blocking |
| `vx_rt_wtrace_pl` (TRACE.PL) | 7, 2 (R4) | as TRACE, plus per-lane flags\|cull in `rs2` and scene in `rs3` | used when the configuration is not warp-uniform |
| `vx_rt_wait` (WAIT) | 7, 1 | `rs1` = handle; `rd` = status | blocks the warp until the handle's record is in the window |
| `vx_rt_continue` (CB_RET) | 6, 0 (R4) | `rs1` = action \| handle << 8; `rs2` = `t` (FP); `rs3` = hit attribute | posted; answers the lanes that execute it |
| `vx_rt_get_attr` (GETW) | 6, 3 | first slot in `funct7[6:2]`, count in the `rs2` field | reads `count` integer slots |
| `vx_rt_get_objray` … (GETWF) | 6, 2 | as GETW | reads `count` FP slots into x registers, sign-extended on RV64 |

The window is read-only to the shader. Every value the shader returns (an
intersection's `t` and hit attribute) rides the operands of `vx_rt_continue`.
The FPU is Zfinx, so GETWF and CB_RET read and write x registers like every
other instruction. `funct2` 1 under `funct3` 6 and
`funct2` 3 under `funct3` 7 are reserved and raise an illegal-instruction
exception.

### 2.2 Programming model

```c
uint32_t h   = vx_rt_wtrace(scene, payload, flags, cull, &ray);  // async
/* independent work */
uint32_t sts = vx_rt_wait(h, &hit);
while (vx_rt_sts_is_yield(sts))
    sts = vx_rt_continue(h, decide(&hit), t, attr, &hit);
```

`vx_rt_wait` reads `t`, `u`, `v` with one GETWF and the four ids with one GETW,
each chained on the status register, so the scoreboard dependency is the
completion fence. `vx_hit_t` orders its fields differently from the window;
static asserts pin both layouts so neither is bulk-copied.

| Action (`rtu_cb_actions`) | On an any-hit / intersection candidate |
|---|---|
| `IGNORE` (0) | drop the candidate, resume the walk |
| `ACCEPT` (1) | commit it (an intersection at the shader's `t`, if nearer than the committed hit), resume |
| `TERMINATE` (2) | commit it and end the ray |
| `DONE` / `ABORT` (3) | end the ray without committing it (`rayQueryTerminateEXT`); on a closest-hit or miss yield, the shader has finished |

Rules the shader must follow:
- A warp holds at most D open traces (`VX_CAPS_RTU_TRACE_DEPTH`). A TRACE
  beyond D waits at issue until one of the warp's own traces is consumed.
- Every lane that traced reads its terminal status. A trace no lane consumes
  stays open until the warp starts its next program, which flushes it (counted
  in `RTU_LEAKS`).
- The handle a WAIT or CONTINUE names is read from the first active lane. A
  compiler that may hold different handles across lanes (a query initialized on
  both sides of a branch) issues one WAIT or CONTINUE per distinct handle.

### 2.3 Hit-window layout

Slot ids are in [`VX_types.toml`](../../VX_types.toml) `[rtu_slots]`
(`VX_RT_SLOT_COUNT = 32`). The RTU moves each span as a base+count burst, so
span members are contiguous.

| Slots | Content | Written |
|---|---|---|
| 0–2, 3–5, 6, 7 | ray origin, direction, `t_min`, `t_max` | never stored: streamed into staging by TRACE |
| 8, 9 | ray flags, cull mask | never stored: ride the arm (or TRACE.PL beats) |
| 10–16 | hit `t`, `u`, `v`, primitive id, instance id, geometry index + flags, instance custom index | every record |
| 17–22 | object-space ray origin and direction | candidate records |
| 23, 24, 25 | candidate type (`ANYHIT`/`PROC`/`CHS`/`MISS`), SBT index, handle | candidate records |
| 26 | STATUS (`rtu_status`) | every record, **last** |
| 27 (+28 on RV64) | payload pointer | every record |
| 29 | hit attribute | on commit |

A parked WAIT completes on the write to slot 26, so STATUS goes last: every
other word of the record is in the window when the warp resumes.

Status codes: `DONE_HIT` 0, `DONE_MISS` 1 (end the loop), `YIELD_ANYHIT` 2,
`YIELD_PROC` 3 (stay in the loop), `ERROR` 128. Ray flags (`rtu_flags`) follow
`SpvRayFlags*`, plus `ENABLE_CHS` (0x400) and `ENABLE_MISS` (0x800).

The geometry-index word (`rtu_hit_bits`) holds the index in bits 0–27 and four
flags:

| Bit | Flag | Record | Meaning |
|---|---|---|---|
| 31 | `BACK_FACING` | any | triangle hit on its back face after the instance's flip |
| 30 | `COMMITTED_CB` | terminal | the committed hit was accepted by a shader verdict |
| 29 | `COMMITTED_PROC` | terminal | the committed hit is procedural, at the shader's `t` |
| 28 | `OPAQUE` | candidate | the candidate is opaque after geometry, instance and ray overrides (a procedural box: runs its intersection shader, skips any-hit) |

### 2.4 Device configuration registers

| Address | Name | Read by |
|---|---|---|
| 0x0A7, 0x0A8 | `RTU_SPILL_BASE_LO/HI` | RTL and SimX: base of the spill region, one 24-row record per `{core, handle}` (§3.3). The runtime allocates it and writes these at device open ([`device.cpp`](../../sw/runtime/common/device.cpp)). |
| 0x0A0–0x0A6 | `RTU_CONFIG`, `TLAS_ROOT`, `CB_ENTRY`, `REFORM_THRESH`, `STATS_RESET` | neither model; `vortex::raytrace::program()` writes CONFIG, CB_ENTRY and REFORM_THRESH (§5) |

Everything per trace (scene pointer, flags, cull mask, payload) rides the
instruction. The walker reads the scene root from the scene header.

### 2.5 Acceleration structure (CW-BVH)

The byte layout is shared by host and device:
[`rtu_cfg.h`](../../sw/common/rtu_cfg.h) and
[`VX_rtu_pkg.sv`](../../hw/rtl/rtu/VX_rtu_pkg.sv).

| Record | Size | Content |
|---|---|---|
| scene header | 16 B | root offset, scene kind, node count, leaf count |
| internal node | 64 B (width 4, one cache line), 96 B (width 6) | kind + child count; quantization origin (3 × f32) and per-axis exponent (3 × i8); W child offsets (bit 31 = leaf); W × 3 min and max corners (u8, rounded outward) |
| leaf header | 16 B | kind \| count << 8, geometry index, flags, primitive base |
| triangle | 40 B | `v0`, `v1`, `v2` (f32), flags (OPAQUE, PROCEDURAL, SBT index << 8) |
| instance (`LEAF_INST`) | 64 B | 3×4 world→object matrix; BLAS address (bits 31..0, bits 47..32 in the top half of the cull word); custom index; instance id; cull mask + `VkGeometryInstanceFlagBits` |

Leaf kinds are `LEAF_TRI`, `LEAF_INST` and `LEAF_PROC` (a procedural box,
answered by an intersection-shader yield). A BLAS is a scene of its own, its
root at offset 64 of its 64-byte-aligned address, so any number of TLASes may
share it. The classifier combines triangle flags, instance flags (force
opaque / no-opaque, face-cull disable, flip facing) and ray flags into commit,
yield or cull.

Two producers emit it, both one primitive per leaf (so
`gl_PrimitiveID = prim_base` is exact):
- **Host builder** `vortex::raytrace::BvhBuilder`, `build_bvh_scene`,
  `build_tlas_scene` ([`raytrace.h`](../../sw/runtime/include/raytrace.h)):
  top-down binned SAH, two-level TLAS→BLAS; `relocate_tlas_scene` binds a TLAS
  image to its load address. It refuses scenes over 16 KB
  (`RTU_BVH_MAX_SCENE_BYTES`).
- **Vulkan driver**: the device kernel `as_k`
  ([`gfx_as_k.h`](../../sw/gfx/gfx_as_k.h)) encodes each
  `VkAccelerationStructure` into a driver region of the structure's own memory
  when it is built; the driver keeps that memory resident and a trace reads it
  there.

---

## 3. How does it work?

The figure at the top shows one trace from issue to wait, with the host that
builds the scene and the L2 that holds it; the steps below walk it. Before any
trace, vortexpipe encodes each acceleration structure on the device (`as_k`)
when it is built, or the `raytrace.h` host builder uploads one, and libvortex
allocates the spill region at device open.

Each SFU block of a SIMT core has a front end,
[`VX_rtu_unit`](../../hw/rtl/rtu/VX_rtu_unit.sv) (the block's `PE_IDX_RTUW`
slot), which owns the hit windows and trace handles of the warps the block
serves (`wid mod NUM_SFU_BLOCKS`). Each block offers one beat a cycle -- its
spill acknowledgement, then its held CONTINUE's RESTORE, a flush, the
CONTINUE's replay, and only then its op's own beats -- and the blocks' beats
merge onto the core's one req channel round-robin. Each socket has `NUM_RTU_CORES` traversal cores,
[`VX_rtu_core`](../../hw/rtl/rtu/VX_rtu_core.sv), each serving
`SOCKET_SIZE / NUM_RTU_CORES` cores, and the RTCache. The socket bus
([`VX_rtu_bus_if.sv`](../../hw/rtl/rtu/VX_rtu_bus_if.sv)) has three channels,
so none can block another:

| Channel | Direction | Carries | Flow control |
|---|---|---|---|
| arm | unit → core | warp-uniform config, identity, handle | always accepted |
| req | unit → core | RAY beats, CONTINUE, WAIT (FETCH / REFETCH / CONSUME / FLUSH), RESTORE, spill acknowledgement | always ready; one unit's beats stay in order |
| win | core → unit | one masked slot write per beat, tagged with the handle; SPILLED / RESTORED / FLUSHED notices | STATUS last |

[`VX_rtu_bus_arb.sv`](../../hw/rtl/rtu/VX_rtu_bus_arb.sv) binds cores to RTU
cores statically, in contiguous groups. A dynamic binding could send a warp's
TRACE to one RTU core and its CONTINUE to another, orphaning the parked walk.

### 3.1 ① Trace issue

[`VX_gfx_uops.sv`](../../hw/rtl/core/VX_gfx_uops.sv) expands TRACE into four
uops under `fu_lock`: CFG, ORIGIN (`a0..a2`), DIR (`a3..a5`), ARM (`a6..a7`),
the argument registers `x10..x17` (`RTU_RAY_REG` in
[`VX_rtu_pkg.sv`](../../hw/rtl/rtu/VX_rtu_pkg.sv)), which the kernel pins with
register-pinned asm operands and which need no register windows.
- **CFG** takes the warp's first free staging entry (handle
  `j × NUM_WARPS + wid`, `j < D`), writes the handle to `rd`, and rings the arm
  with the warp-uniform half. With no free entry it holds execute; only the
  warp's own parked WAITs, or a flush the RTU core completes by itself, free
  one, so nothing queued behind it is needed.
- **ORIGIN, DIR, ARM** stream the per-lane ray as RAY beats 0–7. A TRACE.PL's
  CFG also streams flags\|cull (beat 8) and the scene (beat 9, and 10 on RV64).

The lock is safe because the RTU core always accepts an arm (the entry is free
by construction), so a burst never stalls inside the SFU holding the issue
port. The ray is never stored in the window. TRACE releases the warp
(`sched_unlock_if`) on the ARM uop's last beat.

*Decision:* staging entries are per warp, not a core-wide pool. With a shared
pool a warp holding no slot could take the last entry while the warp holding
the slots waits for one, and the two would deadlock.

### 3.2 ② Staging

The RTU core keeps one entry per `{source core, handle}`. An arm and its beats
land unconditionally, in either order (each beat carries its index), so bursts
from different cores and warps interleave on the bus. An entry is 16 rows:
8 ray beats, then a TRACE.PL's config beats. On ASIC, and on FPGA once the ray
rows reach 1,024 words, ray and config beats sit in two RAMs, each as deep as
its beats.

Staging is the ray's only copy: a slot holds a pointer to the entry, and
write-back reads the object-ray and `t_max` words from it. The entry is
released when the trace's terminal record is consumed.

### 3.3 ③ Slot pool and fill engine

`RTU_NUM_SLOTS` traversals run at once, P per core served (default P = 1). A
slot owns `NUM_LANES` contexts, so `NUM_CTX = NUM_SLOTS × NUM_THREADS`. A slot
descriptor holds the staging pointer, warp, handle, payload and a record-walk
state machine.

The **fill engine** claims a free slot of the trace's core for a fully staged
trace and writes each lane's ray into the scheduler's ray store with its
config. Each lane's write is its launch, so early lanes walk while later lanes
are still filling.

**Reservation rule.** A warp's traces may hold min(D, P) of its core's slots. A
staged trace whose warp already holds k slots claims one only while the core
has at least min(D, P) − k free. Without nesting, this keeps one traversal per
warp.

**Shared reserve (with `VX_CFG_RTU_CTX_POOL_ENABLE`).** The per-warp
rule keeps D − 1 slots spare behind every traversing warp: at D = 4, P = 5 two
warps traverse and three slots wait for nested traces that ray queries without
nesting never open. Under the context pool the core keeps one reserve for all
its warps instead: a trace whose warp holds none of the core's slots launches
while more than RSV = min(1, P − 1) are free, and one whose warp holds a slot
launches into any free slot. P − RSV warps traverse, and a
nested trace finds a slot without an eviction while the reserve lasts. At
RSV = 1 and P ≤ 2 the two rules admit the same traces.

- *Deadlock:* lazy eviction is unchanged and does not depend on the rule: a
  trace the rule holds back, with no other trace ready, evicts the lowest
  parked, unpinned slot of its core once every occupied slot is parked. A slot
  that is not parked parks or frees on its own (a walk waits only on memory; a
  fill, write-back or restore is bounded), and a pinned slot was brought back
  for a WAIT or CONTINUE the unit already holds, so it is served without
  another slot. Each eviction frees one slot, and RSV < P, so the trace held
  back is admitted after at most P evictions.
- *Starvation:* traces launch lowest staging entry first, as with the per-warp
  rule, which also lets a warp holding k slots in at a lower count
  (min(D, P) − k) than a warp holding none. The shared rule keeps that shape
  with 1 and RSV + 1.

**Lazy eviction.** A parked trace (record held, candidate awaiting CONTINUE,
or terminal delivered but not consumed) keeps its slot. Only when a staged
trace is held back and every occupied slot of its core holds a parked trace is
the lowest one evicted: the core sends SPILLED, writes the slot's 24 rows
(`VX_RT_SPILL_ROWS`: hit and candidate spans, SBT, hit attribute, object ray,
candidate key, lane flags: hit, attribute, candidate, object ray, callback
type, procedural AABB reached) to the spill region through the RTCache, and frees
the slot once the unit acknowledges. The walk reads and captures each row, then
sends it one part per cycle (a line-sized part each when the row is wider than a
line); it holds while the RTCache refuses a part, and no record goes out until
it ends. The acknowledgement goes behind every CONTINUE the unit already sent;
a CONTINUE that reached the trace first calls the eviction off. A WAIT that
needs the record, or a RESTORE for a held CONTINUE, brings the trace back
under the same rule: rays reload from staging, rows from memory, and the trace
parks as it was. While a trace of a core is asked back, the fill grants that
core no fresh trace: the slot an eviction frees goes to the restore, whose op
(and, for a held CONTINUE, its whole SFU block) is waiting on it, rather than
to the lowest staging entry. This is what makes nested
traces, side-by-side queries and workgroup barriers with traces open
deadlock-free at P = 1.

**Context pool (`VX_CFG_RTU_CTX_POOL_ENABLE`, off by default).** With the pool, the
`NUM_CTX` contexts are shared by the slots, which then only bound the open
traces (`NUM_CTX` a whole number of warps, any `NUM_SLOTS`). The per-lane
record flags stay indexed by trace lane {slot, lane}; the walk state is per
context.

- *Take:* a landing ray takes the lowest free context (a registered priority
  pick; rays land a lane's beats apart). A {slot, lane} → context LUTRAM
  serves a restored lane's walk state, and a context → {slot, lane} register
  file gives EXEC the lane whose flags it updates.
- *Give back:* a context returns when its walk ends with no candidate left to
  answer for, when its lane's CONTINUE answers without a re-walk, when its slot
  is evicted, or when its restored slot comes back with no candidate in that
  lane. A yielded lane keeps its context across the CONTINUE, and the re-walk
  walks in it again.
- *Admission:* a launch (fresh or a spilled trace coming back) also waits for
  the pool to hold all its lanes, and reserves them at the launch (warp-atomic
  admission). Its releasers never wait on a context: a walk ends, a CONTINUE
  answers, or the eviction rule above, which counts a launch short of contexts
  as held back, frees what parked traces hold. A launch short only of contexts
  spills only a parked trace that holds some (a yielded any-hit or procedural
  lane); spilling one that holds none would free nothing it needs.
- *Front end:* SELECT picks among groups of `NUM_THREADS` contexts instead of
  slots (§3.4).
- *Collector waiters:* a DISPATCH that finds every box-collector entry taken
  parks its context instead of retrying. While an entry is free, one parked
  context a cycle is woken, round-robin, to retry. With 128 walks resident,
  retries would take most SELECT turns from the entry owners that must feed
  and free their entries.
- *Collector size:* with the pool the walks need `VX_CFG_RTU_COLL_SIZE` = 64.
  At 16 entries the RTL runs 1.19–1.27× SimX, which does not cap the
  collector; at 64 it is within 3%. Without the pool, 16 entries already
  cost the RTL 1.07–1.16× over SimX; 64 close that gap too.
- *Cost (Beacon, `rtu` key):* the pool logic is small: +9.2K LUT and
  +3.8K LUTRAM at 4 slots, with no deeper path. Each slot costs about 9.1K
  LUT of per-slot record logic. The per-lane seed and record state is written
  one decoded word at a time and read through slot-major views, so a slot adds
  rows, not a mux in front of every lane. Depth stays at 17 levels up to
  5 slots; at 8 slots the core's slot state machine (staging pick → fill
  launch → trace state) reaches 21. The pool gains nothing at 4 slots (a slot
  per warp of contexts); 5 slots give about 95% of the gain of 8, 6 about
  99%, and 8 the same as 16. With 64 entries and the FP32 PE depth, 5 slots
  cost 191.4K LUT with the pool and the pass diet against 179.3K without the
  pool (+6.7%), at 17 and 18 levels. ASIC Fmax at 5 slots with the pool was
  1,001 MHz until the box feed's pruning bound moved to a register-headed
  queue, and is 1,079 MHz after it, the 4-slot core's with 16 entries.

**Leaked traces.** A warp that starts a new program with a trace open sends a
FLUSH per open handle; the core drops each trace once nothing of it is in
flight, writes no record, and answers FLUSHED.

### 3.4 ④ Context-pool scheduler

[`VX_rtu_scheduler.sv`](../../hw/rtl/rtu/VX_rtu_scheduler.sv) walks both
scene formats (CW-BVH for `RTU_BVH_WIDTH > 0`; for 0 a flat TLAS whose
instances each point at a triangle-list BLAS, which
`vortex::raytrace::wrap_flat_scene` makes of a plain triangle list as one
identity instance). All per-context state is a row of context-indexed RAMs
(LUTRAM below 64 contexts, block RAM from 64), walked by three stages:

| Stage | Work |
|---|---|
| SELECT | pick a ready context (wake bit set) round-robin within a group of `NUM_THREADS` contexts (a slot's, without the pool) chosen the cycle before, each group with a rotation of its own; issue every context-RAM read |
| ALIGN | capture the RAM outputs; compute the absolute structure address; snapshot the box-collector head |
| EXEC | byte-align and decode the fetched node, advance the context's state machine (setup, header, node, box feed/collect, stack push/pop, triangle/instance/procedural leaf loops, done), drive one PE or memory request, write the context back |

The stages hold three different contexts, so the walker retires one step per
cycle. SELECT clears a context's wake bit; only its own EXEC or the one event it
waits on sets it again, so a context is never in two stages and every RAM is a
plain write-first RAM. Events (memory response, PE result, ray launch) carry
the context id and set its wake bit. A busy port or a full queue re-arms the
wake bit to retry: there is no stall network. A rotation shared by the groups
would fall into step with the group pick, and the same few retrying contexts of
each group would then take every turn from the ones they wait on.

**Node order.** The box collector holds `VX_CFG_RTU_COLL_SIZE` (16 by
default, shared by the RTL and SimX) node collections in flight; each insertion-sorts its node's hit children by `t` as
the box PE returns them, so descent is nearest first. A node takes an entry at
its dispatch and gives it back at its last push; a dispatch that finds none
free re-arms and retries.

With fused walk steps (§4.10) the collector is split into a bank per box PE;
at `VX_CFG_RTU_FE_WIDTH` = 2 entry `c` belongs to PE and lane
`c / (COLL_SIZE / 2)`, and a lane's DISPATCH takes an entry in its own bank.

**Front-end lanes.** `VX_CFG_RTU_FE_WIDTH` = 2 (with the pool and a BVH scene)
builds the three stages twice. Lane `b` walks the contexts whose index is `b`
modulo 2, from its own bank of every context-indexed RAM, so each bank keeps
one read and one write port. Both lanes take the same group, chosen while
it holds a ready context in each bank. Each lane has its own reciprocal unit,
commit queue, box PE, feed lane and collector half. The memory port and the
triangle and transform PEs are shared. When both lanes want one of them in the
same cycle, the turn alternates. A fetch that loses waits in its lane's
two-entry request buffer. A pass that loses a PE is refused and re-arms its
wake bit (§4.11).

**Short stack with restart.** Each context has a stack of `RTU_STACK_DEPTH`
(16) entries; with fused steps each entry is a row holding a node's
unvisited sorted children (§4.10). A child that does not fit is dropped and recorded; the walk then
only descends, and where it would pop it restarts from the root along the
dropped child's rank path (its child rank at each level). Every node before
that path has been visited, a tightened `best_t` only culls a suffix of a
node's sorted children, and each restart starts further along, so the walk is
exact and terminates for trees up to 63 levels. A deep tree costs restarts,
not hits.

**Pruning against the held candidate.** A walk offers candidates in `(t, key)`
order, so before it hands back the one it holds it must see every box that
could hold an earlier one. Child boxes are tested against
`min(best_t, Y)`, where `Y = yld_t + S` and the slack `S` is the larger of
`2^-12 · yld_t` and 16 times the box test's absolute rounding. Without the
slack, a nearer candidate whose box entry rounds past the held one would be
pruned. Every resume walks again from the root, so a box pruned for a
candidate the shader then rejects is visited by the next walk.

**An accepted any-hit candidate ends the lane** unless its re-walk could find
something. That walk would run with the committed `t` as both its `t_max`
and its floor. No triangle can pass, because a triangle must satisfy
`t < t_max` while sitting above the floor. A procedural box can, if it is
entered exactly at that `t`, because a box is a candidate at `t <= t_max`.
The walk that offered the candidate saw every box up to its `t`. So the lane
re-walks only if one of the trace's walks has reached a procedural AABB.
That bit is one of the lane flags the spill record keeps, so an evicted trace
gets the shortcut too. The lane also re-walks if it owes a closest-hit callback,
because the re-walk's end stages that callback. The result is the same as the
re-walk's; the lane just skips a second full traversal per accepted candidate.

**Outputs.** The commit engine writes hit commits and candidate stagings into
the *window store* (a `{slot, word}` row RAM, one row per word across all
lanes), one row per cycle, behind a four-entry queue
(`VX_RT_COMMIT_QUEUE_DEPTH`). The pass that decides a result pushes it when
that pass runs, right after the PE result wakes the context; with the queue
full the pass re-arms and retries. The barrier walker runs the per-slot
whole-record steps one row at a time: *finalise* (stage closest-hit on hit
lanes, or zeroed attributes on miss lanes, when those shaders are enabled) and
*resume* (commit accepted candidates, merge the returned hit attribute).

A candidate record is written once every lane's walk has ended or yielded. A
lane with nothing left to decide reads its terminal status in that record and
leaves the loop at once.

### 3.5 ⑤ Geometry PEs and RTCache

**⑤a Geometry PEs.** All FP32, fixed latency, built from the FPU's
`VX_fma_unit` and `VX_fncp_unit` (subnormals flushed) and the library's
table reciprocal [`VX_fp_rcp`](../hardware_library.md#vx_fp_rcp) (the TFU's
`rcp`, within 0.834 ULP, `VX_FP_RCP_LATENCY` = 8 cycles). `VX_CFG_RTU_USE_DSP`
maps the FMAs onto vendor FP IP on FPGA synthesis.

| PE | Function | Rate |
|---|---|---|
| [`VX_rtu_box_pe`](../../hw/rtl/rtu/VX_rtu_box_pe.sv) | slab test of one child box against `[t_min, bound]`, corners taken relative to the ray origin (`q·2^exp + (origin − ro)`); raw boxes for procedural leaves; `inv_d = FLT_MAX` for a zero direction component | 1 box/cycle |
| [`VX_rtu_tri_pe`](../../hw/rtl/rtu/VX_rtu_tri_pe.sv) | watertight test (Woop, Benthin, Wald, JCGT 2013): shared edges give exactly negated weights; accepts `t_min < t < t_max`; `1/dir[kz]` and `1/det` on two `VX_fp_rcp`; `2 + R + max(R, F) + 7F` deep (`R` = 8, `F` = `FMA_F32_LATENCY`, the FP32 datapath's FMA depth, which the D extension does not deepen, and at least 6 + `LATENCY_IMUL` = 9, where the soft FMA keeps an inferred multiply: 82 in simulation and ASIC) | 1 triangle/cycle |
| [`VX_rtu_xform`](../../hw/rtl/rtu/VX_rtu_xform.sv) | world→object ray: 3 dependent FMAs per component, 18 FMAs, 3 × `F` deep | 1 ray/cycle |
| [`VX_rtu_recip`](../../hw/rtl/rtu/VX_rtu_recip.sv) | `inv_d` on `VX_fp_rcp`, 8 stages; `+FLT_MAX` for a zero or subnormal component | 1/cycle |

Box and triangle PEs match SimX `ray_box` and `ray_triangle` bit for bit. The
contexts hide the PE latency, whatever the backend sets it to.

**⑤b RTCache.** One `VX_cache_cluster` per socket: 8 KB, 1 bank, 2 ways,
16 MSHRs, `NUM_RTCACHES = max(1, ⌈NUM_RTU_CORES / 4⌉)` instances. It is write-through
with no write-allocate; its only writes are spill rows. Each fetch is one line
read tagged with the context id. A structure may straddle lines; the scheduler
reads `RTU_NODE_LINES` lines and byte-aligns them before decode. Duplicate
fetches are not merged: outstanding reads are bounded by the RTCache MSHRs.
Port 0 carries the DCR-triggered flush for acceleration-structure re-uploads.
Misses go to L2 through the socket's memory arbiter.

### 3.6 ⑥ Record write-back

A slot's record is ready when its walk finishes or yields. It is written at
once if its warp has no other open trace and the window's last record was this
trace's, or when a WAIT asks for it; otherwise it is **held** in the slot.
Writing early could overwrite a record of another of the warp's traces that the
shader has not read.

The descriptor state machine emits one masked window write per word: hit and
candidate spans from the window store, object ray and `t_max` from staging,
flags from registers, STATUS last. Each record writes only the lanes of its
trace. A terminal written to a parked WAIT releases the trace once the lanes
of that WAIT are the last to read their terminal; otherwise it stays
**delivered** in its slot and can be written again (REFETCH). A candidate keeps
the slot for its CONTINUE.

### 3.7 ⑦ Wait and continue

![RTU trace lifecycle](../assets/img/rtu_trace_lifecycle.svg)

**The parked WAIT.** A WAIT retires from the in-order execute port at once and
parks in a one-entry-per-warp table; its write-back fires when the record lands
and releases the warp. A WAIT held at execute would block every other warp's
TRACE burst, the instructions that feed the RTU. Each WAIT sends one WAIT beat
naming its handle:

| Request | When |
|---|---|
| FETCH | the record has not reached the window |
| REFETCH | it did, and a later record of another handle overwrote it |
| CONSUME | it is in the window now; the core may release the trace |

The unit tracks, per warp, whose record the window holds and whether it is
unread; per handle, whether its current record arrived and whether it is a
candidate awaiting a CONTINUE.

**CONTINUE** answers the lanes that execute it; an answered lane resumes its
walk at once (step ④). A candidate no CONTINUE has answered yet is returned
again with the next record. A CONTINUE for a spilled trace waits in its front
end's one-entry buffer while a RESTORE brings the trace back; a CONTINUE held in
one SFU block does not stall another block's.

*Decision:* candidates return to the issuing warp, which shades them inline.
The alternative, a trap into a callback dispatcher, needs a trap path in the
traversal core and a stack switch per candidate; the inline loop is the
`rayQueryProceedEXT` structure 1:1.

---

## 4. How is it made fast and efficient?

No gate toggles these optimizations; gains are design numbers unless a gate
entry is named. At the defaults (`SOCKET_SIZE` = 1) a socket has one RTU core
with 1 slot; at NT = 16 that is 16 contexts.

### 4.1 Interleaved walks on one pipeline

- **Problem:** a walk is a pointer chase: each step waits for a node fetch or a
  PE result before it knows the next step. One walk at a time leaves the
  pipeline idle for the whole memory or PE latency.
- **Mechanism:** ④ keeps every lane's walk as a row of context-indexed RAMs and
  picks a ready context each cycle; an event sets the waiting context's wake bit
  (§3.4). A busy port re-arms the wake bit: there is no stall network.
- **Gain:** one walk step per cycle while at least one of the `NUM_CTX`
  contexts is ready; the PE and memory latency is hidden by the others.
- **Cost:** context RAMs sized by `NUM_CTX` ([§4.7](#47-storage-and-arithmetic-mapping)).

### 4.2 Shared geometry PEs

- **Problem:** a PE per lane would build `NUM_CTX` box and triangle units.
- **Mechanism:** ⑤a has one box PE, one triangle PE, one transform and one
  reciprocal unit per RTU core, fully pipelined, shared by all contexts;
  results return tagged with the context id. `VX_CFG_RTU_FE_WIDTH` = 2
  builds a box PE and a reciprocal unit per front-end lane (§4.11).
- **Gain:** 1 box PE and 1 triangle PE per RTU core instead of `NUM_CTX`
  (16 at NT = 16).
- **Cost:** one box test and one triangle test per cycle per RTU core
  ([§4.9](#49-performance-model)).

### 4.3 Compressed-wide nodes

- **Problem:** a 4-wide node with f32 child boxes is 116 bytes (header,
  4 offsets, 24 floats): two 64-byte lines per node.
- **Mechanism:** child boxes are quantized to 8 bits against a per-node origin
  and per-axis exponent, rounded outward (§2.5); ⑤a dequantizes each box
  relative to the ray origin before its slab test.
- **Gain:** a 4-wide node is 60 bytes, one line: one RTCache read per node
  instead of two.
- **Cost:** outward rounding makes some boxes larger, so a ray may enter a
  child the exact box would reject (not measured); the dequantize in the box
  PE.

### 4.4 Nearest-first descent

- **Problem:** visiting children in node order finds the nearest hit late, so
  the walk tests boxes and triangles behind it.
- **Mechanism:** ④'s box collector insertion-sorts each node's hit children by
  entry `t` (`VX_CFG_RTU_COLL_SIZE` nodes in flight, 16 by default); the walk
  descends nearest first and culls every box beyond the committed `best_t`.
- **Gain:** not measured; `RTU_BOX_TESTS` and `RTU_TRI_TESTS` per ray show it.
- **Cost:** a `VX_CFG_RTU_COLL_SIZE`-node collector; 64 nodes cost +12.9K LUT
  and +12.9K FF over 16, at the same depth.

### 4.5 Short stack with restart

- **Problem:** a full traversal stack per context needs an entry per level and
  pending sibling: up to 63 levels × 3 siblings at width 4, times `NUM_CTX`.
- **Mechanism:** ④ keeps 16 entries per context; a child that does not fit is
  dropped and the walk later restarts from the root along its rank path
  (§3.4).
- **Gain:** 16 stack entries per context; exact for trees up to 63 levels.
- **Cost:** a restart for each overflow, counted in SimX `PerfStats`; restarts
  add box tests (`RTU_BOX_TESTS` counts them).

### 4.6 Precomputed ray setup

- **Problem:** a slab test needs `(b − o) / d` per box face: 6 divides per box.
- **Mechanism:** ④ computes `inv_d` once per ray (and once per instance
  transform) on the reciprocal unit; box tests multiply by it. A trace
  reloaded after a spill skips the setup when the world ray is unchanged.
- **Gain:** 3 reciprocals per ray instead of 6 divides per box test.
- **Cost:** a setup step of `VX_FP_RCP_LATENCY` = 8 cycles per ray before
  its first box. `inv_d` is within 0.834 ULP rather than correctly rounded,
  so a slab end `(b − o)·inv_d` is within about 1.34 ULP of the exact `t`
  instead of 1.0: both slab ends of an axis scale by the same `inv_d`, the
  quantized child boxes' outward rounding (§4.3) covers the shift, and the
  prune slack against the held candidate (§3.4) is at least `2^-12` of `t`.
  A raw procedural box (`LEAF_PROC`) is not widened, so a ray grazing one of
  its faces within that margin may be decided either way, as it could within
  1.0 ULP before. A zero or subnormal direction component still gives
  `inv_d = FLT_MAX`.

### 4.7 Storage and arithmetic mapping

| structure | mapping |
|---|---|
| ④ context RAMs | LUTRAM below 64 contexts, block RAM from 64; every address from a register |
| ② staging | ray and config beats in two RAMs on ASIC, and on FPGA from 1,024 ray words: 10 rows per entry instead of 16 at XLEN 32 (12 at XLEN 64) |
| ⑤a box, triangle, transform PEs | FMA on vendor FP IP on FPGA (`VX_CFG_RTU_USE_DSP`) |
| ⑤a reciprocals (`inv_d`, the triangle PE's two) | `VX_fp_rcp` on every target: a 128 × 72-bit coefficient ROM (block ROM on FPGA) and three small multipliers (`xl²`, `a1·xl`, `a2·xl²`) each, no divider |

**Gain:** at c4a8d1956 (key `rtu`, NT = 16): Vivado 24 BRAM, 6,971 LUTRAM,
159 DSP; Yosys ASAP7 39,250 µm² of SRAM in 100,187 µm².

### 4.8 Timing closure

| where | technique |
|---|---|
| ④ SELECT | the round-robin arbiter works on the next-cycle wake vector and its grant is registered, so every context-RAM address comes from flops; the EXEC self-wake and box-collection completion are registered first, so a context woken in another group is seen one cycle later |
| ④ collector | the insertion slot is the first zero of a thermometer ("entries with `t` ≤ incoming" is a prefix of ones): a neighbouring-bit decode, no popcount; the box PE presents its tag one stage early (`tag_out_pre`), so the collector row is selected a cycle ahead |
| ④ ALIGN | the pruning bound `Y` is formed on the bit pattern (`box_tmax_q`), bit for bit as SimX `box_cull_t` |
| ① ⑦ front end | the handle of a WAIT or CONTINUE and each lane's handle lookups go through one priority tree over the lanes, with no lane index decoded |
| ③ fill, notices | the fill pick takes the lowest ready staging entry chosen the cycle before beside each core's lowest free slot, no fresh one while a trace of that core is asked back; the SPILLED / FLUSHED pick is registered the same way; owed side beats (spill acknowledgement, a held CONTINUE's replay) are registered off the next state of their terms |

**Gain:** Vivado 300.1 MHz, Yosys ASAP7 1,105 MHz at c4a8d1956 (key `rtu`);
the gain of each technique is not measured. **Cost:** one cycle of wake
latency across slots.

### 4.9 Performance model

**Throughput model.** Per RTU core: one walk step per cycle (one per
front-end lane with `VX_CFG_RTU_FE_WIDTH`), one box test (one per lane),
one triangle test and one node fetch per cycle. A context waiting on memory or a PE yields the
pipeline to the other `NUM_CTX − 1` contexts, so latency is hidden while enough
lanes are resident. The serial points are knobs:

| Axis | Mechanism | Knob |
|---|---|---|
| concurrent traces | slot pool, P per core | `VX_CFG_RTU_NUM_SLOTS` |
| traces per warp | staging entries | `VX_CFG_RTU_TRACE_DEPTH` |
| lanes per trace | one context per thread; with the pool, per landed ray | `NUM_CTX = NUM_SLOTS × NUM_THREADS`, or the pool's size with `VX_CFG_RTU_CTX_POOL_ENABLE` |
| cores per RTU core | static bus binding | `SOCKET_SIZE / NUM_RTU_CORES` |
| walk steps per cycle | front-end lanes per RTU core | `VX_CFG_RTU_FE_WIDTH` |
| traversal engines | RTU cores per socket | `VX_CFG_NUM_RTU_CORES` |
| node bandwidth | RTCache banks × instances | `VX_CFG_RTCACHE_NUM_BANKS`, `VX_CFG_NUM_RTCACHES` |
| tree width | 4-ary or 6-ary nodes | `VX_CFG_RTU_BVH_WIDTH` |

**Gate entries.** Cycles: `ci/baselines/sim_gate/sim_graphics.json`
(`sim_graphics:rt_raycast:rtlsim`, `rt_nested`, `rt_evict`). Area and Fmax:
key `rtu` of `ci/baselines/synthesis/{beacon,beacon_asic,xilinx,yosys}/graphics.json`
(DUT `rtu`, `ci/testcases/logic_gate.yaml`).

**Performance counters (MPM class 15).**

`--perf=15` (`VORTEX_PROFILING=15`, or `vx_device_mpm_query` with
`VX_DCR_MPM_CLASS_RTU`) reads them. They are per socket: every core of a socket
reads the socket's sum. The runtime prints a line per socket and the device
total, and derives hit rate, tests per ray, requests per ray, utilization and
RTCache hit rate. RTL counts only in `PERF_ENABLE` builds.

| CSR | Counter | Counts |
|---|---|---|
| B03 | `RTU_RAYS` | active lanes of trace instructions |
| B04 | `RTU_HITS` | rays whose final result is a hit |
| B05 | `RTU_BOX_TESTS` | ray/box tests, restarts included |
| B06 | `RTU_TRI_TESTS` | ray/triangle tests, restarts included |
| B07 | `RTU_CALLBACKS` | any-hit and intersection candidates returned |
| B08 | `RTU_BUSY` | cycles with a ray in flight |
| B09 | `RTCACHE_READS` | RTU memory requests |
| B0A | `RTCACHE_MISS_R` | RTCache read misses |
| B0B | `RTU_EVICTS` | parked traces spilled (§3.3) |
| B0C | `RTU_RESTORES` | spilled traces brought back |
| B0D | `RTU_REFETCHES` | records written again for a later WAIT |
| B0E | `RTU_LEAKS` | open traces flushed when their warp started over |

Invariants: `RTU_HITS ≤ RTU_RAYS`, `RTU_BUSY ≤ cycles`. The set holds what any
BVH unit has; slot occupancy, restarts and front-end steps stay in SimX
`PerfStats` (`VX_RTU_STATS=1`).

### 4.10 Fused walk steps (`VX_CFG_RTU_CTX_POOL_ENABLE`, BVH scenes)

- **Problem:** an internal node takes about 9 EXEC passes: request, take of
  the line, dispatch, one feed pass per child, wait, one push pass per
  sibling, pop. With 128 walks resident the single EXEC lane is the limit,
  not memory or the PEs.
- **Mechanism:**
  - *Selection:* not a knob. The pool builds them for a BVH scene
    (`VX_CFG_RTU_BVH_WIDTH` > 0), the only walk it has there; a flat scene
    has no internal nodes and keeps the pass-per-state walk.
  - *Feed lane:* DISPATCH hands the whole node to
    [`VX_rtu_box_feed`](../../hw/rtl/rtu/VX_rtu_box_feed.sv) in one pass, a
    4-deep FIFO of node jobs in front of the lane's box PE; it forms the
    node's pruning bound once, at the take, and feeds one child per cycle. A
    procedural leaf's raw box is a one-child job.
  - *Collector banks:* each box PE writes only its own bank of the
    collector, so the insertion sort keeps one write port per entry (§3.4).
  - *Stack rows:* a stack entry is a row `{level, first, last, offsets}`
    holding a node's sorted unvisited children. WAIT pushes the siblings
    as one row (or records the first as dropped) and descends in the same
    pass; POP takes the row's next child and retires the row with its last.
  - *Fused passes:* a response that completes a line runs the step that uses
    it (DISPATCH, the instance step), and every pass that leaves for a fetch
    issues it at once. The fetch address is formed at ALIGN from the state the
    pass will take. A refused request retries from the request state.
  - The last setup pass issues the scene header's request; the header's own
    pass then requests the root.
- **Gain** (RTL, 1 SM, 5 slots, pool of 128, 64 entries; cycles per ray,
  coherent / incoherent): 182.3 → 67.3 (2.71×) / 221.0 → 89.5 (2.47×) with
  1K triangles, 97.5 → 41.7 (2.34×) / 106.5 → 47.3 (2.25×) with 64, then
  with two box PEs. One box PE gives 2.22–2.52×; the second adds only
  1.01–1.08× at one walk step per cycle, so it is built only with a second
  front-end lane (§4.11). In SimX the row stack with one pass per node's
  children alone gives 1.17–1.26×, and the fused passes 2.05–2.26× on top.
  With the shared reserve, the pool's fused walk at width 1 runs 2.37–2.76×
  fewer cycles per ray than the core without the pool at the same 5 slots
  and 64 entries (98.0 / 107.9 / 182.6 / 220.0 → 41.3 / 43.6 / 67.1 / 79.6,
  coh 64 / inc 64 / coh 1K / inc 1K).
- **Cost** (Beacon, `rtu` key): the fused steps with one box PE cost about
  +0.6K LUT, +2.4K FF and +3.5 BRAM (stack rows) over the pool's
  pass-per-state walk, at 17 levels. The pool at width 1 against the core
  without it (5 slots, 64 entries, before the FP32 PE depth): 205.1K vs
  193.9K LUT (+5.8%), +2.0K FF, +4.5K LUTRAM, +1 BRAM, same DSP, 17 vs 16
  levels, the same 243 MHz predicted; ASIC 1,001 MHz, 1,079 MHz once the
  box feed's bound is queued (§3.3).

#### Pass diet (`VX_CFG_RTU_PASS_DIET_ENABLE`, off)

- **Problem:** at width 1 the fused walk is still bound by EXEC passes. A
  leaf, or a node with no child to descend into, ends in a pass of its own:
  CS_POP pops the stack and issues the popped node's fetch. The per-ray
  reciprocal takes one setup pass per axis, three per ray and three again
  per instance transform.
- **Mechanism** (with the pool and a BVH scene; it is not built without
  them):
  - *Folded pop:* every pass that would move to CS_POP runs the pop itself
    and issues the fetch of the popped row's nearest child, or of the root on
    an overflow restart. ALIGN forms that address beside the pass's own
    (`fzp_addr_q`): the popped row's first child, or the root. A CS_POP pass
    still fetches at the address ALIGN formed for it.
  - *Reciprocal trail:* a setup pass issues axis 0, and a two-cycle trail in
    front of the reciprocal unit issues axes 1 and 2 from the vector it
    latched. Only the axis-2 result wakes the context. A pass that needs the
    unit while the trail holds it runs again. The object ray's reciprocal
    leaves with the pass that takes the transform result.
  - SimX: two setup passes instead of four, no pop pass, and one instance
    pass instead of four. The reciprocal park is two cycles longer.
- **Gain** (SimX, rtx5080, 16 SMs, 5 slots, pool of 128; cycles per ray per
  SM, against the same core without the diet): coh / inc 64 41.2 / 43.4 →
  31.8 / 34.5 (1.30× / 1.26×); coh / inc 1K 68.2 / 78.9 → 58.6 / 71.4
  (1.16× / 1.11×); occlusion 54.9 / 64.9 → 48.4 / 58.2; any-hit 68.2 / 83.1 →
  59.8 / 78.0; coh / inc 16K 113.9 / 186.8 → 106.6 / 185.6; latency 4,271 →
  4,094 clk/trace.
- **Cost** (Beacon, `rtu` key): −189 LUT (208,044 → 207,855) and +121 FF;
  LUTRAM, BRAM and DSP unchanged; 17 levels on both. ASIC 1,079 MHz (29
  stages) with and without it; +1.0% cells.

### 4.11 Front-end lanes (`VX_CFG_RTU_FE_WIDTH`)

- **Problem:** with fused steps (§4.10), 128 resident walks keep the single
  SELECT/ALIGN/EXEC lane busy on about 95% of busy cycles. The walk is limited
  to one step per cycle.
- **Mechanism:**
  - *Banked lanes:* width 2 builds the three stages twice.
    - Lane `b` walks the contexts with index `b` mod 2, from its own bank of
      every context-indexed RAM. Each bank keeps one read port and one write
      port.
    - Events (launch, memory response, PE results, reloads) write the bank
      that their context id names.
    - Both lanes select from the same group. The group is chosen the cycle
      before, while it holds a ready context in each bank.
  - *Per-lane units:* each lane has its own reciprocal unit, commit queue,
    box PE, feed lane and collector half; lane `b` allocates in half `b`.
    Width 1 has one box PE: at one walk step per cycle the box tests take
    0.79 of a PE, so a second PE gains at most 1.08× there.
    The commit engine takes a whole record from one lane's queue at a time.
  - *Shared ports:* the memory port and the triangle and transform PEs. When
    both lanes want a port, it goes to the lane whose turn it is, and the turn
    passes.
    - Each lane has a two-entry request buffer, sent in order before the
      passes' fetches. A fetch is taken while an entry is free after that
      cycle's send. A lost fetch therefore costs a cycle, not a pass. The
      second entry halves the refused fetches once the shared reserve fills
      the front end (1 SM: 1.01–1.03× fewer cycles, +0.2K LUT, +0.1K FF).
    - A pass that loses a PE runs again. The PE's turn goes by candidacy
      marked at ALIGN, so its input mux selects on registers.
- **Gain** (RTL, 1 SM, 5 slots, pool of 128, 64 entries, shared reserve;
  cycles per ray):

  | | coh 64 | inc 64 | coh 1K | inc 1K |
  |---|---|---|---|---|
  | width 1 (one box PE) | 41.3 | 43.6 | 67.1 | 79.6 |
  | **width 2 (two box PEs)** | **21.3 (1.94×)** | **24.0 (1.82×)** | **35.2 (1.91×)** | **46.9 (1.70×)** |

  RTL is within 0.9–2.9% of SimX at width 2 and 0.7–4.0% at width 1 (coh
  1K). Before the shared reserve, the lanes alone (two PEs at both widths)
  gave 1.22–1.68× and the second PE 1.10–1.37× of that at width 2. The
  request buffer is worth 1.01–1.09× over refusing the losing fetch.
- **Cost** (Beacon, `rtu` key, against the same core at width 1):
  - +50.3K LUT (+24.5%), +54.2K FF, +41 BRAM and +35 DSP (the second box PE
    and reciprocal unit), at 17 levels.
  - ASIC: 1,001 MHz, unchanged; +21.1% cells.
  - The BRAM doubles for the context RAMs because a block RAM's size is set
    by width. A 64-entry bank of the 1,130-bit context store takes as many
    blocks as the 128-entry RAM did.

---

## 5. What are its limits?

- **Traces per warp:** D = `VX_CFG_RTU_TRACE_DEPTH` (4). The driver refuses a
  shader that may hold more (it runs on llvmpipe, see
  [`vortexpipe_architecture.md`](vortexpipe_architecture.md)).
- **Tree depth:** 63 levels (the rank path's level field is 6 bits); deeper
  levels cost restarts beyond the 16-entry stack (16 rows with fused
  steps).
- **Scene size:** the host builder refuses scenes over 16 KB. The Vulkan
  encoder has no such limit.
- **Leaves:** both producers emit one primitive per leaf. Multi-primitive
  leaves need a primitive-id remap field, which the format lacks.
- **Precision:** FP32, subnormals flushed to zero.
- **Node-fetch merging** (`VX_CFG_RTU_MERGE_DEPTH > 0`) is not implemented;
  RTL and SimX static asserts reject it.
- **Lanes:** `NUM_SFU_LANES == NUM_THREADS` (a trace and the window cover the
  whole warp), and `NUM_ALU_LANES` equal to `NUM_THREADS` or a multiple of 4
  dividing it (the config is packed by `vx_wgather`, which gathers within
  4-lane groups). Static asserts enforce both.
- **No trap dispatcher:** `VX_RT_CALLBACK_ENTRY` in `vx_raytrace.h` and the
  `CB_ENTRY` DCR have no hardware behind them; candidates return only through
  the proceed loop.
- **Unread DCRs:** 0x0A0–0x0A6 are written by `raytrace::program()` but read by
  neither model.

---

## 6. How is it checked and configured?

**SimX model** ([`sim/simx/rtu/`](../../sim/simx/rtu/)) mirrors the RTL blocks:

| File | Models |
|---|---|
| `rtu_unit.cpp` | the front ends: uop generation, handles, the WAIT protocol against a one-record-per-warp window, one CONTINUE buffer, RESTORE / acknowledgement beat and flush queue per SFU block, the order of a block's side beats (the round-robin across blocks is the SFU's, in `sfu_unit.cpp`) |
| `rtu_core.cpp` | staging, slots and the reservation rule, the context pool, lazy eviction, fill, held and delivered records, the commit engine and finalise walk ahead of each record, group-major selection and the front-end lanes, each box PE's feed queue (fused steps), all four candidate types, RTCache traffic |
| `rtu_walker.cpp`, `rtu_isect.cpp`, `rtu_classifier.cpp` | the walk as demand-fetch replay (each miss is the hardware's next node fetch), the front-end passes of each step and where it parks on a PE, pushes a commit or holds a box collector entry, in the ④ scheduler FSM's order (fused under the pool), box/triangle math shared with the host reference, the hit-policy classifier |
| `rtu_memory.cpp` | node fetch: one MSHR entry and one load per fetch, no merging |

SimX keeps a ray's fetched lines where the RTL refetches per structure access,
so `RTU_BUSY` and the RTCache counters are timing measures, not parity values.

**Tests.** [`tests/raytracing/`](../../tests/raytracing/) runs on SimX and
rtlsim (`ci/testcases/raytracing.yaml`). `model_parity-rt_raycast` (x32, x64)
and `-mc` require rays, hits, box tests, triangle tests and callbacks to match
exactly; further parity cases cover abort, procedural flags, per-lane traces,
nesting, async batches, deep stacks and TLASes, eviction and pruning. Vulkan
coverage is `tests/vulkan/rtquery*`, `rqmulti`, `rtqinterleave`, `rtqdraw`,
`raytrace` and `rtpipe`.

**Known-bad controls** (must fail): `VX_DBG_RTU_NO_PRUNE`,
`VX_DBG_RTU_NAIVE_PRUNE` (a resumed walk keeps the decided candidate as its
bound) and `VX_DBG_RTU_NO_PRUNE_RTL` (RTL only, so
`ctl_model_parity-rt_prune_rtl_unpruned` must disagree).

**Knobs** ([`VX_config.toml`](../../VX_config.toml) `[rtu]`, `[rtcache]`):

| Knob | Default | Meaning |
|---|---|---|
| `VX_CFG_EXT_RTU_ENABLE` | false | build the RTU |
| `VX_CFG_NUM_RTU_CORES` | ⌈`SOCKET_SIZE` / 4⌉ | traversal cores per socket |
| `VX_CFG_RTU_BVH_WIDTH` | 4 | 0 = flat (instances over triangle lists), 4 = CW-BVH4, 6 = CW-BVH6 |
| `VX_CFG_RTU_NUM_SLOTS` | `SOCKET_SIZE / NUM_RTU_CORES` | traversal slots (one per core served) |
| `VX_CFG_RTU_TRACE_DEPTH` | 4 | open traces per warp |
| `VX_CFG_RTU_NUM_CTX` | `NUM_SLOTS × NUM_THREADS` | contexts; without the pool a static assert checks it equals the default |
| `VX_CFG_RTU_CTX_POOL_ENABLE` | false | contexts as a pool shared by the slots, with the shared slot reserve and, over a BVH scene, fused walk steps (§3.3, §4.10) |
| `VX_CFG_RTU_COLL_SIZE` | 16 | box-collector entries; 64 with the pool (§3.3) |
| `VX_CFG_RTU_FE_WIDTH` | 1 | walker front-end lanes, each with its own box PE, 1 or 2; 2 needs the pool and a BVH scene (§4.11) |
| `VX_CFG_RTU_PASS_DIET_ENABLE` | false | the fused walk folds the pop into the pass before it and issues the reciprocal's three axes from one pass; needs the pool and a BVH scene (§4.10) |
| `VX_CFG_RTU_STACK_DEPTH` | 16 | short-stack entries per context (rows with fused steps) |
| `VX_CFG_RTU_MERGE_DEPTH` | 0 | must be 0 (§5) |
| `VX_CFG_NUM_RTU_BLOCKS` | 2 | SimX RTCache request ports per RTU core; the RTL drives one |
| `VX_CFG_RTU_USE_DSP` | 1 on FPGA synthesis, else 0 | geometry-PE FMA on vendor FP IP |
| `VX_CFG_RTCACHE_SIZE / NUM_BANKS / NUM_WAYS / MSHR_SIZE` | 8192 / 1 / 2 / 16 | RTCache geometry |
| `VX_CFG_NUM_RTCACHES` | max(1, ⌈`NUM_RTU_CORES` / 4⌉) | RTCache instances per socket |

The RTL is XLEN-clean and builds at any warp count.

---

## Appendix. Rejected alternatives

| Alternative | Reason |
|---|---|
| A shader-writable window (`SETW`) and slot-indexed reads (`GETWS`) | a second writer needs an arbiter and a read port facing the RTU; operands on CONTINUE carry the same data with a read-only 1W1R window |
| Trap-style callback dispatch for any-hit and intersection | needs trap machinery in the traversal core; the inline proceed loop matches `rayQueryProceedEXT` directly |
| Traversal in SIMT software on the cores | divergent lanes serialize the walk; the RTU interleaves them on one pipeline |
| `NUM_SLOTS` and `NUM_CTX` as independent knobs with slot-owned contexts | extra contexts without a slot never traverse; independent sizes need the pool (§3.3) |
| Dynamic core→RTU-core binding | a CONTINUE could reach another RTU core than its trace |
| A core-wide staging pool | two warps can deadlock on the last entry (§3.1) |
| WAIT held at the execute port | blocks other warps' TRACE bursts and starves the RTU (§3.7) |
