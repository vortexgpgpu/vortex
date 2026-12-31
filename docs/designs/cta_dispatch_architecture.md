# CTA Dispatch Architecture — Design

**Scope:** how a kernel launch becomes running warps — the KMU's grid walk,
the launch bus and its fan-out tree, per-core CTA admission, the
fixed-stride LMEM allocator that makes **clustering** work, the context
tables behind the CTA CSRs, and warp retirement. This is the path from a
host DCR write to a warp executing `csrr` on `VX_CSR_CTA_BLOCK_ID_X`.

| Layer | File |
|---|---|
| Grid walk (device) | [`hw/rtl/VX_kmu.sv`](../../hw/rtl/VX_kmu.sv) |
| Launch bus | [`hw/rtl/interfaces/VX_kmu_bus_if.sv`](../../hw/rtl/interfaces/VX_kmu_bus_if.sv) |
| Launch routers | [`hw/rtl/core/VX_kmu_bus_arb.sv`](../../hw/rtl/core/VX_kmu_bus_arb.sv) |
| Fragment launch master | [`hw/rtl/raster/VX_raster_launch.sv`](../../hw/rtl/raster/VX_raster_launch.sv) |
| CTA dispatcher (per core) | [`hw/rtl/core/VX_cta_dispatch.sv`](../../hw/rtl/core/VX_cta_dispatch.sv) |
| Warp lifecycle | [`hw/rtl/core/VX_scheduler.sv`](../../hw/rtl/core/VX_scheduler.sv) |
| Types | [`hw/rtl/VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv) |
| SimX model | [`sim/simx/kmu/`](../../sim/simx/kmu/), [`sim/simx/cta_dispatcher.cpp`](../../sim/simx/cta_dispatcher.cpp) |
| Host surface | [`sw/runtime/common/queue.cpp`](../../sw/runtime/common/queue.cpp), [`sw/runtime/include/vortex2.h`](../../sw/runtime/include/vortex2.h) |
| Kernel surface | [`sw/kernel/include/vx_spawn2.h`](../../sw/kernel/include/vx_spawn2.h) |

Related: [`kernel_entry_and_dispatch.md`](kernel_entry_and_dispatch.md) covers
what a warp *runs* once launched; [`dxa_async_copy_multicast.md`](dxa_async_copy_multicast.md)
is the main consumer of the clustering contract;
[`command_processor.md`](command_processor.md) covers how the DCR writes
and the `start` pulse get there.

---

## 1. The launch path

![CTA launch path](../assets/img/cta_dispatch_hierarchy.svg)

There is **one KMU per processor** ([`Vortex.sv:84`](../../hw/rtl/Vortex.sv#L84)),
and its stream reaches every core through a tree of `VX_kmu_bus_arb` routers.
Each instance is a **single-stage** router — a merge (N → 1) or a distribute
(1 → M), never a crossbar
([`VX_kmu_bus_arb.sv:59`](../../hw/rtl/core/VX_kmu_bus_arb.sv#L59)): a genuine
N → M would chain the fan-in arbiter and the fan-out mux with no register
between them, so the slave-port `ready` would cross both stages
combinationally. Where a level needs both, it composes two instances around a
registered launch link:

| Level | File | Shape | `dest` digit |
|---|---|---|---|
| Device | [`Vortex.sv:185`](../../hw/rtl/Vortex.sv#L185) | 1 → `VX_CFG_NUM_CLUSTERS` | `KMU_DEST_DIV_DEVICE` |
| Cluster merge | [`VX_cluster.sv:121`](../../hw/rtl/VX_cluster.sv#L121) | 2 → 1 | — |
| Cluster distribute | [`VX_cluster.sv:133`](../../hw/rtl/VX_cluster.sv#L133) | 1 → `NUM_SOCKETS` | `KMU_DEST_DIV_CLUSTER` |
| Socket | [`VX_socket.sv:72`](../../hw/rtl/VX_socket.sv#L72) | 1 → `VX_CFG_SOCKET_SIZE` | `KMU_DEST_DIV_SOCKET` |

`NUM_SOCKETS = UP(VX_CFG_NUM_CORES / VX_CFG_SOCKET_SIZE)`
([`VX_gpu_pkg.sv:149`](../../hw/rtl/VX_gpu_pkg.sv#L149)). The cluster merge is
the only fan-in on the trunk: input 0 is the KMU, input 1 is the cluster's
raster engines — each `VX_raster_launch` is a launch master of its own, and
`VX_graphics` merges them (`NUM_RASTER_CORES` → 1,
[`VX_graphics.sv:194`](../../hw/rtl/VX_graphics.sv#L194)) before they join the
trunk ([`VX_cluster.sv:92-131`](../../hw/rtl/VX_cluster.sv#L92), `EXT_RASTER`
only). The boundary between the merge and the distribute is a registered,
busy-visible launch link, so back-pressure never crosses both stages
combinationally.

At the leaf, `VX_core` passes the bus to `VX_scheduler`, which instantiates
`VX_cta_dispatch` as a child ([`VX_scheduler.sv:86`](../../hw/rtl/core/VX_scheduler.sv#L86)).
The dispatcher is the single owner of CTA launch *and* CTA context: admission,
the LMEM allocator, the context tables, the TID pipeline, and the CSR
read-back. The scheduler keeps only warp lifecycle.

### 1.1 Everything on this path must be visible to `busy`

The routers themselves are **stateless**: pure fan-in/fan-out with a
per-output elastic skid (`OUT_BUF = 3` at every level that fans out more than
one way or crosses a hierarchy boundary), and no busy or occupancy counter of
their own ([`VX_kmu_bus_arb.sv:46-49`](../../hw/rtl/core/VX_kmu_bus_arb.sv#L46)).
That skid is still a place a descriptor can hide: a beat resident in it has
left its producer but not reached a consumer — it is invisible to **both**
ends. Without a liveness term the device reports idle while CTAs are still
queued in the tree, and the host's edge-sensitive idle-wait latches that as
completion.

The liveness therefore lives at the **hierarchy levels**, not in the
transport: each level folds its launch links' `valid` — the beat presented at
its input and any beat resident in a per-output skid — into its own `busy`
combinationally, while the child-busy aggregation stays registered
([`VX_socket.sv:901-908`](../../hw/rtl/VX_socket.sv#L901),
[`VX_cluster.sv:499-510`](../../hw/rtl/VX_cluster.sv#L499),
[`Vortex.sv:296-302`](../../hw/rtl/Vortex.sv#L296); the raster merge folds its
own links at [`VX_graphics.sv:213`](../../hw/rtl/VX_graphics.sv#L213)). At the
source, `kmu_busy` covers the presented cycle; at the sink, the dispatcher's
`busy` covers the accept cycle and not just `state == DISPATCH`
([`VX_cta_dispatch.sv:574`](../../hw/rtl/core/VX_cta_dispatch.sv#L574), §5.5);
between the two, the link-`valid` folds cover every cycle a beat spends in
flight. The busy tree is
`VX_cta_dispatch → VX_scheduler:553 → VX_core:483 → VX_socket:908 → VX_cluster:510 → Vortex:302`.

---

## 2. The launch ABI

### 2.1 The programming surface

The host writes the KMU's DCRs, then pulses `start`. The DCR range begins at
`VX_DCR_KMU_STATE_BEGIN` (`0x010`) and ends just before `VX_DCR_KMU_STATE_END`
(`0x025`). On a device with [tensor memory](tensor_memory.md#launch-and-allocation),
the runtime writes the per-CTA column budget to `VX_DCR_KMU_TMEM_COLS`
(`0x024`) on every launch. A zero budget leaves occupancy unchanged.

`VX_kmu` latches the DCRs and never reads them back, so they must all settle
before `start` — which the command processor's ordered DCR-write path
guarantees.

Two fields are computed by the **host**, not the hardware
([`queue.cpp:375-383`](../../sw/runtime/common/queue.cpp#L375)):

```c
ws_x = NUM_THREADS % block[0];
ws_y = (NUM_THREADS / block[0]) % block[1];
ws_z = (NUM_THREADS / (block[0] * block[1])) % block[2];
```

`WARP_STEP` is the per-warp thread-index delta. Doing the division once on
the host is what lets the dispatcher advance `thread_idx` with three adds and
two compares instead of a divider (§5.3).

The KMU latches the geometry fields at their natural widths, not at 32 bits
([`VX_kmu.sv:45-49`](../../hw/rtl/VX_kmu.sv#L45)): `block_dim` and
`block_size` are `CTA_TID_WIDTH+1` bits and `warp_step` is `CTA_TID_WIDTH`
bits, where `CTA_TID_WIDTH = UP(NW_BITS + NT_BITS)` — a CTA maps to a single
core, so all three are bounded by `NUM_WARPS × NUM_THREADS`, and the runtime
rejects a larger block before writing the DCRs
([`queue.cpp:334-340`](../../sw/runtime/common/queue.cpp#L334)). The `+1`
matters: a full-size block or dimension is `NW·NT` itself, one more than any
thread index, and truncating it to `CTA_TID_WIDTH` bits would wrap it to 0.

`CLUSTER_DIM_{X,Y,Z}` is **internal-only**: not a CSR, and not on the launch
bus. It is sized `NW_WIDTH+1` at the source rather than stored 32-bit and
sliced at each use, because cluster members are co-resident on one core and
therefore bounded by `NUM_WARPS`.

### 2.2 `VX_kmu_bus_if` — the wire contract

```systemverilog
logic                   valid;
logic                   kind;   // KMU_KIND_COMPUTE | KMU_KIND_FRAGMENT
logic                   eop;    // last beat of the message
logic [KMU_DEST_W-1:0]  dest;   // placement hint (fragment only)
logic [KMU_DATAW-1:0]   data;   // a kmu_req_t header, or a payload beat
logic                   ready;
```

The unit of arbitration is a **message**, not a beat: the arbs lock an
input→output pair at the first beat and release on `eop`, never
load-balancing across it. A message is therefore *whatever must land
together*, which differs by kind:

| Kind | Message | `eop` |
|---|---|---|
| COMPUTE | one **cluster** (K CTAs) | last member — `VX_kmu.sv:is_last_r` |
| FRAGMENT | one wave: its header, then its payload beat | the payload beat — `VX_raster_launch.sv` |

A launch is a header beat (`kmu_req_t`), and a launch whose header sets
`has_lane_payload` is followed, inside the same message, by one **payload
beat** carrying its lanes' launch words (`NUM_THREADS × KMU_LANE_PAYLOAD_BITS`
bits). The bus is as wide as the wider of the two beats
(`KMU_DATAW = MAX($bits(kmu_req_t), KMU_LANE_PAYLOAD_DATAW)`), so one payload
beat always suffices. A compute message spans several beats because it is a
whole cluster; `eop` delimits a message, not the beat count. §4.5 is why.

The lock keys on `eop`, deliberately **not** on `valid` falling. `VX_kmu`
holds `valid` high continuously for as long as it has CTAs left to issue, so
the usual "sticky until the request drops" rule would never release and would
starve every other master forever.

The master must hold `valid` bubble-free from the first beat through `eop`.
`VX_kmu` satisfies this trivially (`valid = running`), and it matters: a
mid-message bubble would let another master's beat interleave into the same
output stream, which for a compute message means splitting a cluster.

### 2.3 `kmu_req_t` — every launch is a CTA

A launch is a CTA: a GPGPU kernel's, a graphics geometry stage's (vertex
shading, binning), or a **degenerate** one-warp CTA that a launch master
encodes itself. The raster engine launches each fragment wave as grid
`(1,1,1)`, block index 0, `block_dim = (4 × quads, 1, 1)`, cluster size 1, no
LMEM ([`VX_raster_launch.sv`](../../hw/rtl/raster/VX_raster_launch.sv)), so the
dispatcher admits it like any CTA and knows nothing of fragments.

| Field | Meaning |
|---|---|
| `PC`, `entry` | program image PC and kernel entry PC |
| `param` | kargs pointer |
| `ctx_id` | 8-bit launch identity, bumped every `start`, compute or draw; a draw's fragment launches carry their draw's; the dispatcher does not read it |
| `aligned_lmem_size`, `lmem_slots` | per-CTA LMEM footprint, rounded to `LMEM_SLOT_ALIGN`, and the usable slot mask after any TMEM limit |
| `args` | `grid_dim[3]`, `block_idx[3]`, `block_dim[3]`, `block_size`, `warp_step[3]`, `cluster_size`, `is_first_of_cluster`, at their `CTA_TID_WIDTH`-derived widths (§2.1) |
| `has_lane_payload` | present only under `KMU_LANE_PAYLOAD_ENABLE`: a payload beat follows |

A launch with a lane payload is one warp: its lanes start with the supplied
words in place of computed thread indices, so the dispatcher skips the
thread-index window for it and lands the words in the lane records
(§5.3). `KMU_LANE_PAYLOAD_ENABLE` and `KMU_LANE_PAYLOAD_BITS` are derived in
`VX_define.vh` from the masters that use them (the raster engine's 12-bit
stamp slices); without one the field and the payload logic do not exist.

Two things are worth noticing about what is *not* here:

- **`cluster_size` is a scalar, not `cluster_dim[3]`.** The KMU computes the
  product once per kernel into `cluster_size_r` and broadcasts that
  ([`VX_kmu.sv:97-98`](../../hw/rtl/VX_kmu.sv#L97), `:348`).
- **There is no `cta_id`.** The RTL walk keeps a `cta_id` counter for tracing
  only; it never reaches the bus. A CTA's architectural `VX_CSR_CTA_ID` is
  the *local dispatcher slot* it lands in, assigned on arrival. Two CTAs on
  different cores routinely share one. A kernel that needs a global identity
  reads `block_idx`.

### 2.4 Routing — and why the two kinds differ

The bus's `kind` sideband selects the fan-out rule ([`VX_kmu_bus_arb.sv:187-189`](../../hw/rtl/core/VX_kmu_bus_arb.sv#L187)):

- **COMPUTE** → round-robin over the ready outputs (a grid's tail: below). A
  cluster carries no placement hint, so the fan-out drops its first member on
  any ready core and the message lock keeps the rest with it. This is what
  spreads a grid across the machine.
- **FRAGMENT** → routed by this level's digit of `dest`. Fragment work is
  bin→core affine, and that affinity is what keeps same-pixel blend order
  correct; load-balancing it would break the blend order outright.

The round-robin pointer advances only on `eop`, and `rr_sel` scans
descending from `rr_ptr` so the nearest ready output wins. Since a compute
message is a whole cluster (§4.5), `rr_ptr` advances once per *cluster* — so
clusters, not CTAs, are the unit of load balancing.

Both rules are the same idea: affinity that must not be load-balanced is
expressed as message length, and the arb never has to unpack `data` to
honour it.

**Binding.** A COMPUTE header goes to any ready output, so a busy core's skid
holds up to two CTAs bound to it ahead of admission. That is free while other
CTAs remain for any core that frees a slot, but not at a grid's end: the last
CTAs waited in a busy core's skid for a full CTA while another core idled
(`perf_gate-fp16-mc-nt16`: one CTA waited 1,322 cycles on master). So the
grid's last wave, the CTAs the device holds at once, carries `tail` (VX_kmu,
§3.3) and binds late: only to an output whose skid is empty and whose
consumer's `ready`, sampled while nothing was presented to it
(`idle_ready_r`), was high. With no launch presented, the dispatcher's `ready`
says whether a CTA alone in its cluster would be admitted and started now
(§4.4), and a router's own `ready` says whether any of its outputs could take
a tail CTA (an idle link reads `tail` set), so the rule holds at every fan-out
level. A router acts on `tail` as it registered it a cycle earlier, which
keeps its `ready` a function of its own registers; `tail` only rises within a
launch, so the lag moves the boundary by one CTA. Late binding for every CTA
would pay the bind round trip on each refill for no gain (`rt_raycast-mc`
+1.3–1.9 %). A cluster's followers, locked behind its first member, and
FRAGMENT beats fill the skid by room.

---

## 3. The grid walk

![grid walk](../assets/img/cta_grid_walk.svg)

`VX_kmu` walks the grid **two levels deep**
([`VX_kmu.sv:153-334`](../../hw/rtl/VX_kmu.sv#L153)):

- `intra_offset[i]` advances by 1 and wraps at `dcr_cluster_dim[i]`.
- When the full intra-cluster volume wraps (`group_complete`),
  `group_origin[i]` advances by `dcr_cluster_dim[i]` in (X, Y, Z) order
  against `grid_dim`.
- The effective `block_idx[i] = group_origin[i] + intra_offset[i]`.

The inner level fills a cluster before the outer level moves on, so the K
CTAs of a cluster are **consecutive in dispatch order**. `cluster_dim =
(1,1,1)` — the default — makes every `intra_offset` wrap immediately, which
reproduces the plain row-major walk.

`intra_offset` is sized `NW_WIDTH+1`, not 32 bits: cluster members are
co-resident on one core, so the value is bounded by `NUM_WARPS`, and keeping
it narrow keeps the nested wrap chain narrow.

### 3.1 `is_first_of_cluster` is a register

```systemverilog
reg is_first_r;                      // VX_kmu.sv:80
is_first_r <= group_complete;        // VX_kmu.sv:306
```

It is **not** a combinational `intra_offset == 0` predicate. The next fire
begins a cluster exactly when this one completes one, so the walk tracks it
in lockstep with the counters.

That is a deliberate choice, and it generalises: `block_idx_r` and
`is_first_r` are *registered walk variables*, and every other output field is
a config or walk flop. The KMU's output is a chip-spanning broadcast to every
core's dispatcher, so it carries no combinational logic on the source side
and adds no latency. The 32-bit `block_idx` add stays an internal reg→reg
path (one add per axis), off both the output and the KMU→core route.

### 3.2 An empty grid is not a no-op

```systemverilog
wire grid_nonempty = (dcr_grid_dim[0] != 0)
                  && (dcr_grid_dim[1] != 0)
                  && (dcr_grid_dim[2] != 0);
```

The walk's wrap comparisons test `origin_*_n == dcr_grid_dim[*]`, and a zero
bound can never be reached — so starting the walk on an empty grid would fire
CTAs **forever**. `running <= grid_nonempty` is the guard.

A grid-less `start` is instead a **delegated draw launch**: the KMU walks no
CTAs and forwards the frame kick to the raster engines over
`VX_raster_launch_if`. `raster_start_r` holds `busy` from the start pulse
until every engine acknowledges, so the launch fence always observes the
frame; with no raster engines it self-completes. Hence
`busy = running | raster_start_r` ([`VX_kmu.sv:371`](../../hw/rtl/VX_kmu.sv#L371)).
A draw is a launch like any other: its `start` takes the next `ctx_id`, and
the kick carries it to every engine, whose fragment launches stamp it into
their envelopes (`VX_raster_launch`).

### 3.3 The launch tail

The KMU marks the grid's last wave with the bus's `tail` bit, which the
fan-out binds late (§2.4): `NUM_CLUSTERS × NUM_CORES` times the CTAs a core
holds at once, the most whose LMEM slots (`lmem_slots_r`, TMEM budgets
included) and warps fit, a warp counting only if its registers fit
(`dcr_num_regs` against the dispatcher's `warp_fits` test). A small counter
recounts it one CTA per cycle after a write to the LMEM size, TMEM columns,
register count or block size, and a `start` waits on it like the grid size
below; a cluster's CTAs are counted singly, which can only lengthen the tail.
A CTA that fits no core (refused by the runtime) falls back to the device's
warp slots, `NUM_CLUSTERS × NUM_CORES × NUM_WARPS`. Earlier CTAs bind to any
core with skid room and wait there for its warps, which hides the bind round
trip while every core has work queued. The last wave instead binds where it
starts first (§4.4): with only the free-warp rule, a grid of one CTA per core
lost that queueing at every refill (sgemm_tcu 128³, 8 warps a CTA, 4 cores:
64,334 → 66,422 rtlsim cycles), as with the device's warp slots as the tail
nearly every such grid was all tail; with the wave it pays the bind round trip
on its last CTAs only (65,168). It counts the CTAs left from the grid size, a
product of the grid DCRs that it builds one shift-add per cycle after each
grid-dimension write (`x·y`, then `·z`, each pass ending when the multiplier
has no ones left): a few cycles for any real grid, settled long before
`start`. A `start` that finds it still busy marks every CTA of that launch
`tail`, which costs only the bind round trip on each refill. SimX takes the
same counts from its DCRs (`Kmu::wave_ctas()` at `start`).

---

## 4. CTA admission and LMEM placement

![LMEM slots](../assets/img/cta_lmem_slots.svg)

`NUM_CTA_SLOTS = VX_CFG_NUM_WARPS`
([`VX_cta_dispatch.sv:55`](../../hw/rtl/core/VX_cta_dispatch.sv#L55)) — a core
holds at most one CTA per warp slot. Multiple CTAs co-reside, one slot each;
that co-residence *is* the clustering.

### 4.1 The fixed-stride allocator

Within one kernel every CTA has the same aligned footprint, so LMEM is
partitioned into equal slots of pitch `stride = aligned_lmem_size`. Slot *i*
owns bytes `[i·stride, (i+1)·stride)` **for the whole kernel**.

- **LMEM limit.** The LMEM mask admits the largest *m* in `[1, NUM_WARPS]`
  with `m·stride ≤ LMEM_SIZE`, as a thermometer (`lmem_slots_fit` in
  `VX_gpu_pkg`). It is a kernel constant: the KMU computes it once, beside
  `aligned_lmem_size`, and every launch beat carries it as `lmem_slots`, so each
  CTA is admitted against its own kernel's map, from a flop-driven field.
  `m·stride` is constant-times-variable, so there is no divider. `stride == 0`
  leaves every slot eligible under the LMEM limit. A stride exceeding LMEM clamps to one slot.
- **TMEM limit.** With UMMA, the KMU intersects the LMEM mask with
  `tmem_slots_fit` before registering `lmem_slots`. A nonzero budget rounds
  up to a power of two with a minimum of 32 columns. For example, with 128
  columns per core, a request for 33 columns per CTA allows at most two CTAs.
  The runtime checks that a whole cluster fits before launch. Kernels still
  call `tmem::alloc` to obtain their columns.
- **Standalone admission.** A CTA alone in its cluster (`cluster_size <= 1`)
  takes the lowest free usable slot, a priority encode of
  `lmem_slots & ~slot_valid_r`, and is admitted while any is free. It waits
  for capacity, never for one particular earlier CTA to retire — the way a GPU
  places a CTA wherever an SM has room. It leaves `tail_r` alone.
- **Slot LMEM base** = `base_slot · stride`, a small multiply latched at
  accept into `cur_lmem_base_r` — off the ready path — and exposed as
  `cta_csrs.lmem_addr = VX_MEM_LMEM_BASE_ADDR | cur_lmem_base_r`.
- **Retirement** clears `slot_valid_r[slot]` when the CTA's last warp exits:
  immediate and out of order.

### 4.2 The cluster window

![cluster admission](../assets/img/cta_cluster_sequence.svg)

A first-of-cluster beat (K = `cluster_size` > 1) reserves K **consecutive**
usable slots at the round-robin `tail_r`. It restarts at slot 0 when the window
would overrun the usable range (`lmem_slots`), or when K differs from the last
window's size (`win_k_r`):

```systemverilog
window_ones = cluster_therm(K) & lmem_slots;      // K slots, clamped to the usable count
win_k_new   = (K != win_k_r);
base_zero   = is_first_of_cluster ? (~window_fits_tail | win_k_new) : ~tail_usable;
base_slot   = is_single ? lowest_free_slot : (base_zero ? 0 : tail_r);
admit_ok    = is_single           ? any_free_slot
            : is_first_of_cluster ? ((slot_valid_r & (window_ones << base_slot)) == 0)
            :                       ~slot_valid_r[base_slot];
```

All K must be free **up front**, so the following members never stall
mid-cluster. `tail_r` survives launches and is a multiple of `win_k_r`, so
every window is aligned to its own size and `CTA_ID % CTA_CLUSTER_SIZE` is the
member's rank. A window clamped to the usable count stores `win_k_r = 0`, so
the next window restarts at 0. K is clamped, never rejected: a cluster larger
than co-residency degenerates rather than deadlocking.

The window is a **test, not a claim** — nothing marks the other K−1 slots
reserved. They stay free in `slot_valid_r`, and what protects them is only
that no other CTA reaches this dispatcher before the followers do.

Members 2..K (`is_first = 0`) each take the slot at `tail_r` once it is
free, so member *r* lands at `issuer_base + r·stride`. That is the entire
contiguity contract, and it is what DXA multicast resolves against: the
issuer emits its own LMEM-relative address and the SMEM writer resolves each
receiver as `base + r·smem_stride` — no per-slot base table, no
receiver-side translation. The stride must be `MEM_BLOCK_SIZE`-aligned (the
KMU rounds it) because LMEM is block-addressed; a ragged stride would target
the wrong block.

When the core has an LMEM DMA agent (`VX_CFG_EXT_DXA_ENABLE` or
a WGMMA or UMMA tile buffer) the KMU rounds the stride to a whole LMEM bank row
(`LMEM_NUM_BANKS × XLEN/8` bytes) instead, when that is larger: the agents
move whole bank rows, so DXA multicast steps receivers by whole rows and a
block-major WGMMA operand at `__local_mem()` must start one
([tensor_core_wgmma_engine.md §2.4](tensor_core_wgmma_engine.md#24-shared-memory-descriptors)).
With `VX_CFG_TCU_SWIZZLE_ENABLE` the step is the swizzle's period, `P` bank
rows, so every slot sees the same permutation. This is
`LMEM_SLOT_ALIGN` in `VX_gpu_pkg`, mirrored for SimX and the runtime by
[`lmem_slot.h`](../../sw/common/lmem_slot.h). The bank row exceeds
`MEM_BLOCK_SIZE` only when `LMEM_NUM_BANKS` x XLEN/8 does: with the default
64-byte block, more than 16 LMEM banks at XLEN 32 or more than 8 at XLEN 64
(one bank per thread by default), so narrower cores keep the `MEM_BLOCK_SIZE`
pitch.

`get_cluster_rank()` is derived, never sent:
`CTA_ID % CTA_CLUSTER_SIZE` ([`vx_spawn2.h:133`](../../sw/kernel/include/vx_spawn2.h#L133)).

### 4.3 Why fixed-stride rather than a byte ring

The predecessor was a byte-level ring (`lmem_size_ram`, `head_r`,
`lmem_tail_r`, `free_size_r`, wrap padding, in-head-order reclaim) whose
machinery existed to pack *variable-size* CTAs densely while keeping cluster
members byte-contiguous. But the KMU runs **one kernel at a time** (single
DCR config, sequential walk, one `ctx_id` per launch), so **every resident
CTA has the same `aligned_lmem_size`**. Packing N equal blocks into a ring
yields exactly `floor(LMEM_SIZE / stride)` of them — *identical* to a fixed
partition, but with zero wrap-pad waste and no ring carry chain on the
`kmu_bus_if.ready` handshake. The ring's one advantage is never exercised.

Out-of-order reuse is safe by construction: a freed slot reuses its **own**
region, because slot *i*'s base is pinned at `i·stride`. And cluster
contiguity does not depend on reclaim order — it is established by the
reservation taken at admit.

This matches shipping GPUs: NVIDIA and AMD compute occupancy once at launch
(`max_resident_CTAs ≈ SMEM / smem_per_CTA`, a fixed per-kernel stride), and
Hopper thread-block clusters address peer SMEM by rank as
`peer_base = base + rank·stride`.

### 4.4 Nothing expensive on the ready path

```systemverilog
assign kmu_bus_if.ready = ((state == IDLE) && admit_ok && !rem_warps_write_r
                         && !payload_inflight)                   // KMU_LANE_PAYLOAD_ENABLE only
                       || payload_beat;                          // KMU_LANE_PAYLOAD_ENABLE only
```

The occupancy bound is registered, the LMEM multiply is latched at accept,
and the warp count is captured at accept into `cta_size_r` so retirement
keeps the RAM read port to itself. What remains on the handshake is a mask
compare against `slot_valid_r`.

With `valid` low, `ready` is the idle ready the launch routers bind tail CTAs
by (§2.4): `state == IDLE`, no retirement write, a free slot in the slot map
of the last admitted launch (`idle_usable_r`, all slots after reset), and a
free warp whose registers fit for each warp of a CTA of the last admitted
size (`idle_warps_r`: `cta_size_r` against the count of `free_warps`). A slot
alone does not say the CTA can start: slots are counted by LMEM, up to
`NUM_WARPS`, and a CTA of several warps runs out of warps (or, with a packed
register file, of register sets) first. A core that accepts a CTA it has no
warps for holds it until one of its own CTAs retires, and as a CTA's warps
exit one by one, the waiting CTA launches and the core goes back to IDLE
before any slot frees, so the slot test alone kept binding tail CTAs to the
same busy core: `sim_parts a100-sgemm_tcu` (4 cores, 2 CTAs resident each)
ran 5, 4, 4 and 3 CTAs on its cores, 61,621 cycles against 48,868 once every
core ran 4. The warp count is registered, a cycle old: the dispatcher returns
to IDLE a cycle after its last pick, when the count holds it
(`dispatched_warps`, which keeps clearing in IDLE as the launched warps turn
active), and an exit shows a cycle late. It reads registers only, as an idle
beat's data is arbitrary. It is a placement hint: a launch that then needs a
slot or warps the hint did not show waits as before.

`payload_inflight` and the second term exist only with a lane-payload
master. After a header with `has_lane_payload`, `payload_beat` is set and
the launch's warp fires in the cycle its payload beat is accepted, so a
payload launch takes no more dispatcher cycles than a one-beat launch. The
words land in the warp record `TID_STAGES` cycles after the warp fires, but
`payload_r` is a single bank, so the next payload beat must not overwrite it
while an earlier payload warp is still in that pipeline (`payload_inflight`).
The hold sits on the header, so the payload beat behind it is always taken
at once and a fragment launch fires the cycle after its header, as a
one-beat launch does. Every header is held, a compute one too: decoding
`has_lane_payload` into the ready path would add a data term to it, and
holding the payload beat instead fires the next fragment a cycle earlier,
which moves the fragment warps' issue interleaving without gaining cycles
(raster NT=4 +35 cycles, 0.07 %). Pipelining the words instead would cost
`NUM_THREADS × LANE_LAUNCH_BITS` per stage — the whole record replicated.

### 4.5 What actually keeps a cluster on one core

Everything above describes what a dispatcher does once a cluster's members
reach it. None of it explains why they reach the *same* dispatcher — and
nothing in `VX_cta_dispatch` does. **The launch bus is what pins them.**

A compute message is one **cluster**, not one CTA. `VX_kmu` marks `eop` on
the cluster's last member, and every `VX_kmu_bus_arb` level locks its
input→output pair from a message's first beat until `eop`. So the fan-out
picks a ready core for the first member, and the lock delivers every follower
to that same core. Clusters — not CTAs — are what round-robin across the
machine, because `rr_ptr` advances only on `eop`.

This is deliberately the *same* mechanism that keeps fragments bin→core
affine (§2.4). Both are affinity that must not be load-balanced, so both are
expressed as message length rather than as a second, parallel lock.

`cluster_dim = (1,1,1)` — the default — makes every CTA its own message:
`eop` is 1 on every compute beat, the lock never engages for compute, and the
stream is the plain per-CTA round-robin, bit for bit.

`eop` is the walk's own `group_complete` predicate, registered one beat early
([`VX_kmu.sv:213-241`](../../hw/rtl/VX_kmu.sv#L213)). Both properties matter:

- **Derived from the walk**, using the same wrap flags the walk latches, so it
  cannot drift from the CTA it describes. A separate counter over
  `cluster_size` would be a second source of truth for the same predicate, and
  it could disagree — `cluster_size` is a *registered* product while the walk
  reads `dcr_cluster_dim` combinationally, and the product is truncated to
  `NW_WIDTH+1` bits. Either gap ends a grid on a beat with `eop` low, which
  latches the arbiters' lock with no `eop` ever arriving: the launch stream
  wedges until reset. A `RUNTIME_ASSERT` ties the two derivations together so a
  future edit cannot reintroduce the drift silently.
- **Registered**, because every field this module drives onto the bus is
  (§3.1).

Two preconditions make this sound, both already enforced:

- **`grid_dim` must be a whole multiple of `cluster_dim` per axis.** The walk
  advances `group_origin` by `cluster_dim` and tests `origin_*_n ==
  grid_dim[*]`, so a non-multiple would never hit the bound and the walk would
  emit CTAs forever. The runtime rejects it with `VX_ERR_INVALID_VALUE`
  ([`queue.cpp:308-318`](../../sw/runtime/common/queue.cpp#L308)). It also
  guarantees each cluster is complete, so `running` always drops on an `eop`
  beat and the message never truncates.
- **`cluster_dim` is never 0.** The runtime normalises zeros to 1; the KMU's
  DCR block resets it to (1,1,1) for the legacy path that writes DCRs
  directly, and the counter clamps a 0 product to 1. A zero would otherwise
  make `eop` unreachable and lock the stream permanently.

SimX has no bus, so its `Kmu` carries the routing itself: the destination is
fixed **before** a message is sent — a locked cluster's remaining members go
only to the core that took the first, and a new message goes to the nearest
ready core from the round-robin pointer, as the RTL fan-out picks the nearest
ready output
([`kmu.cpp:122-156`](../../sim/simx/kmu/kmu.cpp#L122)).

**Why this is load-bearing rather than an optimisation.** The obvious
consequence of a split cluster is that LMEM peers resolve to another CTA's
region — a silent wrong answer. The *first* consequence is a deadlock, and it
lands earlier: a cluster rendezvous uses `vortex::group_barrier`, which
deliberately does not embed the caller's CTA id, so all members share **one
per-core hardware bar_unit slot**
([`vx_barrier.h:100-112`](../../sw/kernel/include/vx_barrier.h#L100)). Split a
K-member cluster across two cores and each core sees fewer than K arrivals
against a `num_peers` of K, and both sides wait forever — before any
multicast is issued.

The same sharing is why a cluster smaller than the core's CTA capacity puts
its rendezvous in its rank-0 CTA's slot (`group_barrier`'s `cta_slot`,
`get_local_group_id() - get_cluster_rank()`): the window alignment makes that
slot unique per resident cluster. On one slot for the whole core, one
cluster's arrivals complete another's generation, and an issuer multicasts
before its own receivers are ready (`sgemm_tcu_wg-mcast-nw32`, four
clusters of 2 per core, computes wrong results that way).

Verified on `cta_cluster` (K = `NUM_WARPS` = 4), which hangs at `--cores=2`
without the message lock and passes with it, on both SimX and rtlsim. §11.

### 4.6 Register-file occupancy

The register file need not hold a full register set for every warp slot
([register_file.md](register_file.md) is the home of this mechanism; this
section gives the dispatcher's part). Each of the core's NC =
`ISSUE_WIDTH × NUM_OPCS` operand collectors holds `VX_CFG_GPR_ROWS`
warp-registers; warp `w` takes register set `w / NC` of collector `w mod NC`
and fits iff `(w / NC + 1) · R ≤ GPR_ROWS`, where R is the launch's register
count (`VX_DCR_KMU_NUM_REGS`; 0 is every register) rounded up to a multiple
of `GPR_ALIGN` (register_file.md §3.8). The fitting slots are a
prefix, the first `min(NUM_WARPS, (GPR_ROWS / R) · NC)`. On the `h100` and
`a100` profiles (256 rows of 64-bit registers per collector, the parts'
256 KB) that is 4, 8, 16 or 32 warps at 256, 128, 64 or 32 registers per
thread, the parts' occupancy at twice the count of their 32-bit registers.

- **Admission.** When it accepts a CTA from idle, the dispatcher latches the
  fit mask (`warp_fits_r`) and the register layout (`gpr_layout`), and places
  warps only in fitting slots. A CTA's warps, and a cluster's CTAs, must fit
  together: the runtime refuses a larger launch with
  `VX_ERR_OUT_OF_RESOURCES` (`check_launch_admission`), and the dispatcher
  asserts it. A grid-less draw kick admits no CTA and is not checked; its
  fragment warps are single-warp CTAs.
- **Spawned warps.** `resident_mask` (the latched fit) gates `wspawn`, and
  `VX_CSR_RESIDENT_WARPS` (`0xFC5`) reads the count, so the legacy
  `vx_start` and `vx_spawn_threads` start only warps whose registers fit.
- **Drained core.** The layout reloads only at a new launch, and the command
  processor's launch sequencer starts a launch only after the previous one
  has drained, so two kernels with different register counts are never
  resident together. `VX_scheduler` (simulation) and SimX's dispatcher
  assert it; `kernel-regs-256-b2b` alternates register counts back to back.

---

## 5. Dispatcher microarchitecture

![dispatcher microarchitecture](../assets/img/cta_dispatch_microarchitecture.svg)

### 5.1 The FSM

Two states ([`:122-123`](../../hw/rtl/core/VX_cta_dispatch.sv#L122)). `IDLE`
accepts one CTA (latching the descriptor, claiming `base_slot`, advancing
`tail_r` for a cluster member); `DISPATCH` emits one warp per cycle until `is_last_warp`. Because
`ready` is gated on `state == IDLE`, admission and expansion never overlap:
the KMU sees back-pressure for the whole expansion and holds the next CTA on
the wire with `valid` still high — which is exactly why the arb lock must key
on `eop`. A CTA of N threads expands over `ceil(N / NUM_THREADS)` cycles, so
the dispatcher, not the KMU, sets the launch rate.

### 5.2 Warp expansion

Each issue slice (`wid % ISSUE_WIDTH`) offers its lowest free warp, from a
`VX_priority_encoder` over `~(active_warps | dispatched_warps)`;
`dispatched_warps` prevents offering the same warp twice before the scheduler
marks it active: a warp's bit is set as it is picked and drops once the warp
shows in `active_warps`. A slot freed by an earlier warp of the same CTA is thus
free for its later ranks.

A CTA's warp rank r runs on slice `(s0 + r) % ISSUE_WIDTH`, where s0, the slice
of rank 0, is the first slice with a free warp in round-robin order from
`slice_rr_r`. Any `ISSUE_WIDTH` consecutive ranks, so every WGMMA warpgroup, sit
on distinct slices, as each warp of an NVIDIA warpgroup sits on its own SM
sub-partition. A later rank waits for a free warp on its own slice instead of
taking one on another slice. Ranks launch in order, at most one per lane per
cycle, and `slice_rr_r` moves past the last rank launched. A single-warp CTA is
placed as before: on the first slice with a free warp.

A cluster's later members start exactly at `slice_rr_r` and wait for it, rather
than take the first free slice, so a cluster's warps take consecutive slices from
its first member's. A waiting rank is released by a warp of its slice retiring.
Launched warps do not wait on a CTA still being launched, except cluster members
at a cluster barrier. W consecutive warps hold at most `ceil(W / ISSUE_WIDTH)`
warps of any slice, so a cluster that fits the core by warp count also fits it
by slice, and the warps it waits for belong to earlier CTAs, which never wait on
it. Were a later member to take the first free slice, a slice held for a moment
by an earlier cluster's warp would shift it, and a cluster that fills the core
could end with a rank waiting on a slice its own members hold.
`sgemm_tcu_wg-mcast-iw4` runs that case.

When a CTA's warp count is not a multiple of `ISSUE_WIDTH`, the next CTA starts
on the slice after its last warp, so slices fill evenly and occupancy by warp
count is kept.

`NUM_THREADS` is a power of two, so every divide is a bit slice
([`:226-244`](../../hw/rtl/core/VX_cta_dispatch.sv#L226)):

```systemverilog
cta_num_warps   = block_size_r[hi] + |block_size_r[lo];   // ceil(block_size / NT)
block_size_next = {block_size_r[hi] - 1, block_size_r[lo]};
is_full_warp    = |block_size_cur[hi];
partial_tmask   = (1 << block_size_cur[lo]) - 1;
```

`block_size_cur = warp_fire_r ? block_size_next : block_size_r` — the
registered `block_size_r` retires the previously latched warp's threads a
cycle late, so the count left for the warp being latched now excludes them.

### 5.3 Context tables and the TID ripple

Storing per-warp context as full-record flops is too expensive, so it lives
in two `VX_dp_ram`s (both `RDW_MODE="R"`, `OUT_REG=1`):

- **`cta_ctx_ram`** — per CTA slot: `cta_size`, `block_idx[3]`,
  `block_dim[3]`, `grid_dim[3]`, `entry`, `param`, `lmem_addr`,
  `cluster_size`. Written at launch, read by `csr_rd_cta_id`.
- **`cta_warp_ram`** — per warp: `cta_rank` and `lane_launch[NUM_THREADS]`.
  Written by the TID pipeline, read by `csr_rd_wid`.

SimX derives each lane's thread coordinate by **division at CSR-read time**.
RTL cannot afford a runtime divider, so it precomputes all lanes at launch:
lane 0 is the warp base, each later lane is +1 in X with a single carry into
Y then Z. The expansion is a serial ripple, so it is pipelined `TID_STEP = 2`
lanes/cycle over `TID_STAGES = ceil((NUM_THREADS-1)/2)` stages. The added
write latency is hidden because `cta_warp_ram` is read many cycles after
launch (fetch/decode/issue ≫ `TID_STAGES`). This has no SimX counterpart.
The stages carry `block_dim` at its full `CTA_TID_WIDTH+1` width: a dimension
spans `1..NW·NT` *inclusive*, one bit more than a thread index, and a
truncated full-width dimension would read as 0 and make every lane wrap
([`:665-669`](../../hw/rtl/core/VX_cta_dispatch.sv#L665)).

**`lane_launch` is an overlay, not a concatenation** ([`cta_lane_t`,
`VX_gpu_pkg.sv:838-854`](../../hw/rtl/VX_gpu_pkg.sv#L838)). A warp is
launched *either* with its lanes' expanded `{x,y,z}` thread indices (read as
`CTA_THREAD_ID_*`) *or* with the launch words its launch supplied (the
raster engine's stamp slices, read as `FRAG_*`). They are alternatives, not
companions: a launch with a lane payload computes no thread index, exactly as
a real GPU's fragment shader has `gl_FragCoord` and no `threadIdx`. So they
are one resource. A packed union cannot express the overlay — its members
must be equal-width, and either view may be the wider one — so `cta_lane_t`
is the raw `LANE_LAUNCH_BITS` vector: both views sit in the low bits and each
reader takes its own slice. Which view a warp holds is a property of the
**warp**, not of whatever launch the header stage is holding, so
`is_payload_warp` rides the pipeline alongside it. The RAM is only `NUM_WARPS` deep and therefore
entirely width-bound in BRAM — the lane width is what costs area.

A quad's four lanes share **one** stamp (lane *l* holds slice `l & 3`), so
`FRAG_LANE_BITS = FRAG_STAMP_BITS / 4` — a quarter of a naive per-lane copy.

### 5.4 Retirement

`warp_done` is `tmc_valid && (tmc.tmask == 0)`
([`VX_scheduler.sv:84`](../../hw/rtl/core/VX_scheduler.sv#L84)) — a warp
retires by masking all its threads off. The decode is a three-stage pipeline:

| | |
|---|---|
| T0 | `done_slot = cta_slot_per_warp_r[warp_done_wid]` — a flop array, so the combinational read skips the registered `raddr` a DP-RAM would need |
| T1 | `warp_done_r` / `done_slot_r` latched; `rem_warps_ram` read issued (retirement exclusively owns the read port) |
| T2 | `cta_done = (rem_warps_rdata_fwd == 1)` → `slot_valid_r[slot] <= 0` |

Back-to-back retirements to the same slot need write forwarding, and it takes
**two** shadow stages because `RDW_MODE="R"` + `OUT_REG=1` means a read
sampled in the same cycle as a write returns the pre-write value — so the
write stays invisible for two cycles. `_r` covers the 1-cycle gap, `_rr` the
2-cycle gap.

### 5.5 `busy`

```systemverilog
assign busy = (state == DISPATCH) || kmu_bus_if_fire;
```

The accept→DISPATCH transition is registered, so gating on `state` alone
leaves the accept cycle un-busy. At `SOCKET_SIZE > 1` the socket busy
aggregation is itself registered, so on the final CTA `kmu_busy` drops before
the buffered per-core busy rises — a 1-cycle device-idle gap the host's
edge-sensitive wait latches as premature completion. Covering the accept
cycle closes it.

### 5.6 Every launch enters at the image base

The dispatcher keeps no record of which warp slots or lanes have run the
kernel prologue: every warp it launches starts at `cta_PC`, the image base,
and runs the same fixed prologue
([kernel_entry_and_dispatch.md](kernel_entry_and_dispatch.md) §3.6). The
prologue's per-lane values come from the CSR unit (`VX_CSR_STACK_PTR`,
`VX_CSR_TLS_PTR`), so a warp's instruction count does not depend on which slot
it lands in or what that slot ran before. A per-lane or per-slot first-use
record would make the count follow warp concurrency, which differs between
SimX and the RTL.

---

## 6. The dispatcher ↔ scheduler contract

![launch sequence](../assets/img/cta_launch_sequence.svg)

Only `VX_scheduler` may be the `.master` of `VX_sched_csr_if`, so the
dispatcher exposes a **plain-signal data contract** — no interface ownership
transfer, no modport conflict — which the scheduler wires into
`sched_csr_if`:

```systemverilog
input  wire [NW_WIDTH-1:0]       csr_rd_wid;       // = sched_csr_if.csr_rd_wid
input  wire [NCTA_WIDTH-1:0]     csr_rd_cta_id;    // = sched_csr_if.csr_rd_cta_id
output cta_csrs_t                cta_rd_csrs;      // -> sched_csr_if.cta_csrs
output cta_lane_t [NT-1:0]       cta_rd_lane;      // -> sched_csr_if.cta_lane
input  wire [NW_WIDTH-1:0]       schedule_wid;     // scheduled warp ->
output wire [NCTA_WIDTH-1:0]     schedule_cta_id;  //   its CTA id
```

The scheduler retains exactly the two couplings that mutate scheduler-owned
warp state:

1. **Warp activation** on `cta_fire`/`cta_wid`/`cta_PC`/`cta_tmask`
   — writes `active_warps`, `warp_pcs`, `thread_masks`
   ([`VX_scheduler.sv:175-180`](../../hw/rtl/core/VX_scheduler.sv#L175)).
2. **`mscratch_r`** latched from `cta_param`. Per-warp state written from
   three sources (CTA launch, CSR write, wspawn), so it stays in the
   scheduler.

### 6.1 `cta_id` travels with the instruction

`cta_id` is not looked up at CSR-read time — it rides the pipeline. The
dispatcher latches `wid → cta_id` at launch (`cta_id_per_warp_r`); the
scheduler indexes that with `schedule_wid` and stamps `schedule_cta_id` into
the instruction header at issue
([`VX_scheduler.sv:504`](../../hw/rtl/core/VX_scheduler.sv#L504)); the CSR
unit reads it back out of the header
(`read_cta_id = execute_if.data.header.cta_id`,
[`VX_csr_unit.sv:111`](../../hw/rtl/core/VX_csr_unit.sv#L111)). So by the time
a `csrr` executes, its `cta_id` is already in hand and the read is a direct
RAM index — one cycle, no reverse lookup, no divider.

---

## 7. The CTA CSR surface

Uniform (per-warp / per-CTA) CSRs resolve in `VX_csr_data.sv:210-224` from
`sched_csr_if.cta_csrs`; per-lane CSRs resolve in `VX_csr_unit.sv:216-221`
from `cta_lane`.

| CSR | Addr | Source |
|---|---|---|
| `VX_CSR_CTA_ID` | `0xCD0` | local dispatcher slot |
| `VX_CSR_CTA_RANK` | `0xCD1` | `cta_warp_ram.cta_rank` |
| `VX_CSR_CTA_SIZE` | `0xCD2` | `cta_ctx_ram.cta_size` |
| `VX_CSR_CTA_THREAD_ID_{X,Y,Z}` | `0xCD3`–`0xCD5` | `cta_lane` low `CTA_TID_LANE_BITS` slice (per lane) |
| `VX_CSR_CTA_BLOCK_ID_{X,Y,Z}` | `0xCD6`–`0xCD8` | `cta_ctx_ram.block_idx` |
| `VX_CSR_CTA_BLOCK_DIM_{X,Y,Z}` | `0xCD9`–`0xCDB` | `cta_ctx_ram.block_dim` |
| `VX_CSR_CTA_GRID_DIM_{X,Y,Z}` | `0xCDC`–`0xCDE` | `cta_ctx_ram.grid_dim` |
| `VX_CSR_CTA_LMEM_ADDR` | `0xCDF` | `cta_ctx_ram.lmem_addr` |
| `VX_CSR_CTA_CLUSTER_SIZE` | `0xCE0` | `cta_ctx_ram.cluster_size` |
| `VX_CSR_CTA_ENTRY` | `0xCE1` | `cta_ctx_ram.entry` |
| `VX_CSR_FRAG_POS` / `VX_CSR_FRAG_PID` | `0xCE2`–`0xCE3` | `cta_lane` low `FRAG_LANE_BITS` slice, quad-gathered (per lane, `EXT_RASTER`) |
| `VX_CSR_STACK_PTR` | `0xCE6` | `VX_MEM_STACK_BASE_ADDR − (mhartid << VX_MEM_STACK_LOG2_SIZE)` (per lane) |
| `VX_CSR_TLS_PTR` | `0xCE7` | TLS base + (`mhartid` << log2), from `VX_DCR_BASE_TLS_LO/HI` (per lane) |

`FRAG_*` and `CTA_THREAD_ID_*` read the two views of the same lane bits — the
CSR unit takes the slice the accessed CSR calls for
([`VX_csr_unit.sv:152`](../../hw/rtl/core/VX_csr_unit.sv#L152), [`:188`](../../hw/rtl/core/VX_csr_unit.sv#L188));
for `FRAG_*` it gathers the four quarter-slices of the lane's quad back into
one stamp.

The stack and TLS pointers are a base the CSR unit forms at decode, from the
request's first hart id, with a lane field on top. The core's share of each
base changes only with the DCRs, so it is registered; a request adds only its
warp's share in the low bits, and the carry selects the registered high part
or its neighbour. Both bases are multiples of
`NUM_LANES` fields: the stack window top is aligned to `NUM_THREADS` stacks,
and the loader aligns the TLS base to `NUM_THREADS` blocks. So lane i's value
is a concatenation, `{base, i}` shifted by the stride, except that the stack
pointer runs downward: lane 0 takes its own base and lane i > 0 the field
`NUM_LANES − i` over the request's last stack.

Kernel-side helpers ([`vx_spawn2.h`](../../sw/kernel/include/vx_spawn2.h)):
`get_local_group_id()` → `CTA_ID`, `get_cluster_size()` → `CTA_CLUSTER_SIZE`,
`get_cluster_rank()` → `CTA_ID % cluster_size`, `get_sub_group_id()` →
`CTA_RANK`, `get_num_sub_groups()` → `CTA_SIZE`, `__local_mem()` →
`CTA_LMEM_ADDR`.

Host-side, `cluster_dim[3]` is a field of `vx_launch_info_t`
([`vortex2.h:202`](../../sw/runtime/include/vortex2.h#L202)).

---

## 8. Parallelism and scaling

| Axis | Scales with | Note |
|---|---|---|
| CTAs in flight per core | `NUM_WARPS` | one slot per warp; `min` with `floor(LMEM/stride)` |
| Warps per CTA | `ceil(block_size / NUM_THREADS)` | expansion cost in cycles |
| Launch rate | 1 CTA per `ceil(block_size/NT)` cycles per core | dispatcher-limited, not KMU-limited |
| Cores fed | `NUM_CLUSTERS × NUM_CORES` | one KMU, a single-stage router per hierarchy level |
| Cluster size K | ≤ the usable slot count (`lmem_slots`) | clamped, not rejected |

The KMU is a **single serial walker** for the whole device: one CTA per
cycle, maximum. With enough cores that is the launch bottleneck for
short-CTA kernels — a CTA that expands to one warp consumes one dispatcher
cycle, so a device of N cores cannot start more than one CTA per cycle in
aggregate regardless of N. It is not a bottleneck for realistic CTA sizes,
where expansion dominates.

Area scales as: `cta_ctx_ram` is `NUM_CTA_MAX`-deep (`= NUM_WARPS`), and
`cta_warp_ram` is `NUM_WARPS`-deep × `NUM_THREADS × LANE_LAUNCH_BITS` wide —
the latter is width-bound, which is what motivates the lane overlay (§5.3).
`TID_STAGES` grows with `NUM_THREADS`, which is invisible at NT=4 and is what
makes `payload_inflight` necessary by NT=16.

---

## 9. The SimX model

SimX is the structural reference this design mirrors: a single
[`CtaDispatcher`](../../sim/simx/cta_dispatcher.cpp) owns CTA launch *and*
context (no separate storage object), `step()` returns the full
`cta_warp_record_t`, and the scheduler owns it as a child, copying the record
into per-warp state via `activate_warp(wid, rec)`. The fixed-stride allocator
mirrors line for line (`usable_slots()`, the lowest free slot for a single
CTA, the round-robin `tail_slot_` and `win_k_` for a cluster), and the
`sim_gate` cases hold the two models' cycle counts within their tolerance.

The KMU→core transport is modelled as per-core **launch lanes**: each lane is
a registered boundary stage feeding the dispatcher's endpoint, and the KMU
paces every core with explicit accounting
([`kmu.cpp`](../../sim/simx/kmu/kmu.cpp)). The dispatcher returns a
`kmu_credit_t` when it admits a launch or its idle ready (§4.4) changes
([`cta_dispatcher.cpp`](../../sim/simx/cta_dispatcher.cpp)). With several
cores the KMU binds a tail message (§2.4) only to a core with none of its
launches in flight that last reported idle ready, acting, as the routers do,
on the tail of the CTA presented a cycle earlier. Every other launch is paced
by `LAUNCH_CREDITS = 2`, the two-entry skid made explicit. Pacing rests
on slot accounting rather than on peeking at the consumer's state. The lanes
are flat, one per core, so the model is exact while a single level of the tree
fans out; where two levels fan out (several clusters of
several cores, or several sockets of several cores) the upper level's shared
skids are not modelled.

The differences are deliberate, not drift:

| | RTL | SimX |
|---|---|---|
| Per-lane thread index | precomputed at launch by the TID ripple | divided at CSR-read time |
| CTA/warp context | BRAM (`cta_ctx_ram`, `cta_warp_ram`) | plain struct fields |
| `usable_slots` | `lmem_slots` thermometer from the KMU | `lmem_capacity_ / stride` |
| Bus payload | `cluster_size` (scalar), `aligned_lmem_size`, `lmem_slots` | `cluster_dim[3]`, raw `lmem_size` |
| `cta_id` on the bus | absent | present (model-only, unused as identity) |
| Stride rounding | in the KMU | in the dispatcher |
| Launch pacing | skid room; tail CTAs late-bound on the sampled idle `ready` | `LAUNCH_CREDITS = 2`; tail CTAs on the idle-ready messages |

A fragment wave is a launch on both sides: the cluster's raster engine packs
covered quads into warps and sends each to its owner core, where a per-core
[`LaunchMerge`](../../sim/simx/kmu/launch_merge.h) interleaves it with the
KMU's CTAs ahead of the dispatcher. The RTL merges the two streams once per
cluster, ahead of the fan-out to its cores; SimX merges per core because its
KMU lanes are per core, so the cluster merge's head-of-line blocking between
cores is not modelled. The dispatcher admits it into a CTA slot like any CTA
and lands its lane words in the warp's `lane_launch` instead of thread
indices. As in the RTL, the payload beat is a message of its own: after a
header the merge takes nothing but that master's payload beat, and the
dispatcher takes no header until the last payload warp's record is written
(`payload_inflight`), so a held header holds the merge and, through the
lane's back-pressure, the raster launch builder. The merge returns the dispatcher's
idle ready to the KMU, and an admission only for the KMU's own CTAs.

The `cluster_dim[3]`-vs-`cluster_size` split is a real ABI divergence, though
a benign one — SimX computes the product where RTL receives it
([`cta_dispatcher.cpp:108-111`](../../sim/simx/cta_dispatcher.cpp#L108)).

---

## 10. Open items

1. **Raster fan-in latency behind a compute cluster.** The cluster merge arb
   is the one with two inputs (the KMU trunk and the cluster's merged raster
   stream), and its fan-in lock masks the other input for the length of a
   message. A compute cluster
   therefore holds the merged stream for K beats — including any cycles the
   KMU spends back-pressured — and fragment dispatch waits. In the other
   direction a fragment launch holds the merge and the fan-outs for its two
   beats, longer when its header waits at the dispatcher for the previous
   payload warp's record (`payload_inflight`), and sibling cores' compute CTAs
   wait; the 2-deep output buffers (`OUT_BUF = 3`) at each fan-out level hide
   most of it and should stay that deep with a lane-payload master. Compute
   costs nothing here today (`cluster_dim` is (1,1,1) on every graphics path,
   so a compute message is one beat) and both are latency effects, not
   correctness ones. It becomes real only if a geometry stage ever launches
   clustered while raster is pushing. The fix then is to keep the distribute
   lock (co-residency) while releasing the merge between a cluster's beats —
   but that needs a cluster sideband and a `sel` that exempts fragments, which
   is more area for a case that does not exist yet.

2. **Cluster larger than co-residency degenerates.** `cluster_k` is clamped to
   the usable slot count, `lmem_slots` (§4.2), so the window test reserves fewer slots than the
   message has members. The extra members still land on the same core (the
   lock holds) but serialise into slots as they free, and are not
   co-resident — so a `group_barrier` rendezvous over the full K would
   deadlock. Clamping keeps the allocator from deadlocking; it does not make
   an oversized cluster work. The runtime does not reject
   `cluster_size > floor(LMEM/stride)`.

3. **Cross-core (DXA Path B) multicast.** Contiguity is local per core, and
   receiver bases on other cores have no rendezvous (the issuer is intra-core
   only). A cross-core DSMEM path would need a new mechanism. This is a
   designed boundary, not a gap.

4. **Concurrent multi-kernel residency.** Fixed-stride slots assume a single
   resident kernel (true today: one `ctx_id` at a time). Two kernels with
   different `aligned_lmem_size` co-resident would need per-context stride.

5. **Retirement RDW cleanup.** `rem_warps_ram` uses `RDW_MODE="R"` with
   two-tier write forwarding
   ([`:285-288`](../../hw/rtl/core/VX_cta_dispatch.sv#L285)); switching to
   `RDW_MODE="W"` collapses the `_rr` shadow and the second compare (§5.4).

6. **PPA quantification.** The fixed-stride allocator's expected −672 flops
   and critical-path removal have no before/after Yosys/OpenSTA report;
   relevant to the U55C @ 300 MHz target. The cluster `eop` adds one flop plus
   a three-way compare on the walk's next state to `VX_kmu`, unmeasured but
   reg→reg and off the output path.

**Superseded directions** (recorded to avoid revival): the
`VX_cta_table_if.sv` interface and the three dispatcher translation tables
(`slot_to_lmem_base_r`, `slot_to_wid_base_r`, `wid_to_lmem_base_r`) plus the
DXA receive-side translator in `VX_mem_unit.sv` — all **deleted** in favour
of the contiguity + stride-arithmetic model. (`cta_slot_per_warp_r` is
correctly retained for retirement.)

---

## 11. Verification

| Test | Covers |
|---|---|
| [`tests/regression/cta_cluster/`](../../tests/regression/cta_cluster/) | `cluster_dim` launch + DXA multicast broadcast SAXPY; K fills one core |
| [`tests/regression/dxa_copy_mcast/`](../../tests/regression/dxa_copy_mcast/) | multicast against the stride contract (5 CI cells) |
| [`tests/regression/sgemm2_dxa_mcast/`](../../tests/regression/sgemm2_dxa_mcast/) | multicast under a real GEMM |
| [`tests/regression/sgemm_tcu_wg/`](../../tests/regression/sgemm_tcu_wg/) (`MCAST=2`) | multicast + TCU workgroup |

### 11.1 The coverage shape

Multi-core itself is well covered — 65 of the catalog's ~550 cells run
`shape.cores > 1` or `shape.clusters > 1`, across `sgemm`, `diverge`,
`gfx_draw3d`, `dogfood`, `amo`, `occupancy` and more. What matters for §4.5 is
narrower: **only four apps set `cluster_dim` at all**, and they are the only
ones that can exercise the message lock.

| App | Uses `cluster_dim` | Multi-core cells |
|---|---|---|
| `cta_cluster` | yes — K = `NUM_WARPS` | `cta_cluster-mc`, `cta_cluster-2c2s` |
| `dxa_copy_mcast` | yes — K = receiver count | `dxa_copy_mcast-mc`, `dxa_copy_mcast-2c2s` |
| `sgemm2_dxa_mcast` | yes | `sgemm2_dxa_mcast-mc` |
| `sgemm_tcu_wg` (`MCAST`) | yes | `sgemm_tcu_wg-mcast-mc` |

Before those cells, every one of the 18 cluster/multicast cells ran at 1
cluster × 1 core, where each fan-out level is 1-wide and the lock never
engages — and `cta_cluster`, the dedicated cluster test, was not in the
catalog at all. That is precisely why §4.5 could regress unnoticed: the
mechanism had **zero** coverage while the surrounding multi-core paths had
plenty.

`-mc` (2 cores) exercises the cluster-level arb's fan-out lock; `-2c2s`
(2 clusters × 2 cores) additionally locks the device-level arb, so the two
together cover both fan-out levels a cluster traverses.

### 11.2 Results

All cells run `xlen: [32, 64]` on both drivers, per the `dxa.yaml` defaults.
`--cores=2 --l2cache` is the configuration that deadlocks without the message
lock — the `l2cache` is not incidental: `cores ≥ 2` without a shared L2 is
independently broken, so it has to be enabled for the cell to be testing
clustering rather than that.

| Test | Topology | 32-bit | 64-bit |
|---|---|---|---|
| `cta_cluster-1` | 1 core | simx, rtlsim | simx, rtlsim |
| `cta_cluster-mc` | 2 cores + L2 | simx, rtlsim | simx, rtlsim |
| `cta_cluster-2c2s` | 2 clusters × 2 cores + L2 | simx, rtlsim | simx, rtlsim |
| `dxa_copy_mcast-mc` | 2 cores + L2 | simx, rtlsim | simx, rtlsim |
| `dxa_copy_mcast-2c2s` | 2 clusters × 2 cores + L2 | simx, rtlsim | simx, rtlsim |
| `sgemm2_dxa_mcast-mc` | 2 cores + L2 | simx, rtlsim | — |
| `sgemm_tcu_wg-mcast-mc` | 2 cores + L2 | simx, rtlsim | — |

`cta_cluster-mc` is the direct guard: it is the configuration measured to
deadlock without the message lock, on the app whose whole purpose is to
exercise `cluster_dim`.

### 11.3 What is still uncovered

- **No `sim_gate` cell exercises the lock.** Every parity cell runs either
  `cluster_dim = 1` or a single core, so none of them constrains SimX and RTL
  to agree on *clustered* multi-core timing. The two models arrive at
  co-residency differently — the RTL fan-out picks a ready core, SimX hands the
  cluster to whichever core asks first — so their cycles may legitimately
  differ there. A parity cell would need its tolerance justified rather than
  assumed, which is why one is not added here.
- **`model_parity-copy-mcast` and `model_parity-wgmma-dxa-mcast` are
  `known_issue` xfails** for a pre-existing reason (SimX does not model the
  decoupled LSU pending pool; ~9% cycle gap). They are not checking anything, so
  the live parity signal for the launch path is `model_parity-sgemm2-dxa-mcast`.
