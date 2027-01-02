# Load/Store Unit (LSU) — Design

**Scope:** the path a memory instruction takes from the execute stage to the
data cache or local memory and back — address generation and the stack
interleave, per-lane classification and formatting, fence ordering,
multi-packet tracking, the shared memory scheduler and its outstanding pool,
address-class steering, coalescing, and the response path. Covers the RTL
([`VX_lsu_unit.sv`](../../hw/rtl/core/VX_lsu_unit.sv),
[`VX_lsu_block.sv`](../../hw/rtl/core/VX_lsu_block.sv),
[`VX_lsu_agu.sv`](../../hw/rtl/core/VX_lsu_agu.sv),
[`VX_lsu_scheduler.sv`](../../hw/rtl/core/VX_lsu_scheduler.sv),
[`VX_mem_scheduler.sv`](../../hw/rtl/libs/VX_mem_scheduler.sv),
[`VX_mem_unit.sv`](../../hw/rtl/core/VX_mem_unit.sv)) and the SimX model
([`sim/simx/lsu_unit.cpp`](../../sim/simx/lsu_unit.cpp)).

What happens past the LSU's memory port is documented elsewhere: the data
cache in [`cache_subsystem.md`](cache_subsystem.md), address translation in
[`virtual_memory_subsystem.md`](virtual_memory_subsystem.md), and the
atomics that ride this path in
[`atomic_memory_operations.md`](atomic_memory_operations.md). This document
is the LSU deep-dive.

![LSU architecture](../assets/img/lsu_architecture.svg)

---

## 1. Overview

A memory instruction crosses three modules:

1. **`VX_lsu_unit`**, in the execute stage, holds one **slice** per LSU
   block. A slice turns an instruction into a memory request: it generates
   the per-lane addresses, classifies and formats each lane, enforces fence
   ordering, and packs everything the response will need into a tag.
2. **`VX_lsu_scheduler`**, at core level, owns the block's memory port. It
   stages requests, parks each load's tag in an **outstanding pool**, and
   dispatches the lanes. It is shared: the tensor unit's warp-level address
   generator is a second client of the same scheduler.
3. **`VX_mem_unit`** steers each lane by address class — to local memory, or
   through the coalescer to the data cache.

Responses return **in any order**. The slot index carried through memory
recovers the parked tag, and each response beat is formatted and committed as
it arrives.

The design's purpose is **memory-level parallelism**: a load that misses
holds up its own instruction and nothing else.

---

## 2. Address generation — `VX_lsu_agu`

All address arithmetic lives in
[`VX_lsu_agu.sv`](../../hw/rtl/core/VX_lsu_agu.sv), one instance per lane.
The slice contains none.

| form | address | used by |
|---|---|---|
| plain | `rs1 + sext(offset)` | loads, stores, fences, atomics |
| packed load | `rs1 + idx × rs2`, `idx` = `offset[1:0]` | the packed-load micro-ops |

Both forms are *base + addend*, so the form select sits ahead of a 3:2
compressor and a single carry-propagate adder serves both. The packed form's
two-bit multiply is a shift-and-add folded into the compressor — there is no
multiplier.

### 2.1 Stack interleave

![Stack interleave](../assets/img/lsu_stack_interleave.svg)

The kernel ABI gives each hardware thread a contiguous stack
(`sp = VX_MEM_STACK_BASE_ADDR − hartid << VX_MEM_STACK_LOG2_SIZE`). The same
frame slot across a warp's threads then sits one stack apart — `NUM_THREADS`
separate cache lines with the same set index, all in one dcache bank.

With `VX_CFG_LSU_STACK_INTERLEAVE_ENABLE` (on by default) the AGU remaps
every address inside the stack window so that, within each group of
`NUM_THREADS` stacks, offset `{thread, word, byte}` is stored as
`{word ⊕ (group × S), thread, byte}`. A warp-wide spill fills one contiguous
block — the layout NVIDIA local memory and AMD scratch use.

Load-bearing properties:

- **The map is a function of the address alone.** It does not depend on the
  issuing thread, so a pointer into another thread's stack still resolves.
  Software, `sp`, and frame offsets are unchanged.
- **The XOR with the group index is what spreads warps across sets.** A
  group spans a power of two larger than a cache way; without the skew, the
  same frame slot of every warp would share a set. The skew moves in whole
  dcache lines: one slot row is `NUM_THREADS` words, and when that is
  narrower than a line (16 B against 64 B at 4 threads), `S` is the rows per
  line, otherwise 1. A skew of one row would keep up to `S` warps in one line's
  set.
- **It is a bit permutation plus one narrow XOR, with no arithmetic.** The
  window top `VX_MEM_STACK_BASE_ADDR` is a multiple of the group size
  (`NUM_THREADS` stacks), so groups start on absolute group boundaries and
  the map needs no subtract or add of the window base: it rewires the
  thread and word fields and XORs the word field with the low bits of the
  group index shifted left by log2(`S`). The base is aligned to the larger of 512 KB and a group, so
  any thread count keeps it a group multiple; above 32 threads it moves down,
  and the local memory window, which starts there, moves with it.
- **Window membership is a narrow compare.** Both window bounds are asserted
  to be multiples of the stack size, so the test uses only the bits above it.

The AGU sits between the lane-dispatch registers and the scheduler's staging
queue, which is why every operation in it is reduced to the narrowest width
that is provably equivalent.

---

## 3. The slice — request side

[`VX_lsu_block.sv`](../../hw/rtl/core/VX_lsu_block.sv).

### 3.1 Classification

Each lane carries a `mem_bus_attr_t`
([`VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv)) through the scheduler's user
channel and on into the memory fabric:

| field | set when | consumed by |
|---|---|---|
| `is_flush` | the instruction is a fence | the data cache: a flush request |
| `is_addr_io` | the address is in the IO range, or in the OM aperture | the cache: bypassed, uncached |
| `is_addr_local` | the address is in the local-memory window | `VX_lmem_switch` |
| `is_addr_om` | the address is in the OM fragment-export aperture | the cluster's OM steer |
| `amo` | the instruction is an atomic | the commit point |

The local-memory test is an **equality on the block-address bits above the
window**. The window base is asserted aligned to the capacity, so the prefix
compare is exact and needs no end address — which is not representable when
the window ends at the top of the address space.

An OM aperture store is presented to the cache hierarchy as an ordinary IO
store: `is_addr_io` is asserted alongside `is_addr_om`. Uncached, bypassed
and posted is exactly the behavior a fragment export wants, and no cache
level needs to know the aperture exists.

### 3.2 Formatting

| what | how |
|---|---|
| request address | the word address; the low bits are kept as the lane's **alignment** |
| byte-enable | from the access size and the alignment |
| store data | shifted left by the alignment, so it sits at its byte position in the word |
| request direction | store, unless the instruction is an atomic — atomics always travel as `rw = 0` |

**Misaligned access is not supported.** An address that is not a multiple of
the access size is a runtime assertion, not a handled fault -- except for an
atomic: its warp traps through the atomic's alignment check, and the block
drops it from the packet holding its first misaligned lane on, retiring those
packets through the no-response path with an empty mask
(atomic_memory_operations.md).

### 3.3 Fence ordering

A fence is a **total barrier on its slice**. The slice sets `fence_lock` when
a fence's last packet is accepted and clears it when that fence's response
returns. While locked, the slice accepts nothing.

The fence itself travels to memory as a request with `is_flush` carrying its
fence operation (`IO` for a fence ordering only device accesses; otherwise
`ACQ`, `REL` or both), behind every
request the slice issued before it, so its response proves they have drained.
With more than one LSU block or a DMA client of local memory (§5.2), a
release token waits at the local-memory switch until its block's local
buffer is empty, and with a DMA client or row engines also until the last
bank pass of the block's earlier stores. Acquire-only and IO-only tokens
skip this wait.
Only the last packet of a multi-packet fence is sent; the earlier packets
complete immediately.

### 3.4 Multi-packet tracking

When the lane count is below the SIMD width, one instruction is dispatched as
several **packets**, each with its own `pid`. Packets are independent memory
requests and their responses interleave. The writeback path, though, needs to
know when the *instruction* begins and ends.

The slice keeps `VX_CFG_LSU_PENDING_SIZE` packet slots, present only when an
instruction can span packets:

| event | action |
|---|---|
| a load's first packet is accepted | mark the slot's start flag |
| each load packet accepted | count it |
| a load's last packet is accepted | mark the slot's end flag; the slot is taken and the next instruction gets another |
| a packet's final response | uncount it |
| the final response, end flag set, count at 1 | that response is the instruction's last; release the slot |

This separates the **memory-level** start and end of a response, which the
scheduler reports per request, from the **instruction-level** start and end
the writeback sees.

The slot is taken per block, not per warp, so the slice relies on the dispatch
path's packet-contiguity contract (see
[microarchitecture.md](microarchitecture.md#vortex-pipelinedatapath)): an
instruction's packets reach the block back to back, and a first packet arriving
while another instruction is open is a protocol error the slice asserts on.

### 3.5 The tag

Everything the response side needs rides in the request tag:

```
{ uuid, packet slot, rest of header, op_type, per-lane alignment, is_fence }
```

The header carries the instruction's identity — uuid, warp, thread mask,
`pid`, destination register, writeback flag. The width is fixed in the
package and asserted against the slice, so the two cannot drift. The uuid
and the packet slot lead: the scheduler passes them through with the memory
request (section 4.2), so the packet slot returns from the D-cache
coalescer's table alone, not from the scheduler's pool behind it.

### 3.6 Instructions with no response

A store that writes no register, and the early packets of a fence, have
nothing to wait for. They enter a small queue on the request side and
complete as soon as the scheduler accepts the request. The result arbiter
merges that queue with the load results, **load results first**.

---

## 4. The scheduler

[`VX_lsu_scheduler.sv`](../../hw/rtl/core/VX_lsu_scheduler.sv) is
instantiated once per LSU block in
[`VX_core.sv`](../../hw/rtl/core/VX_core.sv). It wraps one
[`VX_mem_scheduler`](../../hw/rtl/libs/VX_mem_scheduler.sv), the generic
library block also used by the caches' other clients.

### 4.1 Clients

| client | source | present |
|---|---|---|
| 0 | the block's `VX_lsu_block` | always |
| 1 | the tensor unit's warp-level address generator | on block 0, when the tensor metadata path is enabled |

Arbitration is round-robin, and the granted client's index is inserted
below the uuid, in the section the scheduler passes through, so the response
is routed back. With a single client the arbiter is
a pass-through with no tag extension.

Sharing one scheduler is what lets a second memory client reuse the LSU's
staging, pool, coalescer and cache port rather than owning a port of its own.

### 4.2 The outstanding pool

![Outstanding pool](../assets/img/lsu_pending_pool.svg)

The pool is an index buffer — a free list and a RAM. A request that expects
a response takes a free slot **when it is accepted**, writes its tag there,
and carries only the passthrough section (`LSU_PASS_WIDTH`: uuid, client
index, packet slot) and the slot index onward:

```
memory tag = { uuid, client index, packet slot, slot index, batch index }
```

The D-cache coalescer below keeps everything but the uuid in its own index
table, so the D-cache tag is `{ uuid, coalescer slot }`. A configuration with
no coalescer (one lane, or a D-cache word no wider than the LSU's) passes the
uuid alone, so the client index and packet slot stay in the pool and the
D-cache tag does not widen. Local memory takes the scheduler's tag whole, so
its tag carries the client index and packet slot as well.

Consequences:

- **Responses can arrive in any order.** The slot index routes a response to
  its tag; the slot is released by the response that clears the last owed
  lane, not by arrival order.
- **No associative search.** Acquire and release are constant-time.
- **The tag stays narrow through the cache hierarchy.** Every level below
  carries the uuid and one slot index (the coalescer's, or the pool's without
  a coalescer) instead of the instruction header.
- **Stores do not take a slot.** A stream of stores does not stall behind a
  full pool; it is limited only by the staging queue.
- **Atomics do.** They travel as `rw = 0` and return a value.

Each slot also holds a **remaining-lane mask**, written from the request's
thread mask on acquire and cleared lane by lane as responses arrive.

### 4.3 Three depths

| structure | knob | default | holds | sized for |
|---|---|---|---|---|
| staging queue | `VX_CFG_LSU_QUEUE_IN_SIZE` | `max(4, 2 × SIMD / lanes)` | whole requests, every lane's address and data | back-pressure |
| outstanding pool | `VX_CFG_LSU_PENDING_SIZE` | `min(LSU_PENDING_LIMIT, max(8, 2 × warps × SIMD / lanes))` | a tag and a lane mask | miss latency |
| memory-side queue | derived | `max(pool, LSU_LINE_SIZE / word)` | the coalescer's in-flight entries | covering the pool |

The staging queue and the pool are deliberately decoupled. A staging entry is
`lanes ×` (address + data + byte-enable + attribute) wide and is expensive to
deepen; a pool entry is a tag. Decoupling them lets the pool be provisioned
for about two loads in flight per warp without widening the staging queue.

The pool's bound, `VX_CFG_LSU_PENDING_LIMIT`, is the block's share of the bytes
the platform keeps in flight to reach its peak memory bandwidth (Little's law:
`PLATFORM_MEMORY_PEAK_BW / PLATFORM_CLOCK_RATE × PLATFORM_MEMORY_LATENCY`),
counted in `LSU_LINE_SIZE` packets and rounded up to a power of two, within
32 to 256. With no platform latency it is 32. Every width that depends on the
pool (the tag id, the packet slots, the dcache tag) derives from its size, so
a profile may raise the bound.

The memory-side depth is **not** a knob. It sets the width of the tag's
index field facing the data cache and must cover the pool, so it is derived
from the pool size.

### 4.4 Dispatch and batching

The scheduler is instantiated with `LINE_SIZE = WORD_SIZE` and one memory
channel per lane, so inside the LSU's scheduler nothing is merged and nothing
is batched: a request's lanes leave together, one per channel. The library
block can also slice a request whose lanes outnumber its channels into
sequential batches, tagging each with a batch index; the LSU does not use
that mode.

### 4.5 Whole responses

The scheduler runs with `RSP_PARTIAL = 0`. A request whose lanes hit
different cache banks, or partly miss, returns in several fragments; the
scheduler keeps each fragment's lanes in its response store and answers once,
with `sop` and `eop` set, when the slot's remaining-lane mask empties. A
fragment that completes nothing waits for room in the response buffer like the
last one.

One answer per request is one commit beat. The commit port writes a whole
SIMD slice per beat, and the instruction's dependents wait for its last lane,
so forwarding each fragment (`RSP_PARTIAL = 1`) bought no latency and spent a
beat per fragment. On a commit-bound kernel those beats were the cycles:
`sgemm_tcu` fp16 (one warp per CTA, 2026-12-07), 2 cores x 8 warps x 16 threads, 128^3, spent 44k of its 77k
commit beats on 14k LSU instructions, and its cycle count followed the fragment count,
which moved with the issue order by 20 %. The store costs `LSU_PENDING_SIZE`
words per lane in LUT RAM.

The one hazard is a slot acquired in the same cycle a response for it is
consumed. Both events write the slot's mask and the retiring update lands
last, so the new occupant would inherit its predecessor's remainder, complete
on its first beat, and release the slot with lanes still owed. The scheduler
asserts that the two never coincide on one slot.

---

## 5. Steering and the two memories — `VX_mem_unit`

[`VX_mem_unit.sv`](../../hw/rtl/core/VX_mem_unit.sv).

### 5.1 `VX_lmem_switch`

Splits the lanes of **one** request by `is_addr_local`. Both subsets may be
non-empty: a request is accepted when the buffers of whichever subsets exist
can take them, and both subsets enter their buffers in that one cycle, so
neither is sent twice while the other waits.
The attribute passes through untouched on both paths.

### 5.2 Local path

Each LSU block hands its local requests whole to
[`VX_lmem_unit`](../../hw/rtl/mem/VX_lmem_unit.sv), the warp-wide local
memory. By default, a block arbiter takes one request at a time into a
pass engine ([`VX_lmem_engine`](../../hw/rtl/mem/VX_lmem_engine.sv)),
which compares the lanes' words once and then serves the request in
bank-conflict-free passes. Each bank goes to its lowest pending lane.
All lanes reading that word share the result (a broadcast). The remaining
lanes replay. The engine finishes a request before starting the next, so
each lane's accesses reach the banks in program order. A conflict-free
request takes one cycle at the banks. Each response carries all lanes
served in that pass.

The compare stage finds the first pass's winners and also the lanes that pass
leaves, so the pass stage finds the second pass's winners while the first goes
out: a two-pass request takes two cycles at the banks, back to back. A later
pass's winners are found in the cycle after the pass before it, so from the
third pass on a request replays at one pass per two cycles.

The banks are single-ported. With several blocks sharing one engine,
the arbiter chooses the block a cycle ahead, so the ready a block sees comes
from a register. Its round-robin order moves only when the engine takes a
request. If the order also moved in the cycles the engine is busy, an engine
busy for a multiple of the block count would find the same blocks chosen each
time it frees, and the others would starve.

**Why one port.** The banks are most of the unit's RAM area, and a second
port nearly doubles an ASIC macro. A separate tensor read port was removed for
that cost (2026-12-30). The cycles it saved, and what they cost now:

| `h200s`, one core | Without the port (now) | With the port | Change |
|---|---:|---:|---:|
| RAM macros of the unit, 228 KB in 16 banks (µm², estimated) | 188,378 | 357,917 | -47% |
| Cells / flip-flops of the unit (Beacon ASIC) | 1,361,198 / 205,590 | 1,362,237 / 205,591 | -0.1% / 0% |
| Fmax of the unit (Beacon ASIC) | 1318 MHz | 1277 MHz | +3.2% |
| `sgemm_tcu_umma -m64 -n16 -k128` (RTL cycles) | 7,072 | 7,072 | 0.0% |
| `sgemm_tcu_umma -m128 -n128 -k256` (RTL cycles) | 29,122 | 23,428 | +24.3% |
| `sgemm_tcu_umma -m256 -n256 -k256` (SimX cycles) | 99,654 | 83,547 | +19.3% |
| `sgemm_tcu_umma -m128 -n128 -k1024` (SimX cycles) | 83,198 | 66,628 | +24.9% |

| Default profile, one core | Without the port (now) | With the port | Change |
|---|---:|---:|---:|
| `sgemm_tcu_wg` RS 128x128x128, RV32 (RTL cycles) | 400,067 | 367,320 | +8.9% |
| `sgemm_tcu_wg` RS 128x128x128, RV64 (SimX cycles) | 420,812 | 387,702 | +8.5% |
| `sgemm_tcu_wg` DXA, one LSU block, 128x128x64, RV32 (RTL cycles) | 21,521 | 20,865 | +3.1% |
| `flashattention4 -l64 -n32 -d64 -b4`, RV32 (SimX cycles) | 42,825 | 40,774 | +5.0% |
| `sgemm_tcu` (WMMA), `sgemm_tcu_wg` SS 128x128x128 | | | 0% to 0.1% |

Each pair ran the same binary and the same instruction count. The WGMMA RS
runs use 8 threads, 8 warps, issue width 4, `VX_CFG_TCU_FEDP2K`, and one ALU,
LSU and FPU block. The `h200s` runs set `-DUMMA -DVX_CFG_NUM_WARPS=64`.

The port saved cycles in two ways:
- **UMMA on `h200s`: it overlapped narrow DXA writes with tensor reads.**
  - With a K-tile of 16 fp16 values, each tile row is 32 bytes. One DXA bank-row write therefore fills about 45 of the 128 bytes of a row (14,602 writes for 128x128x256).
  - A tensor read takes all 16 banks, so on single-ported banks no write can go beside it.
  - The port let a write and a read to different rows go in the same cycle.
- **WGMMA with A in registers (RS): it changed the arbitration as well.**
  - With the port, an LSU load alternated with a pending tensor read.
  - Without it, a pending direct-memory request stops every LSU pass (below). The `ldmatrix` loads that bring A in then wait behind B refills: the mean load latency rises from 34.8 to 41.8 cycles.
  - Bank traffic is the same in both builds (294,912 requests, 49,152 bank stalls).

The RAM row follows from the price model, 0.9 of a one-port macro for the
second port, not from a layout (`hw/syn/yosys/sram_cost.py`). The Beacon rows
are the `lmem` DUT on a 1000 MHz target. The RTL cycles of the `h200s` rows
were measured on 2026-12-25, the others on 2026-12-30. An FPGA hides the cost,
since its block RAM has two ports anyway. If the overlap is needed again, one
option is to split each bank into two single-ported halves by row parity, so a
read and a write to different halves proceed together. In SimX that wins back
about half of the `h200s` UMMA cost; it is not built.

The direct-memory clients (the DXA writes and the tensor unit's reads) take
whole bank rows. A DMA request seen in one cycle books the banks for the
next, because a pass issued in that cycle would reach them then; no pass
issues in a booking cycle.

A pass that is ready beside a waiting DMA request wins the next cycle's turn.
In that cycle the pass issues and the DMA request does not book. A DMA request
gives at most four turns in a row (`PASS_BOUND`) before it books. The count of
turns restarts only when a DMA access is served outside a turn; an access
booked before a turn that goes in it, or a read held back by a full response
buffer, leaves the count running. The turn is decided a cycle ahead and
registered, so the pass enable stays a function of the DMA valids and flops.

Without the turn, a tensor unit refilling its operands would hold off every
LSU pass. WGMMA with A in registers (RS) loads its A fragments through the
LSU, so those loads waited behind the B refills. Measured on 2026-12-31,
toolchain v3.0.17, one core unless stated, same instruction counts in each
pair:

| Case | Driver | Without the turn | With | Change |
|---|---|---:|---:|---:|
| `fullgpu64`, sim_gate `wgmma-fp16` | RTL | 31,146 | 26,916 | -13.6% |
| `fullgpu64`, sim_gate `wgmma-fp16` | SimX | 26,954 | 27,675 | +2.7% |
| default, `sgemm_tcu_wg` RS 128³, RV32 | RTL | 389,128 | 369,879 | -4.9% |
| default, `sgemm_tcu_wg` RS 128³, RV32 | SimX | 389,085 | 369,938 | -4.9% |
| default, `sgemm_tcu_wg` RS 128³, RV64 | SimX | 406,472 | 390,679 | -3.9% |
| `h100`, `sgemm_tcu_wg` RS 256x256x128 | SimX | 338,961 | 338,013 | -0.3% |
| `h200s`, `sgemm_tcu_umma -m128 -n128 -k256` | SimX | 28,370 | 28,052 | -1.1% |
| `h200s`, `sgemm_tcu_umma -m256 -n256 -k256` | SimX | 99,666 | 100,413 | +0.7% |
| `h200s`, `sgemm_tcu_umma -m128 -n128 -k1024` | SimX | 83,210 | 83,299 | +0.1% |
| `h200s`, `sgemm_tcu_umma -m256 -n256 -k256`, `KB=2` / `KB=4` | SimX | 89,788 / 126,333 | 88,425 / 127,840 | -1.5% / +1.2% |
| `h200s`, `sgemm2_dxa -n64 -t8 -m2` | SimX | 67,621 | 69,399 | +2.6% |
| `h200s`, `sgemm2_dxa -n128 -t8 -m2` | SimX | 501,973 | 476,168 | -5.1% |
| `h200s` at 22 cores, `sgemm2_dxa -n256 -t8 -m2` | SimX | 188,918 | 185,518 | -1.8% |
| WGMMA fed by the DXA, default UMMA, `umma_ops`, `flashattention4`, `h100` WGMMA with the DXA | SimX | | | 0 |

The turn costs the DXA writes: they wait behind LSU passes. In `sgemm2_dxa`
the DXA's drain stalls (worker cycles a returned line waits for the LMEM
writer) go from 558 to 6,332 at `-n64` and from 5,108 to 63,456 at `-n128`. At
`-n64` on one core the longer drain outweighs the earlier passes; at the
larger shapes it does not. At 22 cores `-n64` gives each core too few tiles
for the DXA and the LSU to meet, and the run does not change. The SimX
`wgmma-fp16` row does not come from the turn's arbitration: with the turn both
models hold back 148 and 154 passes and stall the tensor buffers alike (11,637
and 11,618 cycles). Where the remaining difference between the models sits is
open (#967).

The bound trades the DMA's share for the LSU's. While a DMA request waits, it
gets at least one bank cycle in `PASS_BOUND + 1`: 20% with four turns. On the
cases above, five turns (17%) gain more on most rows, up to -10.2% on
`sgemm2_dxa -n128`, and three (25%) cost the 256³ UMMA +2.0%.

A DMA client reaches the banks around the block queues. A tensor read could
see a word that a bank-conflicting store has not written yet, and a DXA write
could land between two passes of such a store and be overwritten by a later
one. In a build with a DMA client, a workgroup barrier and a release fence
therefore wait until every earlier store and atomic of the warp's LSU block
has issued its last pass. When multi-request pairs two blocks' requests,
each block stops waiting once its own last lane has issued. Without a DMA
client or row engines, every access passes the one engine in order and
neither waits for the passes.

**Store merging** (`VX_CFG_LMEM_STORE_MERGE_ENABLE`, off by default, on in the
`a100` and `h100` profiles). A store lane takes its bank alone, so at XLEN 64
two FP32 lanes that write the two halves of one 8-byte bank word need two
passes. With the knob they share one:

![Store merging](../assets/img/lsu_store_merge.svg)

1. Two lanes of a plain store that write different 4-byte units of one word do
   not count as competing for its bank, so both win it in the same pass.
2. A lane's unwritten unit is cleared as the request enters the pass stage. The
   bank mux, an AND-OR, then merges the winners: one row, disjoint byte
   enables, disjoint data.
3. A lane waits for every lower pending lane it still competes with: one that
   writes the same unit, so lanes sharing a unit land in lane order, or another
   word of the bank. The rule needs no second lane matrix. Its price is a missed
   merge when a lane between the two halves stores to another word of the bank:
   A.lo, B, A.hi take three passes, not two.

Atomics never merge, and neither do 8-byte stores, which write both units. Two
lanes on different rows of one bank still take two passes. With the default
four-byte unit, a 32-bit bank word holds one unit and needs no merger.
[Byte merging](#per-block-row-engines) also works on 32-bit words.

It pays where the engine is the bottleneck, that is where a warp is wider than
the LSU lanes and several blocks share the engine. On one core (SimX,
2026-12-17), `sgemm2 -n128 -t16` drops from 531,159 to 469,364 cycles in the
`h100` profile, 32 threads on 8 lanes and 4 blocks. With 16 threads on 16 lanes,
`sgemm2 -n64 -t16` does not move (102,309 and 102,306). On the 8-lane, 16-bank
unit it costs 1.4% more LUTs and no register or logic level (Beacon, `lmem`,
2026-12-17).

**Multi-request** (`VX_CFG_LMEM_MULTI_REQ_ENABLE`, off by default, on in the
`a100` and `h100` profiles). With several LSU blocks the engine takes one
request a cycle, and a request whose lanes are fewer than the banks leaves
banks idle: at 8 lanes and 16 banks, a conflict-free request uses half of
them. With the knob the engine takes the
requests of two blocks in one cycle and serves them as one request of two
contexts:

![Local-memory multi-request](../assets/img/lsu_lmem_multi_request.svg)

In the figure, ① two blocks' 8-lane requests enter one 16-lane pass as
contexts 0 and 1, and two responses a cycle go back to the blocks. ② Each bank
goes to the lowest pending lane, context 0's first; a read of the winner's
word joins it, and a lane on another word replays. ③ Two requests that each
fit one pass alone but conflict together are served back to back, one per
pass, so each answers in one response. ④ An atomic or an LR/SC goes alone.
In detail:

1. The arbiter chooses two blocks a cycle ahead. The first choice is the
   single arbiter's; the second is the next requesting block after it. Both
   readies come from registers: the two go as a pair only if both requests
   waiting then stay for the next cycle, untaken, and neither is an atomic,
   which goes alone. A request that arrives in the cycle of the choice is not
   known yet, so its block goes alone. A pair taken moves the round-robin
   order past its second block, and a second block left out is the next first
   choice, so a stream of atomics sees the order it sees without the knob.
2. The two requests' lanes are numbered across both, the first block's first,
   and compared pairwise once, as one request's are. Each bank goes to the
   lowest pending lane of either; a read lane joins only a read winner of its
   word, and only stores merge. Every bank still serves its lanes in program
   order: the first request's lanes come before the second's.
3. Each bank register carries its own direction, so a pass may read some banks
   and write others. When each request alone goes in one pass but the two
   conflict, the first pass serves the first request and the second pass,
   with no replay bubble, the second. Each request then answers in one
   response, as it would alone; serving the second's free banks in the first
   pass instead split its response in two and slowed the LSU (a padded-tile
   transpose of 8-byte words at pitch 33: 7% more cycles than without the
   knob).
4. A pass answers each request it served lanes of, so it may push two
   responses. The response queue is two interleaved queues, which take and give
   two responses a cycle in order, and the second response goes to its block's
   register in the cycle the first does, if the blocks differ.

With one LSU block the knob builds nothing, so the default configuration
runs the same cycles with it, at 1 and at 16 cores. In the `h100` profile
(SimX, 2026-12-19), over 15 LMEM workloads it saves 6.4% of the cycles
(geomean) at 1 core and 4.1% at 16 cores, 7.6% and 4.9% with store merging
against neither. `sgemm2 -n128 -t16` drops from 534,946 to 399,575 cycles
(1 core). On the 4-block, 8-lane, 16-bank unit it costs 47% more LUTs and 21%
more flip-flops (Beacon, `lmem`, 2026-12-19), 1.2% of the LUTs of a core of
that shape (Beacon, `core`, 16 warps). It adds no ASIC stage, and the FPGA
estimate falls from 322.3 to 310.7 MHz. Per mechanism:
- the bank multiplexers, which choose among 16 lanes instead of 8, take 45%
  of the added LUTs;
- the full-address compares between the two requests' lanes take 2%: comparing
  them by bank only, so that a read of a word the other request also reads
  waits for the next pass, saves 270 LUTs of 37,326 and no logic level or MHz,
  and costs up to 15% of the cycles (SimX, `h100`, 2026-12-19, `sgemm2`: 5% at
  1 core and 13% at 16, 10% and 15% with store merging), so the full-address
  compares stay;
- the FPGA estimate falls because S0's output register drives twice the lanes,
  not because of the compares' width.

A few barrier-bound OpenCL kernels run up to 1.6%
slower (`pathfinder` and `hotspot`, 1 core): LMEM time falls there, but the
order in which warps reach a barrier changes, and the sign of the change flips
with the input size. Store merging alone does the same.

The alternative, gathering a block's consecutive requests over cycles before
the engine (temporal), needs a gathering register per block on top of the same
engine widening. It also gains less, because it pairs only packets of one
instruction: 1.9% and 1.7% (SimX, 2026-12-18, over 21 workloads with four
transposes), against 8.9% and 7.9% for this design in that comparison.

#### Per-block row engines

A single engine can leave banks idle while another block has work for
them. With `VX_CFG_LMEM_WR_ROW_ENABLE`, each LSU block has its own pass engine,
input queue and response credits. The engines share the banks. The row
switches default to off. They exclude multi-request and
four-byte store merging. A single LSU block keeps the shared engine.

![Row engines and parallel bank claims](../assets/img/lsu_lmem_row_engines.svg)

**① One engine per block.** Each engine selects lanes for its next pass
and presents its bank mask when it has room for the response. A pass
takes all those banks or waits. With `VX_CFG_LMEM_WR_ROW_ENABLE` alone, stores
to disjoint banks can issue together. Adding `VX_CFG_LMEM_RD_ROW_ENABLE` lets
ordinary loads share a cycle with loads or stores to other banks. Atomics
and LR/SC always go alone.

A workgroup barrier waits for the last write pass in each engine used
by the arriving warp. Accepting a store only queues it. Without this
wait, another block could read a stale word between two passes of a
bank-conflicting store.
A wide atomic reserves its pair through writeback and holds off new
passes for three cycles after issue.

**② Parallel bank claims.** Each eligible engine compares its bank mask
with every earlier eligible engine in round-robin order. An overlap
blocks the later pass. An exclusive pass, such as an atomic, conflicts
with every other pass. Priority rotates past the first eligible engine.

In the figure, A and D win. B waits for A on bank 0. C waits for B on
bank 1 even though B did not win. This can leave a bank idle, but each
grant depends only on the masks and priorities, so the grants can be
computed in parallel. The SimX [local memory](../../sim/simx/mem/local_mem.cpp)
uses the same priority rule.

**Byte merging.** With `VX_CFG_LMEM_STORE_MERGE_ENABLE`, set
`VX_CFG_LMEM_STORE_MERGE_UNIT` to 1 instead of the default 4 to compare
individual bytes. This works with one engine or with
per-block engines. Byte merging excludes multi-request mode.
Within a request, ordinary stores to the same word
can merge if their byte masks are disjoint. Two lanes writing bytes 0
and 1 of one 32-bit word can therefore share a pass even at XLEN 32.
Lanes writing the same byte still take turns in lane order.

**Standalone LMEM measurements (2026-12-21).** The tests use one core,
eight warps of eight threads, four issue slots, four eight-lane LSU blocks
and 16 banks. Each count covers the entire kernel, including setup. The
store and load tests use the external `smem_rate` kernels 11 and 12 with
eight iterations. Both row engines and the shared multi-request engine
give the same cycle counts on these inputs. Multi-request pairs two
requests, while row engines can issue up to four independent passes.

| RV64 workload | Configuration | SimX cycles | RTL cycles |
|---|---|---:|---:|
| Independent stores | Default | 11,351 | 11,354 |
| Independent stores | MULTI_REQ_ENABLE | 8,766 | 8,792 |
| Independent stores | WR_ROW_ENABLE | 8,766 | 8,792 |
| Independent loads | Default | 11,385 | 11,409 |
| Independent loads | WR_ROW_ENABLE | 11,382 | 11,406 |
| Independent loads | MULTI_REQ_ENABLE | 8,790 | 8,816 |
| Independent loads | WR_ROW_ENABLE + RD_ROW_ENABLE | 8,790 | 8,816 |

For the store merger, both columns below enable merging. Kernel 13
pairs two 32-bit stores in a 64-bit word. Its RV32 variant writes
distinct bytes in a 32-bit word and verifies them after the loop.

| Workload | SimX cycles, 4 B → 1 B | RTL cycles, 4 B → 1 B |
|---|---:|---:|
| RV64 paired stores | 11,423 → 11,423 | 11,419 → 11,419 |
| RV32 byte stores | 59,612 → 10,596 | 59,622 → 10,591 |

Beacon models the LMEM unit with the same block, lane and bank counts.
The FPGA columns give logic levels, LUTs and flip-flops. The ASIC columns
give logic stages, cells and flip-flops with ASAP7.

All rows use RV64 unless marked RV32. Each comparison changes only the
named option. Both unit-size comparisons keep store merging enabled.

| Option | FPGA before | FPGA after | ASIC before | ASIC after |
|---|---:|---:|---:|---:|
| MULTI_REQ_ENABLE | 12 / 25,701 / 24,073 | 12 / 37,032 / 29,165 | 18 / 159,061 / 29,833 | 22 / 240,319 / 34,925 |
| WR_ROW_ENABLE | 12 / 25,701 / 24,073 | 12 / 52,698 / 46,446 | 18 / 159,061 / 29,833 | 20 / 352,702 / 64,878 |
| RD_ROW_ENABLE (+WR_ROW_ENABLE) | 12 / 52,698 / 46,446 | 12 / 52,698 / 46,446 | 20 / 352,702 / 64,878 | 20 / 352,698 / 64,878 |
| STORE_MERGE_ENABLE (4 B) | 12 / 25,701 / 24,073 | 12 / 26,067 / 24,073 | 18 / 159,061 / 29,833 | 18 / 160,775 / 29,833 |
| STORE_MERGE_UNIT (4 B → 1 B) | 12 / 26,067 / 24,073 | 12 / 26,932 / 24,073 | 18 / 160,775 / 29,833 | 18 / 165,707 / 29,833 |
| RV32 STORE_MERGE_UNIT (4 B → 1 B) | 11 / 16,892 / 17,956 | 11 / 17,258 / 17,956 | 16 / 108,194 / 21,732 | 16 / 109,420 / 21,732 |

For these independent stores and loads, the shared multi-request engine
achieves the same throughput with fewer LUTs and flip-flops. The per-block
design replicates request queues and response state, but its longest ASIC
path is two stages shorter. Concurrent loads reuse the store engines.

**Regression kernels, shared engine against row engines (2026-12-23; the H200 column 2026-12-25, after master's UMMA changes of #878).**
The table compares `MULTI_REQ_ENABLE` (shared) with `WR_ROW_ENABLE` +
`RD_ROW_ENABLE` (row) on existing regression apps. All runs use RV64 RTL
(fsim), one core, four issue slots, four eight-lane LSU blocks and 16 banks,
with store merging off in both columns. The H200
core is the `h200s` profile reduced to one core: 64 warps of 32 threads,
with `VX_CFG_DXA_PREFER_IDLE=0`. The small core has no profile: eight warps
of eight threads, with DXA and the TCU enabled. Each count covers the
entire kernel. Shared and row retire the same instructions on every input.
A negative change is a gain.

| Kernel and arguments | H200 shared | H200 row | Change | Small shared | Small row | Change |
|---|---:|---:|---:|---:|---:|---:|
| `sgemm2 -n64 -t8` | 65,063 | 40,212 | -38.2% | 269,980 | 268,217 | -0.7% |
| `sgemm2 -n64 -t4` | 87,073 | 63,312 | -27.3% | 424,056 | 429,455 | +1.3% |
| `sgemm2 -n128 -t8` | 479,759 | 261,654 | -45.5% | 1,943,437 | 1,926,609 | -0.9% |
| `sgemm2_dxa -n64 -t8 -m1` | 139,267 | 74,594 | -46.4% | 437,765 | 344,612 | -21.3% |
| `sgemm2_dxa -n64 -t8 -m2` | 142,495 | 78,859 | -44.7% | 477,669 | 354,996 | -25.7% |
| `lmem_access -n16 -s` | 1,239,431 | 982,690 | -20.7% | 115,366 | 115,098 | -0.2% |

Beacon measures the LMEM unit in the same two configurations: the
`logic_gate` lmem entry at profile `h200s` with `-DVX_CFG_NUM_CORES=1`, or
with no profile and the small core's defines, plus
`-DVX_CFG_NUM_LSU_LANES=8 -DVX_CFG_NUM_LSU_BLOCKS=4 -DVX_CFG_LMEM_NUM_BANKS=16`
(levels / LUTs / flip-flops for the FPGA, stages / cells / flip-flops for
ASAP7):

| Core | Shared, FPGA | Row, FPGA | Shared, ASIC | Row, ASIC |
|---|---:|---:|---:|---:|
| H200 | 12 / 37,195 / 28,578 | 12 / 52,552 / 45,523 | 23 / 236,619 / 34,114 | 20 / 346,801 / 63,827 |
| Small | 11 / 16,630 / 15,998 | 10 / 25,670 / 25,395 | 23 / 109,489 / 20,214 | 20 / 176,019 / 42,259 |

On the H200 core the row engines add 41% LUTs, 59% flip-flops and 47%
ASIC cells to the LMEM unit. They cut cycles by 21% to 46% on all six
kernels. On the small core they add 54% LUTs, 59% flip-flops and 61% cells.
Only the two `sgemm2_dxa` inputs gain there (21% and 26%); `sgemm2 -t4` is
1.3% slower and the other three change by less than 1%. The Beacon rows
were measured on an earlier base of this change, whose LMEM unit this tree
keeps. The row engines are therefore
off by default and enabled in the `h200s` profile, which `h200g2` extends.
These are LMEM-unit costs only: whole-core area and placed Fmax were not
measured.

**Byte merging on the H200 core (2026-12-25, after master's UMMA changes of #878).**
The `h200s` core above, with row engines and byte merging as the profile
sets them, turns byte merging off. Both sides had the tensor read port,
which has since been removed. Byte merging off
means no store merging, since row engines exclude four-byte merging. Cycles
are whole-kernel RTL (fsim) counts, built / not built, with the same
instructions; Beacon measures the LMEM unit with the `logic_gate` lmem
entry at profile `h200s` and `-DVX_CFG_NUM_CORES=1 -DVX_CFG_NUM_THREADS=32
-DVX_CFG_NUM_WARPS=64`, on an earlier base of this change whose LMEM unit
this tree keeps.

| Mechanism | Input | Cycles | FPGA built vs not | ASIC built vs not |
|---|---|---:|---:|---:|
| Byte merging | `sgemm2 -n64 -t4` | 61,430 / 63,312 (-3.0%) | 12 / 57,525 / 45,524 vs 12 / 52,796 / 45,524 | 21 / 373,372 vs 21 / 347,588 |
| | `sgemm2 -n64 -t8` | 37,810 / 40,212 (-6.0%) | | |
| | `lmem_access -n16 -s`, `LMEM_ROW_ORDER` | 967,380 / 1,004,693 (-3.7%) | | |

Byte merging adds 9.0% LUTs and 7.4% cells to the unit for 3.0% to 6.0%
fewer cycles.

### 5.3 Global path

| stage | role |
|---|---|
| `VX_mem_coalescer` | merges word-sized lanes onto data-cache-word channels; lanes addressing the same cache word become one request |
| `VX_lsu_adapter` | turns the lane bundle into one memory bus per channel; registers the request boundary |
| `VX_dcr_flush` | injects the host's cache-flush token on lane 0 of a private dcache, and on every lane otherwise (a shared dcache's socket arbiter, or a disabled dcache's passthrough, buffers each lane on its own) |

The coalescer exists when there is more than one lane and the data-cache
word is wider than an LSU word; otherwise the path is a pass-through that
asserts the cache's tag can hold the pool's slot index. An atomic lane is
marked `no_merge`: two read-modify-writes to one word are two operations.

The number of cache ports follows from the word sizes:

```
DCACHE_CHANNELS = max(1, NUM_LSU_LANES × LSU_WORD_SIZE / DCACHE_WORD_SIZE)
DCACHE_NUM_REQS = NUM_LSU_BLOCKS × DCACHE_CHANNELS
```

### 5.4 Busy reporting

The block reports **empty** only when no store is in flight anywhere on the
global path — not in the coalescer, and not in the adapter's request buffer.
That signal folds into the core's `busy`, so the end-of-kernel cache flush is
ordered strictly behind the last store.

---

## 6. The slice — response side

The response tag is unpacked back into the header, operation, per-lane
alignment and packet slot. Each lane is then formatted:

| format | result |
|---|---|
| `B`, `H`, `W` | the sub-word at the saved alignment, sign-extended |
| `BU`, `HU`, `WU` | the same, zero-extended |
| `D` | the full word |

FP values live in x registers (Zfinx), so a single-precision load is a plain
`LW`: on `XLEN = 64` it is sign-extended like any word.

The formatter needs the alignment the request was issued with, which is why
it rides in the tag rather than being recomputed.

---

## 7. Memory-level parallelism

What each mechanism contributes, in rough order:

| mechanism | effect |
|---|---|
| outstanding pool | up to `LSU_PENDING_SIZE` loads in flight per block, answered in any order |
| whole responses | a request commits once, in one beat, when its last lane returns |
| store decoupling | stores take no pool slot and do not wait behind loads |
| coalescing | lanes to one cache word cost one request, freeing channels |
| per-block independence | `ISSUE_WIDTH` slices issue independently; one stalled on a miss does not block the others |
| stack interleave | a warp-wide stack access is one line, not `NUM_THREADS` conflicting lines |

The pool depth bounds the throughput of a block at
`min(1, LSU_PENDING_SIZE / average load latency)` requests per cycle. With
hits the slice's own one-request-per-cycle rate binds; at long latencies the
pool does.

---

## 8. Configuration

[`VX_config.toml`](../../VX_config.toml) `[lsu]`:

| knob | default | meaning |
|---|---|---|
| `VX_CFG_NUM_LSU_BLOCKS` | issue width | slices, schedulers, memory ports |
| `VX_CFG_NUM_LSU_LANES` | SIMD width | lanes per request |
| `VX_CFG_LSU_STACK_INTERLEAVE_ENABLE` | true | §2.1 |
| `VX_CFG_LSU_LINE_SIZE` | `min(lanes × XLEN/8, L1_LINE_SIZE)` | the coalescer's default output granule |
| `VX_CFG_LSU_QUEUE_IN_SIZE` | §4.3 | staging depth |
| `VX_CFG_LSU_PENDING_SIZE` | §4.3 | outstanding-pool depth |
| `VX_CFG_LSU_PENDING_LIMIT` | §4.3 | bound on the outstanding pool |

`NUM_THREADS` must be a power of two for the stack interleave, the stack
window top must be a multiple of `NUM_THREADS` stacks, and a stack access
must fit a word (`FLEN ≤ XLEN`, which holds because Zdinx needs `XLEN = 64`).

The [local path](#per-block-row-engines) uses WR_ROW_ENABLE and
RD_ROW_ENABLE to control concurrent passes. STORE_MERGE_UNIT selects
the store granularity.

---

## 9. SimX model and performance counters

[`LsuUnit`](../../sim/simx/lsu_unit.h) mirrors the structure with the same
two depths: a staging ring of `VX_CFG_LSU_QUEUE_IN_SIZE` and a pending table
of `VX_CFG_LSU_PENDING_SIZE` per block, a per-block fence lock that holds
the input from the fence's entry into the request queue until its token is
answered (§3.3), and `LsuUopGen` for the packed-load micro-ops. The memory side
follows the RTL module for module — `local_mem_switch`, `mem_coalescer`,
`lsu_mem_adapter` ([`sim/simx/mem/`](../../sim/simx/mem/)).

Perf: MPM class `MEM` — `MEM_READS` (0xB03), `MEM_WRITES` (0xB04), `MEM_LT`
(0xB05, accumulated latency), `MEM_BANK_ST` (0xB06, bank conflicts),
`LMEM_READS` / `LMEM_WRITES` / `LMEM_BANK_ST` (0xB07–0xB09), and
`COALESCER_MISS` (0xB0A).

A simulation-only watchdog in the scheduler tracks each pool slot's age and
asserts when one exceeds a fixed cycle bound, which turns a lost response
into a failure at the slot that lost it.

---

## 10. Not implemented

- **Misaligned access.** No splitting; the software contract requires
  aligned addresses (a misaligned atomic traps instead).
- **Prefetching.** Every request is demand-driven.
- **Address-ranged fences.** A fence is a total barrier on its slice; there
  is no ordering between specific address ranges.
- **Temporal coalescing.** Lanes of one request merge; two requests issued
  on consecutive cycles to the same cache word each pay their own request.
- **Request reordering.** Requests leave the staging queue in arrival order,
  so a request behind one that is back-pressured waits with it.
