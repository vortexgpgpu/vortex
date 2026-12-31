# Atomic Memory Operations (RVA) — Design

**Scope:** the Vortex implementation of the RISC-V "A" extension — `LR`/`SC`,
the nine `AMO*` read-modify-write operations in `.W` and `.D` widths, and the
Zacas compare-and-swap (`AMOCAS`). Covers instruction decode, the per-lane
sideband the LSU attaches, the two places an atomic commits (the last-level
cache bank and the local-memory bank), the reservation stations, and the
SimX model. RTL: [`VX_amo_alu.sv`](../../hw/rtl/cache/VX_amo_alu.sv),
[`VX_amo_unit.sv`](../../hw/rtl/cache/VX_amo_unit.sv),
[`VX_cache_amo.sv`](../../hw/rtl/cache/VX_cache_amo.sv),
[`VX_lmem_unit.sv`](../../hw/rtl/mem/VX_lmem_unit.sv). SimX:
[`sim/simx/amo/`](../../sim/simx/amo/),
[`sim/simx/mem/cache.cpp`](../../sim/simx/mem/cache.cpp),
[`sim/simx/mem/local_mem.cpp`](../../sim/simx/mem/local_mem.cpp).

How atomics behave across a multi-level cache hierarchy — the passthrough
role of a cache above the last level, issuer self-consistency, and the
coherence model — is in
[`multicache_amo_coherence.md`](multicache_amo_coherence.md). The cache bank
the engine plugs into is in [`cache_subsystem.md`](cache_subsystem.md). This
document is the atomics deep-dive.

![Atomics architecture](../assets/img/amo_architecture.svg)

---

## 1. Overview

An atomic is a **load that also writes**. It travels the load path end to
end — a load-class LSU slot, a request with `rw = 0`, a response carrying a
value for `rd` — and the read-modify-write happens at the one place that
owns the word:

1. **Decode** classifies opcode `0x2F`, maps `funct5` to an operation, and
   routes the instruction to the LSU as a load.
2. The **LSU** attaches a per-lane sideband (`amo_req_t`) naming the
   operation and the issuing hart, and forces the request's `rw` to 0.
3. The **memory fabric** steers each lane by address class and never merges
   an atomic lane with another.
4. The lane **commits** at one of two points: the **local-memory bank** for a
   shared-memory address, or the **last-level cache (LLC) bank** for a global
   address. Both use the same ALU and the same reservation unit.
5. The **response** returns the word as it was before the operation (or the
   `SC` outcome) and the LSU writes it to `rd`.

The defining choice is that **global atomics resolve at the LLC**. Every cache
level above it is required to be write-through (§9), so the LLC observes every
store to a line and can keep `LR`/`SC` reservations honest.

---

## 2. Instruction decode

[`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv),
[`sim/simx/decode.cpp`](../../sim/simx/decode.cpp). Opcode `0x2F` is
`INST_AMO`.

| field | meaning |
|---|---|
| `funct3` | width — `010` = `.W` (32-bit), `011` = `.D` (64-bit) |
| `funct5` | operation (table below) |
| `aq`, `rl` | captured, carry no behavior — commit at a single serialization point makes the ordering hints redundant |
| `rs1` | address (no immediate offset) |
| `rs2` | operand; not read by `LR` |
| `rd` | destination; for `AMOCAS` also the comparand |

| `funct5` | instruction | `amo_op_e` | `amo_unsigned` |
|---|---|---|---|
| `00010` | `LR` | `AMO_OP_LR` = 0 | 0 |
| `00011` | `SC` | `AMO_OP_SC` = 1 | 0 |
| `00000` | `AMOADD` | `AMO_OP_ADD` = 2 | 0 |
| `00001` | `AMOSWAP` | `AMO_OP_SWAP` = 3 | 0 |
| `00100` | `AMOXOR` | `AMO_OP_XOR` = 4 | 0 |
| `01000` | `AMOOR` | `AMO_OP_OR` = 5 | 0 |
| `01100` | `AMOAND` | `AMO_OP_AND` = 6 | 0 |
| `10000` / `11000` | `AMOMIN` / `AMOMINU` | `AMO_OP_MIN` = 7 | 0 / 1 |
| `10100` / `11100` | `AMOMAX` / `AMOMAXU` | `AMO_OP_MAX` = 8 | 0 / 1 |
| `00101` | `AMOCAS` (Zacas) | `AMO_OP_CAS` = 9 | 0 |

The unsigned min/max variants collapse onto the signed opcodes plus one bit,
so the operation field stays four bits wide.

**Compare-and-swap reads `rd`.** `AMOCAS` compares memory against `rd`, stores
`rs2` on a match, and writes the old value back to `rd`. The decoder routes
`rd` into the third operand slot — for an atomic that slot's register field
is the `funct5` bits and is otherwise unused — so the comparand reaches the
LSU as `rs3_data` with no new operand path.

A misaligned atomic (`.W` not on 4 bytes, `.D`, native or register pair, not
on 8) is never split: it
raises the RISC-V address-misaligned exception, load (`mcause` 4) for `LR`,
store/AMO (6) for every other atomic, with `mepc` the atomic. `mtval` stays
read-only zero. The trap is precise: no instruction after the atomic runs
before the handler, and the handler may return to `mepc + 4`. A register-pair
atomic with an active lane in the interleaved stack window takes the same path
with a store/AMO access fault (7) when no lane is misaligned (see **AMO64
requests**), and so does any atomic other than `LR` with an active lane in the
I/O window (`VX_MEM_IO_BASE_ADDR` to `VX_MEM_IO_END_ADDR`), which takes no
atomic: the RISC-V PMA rule for a region without AMO support.

- **The check.** The uop sequencer (`VX_uop_amo`) puts an alignment check
  ahead of every atomic: a branch-port uop on `rs1` (`INST_BR_AMOCHK`,
  `INST_BR_LRCHK`) that the ALU resolves like a branch, not taken when every
  active lane is aligned, a trap otherwise. The ALU holds a misaligned lane of
  an earlier SIMD slice or packet until the instruction's last, which resolves
  the check. The atomic stalls its warp's fetch at decode, as a branch does,
  until the check resolves.
- **The drop.** The LSU decides the same from `rs1` on its own: from the packet
  holding the first misaligned lane on, the atomic's packets perform no access
  and retire through the no-response path writing nothing. Packets ahead of it
  have gone to memory, so with several LSU packets per warp their lanes
  perform their atomics. A dropped last packet holds the LSU block until
  those packets are answered, and only then retires the instruction, so the
  next instruction's requests never join the dropped one's.

The stall costs an atomic a branch's fetch bubble.

**Refused encodings trap.** An encoding the build does not implement raises
the illegal-instruction trap (`mcause` 2, through the same ALU trap path as
`ECALL`): a `funct5` with no operation, `AMOCAS` without Zacas, a `funct3`
other than `.W`/`.D`, and on a 32-bit hart every `.D` atomic unless AMO64 is
built in. Under AMO64, `LR.D`/`SC.D` and a `.D` atomic naming an odd `rd` or
`rs2` still trap. A 32-bit hart also refuses the RV64 load and store encodings
(`LD`, `LWU`, `SD`), and the FP loads and stores do not exist (the FPU is
Zfinx), so on it an LSU op of 64-bit width is only ever a register-pair
atomic.

### 2.1 64-bit atomics on a 32-bit hart (AMO64)

With `VX_CFG_EXT_AMO64_ENABLE` a 32-bit hart runs the `.D` read-modify-write
atomics and `AMOCAS.D` on even-aligned register pairs — the pairing Zacas
defines for `amocas.d` on RV32: `rs2`/`rs2+1` is the operand (low word in the
even register), `rd`/`rd+1` receives the old value and, for compare-and-swap,
carries the comparand in. `x0` as a pair base names `x0` for both halves.

Five registers in and two out exceed one instruction's three source slots and
one destination, so the atomic expander
([`VX_uop_amo.sv`](../../hw/rtl/core/VX_uop_amo.sv), SimX `LsuUopGen`) makes
its atomic a burst of three uops:

    check [release fence] CMP AMO HI [acquire fence]

| uop | reads | writes | does |
|---|---|---|---|
| CMP | `rd`, `rd+1` | — | the LSU stages the 64-bit comparand (used by `AMOCAS.D`); retires like a store |
| AMO | `rs1`, `rs2`, `rs2+1` | `rd` | the atomic; retires the old low word |
| HI | — | `rd+1` | reserves `rd+1`; the LSU drops it and retires the old high word into `rd+1` from the AMO's response |

CMP leads every pair atomic, not only compare-and-swap: AMO's own register
check covers `rd` alone, and an older still-pending write of `rd+1` (a load
that missed) would otherwise land after HI's reservation, clobbering the high
word and leaving `rd+1` reserved forever. Reading `rd+1` in CMP orders the burst
behind it.

The burst holds the issue slot's lock (`fu_lock` on CMP, `fu_unlock` on HI).
The LSU keeps one staging entry per (issue slot within the block, operand
collector, packet): a warp's uops leave its collector in order and the lock
keeps another warp of the slot from issuing inside the burst, so the entry
cannot be overwritten in between. The entry holds the staged comparand and
whether the AMO's packet faulted: a misaligned pair atomic is checked and
dropped like a word atomic, and its HI uop, which otherwise only waits for the
AMO's response, retires writing nothing exactly for the packets the AMO
dropped. Packets ahead of the misaligned one went to memory, and their lanes
get both old words.

HI reserves `rd+1` when it issues, behind the AMO, so the AMO's last high-word
response can reach the LSU first. `rd+1` is released by whichever of the two
arrives last. If HI arrives first, it marks the AMO's packet slot (recorded in
the staging entry) and the response retires as usual. If the response arrives
first, it writes `rd+1` without ending the instruction and marks the staging
entry; HI then retires writing nothing, which releases `rd+1`. The memory
response path never waits on HI. The LSU recognizes a pair atomic by its
8-byte operation type. AMO64 asserts `FLEN` 32, which every 32-bit hart has:
double precision (Zdinx) needs `XLEN` 64.

---

## 3. The LSU sideband

[`VX_lsu_block.sv`](../../hw/rtl/core/VX_lsu_block.sv) packs one `amo_req_t`
per lane into the lane's memory attribute
([`VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv)):

| field | width | meaning |
|---|---|---|
| `hart_id` | `NC_BITS + NW_BITS + NT_BITS` | `{core, warp, thread}` — the reservation owner; the OM ingress pairs an export's words by its warp bits, which an OM build drives without the A extension |
| `amo_cmp` | `XLEN`, 64 with AMO64 | compare-and-swap comparand; present only with Zacas |
| `amo_wide` | 1 | AMO64 only: the lane is half of a 64-bit atomic on a 32-bit hart |
| `amo_unsigned` | 1 | unsigned `MIN`/`MAX` |
| `amo_op` | 4 | `amo_op_e` |
| `amo_valid` | 1 | the lane is an atomic; sits at `MEM_ATTR_AMO_OFFS` |

Load-bearing properties:

- **`rw` is forced to 0 for every atomic, `SC` included.** A store that misses
  allocates and writes; a store-conditional that misses must instead fetch
  the line and then decide. Riding the load path gives that ordering for
  free, and gives every atomic the response slot it needs to reach `rd`.
- **Width is not carried.** The commit point derives it from the request's
  byte-enable popcount — four bytes is `.W`, eight is `.D`.
- **The operand rides the data word**, lane-positioned exactly like a plain
  store's data. Compare-and-swap needs a third value and the data word is
  already taken by the swap value, which is why the comparand travels in the
  sideband — and why Zacas is off by default: it widens every memory request
  by `XLEN` bits.
- **The sideband is opaque to the fabric.** The attribute field is cast by
  offset at the commit point, so the shared library blocks under
  `hw/rtl/libs/` contain no atomic logic. The coalescer is told only
  `in_req_no_merge` ([`VX_mem_unit.sv`](../../hw/rtl/core/VX_mem_unit.sv)):
  an atomic lane is never merged, because two read-modify-writes to one word
  are two operations, not one — except the two halves of an AMO64 atomic.

**AMO64 requests.** A 32-bit hart's LSU word is four bytes, so a 64-bit atomic
rides two lanes, as a 64-bit access does on NVIDIA's 32-bit banks: the LSU
issues one thread per request on the even/odd lane pair holding the thread's
own lane (the low word on the even lane), both marked `amo_wide` and carrying
the thread's attribute and 64-bit comparand. Staying on the thread's lane pair
keeps the atomic behind the thread's older accesses to the same word, which
travel the same lane, through the coalescer group and the cache port. The dcache coalescer fuses the pair into one 8-byte request (its
byte enables make the commit point a `.D`), and splits the old value back onto
the two lanes. The LSU retires each response twice, the low word into `rd`,
then the high word into `rd+1`. One thread per request keeps two threads'
atomics to one word from ever being fused; the alignment field of the request
tag, unused by an 8-byte-aligned pair, names the thread. A pair atomic
addresses global or local memory, not the stack window: with
`VX_CFG_LSU_STACK_INTERLEAVE_ENABLE` the window interleaves the threads'
stacks word by word, so the pair's two words are a row of `NUM_THREADS` words
apart, in two cache words (two lines from 16 threads), which no one request
can update together. Splitting the pair into its two words would lose the
carry of an add, and the compare of a compare-and-swap or a min/max, across
them; interleaving the stack by 8 bytes would halve the coalescing of every
32-bit spill. A pair atomic with an active lane in the window therefore traps
precisely, as a misaligned one does, with a store/AMO access fault (`mcause` 7)
when no lane is misaligned (`LR.D` is illegal on a 32-bit hart), and performs
nothing: the check uop (`VX_alu_int`, SimX `AluUnit`) raises it and the LSU
drops the atomic. OpenCL and CUDA define no atomics on private memory. Wider issue (several
pairs per request) is not implemented, and the local memory relies on it: its
wide path serves exactly one pair per pass (a runtime assertion in
`VX_lmem_unit`).

A virtual-memory build checks an atomic's permissions as a **write**: the
request arrives with `rw = 0`, so the MMU takes the write intent from the
`amo` bit, and a fault records it
([`virtual_memory_subsystem.md`](virtual_memory_subsystem.md)).

---

## 4. The RMW kernel — `VX_amo_alu`

[`VX_amo_alu.sv`](../../hw/rtl/cache/VX_amo_alu.sv) is pure combinational
logic shared by both commit points.

| port | direction | meaning |
|---|---|---|
| `op`, `is_unsigned`, `width` | in | operation, min/max variant, `.W` (2) or `.D` (3) |
| `old_word` | in | the word currently in memory, right-aligned |
| `rhs` | in | the operand (`rs2`) |
| `cmp` | in | the compare-and-swap comparand |
| `new_word` | out | the value to write |
| `ret_word` | out | the old value, zero-extended |

| operation | `new_word` |
|---|---|
| `LR` | old (nothing is stored) |
| `SC`, `SWAP` | `rhs` |
| `ADD`, `AND`, `OR`, `XOR` | old *op* `rhs` |
| `MIN`, `MAX` | signed or unsigned compare, selected by `is_unsigned` |
| `CAS` | `rhs` if old equals `cmp`, else old |

A `.W` operation on a 64-bit datapath masks both operands to 32 bits and
sign-extends at bit 31 for the signed comparisons.

Two parameters keep the datapath no wider than the build needs:

- `DATA_WIDTH` — the operand width, the cache word capped at 64. A 32-bit
  word can only carry `.W`, so the adder and comparators are built 32-bit.
- `ARITH_WIDTH` — the width of every operation **except** compare-and-swap.
  A 32-bit hart without AMO64 issues no 64-bit atomic, so its adder and
  comparators shrink to 32 bits (the equality compare stays full width); the
  bank asserts that no `.D` atomic reaches such a build. With AMO64 the
  arithmetic is 64-bit.

**A failed compare-and-swap still stores.** On a mismatch the old value is
written back unchanged rather than the store being suppressed. The commit
therefore still breaks other harts' reservations on the word — which the
specification requires — and the operation needs no special case downstream.

---

## 5. Reservations — `VX_amo_unit`

[`VX_amo_unit.sv`](../../hw/rtl/cache/VX_amo_unit.sv) holds the ALU and a
bounded set of reservation stations.

![Reservation stations](../assets/img/amo_reservation.svg)

### 5.1 Storage

The stations are **direct-mapped on the reserved line's low address bits**.
Each holds `{valid, hold credit, hart_id, tag}`: the valid bit and the credit
in resettable flops, the `{hart_id, tag}` payload in a block RAM read one
stage ahead so the registered entry is present the cycle the commit decision
is made. Capacity is the next power of two at or above the configured count.

A bounded set, rather than one slot per hart, is what keeps the storage
independent of the hart count — a 128-hart configuration would otherwise
carry 128 line addresses and a 128-way compare **per bank**.

### 5.2 Events

| event | source | effect |
|---|---|---|
| `res_reserve` | an `LR` commits | claim the station for `{hart, line}` unless refused (§5.3) |
| `res_clear` | an `SC` commits, pass or fail | clear the station if this hart holds it |
| `res_invalidate` | any store commits to the line | clear the station if it holds that line, whichever hart reserved it |
| `res_check` | combinational | `SC` succeeds iff the station holds `{this hart, this line}` |

### 5.3 The holder is protected

Every hart contending one word maps to the same station. If each `LR`
overwrote it, no `SC` would ever find its own reservation and a contended
retry loop would make no progress. So a live reservation is **not handed to
another hart on demand**: an `LR` from a different hart for the same line is
refused — it reserves nothing, and its `SC` fails.

The protection is bounded. A retry loop is free to abandon an attempt, and a
holder that never issues its `SC` would otherwise own the station forever.
Each refused `LR` spends one **hold credit**; when the credit reaches zero the
next foreign `LR` takes the station.

The budget is counted in harts, not cycles. Between a holder's `LR` and its
`SC`, every other hart that can reach the bank can be refused, and a refused
hart can retry once more, so each deployment covers at least two refusals per
such hart. A fixed budget lapses the holder before its `SC` lands once enough
harts contend, and the retry loop livelocks. `isa:lrsc-simd32` (256 harts of
one core on one word) is the stress case.

| deployment | stations | `HOLD_CREDIT_BITS` | budget |
|---|---|---|---|
| cache LLC bank | `VX_CFG_AMO_RS_SIZE` | `max(6, HART_ID_BITS + 1)` | two per hart of the device, never below 63 |
| local-memory bank | `min(VX_CFG_AMO_RS_SIZE, 4)` | `clog2(NUM_WARPS × NUM_THREADS) + 1` | two per hart of the core |

### 5.4 Why this is legal

RISC-V allows `SC` to fail for any reason, so capacity eviction, an index
conflict between two lines, and a refused `LR` are all conforming. What the
specification forbids is a spurious **success**, and every path that can
write the line — an atomic's store, a plain store arriving write-through
from above, the LLC's own write hit or miss — drives `res_invalidate`. The one
exception is a DMA row write into local memory (§7). Forward
progress is the system property the hold credit exists to preserve: one hart
wins each round.

---

## 6. Commit at the last-level cache

[`VX_cache_amo.sv`](../../hw/rtl/cache/VX_cache_amo.sv) is instantiated by
every cache bank when atomics are enabled. With `IS_LLC = 1` it commits; with
`IS_LLC = 0` it forwards
([`multicache_amo_coherence.md`](multicache_amo_coherence.md)). The two roles
are exclusive, so each ties off the other's outputs and only the selected
datapath is synthesized.

![LLC commit datapath](../assets/img/amo_llc_commit.svg)

### 6.1 The commit stage

An atomic that hits reaches the commit stage with the line word read. There:

```
amo_hit  = atomic ∧ hit ∧ core request
sc_fail  = (op == SC) ∧ ¬res_check
do_store = amo_hit ∧ (op ≠ LR) ∧ ¬sc_fail
```

The **response fires from this stage**, before any arithmetic. It is the old
word, left where it sits in the line word and masked by the request's
byte-enable; an `SC` outcome is a single bit shifted to the addressed byte
offset. The requester extracts its sub-word by address, so no full-width
shift round trip sits on the read-to-response path.

A miss takes an MSHR entry like a load. The fill replays the atomic through
the same stage, so miss and hit commit identically.

### 6.2 The lane datapath

An atomic touches at most eight naturally aligned bytes. A wide-word LLC —
one whose word is the L2 word (`VX_CFG_L2_WORD_SIZE`) — would otherwise pay for full-word shifters,
queues and compares that only ever carry one such **lane**. The engine
selects the lane first and runs everything downstream at lane width; each
full-width output is rebuilt by replicating the lane under a lane-positioned
byte-enable. Natural alignment is asserted: an atomic's byte-enable may not
cross its lane.

### 6.3 Compute stage and writeback queue

| stage | holds | does |
|---|---|---|
| compute | one operation: aligned `old`, `rhs`, `cmp`, op, width, lane, offset | `VX_amo_alu`, then re-align to the lane — a full cycle, off the response path |
| writeback queue | 2–4 entries, one per `{line, word, lane}` | queues the result; a result for a target already queued byte-merges into that entry |
| settling entry | the drained head, for 2 cycles | covers the window until the array write lands |

The queue head drains as a **synthetic store** through the bank's
core-request slot: `rw = 1`, `amo_valid = 0`, the lane's byte-enable. It
takes the ordinary write path, so on a write-through LLC it also goes to
memory, and on a write-back LLC it dirties the line.

The queue depth is bounded by the distinct targets one instruction's requests
can touch in a bank, which is the core-port fan-in — not the line width.
Overflow is asserted.

### 6.4 Read forwarding

A request that reads an atomic's bytes while the result is still queued or
settling must observe them. The forward network yields, per byte, the queued
writer, else the settling entry, else the array. The queue keeps at most one
entry per `{line, word, lane}` and a queued write drops its bytes from the
settling entry, so every byte has **at most one writer** and the merge is a
plain OR-tree rather than a newest-wins priority scan.

The same network supplies the next atomic's old operand. And it works in the
other direction: a younger plain store to queued or settling bytes
supersedes them, clearing those bytes so neither the writeback nor the
forward resurrects a stale value.

### 6.5 Ordering controls

| signal | condition | effect |
|---|---|---|
| `commit_busy` | from the lookup-stage prediction through compute and writeback | new core requests wait — atomic instructions commit one at a time |
| `chain_stall` | an atomic is computing and the commit stage holds a request to the same line | the pipe stalls one cycle, so a chained replay reads the previous result |
| `req_input_defer` | an atomic to the incoming request's line waits in the MSHR or is allocating | the request waits at the input |

`commit_busy` does not block replays: the MSHR streams same-line atomics that
coalesced on a miss back to back, and `chain_stall` paces those instead. In a
deep bank the lookup and commit stages are several cycles apart, so the
lookup-stage prediction is carried across the gap to keep `commit_busy`
continuous. `req_input_defer` consumes a **registered** MSHR probe, which
keeps the MSHR's address compare off the request-ready path at the cost of
deferring, at most, one cycle longer than strictly needed.

---

## 7. Commit at the local-memory bank

Shared (local) memory is a per-core SRAM, not a cache, so there is no line
to fetch and no level below: [`VX_lmem_unit.sv`](../../hw/rtl/mem/VX_lmem_unit.sv)
commits in place. [`VX_lmem_switch.sv`](../../hw/rtl/mem/VX_lmem_switch.sv)
passes the attribute through unchanged on the local path.

By default, each bank has a single port. Even with the optional TCU read
port or [per-block row engines](lsu_pipeline_design.md#per-block-row-engines),
an atomic retains exclusive access through write-back. A single-word atomic
uses three cycles.

| cycle | bank | reservation |
|---|---|---|
| 1 — read | the request reads the word; this read is also the response | the station is read, look-ahead |
| 2 — capture | the word is registered | `LR` reserves, `SC` checks and clears, a store invalidates |
| 3 — write back | the ALU result is written under the request's byte-enable | — |

The word is registered **before** the ALU sees it. Feeding the ALU from the
SRAM output would put the memory's clock-to-out, the adder, and the memory's
setup in one period; the register splits that in two.

On a 64-bit hart the bank word holds two 32-bit lanes. A `.W` atomic to the
upper lane shifts its operands down, computes right-aligned, and shifts the
result back; the `SC` outcome is likewise placed in the addressed lane,
because the LSU extracts by address and an outcome left at bit 0 would read
as success for every upper-lane `SC`.

A plain store reaches the reservation stage the same way an atomic does, one
cycle after acceptance, so a plain store to a reserved word breaks the
reservation. The reservation set is the bank word (`XLEN` bits): a store or
an atomic to any of its bytes breaks it, whichever hart makes it, so on a
64-bit hart a write to one 32-bit half breaks a reservation on the other.

**A DMA row write leaves reservations in place.** DXA row writes take the
bank's port without passing the reservation stage, so an `SC` still succeeds
after a DMA write into its reserved word. RISC-V requires that `SC` to fail
(a write from a device other than a hart between the `LR` and the `SC`); this
is a documented departure (§11). As with an asynchronous copy into shared
memory on NVIDIA GPUs, a program orders such a write against its atomics
through the copy's completion barrier, never through a reservation. Breaking
them would cost a register per bank and +108 LUTs (+0.75%) on the `lmem`
Beacon DUT (`logic_gate`, 2026-12-18), with the depth unchanged.

**Wide atomics (AMO64).** The two words of a 64-bit atomic on a 32-bit hart sit
in adjacent banks on one row, and arrive as one warp request whose two lanes
(the low word on the even lane) are marked `amo_wide`. The engine serves a
request whole and in order, after every request it took before, so the
atomic is already behind every older access to its words; its one pass gives the two
lanes their two banks. The banks do their atomics word by word, so the pair's
read-modify-write is done apart, in `VX_lmem_unit`:

| cycle | banks | wide read-modify-write |
|---|---|---|
| 1 — read | both words are read; the reads are the response, on both lanes | the reservation stage of each bank sees an atomic: a reservation on either word breaks |
| 2 — capture | — | both words are registered |
| 3 — compute | — | the 64-bit result (`VX_amo_alu`, 64-bit) is registered, keeping the adder off the bank write path |
| 4 — write back | the even bank takes the low word, the odd bank the high word | — |

No pass and no DMA access is issued in the three cycles after a wide atomic's
pass, one more than after a word atomic's. The performance counters count a
wide atomic as its two lanes, both reads (atomics carry `rw = 0`).

Without AMO64 the attribute carries no wide flag and the wide path is not
built: the banks and their timing are those of a build without it.

---

## 8. SimX model

| aspect | RTL | SimX |
|---|---|---|
| RMW kernel | `VX_amo_alu` | `amo_compute()` in [`amo_ops.h`](../../sim/simx/amo/amo_ops.h) |
| operation encoding | `amo_op_e`, 0–9 | `MemOp::AMO_LR`…`AMO_CAS`, 3–12, inside the unified memory-op enum |
| request direction | `rw = 0` | `is_write()` is **true** for an atomic |
| LLC commit | `VX_cache_amo`, commit role | `CacheBank::commitAmo()` |
| above the LLC | `VX_cache_amo`, passthrough role | `AmoProbe` request type |
| local memory | 3-cycle in-place RMW | same occupancy, modeled as a per-bank busy count |
| AMO64 pair | the thread's lane pair, fused by the coalescer; at local memory one pass on two banks and a 64-bit read-modify-write | one 8-byte request on the thread's lane; at local memory one pass, the banks held one cycle longer than for a word atomic, as the RTL does |
| reservations | bounded line-indexed stations with hold credit | one reservation **per hart** |

Two of these differences matter when mirroring logic between the models:

- **Request direction.** A SimX predicate written to mirror an RTL condition
  gated on `~rw` must admit atomics explicitly —
  `!is_write() || memop_is_atomic(op)` — or it silently excludes exactly the
  requests it was written for.
- **Reservation policy.** [`AmoUnit`](../../sim/simx/amo/amo_unit.h) keeps a
  `hart → line` map: a hart's reservation is never displaced by another
  hart's `LR`. Both policies are RISC-V-legal and both produce correct final
  results, but they fail spuriously at different rates, so a contended retry
  loop runs a different number of iterations in each model. **An application
  that uses `LR`/`SC` cannot host a `sim_gate` case**, which requires an
  exact retired-instruction match. The read-modify-write atomics and
  compare-and-swap have no retry loop and are unaffected. Invalidation
  agrees: a committed write breaks every reservation on its line (on its
  bank word in local memory), the writer's own included.

---

## 9. Configuration

[`VX_config.toml`](../../VX_config.toml):

| knob | default | meaning |
|---|---|---|
| `VX_CFG_EXT_A_ENABLE` | false | the A extension; sets `MISA` bit 0 |
| `VX_CFG_EXT_ZACAS_ENABLE` | false | compare-and-swap; requires A, widens every memory request by `XLEN` |
| `VX_CFG_EXT_AMO64_ENABLE` | false | 64-bit atomics on a 32-bit hart (§2.1); requires A, `XLEN` 32, `FLEN` 32, an even number of LSU lanes, a dcache word of at least 8 bytes and, with local memory, at least two local-memory banks; `AMOCAS.D` also needs Zacas |
| `VX_CFG_AMO_RS_SIZE` | `max(NUM_WARPS, NUM_CORES × NUM_WARPS / L2_NUM_BANKS)` | reservation stations per LLC bank |

`AMO_ENABLE` is a **parameter** on the cache and local-memory modules, driven
by `VX_CFG_EXT_A_ENABLED`, not a preprocessor gate. The operation enum and
the sideband are defined unconditionally so that the parameter can do the
gating; with the extension off, the sideband bits are still allocated in the
attribute field and the engine is generated away.

**Every cache level above the LLC must be write-through.** A write-back
intermediate could absorb a store without the LLC seeing it, and a later `SC`
to that line would then succeed when it must not. The requirement is a build
failure, not a convention:

| hierarchy | LLC | asserted |
|---|---|---|
| L1 only | L1 | nothing — the LLC itself may be write-back |
| L1 + L2 | L2 | `DCACHE_WRITEBACK == 0` |
| L1 + L2 + L3 | L3 | `DCACHE_WRITEBACK == 0`, `L2_WRITEBACK == 0` |

Enforced in [`Vortex.sv`](../../hw/rtl/Vortex.sv) and
[`processor.cpp`](../../sim/simx/processor.cpp). The default write-back
expressions already satisfy it, since each level is write-back only when it
is the LLC.

---

## 10. Verification

`tests/regression/amo` runs each case across every hart of the launch:

| # | case | checks |
|---|---|---|
| 0–5 | `amoadd`, `amoor`, `amoand`, `amoxor`, `amomax`, `amominu` | the final word after every hart hammers one address |
| 6 | `amoswap` | the final word and every observed old value is the initial sentinel or a valid hart id |
| 7 | `lrsc_counter` | a lock-free `LR`/`SC` increment loop; the forward-progress case |
| 8, 9 | `amoadd_aqrl`, `lrsc_counter_aqrl` | the `aq`/`rl` encodings decode and behave identically |
| 10 | `atomic_reduction` | an `atomicAdd` reduction |
| 11 | `atomic_critical` | a spinlock around a plain load/store critical section, one thread per warp |
| 12 | `self_consistency` | a hart reads back its own atomic through a plain load |
| 13, 14 | `amoadd_lmem`, `lrsc_lmem` | cases 0 and 7 on local memory |
| 15 | `amo_ops_lmem` | every other atomic operation on local memory |
| 16, 17 | `cas_ladder`, `cas_lmem` | every hart races compare-and-swap for each slot; compiled only with Zacas |
| 18, 19 | `cas_counter`, `cas_counter_lmem` | compare-and-swap increment from a nonzero base |
| `lrsc_word_lmem` | between a local-memory `LR` and its `SC`, another hart stores a byte, a half-word or a word, or adds atomically; or the reserving hart stores | the `SC` fails exactly when the write fell in the reserved bank word, and the word agrees with each outcome |
| `lrsc_own_line` | between a global-memory `LR` and its `SC`, the reserving hart stores a byte or a word, or adds atomically, inside or outside the reserved line | the `SC` fails exactly when the write fell in the reserved LLC line, and the word agrees with each outcome |
| `amo64_*` | `arith`, `bits` (global and local), `cas_counter`, `cas_counter_lmem`, `cas_ladder` | every 64-bit atomic, contended; operands that make each half matter, and every returned old value checked; on a 64-bit hart, or a 32-bit one with AMO64 |
| `amo64_illegal` | a 32-bit hart's refused `.D` encodings | `LR.D`, an odd `rd` or `rs2` pair (AMO64) or any `.D` atomic (without), trap with `mcause` 2 and leave memory alone |
| `amo64_war`, `amo64_war_lmem` | a load into `rd+1` that misses, then `amoadd.d` | the atomic waits for the older write of `rd+1`; every old value decodable and the counter exact |
| `amo64_store_amo`, `amo64_store_amo_lmem` | a thread stores 0 then adds 1 to its own word | the atomic stays behind the thread's store (lane pair, the local memory's in-order engine) |
| `amo64_x0` | `x0` as a pair's destination | the old value is discarded and `x0` stays zero |
| `amoadd_scatter`, `amo_line_burst` | atomics into more lines than the dcache holds; groups of harts adding into distinct words of cold lines | the counts, with missing atomics replaying back to back into the LLC |
| last | `amo_misaligned` | `amoadd.w`, `lr.w`, `sc.w`, `amocas.w` at misaligned addresses; a warp whose lane 1 alone is misaligned; a misaligned lane opening the second LSU packet, and the second SIMD slice: `mcause`, `mepc` (and `mtval` 0), the instruction after the atomic running once and only after the handler, `rd` and every word of memory |
| `amo64_misaligned` | `amoadd.d` word aligned but not doubleword aligned: every lane, a misaligned lane opening the second LSU packet, and the second SIMD slice; misaligned and aligned warps side by side; an aligned `amoadd.d` on the thread's stack | `mcause`, `mepc`, the instruction after the atomic running once, `rd` and `rd+1`, and every word of memory: only the lanes ahead of the misaligned packet or slice, and the aligned warps, perform; the stack pair faults (`mcause` 7) and changes nothing where the stack is interleaved, and performs elsewhere; AMO64 only |

The `amo` suite in [`ci/testcases/isa/amo.yaml`](../../ci/testcases/isa/amo.yaml)
runs them on both simulators at both `XLEN`s, with and without Zacas, on a
write-back LLC and (the `LR`/`SC` cases, on SimX) a write-through one, at 8
threads, and across the 4-core L2 and L2+L3 hierarchies, alongside the
`rv32ua` / `rv64ua` ISA conformance tests.

A retry loop on one contended word (`lrsc_counter`, `lrsc_counter_aqrl`,
`lrsc_lmem`, the `cas_counter` and `amo64_cas_counter` cases) has one winner
per round, and a round costs an attempt from every hart that contends for the
word, so its work grows as `c² · iters` for `c` contenders: every hart of the
launch for a global counter, the block for a local-memory one. Both models make
progress, but at 1024 harts (`fullgpu64`, one core) and the Makefile's `-n32`,
`lrsc_counter_aqrl` alone would run about 330 M cycles. These cases hold a word
to 2048 updates (`c · iters`, at least one iteration per hart;
`CONTENDED_UPDATES` in `testcases.h`), the most any configuration of the suite
reaches.

Unsigned min/max cases need operands above `0x7fffffff`. With small positive
values the signed and unsigned compares agree, and a test cannot tell the two
variants apart.

---

## 11. Not implemented

- **Atomic performance counters.** There is no count of atomics, failed
  `SC`s, or refused and evicted reservations, in either model.
- **A reservation-unit testbench.** `VX_amo_unit` is covered only through the
  cache and local-memory integration.
- **Reservation-policy convergence** between SimX and RTL (§8). Converging
  means adopting the bounded station set in SimX; until then `LR`/`SC`
  applications are excluded from `sim_gate`.
- **DMA writes and local-memory reservations.** A DXA row write into a
  reserved local-memory word leaves the reservation valid in both models,
  against the RISC-V rule for writes from devices other than harts (§7).
