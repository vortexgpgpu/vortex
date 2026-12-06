# Tensor Core Unit (TCU / WGMMA) — Design

**Scope:** the Vortex tensor core unit — the matrix-multiply-accumulate
engine behind WMMA and WGMMA (NVIDIA-style warp and warpgroup MMA), 2:4
structured sparsity, block-scaled (MX) formats, and the metadata loads that
feed them. Covers the instruction encoding, the tile geometry and micro-op
expansion, the execute-stage unit and its FEDP grid, operand sourcing from
registers and from shared memory, the metadata path, the FEDP backends, and
the SimX model. RTL: [`hw/rtl/tcu/`](../../hw/rtl/tcu/). SimX:
[`sim/simx/tcu/`](../../sim/simx/tcu/). Software:
[`sw/kernel/include/vx_tensor.h`](../../sw/kernel/include/vx_tensor.h),
[`sw/common/tensor_cfg.h`](../../sw/common/tensor_cfg.h).

The generic micro-op sequencer and the rules every accelerator extension
follows are in
[`custom_accelerator_isa_extensions.md`](custom_accelerator_isa_extensions.md).
The asynchronous copy engine that fills shared memory for a WGMMA is in
[`dxa_async_copy_multicast.md`](dxa_async_copy_multicast.md). The memory
scheduler the metadata load shares with the LSU is in
[`lsu_pipeline_design.md`](lsu_pipeline_design.md). This document is the
tensor-unit deep-dive.

![Tensor core unit architecture](../assets/img/tcu_architecture.svg)

---

## 1. Overview

A tensor instruction names a whole **tile** — `C += A · B` over an
`M × N × K` region — that is far larger than one register of lanes. The unit
executes it as a sequence of **micro-ops**, each computing one **block**:

1. **Decode** classifies the instruction and the micro-op sequencer expands
   it. Each micro-op carries its step `(m, n, k)` and the registers it reads.
2. The **tensor unit** in the execute stage splits each block's micro-ops
   between two consumers: metadata loads go to a warp-level address
   generator, everything else to the arithmetic core.
3. The **core** selects its operands — from the register file, or from tile
   buffers that read shared memory — conditions the lanes for sparsity and
   scaling, and runs a grid of **fused element dot products** (FEDP).
4. The result accumulates into a `C` register and commits like any other
   instruction's.

The unit is a RISC-V ISA extension (`MISA` extension bit 9), gated by
`VX_CFG_EXT_TCU_ENABLE`. WGMMA, sparsity, and each number format are
separate knobs on top of it (§10).

---

## 2. Instruction encoding

All tensor instructions are R-type on opcode `0x0B` (custom-0) with
`funct7 = 2` ([`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv)). The register
**fields** are immediates, not register numbers:

| `funct3` | instruction | `rd` field | `rs1` field | `rs2` field |
|---|---|---|---|---|
| 0 | WMMA | output format `fmt_d` | input format `fmt_s` | flags |
| 1 | WGMMA | output format `fmt_d` | input format `fmt_s` | flags |
| 2 | TCU_LD | metadata slot | **register**: base address | input format `fmt_s` |
| 3 | WG_COMMIT | — | — | — |
| 4 | WG_WAIT | group count `N` | — | — |
| 5 | WG_ARRIVE | — | **register**: the batch's first A descriptor | **register**: its first B descriptor |
| 6 | WGMMA.ASYNC.STEP | output format `fmt_d` | input format `fmt_s` | flags: `rs2[0]` commit, `rs2[2:1]` `cd_nregs`, `rs2[4:3]` 0 |

`funct3` 3 to 6 and the async WGMMA flags exist under
`VX_CFG_TCU_ASYNC_ENABLE` (§6.6).

Flags of an MMA instruction:

| bit | meaning |
|---|---|
| `rs2[0]` | sparse — selects the `_SP` operation |
| `rs2[2:1]` | `cd_nregs` — accumulator registers: 0 = 8, 1 = 16, 2 = 32 |
| `rs2[3]` | `a_from_smem` — A comes from shared memory; B always does for WGMMA |
| `rs2[4]` | async WGMMA (`funct3` 1 only, §6.6). The other bits then read: `rs2[0]` commit, `rs2[2:1]` `cd_nregs`, `rs2[3]` ZC (D = A×B, no C read); A and B come from shared memory |

`fmt_d` is fp32 for float and MX inputs and int32 for integer inputs; the
tensor core has no other output format. The kernel API rejects any other output
type at compile time (`static_assert` in `vx_tensor.h`). An instruction that
encodes one anyway trips an assertion in the RTL (`VX_tcu_core`) and in SimX.

| `op_type` | value | operation |
|---|---|---|
| `INST_TCU_WMMA` | 0 | warp MMA |
| `INST_TCU_WGMMA` | 1 | warpgroup MMA |
| `INST_TCU_WMMA_SP` | 3 | sparse warp MMA |
| `INST_TCU_WGMMA_SP` | 4 | sparse warpgroup MMA |
| `INST_TCU_LD` | 5 | metadata load |
| `INST_TCU_WG_COMMIT` | 6 | close the warp's open WGMMA group |
| `INST_TCU_WG_WAIT` | 7 | wait for the warp's groups; `N` in `fmt_d` |
| `INST_TCU_WG_ARRIVE` | 8 | a warp of a warpgroup arrives for its turn |
| `INST_TCU_WGMMA_STEP` | 10–11 | async warpgroup MMA, step form; bit 0 commit |
| `INST_TCU_WGMMA_ASYNC` | 12–15 | async warpgroup MMA; bit 0 commit, bit 1 ZC |

Sparsity is a distinct operation rather than a per-micro-op flag, so the
micro-op arguments do not carry a sparse bit.

### 2.1 Formats

[`VX_tcu_pkg.sv`](../../hw/rtl/tcu/VX_tcu_pkg.sv),
[`tensor_cfg.h`](../../sw/common/tensor_cfg.h). A format is a 5-bit id.

| class | formats | id |
|---|---|---|
| float | fp32, tf32, fp16, bf16, fp8 (e4m3), bf8 (e5m2) | 0–5 |
| block-scaled (MX) | mxfp8, mxbf8, mxfp4, nvfp4 | 8–11 |
| integer | i32, i8, u8, i4, u4 | 16–20 |

An MX format has bit 3 of the id set, which is how decode recognizes that
the instruction depends on scale metadata.

Scales follow the OCP MX and NVFP4 definitions:

- **mxfp8, mxbf8, mxfp4** take an E8M0 scale per 32 elements, worth
  2^(e-127). A product of two scales spans 2^-254 to 2^254. 0xFF is NaN.
- **nvfp4** takes a UE4M3 scale per 16 elements: unsigned, so bit 7 is
  padding, and 0x7F is NaN (PTX `.ue4m3`). A zero exponent field is read as a
  normal; subnormal scales are an open question.
- **Out-of-range products.** A NaN scale makes its block NaN. A product scaled
  below the datapath's exponent range only reaches the sticky bit.

### 2.2 Metadata dependencies

Metadata is not an architectural register, so the scoreboard tracks it with
two extra bits:

| bit | namespace | written by | read by |
|---|---|---|---|
| `XREG_0` | sparse lane-validity | `TCU_LD` with `rd[4] = 0` | every sparse MMA |
| `XREG_1` | MX scales | `TCU_LD` with `rd[4] = 1` | every MMA with an MX input format |

A sparse MMA issued right after its `TCU_LD` stalls on the bit until the
load's writeback releases it. `TCU_LD` writes no general register.

---

## 3. Tile geometry and micro-op expansion

![Tile geometry](../assets/img/tcu_tile_geometry.svg)

### 3.1 Geometry

Everything is derived in [`VX_tcu_pkg.sv`](../../hw/rtl/tcu/VX_tcu_pkg.sv)
from `NUM_THREADS`:

| quantity | derivation |
|---|---|
| block capacity | `NUM_THREADS` words — one register of lanes |
| block shape `TC_M × TC_N` | the most nearly square power-of-two split of the capacity, `M ≥ N` |
| `TC_K` | capacity ÷ `max(TC_M, TC_N)` |
| WMMA tile capacity | `NUM_THREADS × 8` — eight registers |
| tile shape `M × N × K` | the same split, applied to the tile capacity |
| steps | tile ÷ block, per axis |

A tile is as many registers as it has blocks, and a block is one register.
Geometry is counted in 32-bit words; a narrower format packs several
elements into each word, so an FEDP sees `TC_K × (32 ÷ element bits)`
inputs.

| operand | WMMA registers | WGMMA registers |
|---|---|---|
| C — accumulator | from `f0` | from `f0`, 8 / 16 / 32 of them |
| A | from `f10` | `f24`–`f27`, fixed |
| B | from `f24` or `f28` | shared memory only |

### 3.2 Order

[`VX_tcu_uops.sv`](../../hw/rtl/tcu/VX_tcu_uops.sv) emits micro-ops
**k outer, n middle, m inner**:

```
ctr = k × (N_STEPS × M_STEPS) + n × M_STEPS + m
```

Consecutive micro-ops therefore accumulate into **different** registers. A
given accumulator is revisited only `M_STEPS × N_STEPS` micro-ops later, by
which time its previous result has left the pipeline. The micro-ops of one
`k` overlap inside the FEDP pipeline instead of each waiting for the last.

A sparse instruction usually takes half the micro-ops, since 2:4 sparsity
halves the stored `K`. A symmetric block geometry (`TC_M = TC_N`, WMMA only)
keeps the count and changes the lane layout instead.

### 3.3 Register-file conflicts

Three operands per micro-op read three registers. The expander **permutes**
the A, B and C register offsets so that the three always land in different
register-file banks, which removes every read-port stall from the sequence.
The permutation is a fixed function of `(m, n, k)`; software uses the same
function to decide which register holds which block.

### 3.4 What a micro-op carries

| field | meaning |
|---|---|
| `step_m`, `step_n`, `step_k` | the block |
| `fmt_s`, `fmt_d`, `cd_nregs`, `a_from_smem` | copied from the instruction |
| `is_first_uop`, `is_last_uop` | the first and last **compute** micro-op |
| `fu_lock` / `fu_unlock` | bracket the whole sequence, setup included |

`fu_lock` holds the functional unit for the sequence so that another warp's
tensor instruction cannot interleave. The two pairs of flags differ exactly
when a sequence begins with a setup micro-op (§6.4).

---

## 4. The unit — `VX_tcu_unit`

[`VX_tcu_unit.sv`](../../hw/rtl/tcu/VX_tcu_unit.sv) holds
`Q = VX_CFG_NUM_TCU_BLOCKS` blocks, one per issue slot. After lane dispatch,
each block's execute interface is offered to two consumers and its `ready`
is muxed by `op_type`:

| consumer | takes | module |
|---|---|---|
| metadata path | `TCU_LD` | `VX_tcu_agu` |
| arithmetic | every MMA micro-op | `VX_tcu_core` |

`VX_tcu_wgmma` is a third party that only **observes** the dispatch path. It
builds the tile-buffer request from each WGMMA micro-op and returns operand
data and a ready signal, but never drives the handshake itself; the core
does. With async WGMMA the observed ready leaves out the tile buffers' ready,
which `VX_tcu_wgmma` combines with the gang check (§6.6). `VX_tcu_agu` and
`VX_tcu_wgmma` serve every block, so they live in the core-level
`VX_tcu_shared` and reach each block through per-block ports.

---

## 5. The core — `VX_tcu_core`

[`VX_tcu_core.sv`](../../hw/rtl/tcu/VX_tcu_core.sv), one per block.

### 5.1 Operand select

Every difference between WMMA and WGMMA is resolved at the top of the core,
behind one set of wires. Downstream logic never tests which it is.

| operand | WMMA | WGMMA, register-sourced | WGMMA, memory-sourced |
|---|---|---|---|
| A | `rs1` | `rs1` (and `rs2` with FEDP2K) | the block's A buffer |
| B | `rs2` | the shared B buffer | the shared B buffer |
| C | `rs3` | `rs3` | `rs3` |

The B buffer's bus can be wider than a register of lanes, so the register
arm is padded to match.

### 5.2 Lane conditioning

| stage | enabled by | does |
|---|---|---|
| sparse gather — `VX_tcu_sp_mux` | `VX_CFG_TCU_SPARSE_ENABLE` | selects, per dot product, the two of every four B candidates that the validity metadata marks |
| MX scale — `VX_tcu_mx_scale` | `VX_CFG_TCU_MX_ENABLE` | addresses the scale byte of each lane's block for A and for B |
| dynamic sparsity mask — `VX_tcu_dsm` | `VX_CFG_TCU_DSM_ENABLE` | masks a lane whose A or B element is zero |

The sparse layouts of the two instruction families are **incompatible**: a
sparse WGMMA reads B from shared memory K-major, a sparse WMMA reads it from
the register file N-major, and the gather index is computed by a separate
formula for each.

### 5.3 The FEDP grid

`TC_M × TC_N` compute elements, each

```
d[i,j] = c[i,j] + Σ_k a[i,k] · b[k,j]
```

over the FEDP width — `TC_K` words, or `2 × TC_K` for a dense WGMMA with
`VX_CFG_TCU_FEDP2K_ENABLE`.

`VX_CFG_TCU_PE_RATIO` (`R`, default 1) divides the grid, as the FPU's
`*_PE_RATIO` knobs divide its lanes: it holds `TC_M × TC_N / R` elements, and
a micro-op occupies it for `R` cycles, one output slice per cycle. Slices
split `TC_N` first and `TC_M` only when `R > TC_N`, so up to `R = TC_N` an
element keeps its A row and its sparse-gather row and only the B column and
C element move. The micro-op holds the execute interface while its leading
slices enter, under the same admission conditions as a fire, and fires with
the last: its result completes `FEDP latency + 1` cycles after the fire, as
an unsliced one does, and the earlier slices wait in one register each
(`(R − 1) × TC_M × TC_N / R` words). A block's peak is `1 / R` micro-ops per
cycle. `R = 1` is the unsliced grid.

### 5.4 Flow control without an enable

The grid **free-runs**: it has no back-pressure enable. A clock-enable
network spanning the whole grid is what a stalled pipeline would need, and
it is the net that would set the timing.

Instead, admission reserves a slot in a **result landing queue**. A
completing result therefore always has somewhere to land, and the grid never
needs to stop.

| mechanism | role |
|---|---|
| credits | bound the results outstanding to the landing capacity — the hard overflow guarantee |
| landing queue | parks a result whose consumer is stalled; an unblocked result bypasses it with no added latency |
| header queue | carries each micro-op's header beside the grid, popped in lockstep with the result |
| admission stall | holds new micro-ops while a completed result waits, keeping the queue shallow so a chained MMA never queues behind other warps |

A fp32 result on a 64-bit build is NaN-boxed before it leaves.

---

## 6. Operands from shared memory — WGMMA

![WGMMA operand sourcing](../assets/img/tcu_wgmma_operands.svg)

A warpgroup is `Q` warps issuing the **same micro-op in the same cycle**.
Each has its own A; all share one B. `VX_tcu_wgmma` owns everything that
exists only because WGMMA does: the tile buffers, the lockstep gate, and the
WGMMA perf counters.

### 6.1 The descriptor

| bits | field |
|---|---|
| `[17:0]` | byte offset of the slab in shared memory |
| `[31:18]` | row stride in 4-byte words; **0 selects the block-major layout** |

`x10` carries the A descriptor and `x11` the B descriptor. The 18-bit offset
is why a shared memory visible to WGMMA cannot exceed 256 KB. A constant row
stride folds into the packing, so building a descriptor costs one OR.

| layout | slab organization | fetch |
|---|---|---|
| block-major (stride 0) | blocks in micro-op order, each contiguous | adjacent bank rows, a whole stripe at once |
| row-major (stride ≠ 0) | an ordinary matrix, row `r` at `r × stride` | one read per row, extracting the words the step needs; dense B reads consecutive rows whose words lie in one bank row at once and keeps its reads in flight together |

Row-major is the layout of a DXA-loaded slab. The buffers' output muxes are
layout-agnostic; only the fetch differs.

**Alignment.** Each LMEM access returns one bank row
(`NUM_THREADS × XLEN/8` bytes), and the buffers take a row's words from that
one access only, so a descriptor must keep every fetch inside a bank row:

| layout | rule |
|---|---|
| block-major | the offset is a multiple of a bank row |
| row-major | the offset (in bytes) and the stride (in words) are multiples of the operand's **K-slice**: `fedpK` words, or for sparse `tcK` words of A and `2·tcK` of B |

The K-slice is the part of a row one micro-op consumes. It divides a bank
row in every configuration, so an aligned slice never straddles two. One
tile row (`tileK` elements, `tileK/2` for sparse A) is a multiple of the
K-slice everywhere, so a descriptor stepped along K by `tileK` stays legal.
`smem_desc_check` in [`tensor_cfg.h`](../../sw/common/tensor_cfg.h) states the
rule once: SimX aborts on a descriptor that breaks it rather than read the
exact address the hardware cannot, and `wgmma_sync` asserts it in debug
kernel builds.

**Shared-memory swizzle — `VX_CFG_TCU_SWIZZLE_ENABLE`.** A row-major slab
with a 128-byte row stride puts the K-slice of rows `r` and `r + 1` in the
same banks, so the buffers above read one row per access: 16 reads for an A
stripe at NT=16 and `tcN` reads for a K-major B block. The knob adds Hopper's
128-byte swizzle as a layout contract between the producer and the TCU:

| bits (knob on) | field |
|---|---|
| `[17:0]` | byte offset of the slab |
| `[29:18]` | row stride in 4-byte words (12 bits, rows up to 16 KB apart) |
| `[31:30]` | swizzle mode, `tensor_cfg.h` `smem_swizzle_mode`: 0 none, 3 the 128-byte mode |

- **The layout.** The 16-byte chunk at LMEM byte address `a` holds the
  chunk that `a ^ (((a >> 7) & 7) << 4)` names (`smem_swizzle`): a 128-byte
  row's chunk `c` sits at `c ^ row[2:0]`. It is a function of the LMEM
  address, so a descriptor may point inside a slab (a K step), and every CTA
  slot starts on the same 1 KB phase (`LMEM_SLOT_ALIGN`, `lmem_slot_align()`).
- **The producer.** DXA writes the layout: a row-major transfer whose meta
  `SWIZZLE` field is 3 permutes the 16-byte chunks of each 128-byte beat by
  the beat's LMEM row (`VX_dxa_smem_wr`). A kernel may also store the layout
  itself.
- **The gather.** A swizzled dense row-major operand whose rows are one LMEM
  row apart and whose K-slice is one chunk (`fedpK` = 4 words) has 8
  consecutive rows' slices in 8 different chunk columns. The A buffer reads
  them with one **gather read**: a row read on the TCU's LMEM read port
  (`dma_rd_if`) with byte enables set, whose data carries one row address per
  bank (`VX_lmem_unit`). The bank holding chunk `p` reads row
  `R + ((p ^ c0) − R)[2:0]`, where `R` is the read's first row and `c0` the
  slice's unswizzled chunk. An A stripe takes `M_STEPS·tcM / 8` reads (2 at
  NT=16), and a K-major B block its `tcN` rows in one.
- **Otherwise** a swizzled operand (FEDP2K's 32-byte slice, another stride)
  is read one row per access, and the buffer unswizzles the chunks of each
  row. An unswizzled descriptor is read as before. The streaming tile
  buffers (§6.7) also gather 32-byte slices.
- **Limits.** The knob needs a 128-byte LMEM bank row (NT=16 at XLEN 64,
  NT=32 at XLEN 32; static asserts in the A buffer and the DXA writer). Only
  the 128-byte mode of a dense row-major operand (K-major for B) is
  implemented; the buffers, DXA and SimX assert anything else. Sync and async
  WGMMA both use it.

### 6.2 A buffer — `VX_tcu_abuf`

One per block. It holds one **k-stripe**: the `M_STEPS` A blocks of the
current `k`. Its refill key is `{descriptor, step_k}`, and it serves one A
block per micro-op, selected by `step_m`.

The buffer **refetches on the first compute micro-op of every WGMMA**, even
when the descriptor is unchanged. A K-tile loop rewrites the slab in place
and reissues the same instruction; residency keyed on the descriptor alone
would serve the previous iteration's data.

Format-aware sub-word extraction happens in the core. The buffer passes
words through.

### 6.3 B buffer — `VX_tcu_bbuf`

One for the whole unit. It holds the B row that contains block `(k, n)`,
keyed on `{descriptor, B-row index}`, and drives all `Q` cores from the same
storage — structural fan-out, not arbitration. A B row is one TCU block
(`TCU_BLOCK_CAP` 32-bit words), holding `B_SUB_BLOCKS` consecutive `(k, n)`
blocks; a local-memory bank row (`NUM_BANKS × XLEN` bits) carries `ROW_RATIO`
B rows side by side, and asserts require whole blocks per B row and whole B
rows per bank row. The whole B row goes to each core, whose `b_off` selects the
block. A row often
holds several consecutive blocks, which the `TBUF_CACHE_HITS` counter
reports.

The `Q` A buffers and the B buffer are `Q + 1` readers of one
bank-parallel local-memory port, merged by an arbiter.

### 6.4 Descriptor transport and the setup micro-op

| mode | first micro-op | `rs1` of a compute micro-op | `rs2` of a compute micro-op |
|---|---|---|---|
| register A, dense | first compute, `x11` fused | A | `x11`, on the first only |
| register A, dense, FEDP2K | **setup**, carries `x11` | lower A | upper A |
| register A, sparse | first compute, `x11` fused | compressed A | `x11`, on the first only |
| memory A | first compute, `x10` and `x11` fused | `x10`, on the first only | `x11`, on the first only |

A setup micro-op exists in exactly one case:

```
needs_setup = FEDP2K ∧ register-sourced A ∧ dense
```

That is the only combination in which the B descriptor and the upper half of
A compete for the same `rs2`. The setup micro-op has no FEDP result; it
latches the descriptor and resets the tile-buffer transaction. In every
other mode the descriptors are captured when the first compute micro-op
fires, so the buffer refill starts without a capture bubble. Later
micro-ops reuse the latches.

Sparse A stays compressed to `TC_K` words even with FEDP2K, so it never
needs the upper-A operand.

### 6.5 The lockstep gate — `VX_tcu_lockstep`

The shared B buffer assumes **one CTA at a time**. A block records its CTA
when its first compute micro-op enters and releases on its last. A block
presenting a different CTA's WGMMA is deferred — `cta_conflict` — until the
resident warpgroup drains.

| situation | outcome |
|---|---|
| same CTA on several blocks | free — the production case |
| different CTA, no expansion in progress | becomes the owner |
| different CTA, expansion in progress | deferred |

The ownership persists across memory-stall gaps, so another CTA cannot enter
mid-expansion and corrupt the buffer's state. The consumer must AND
`cta_conflict` into both the buffer request and the downstream ready; a
simulation assertion catches a forgotten mask.

---

### 6.6 Asynchronous WGMMA — `VX_CFG_TCU_ASYNC_ENABLE`

The PTX `wgmma.fence` / `wgmma.mma_async` / `wgmma.commit_group` /
`wgmma.wait_group N` sequence, one instruction each (Hopper SASS:
`WARPGROUP.ARRIVE`, `HGMMA` with `gsb0` on the last, `WARPGROUP.DEPBAR.LE`):

```c
ctx::wgmma_arrive(desc_a0, desc_b0);           // WG_ARRIVE: the warpgroup's turn
ctx::wgmma_async(fragC, da0, db0, fragC);      // async WGMMA
ctx::wgmma_async<true>(fragC, da1, db1, fragC);// the last of the batch closes its group
ctx::wgmma_wait<1>(fragC);                     // WG_WAIT 1, then fence fragC
```

An async WGMMA is dense, SS and non-MX; its micro-ops are those of a sync
WGMMA (§3) in groups of up to three fragments (below).

**Step form.** `WGMMA.ASYNC.STEP` (`funct3` 6, `ctx::wgmma_async_step`) is an
async WGMMA that names no descriptor: it takes the warp's previous async
WGMMA's A and B descriptors, one WGMMA K step on, the step CUTLASS's
descriptor iterator takes on Hopper. A row-major operand (stride field ≠ 0)
moves `tileK` along K (`2·tcK` words); a block-major one moves to its next
`tileK` slab (× `xtileM` for A, × `xtileN` for B). It is legal only after an
async WGMMA of the same warp in the same batch, with the same types and
`cd_nregs`, and never has ZC (a simulation assertion in `VX_tcu_wgmma`, an
error in SimX). Its first micro-op reads neither `a0` nor `a1`
(`VX_tcu_uops`), so a batch's later WGMMAs do not wait for the integer writes
of their descriptors. `VX_tcu_wgmma` moves a block's latched descriptors
(`desc_a_r`, `desc_b_r`) one step on when the block's async WGMMA fires its
last micro-op, and a step form's first micro-op takes them where the async
WGMMA takes `rs1`/`rs2`: no register is added and the request path keeps its
2:1 mux. A block runs one warp's WGMMAs of a batch in order, so the latched
descriptors are the same warp's previous WGMMA's.

```c
ctx::wgmma_arrive(da0, db0);
ctx::wgmma_async(fragC, da0, db0, fragC);       // the batch's first takes the descriptors
ctx::wgmma_async_step(fragC, fragC);            // da0/db0 one K step on
ctx::wgmma_async_step<true>(fragC, fragC);      // two K steps on; closes the group
ctx::wgmma_wait<1>(fragC);
``` `WG_COMMIT`, `WG_WAIT` and
`WG_ARRIVE` are not expanded:
they go to the TCU block of their warp, where `VX_tcu_ctl` retires them
through a one-entry result register ahead of the block's results (they write
no register).

`WG_WAIT` and `WG_ARRIVE` stall fetch at decode (`is_wstall`) and are released
by the TCU through the warp-release hook (`VX_sched_unlock_if`), not at
commit: `VX_tcu_ctl` raises a registered pulse when it releases one. The
releases of the TCU blocks serving the warps of one SFU block (and, with the
RTU, that SFU block's own) merge in `VX_tcu_unlock_merge`: per-warp pending
bits and a round-robin that sends one warp per cycle from a register. A sole
raiser drives the port directly. The merge sits where the units are wired:
`VX_execute_slice` (one TCU and one SFU block per slice) or `VX_execute` (TCU
block `j × NUM_SFU_BLOCKS + s` feeds SFU port `s`).

**Block input.** With async WGMMA, `VX_tcu_unit`'s lane dispatch passes each
op straight through (`OUT_BUF(0)`), and each block takes it into its own input
FIFO in `VX_tcu_block` (`IN_FIFO`), two entries, ahead of `VX_tcu_ctl`. A core with backend slices
instantiates the blocks in `VX_execute_slice`, whose lane-dispatch buffer (2
entries) stays the block's input. The op's issue credit returns when the FIFO
accepts it, as with the lane-dispatch buffer it replaces, so the dispatcher
and the scoreboard are unchanged. An entry keeps the low 32 bits of each
operand lane, which is all the TCU reads (descriptors, A/B registers and C
are 32-bit), and rs1's lane 0 whole for `TCU_LD`'s address: at XLEN 64 that
halves the operand storage of the buffer. The default depth matches the
buffer it replaces: SimX shows no gain from a deeper FIFO on the h100
compute-only probe, because the issue credits return at the dispatcher, whose
queue already drains as fast as the micro-ops arrive (depth 6: 112,406 →
111,999 cycles).

Decode gives an async WGMMA op type 12 to 15 (`INST_TCU_WGMMA_ASYNC`, low
bits {ZC, commit}). The `UOP_TCU` selector of `VX_uop_sequencer` expands it in
`VX_tcu_uops`, and `VX_tcu_ctl` turns each micro-op back into
`INST_TCU_WGMMA` toward the block, so the block's datapath is the sync one.

**Expansion.** Fragment order is that of §3.2 (m inner, then n, then k).
Each k-step's NRC fragments run as G micro-op groups (G = 4, 6, 12 for
`cd_nregs` 0, 1, 2), the same in every k-step:

| group | fragments of the k-step | reads | writes |
|---|---|---|---|
| 0 | 0 | the A and B descriptors (`x10`, `x11`) on k0, C(0) | 0 |
| g ≥ 1 | r = 3g − 2 up to rd = min(r + 2, NRC − 1) | C(r) on rs1, C(r+1) on rs2 (three fragments), C(rd) on rs3 | rd, and the others unreserved |

A group cuts the micro-ops through issue and the register-file reads: 8
instead of 16 for `cd_nregs` 0 and 24 instead of 64 for `cd_nregs` 2 (FEDP1K).
`VX_tcu_ctl` feeds a group to the block once per fragment, in ascending order,
holding the micro-op at its input: each fragment but the last writes its
register with `sop = eop = 0`, which the scoreboard and the commit count
ignore, and the last writes rd with the micro-op's `eop`. The group's other
fragments thus commit before rd. Every reader of a fragment (the next k-step,
the next WGMMA, both grouped the same way, or the epilogue after `WG_WAIT`)
reads rd too or waits for the group's completion, so rd's scoreboard entry
orders it. Group 0 is a single fragment because on k0 rs1 and rs2 carry the
descriptors, and every k-step is grouped alike. ZC: the k0 micro-ops read no C (`used_rs` clears it) and
`VX_tcu_ctl` feeds the block a zero C.

**Issue hints.** The batch's commit WGMMA is a locked sequence (`10 … 01`,
`fu_lock` then `fu_unlock`): no other warp's micro-op enters its slot until it
ends, so the turn's micro-ops all reach every block before any of the next
turn's. Every other async WGMMA is unlocked (`00` on every micro-op): the
issue arbiter interleaves it with the slot's other warps (`UOP_ISSUE_YIELD`).
The next turn is granted once every block has accepted the commit WGMMA's
first micro-op, so the next warpgroup's front end runs in that WGMMA's shadow.

**Turn gate** (`VX_tcu_turn`, in `VX_tcu_shared`). It observes every block's
input. A warpgroup (the warps with the same `wid_to_wis`, one per block) whose
warps have all had their `WG_ARRIVE` accepted is granted the turn by a
ping-pong policy: the owner CTA's fully arrived warpgroups go first,
round-robin, and any other CTA's fill the turns the owner has none ready for,
round-robin on an arbiter of their own. The owner's grants do not move the
fill arbiter, so each of the other CTAs' warpgroups gets its fill turns: on
one shared arbiter every fill after an owner grant would search from just past
the owner's warpgroup and take the same warpgroup each time, which can starve
another of a CTA's warpgroups for a whole tile and leave it a solo tail at the
end of the kernel.
A CTA granted two turns in a row while the owner had none ready becomes the
owner (the first grant sets it). The CTA is the `cta_id` its warps carry at
`WG_ARRIVE` (a warpgroup's warps run one CTA, asserted). As in CUTLASS's
ping-pong GEMM, one CTA's two warpgroups thus alternate on the tensor core,
each running its epilogue and next batch's front end while the other
computes, and other CTAs fill the gaps. Against plain round-robin it is 4.7%
faster on the median of the loaded 256x128 FEDP2K cell (h100 SimX, six
startup perturbations; round-robin falls into a slow turn order in half of
them).
The grant releases the four warps and, with the streaming buffers (§6.7),
starts each block's fetch of the batch's first A and B tiles from the
`WG_ARRIVE` descriptors; a block stops prefetching when it accepts the turn's
first async uop. The turn ends once every block has accepted the first uop of
the turn's commit WGMMA (or a `WG_COMMIT` of the turn's warpgroup). Its uops are
locked in their slot, so each block sees all of a turn's uops before any uop of
the next. The K-major B buffer keys a resident row on its B descriptor: WGMMAs
of one CTA at the same (step_k, step_n) read other B blocks.

**Gang fire** (`VX_tcu_wgmma`). The blocks take the turn's async compute
uops together or not at all: a block presenting one holds it until every block
presents one with its core ready (the tap's ready, which with async WGMMA
leaves out the tile buffers' ready; `VX_tcu_core.admit_ok`) and its tile
buffers ready, and then all of them take it in the same cycle. Each fragment of
a group is ganged on its own. Because every block takes a turn's uops in the same
order, the gang's uops are the same uop of the turn (asserted: warpgroup, op,
`rd` and steps match). Control ops retire beside the check, in `VX_tcu_ctl`.
The four warps' uops therefore stay in step even when one warp's front end
lags, so the shared B buffer serves them all with one fetch. An async uop is
admitted even while a completed result waits on its block's commit port, and
that result parks in the landing queue (§5.4) instead of stalling admission.
No uop of its batch reads it, and under the gang one block's admission stall
would stop all four: each fragment takes a commit beat at the lowest commit
priority, so every ALU result on a slice would otherwise cost the whole gang a
cycle. A FEDP array
narrower than the block (`PE_RATIO > 1`) takes a uop over several cycles and
has no gang.

**Groups** (`VX_tcu_ctl`, per warp). A `WG_COMMIT`, or the last uop of a
WGMMA with the commit bit, closes the warp's open group. A group is complete
when:

- every block has accepted the group's closing op (the turn gate's `rd_done`),
  so the tile buffers have read all the operands of all the warpgroup's
  WGMMAs in the group; and
- all of the warp's results up to the close have committed (counted at the
  TCU's commit port, which the register write follows at a fixed cycle).

`WG_WAIT N` releases its warp once at most N of its closed groups are
incomplete (N is capped at `TCU_ASYNC_GROUPS - 1` = 3). A closing op waits at
the block input while its warp has `TCU_ASYNC_GROUPS` groups with results in
flight.

`WG_ARRIVE` and `WG_WAIT` park in per-warp registers of `VX_tcu_ctl`, never at
the block input: they retire at once through the result register, and their
warp stays stalled at decode (`is_wstall`) until the release pulse.

Software contract, as PTX: the warps of a warpgroup (one CTA's, asserted)
all execute `WG_ARRIVE` before each batch, with no barrier between them; a
batch has exactly one
WGMMA with the commit bit, and it is the batch's last; no WMMA or sync WGMMA
runs while a turn is open. Assertions check the turn, a sync MMA during a
turn, a second `WG_ARRIVE` before the turn, an op from a parked warp, and a
`WG_ARRIVE` from a CTA other than the warpgroup's.

A warpgroup is the issue-width warps `wid >> log2(ISSUE_WIDTH)`. The CTA
dispatcher puts a CTA's warp ranks on consecutive issue slices, so a CTA
warpgroup's warps sit on distinct slices, but each rank takes its slice's
lowest free warp, which does not align them to one hardware warpgroup. A CTA
that launches while another CTA still runs on the core, after that CTA has
retired some of its warps, can therefore take warps of two warpgroups and
share one with it. Its warps would then wait on another CTA's `WG_ARRIVE`,
which hangs once that CTA has finished. When a core has the warps
and an LMEM slot for a CTA beside a running one, an async kernel's grid must
run in one wave (persistent CTAs), counting residency by both warps and LMEM
slots; `sgemm_tcu_wg_async` checks this on the host.

`sgemm_tcu_wg_async` with `NOLOAD=1` is a compute-only timing probe: no DXA
loads and no stage barriers, the `WG_ARRIVE`, WGMMA and `WG_WAIT` sequence
unchanged, and the result unchecked. The kernel peels each tile's first k-step
off its k loop, so the ZC choice is static and no branch sits between a
warpgroup's batches. `WGN` splits the CTA's `WGS` warpgroups along N: the CTA
tile is `WGS / WGN` warpgroups high and `WGN` WGMMA tiles wide, the warpgroups
of one row read the same A rows, and each reads its own N slice of the
K-major B stage (`B_KMAJOR`). A wider CTA tile moves fewer bytes per output
(A is re-read `N / (WGN * xtileN)` times instead of `N / xtileN`), and the
host's one-wave check counts the larger stage. In async mode the stage
barriers do not hold the consumers together: no warp arrives on `full[s]`,
whose phase completes when the stage's expected DXA transfers complete, and
the warps wait on it; every warp arrives on `empty[s]` without blocking, and
only the producer warp waits on it before the refill. An arrival on
`full[s]` after the issue would race the transfers: a transfer that
completes first finds no arrival pending and completes the phase, and the
late arrival then completes the next one.

Forward progress (V-FP-1):

| hold | released by | why the releaser does not wait on the holder | stress |
|---|---|---|---|
| `WG_ARRIVE` park | the turn grant | a grant waits only on other warps' arrivals and on the current turn's commit WGMMA, whose warps are already released; ping-pong passes a fully arrived warpgroup over only for the owner CTA's fully arrived warpgroups, whose turns end without it, so it is granted once the owner CTA has none ready at a grant (no turn-count bound: an owner CTA that always has a warpgroup ready keeps the unit until it stalls or ends) | `-wgs2-persist` (2 CTAs × 2 warpgroups) |
| `WG_WAIT` park | the warp's groups completing | completion needs only the blocks' inputs and result paths | `-refill`, `-sync` (`WG_WAIT 0`) |
| closing op at the block input | its warp's oldest group returning its results | results drain to commit without the input | `-sfu2-dq2` |
| gang hold (a block's async compute uop at its head) | every block presenting the turn's same uop with its core and tile buffers ready | each block's head advances without the gang: a control op retires beside it, an empty head fills from its own warp's issue (whose credits are free while the input is not full), and a held core drains its results without taking input; every block takes the turn's uops in the same order, so the next uops at the heads are the same uop | `-1`, `model_parity-wgmma-async`, `-sfu2-dq2` |
| merge pending bit | the round-robin, one pulse per cycle | the scheduler port has no ready; a bit waits at most `NUM_WARPS` cycles | `-1` (`NUM_SFU_BLOCKS=1`, `ISSUE_WIDTH=4`) |

### 6.7 Streaming tile buffers — `VX_CFG_TCU_STREAM_ENABLE`

The buffers of §6.2–§6.3 hold one stripe and one B row, fetch them one read
at a time, and start fetching when a micro-op asks. With the knob (which
needs `TCU_ASYNC_ENABLE` and `TCU_SWIZZLE_ENABLE`), an async WGMMA micro-op
whose operand is a dense slab in the 128-byte swizzle with a 128-byte row
stride (`tcu_stream_ok`; K-major for B, shared memory for A) reads it from
the streaming buffers in `VX_tcu_tbuf`. Sync WGMMA, sparse WGMMA, register A
and every other layout keep the buffers of §6.2–§6.3, which stay beside them.

- **Slots.** `VX_tcu_abuf_stream`, one per block, has
  `TCU_STREAM_ASLOTS` (2) slots of one k-stripe. `VX_tcu_bbuf_stream`, one
  ring for the unit, has `TCU_STREAM_BSLOTS` (2) slots of one **unit**:
  8 K-major rows, the `8 / tcN` consecutive `(k, n)` blocks from block
  `u · 8 / tcN`, where block `(k, n)` is `k · N_STEPS + n`. Each block reads
  the ring through its own port, so blocks may be at different units; a
  block's words go out where the B row of §6.3 holds them.
- **Reads.** All of a slot's reads may be in flight; they carry `{read, slot}`
  in their tag. A read is a gather (§6.1): 8 rows' 16-byte slices, or with
  FEDP2K's 32-byte slices the 4 rows of one parity in an 8-row group (the
  swizzle keeps a 32-byte pair in column `(c >> 1) ^ (r >> 1)`, halves swapped
  on odd rows). An A stripe takes `M_STEPS·tcM / 8` reads, or twice that with
  FEDP2K; a B unit one, or two.
- **Identity.** A slot is keyed by `(te, offset, cd_nregs, unit)`. `te` is a
  turn epoch: each block counts the batch closes it accepts (the last
  micro-op of a commit WGMMA, or `WG_COMMIT`), and the turn gate counts its
  grants. A turn's stages are stable from its `WG_ARRIVE` to its close, so a
  slot fetched for one turn never serves another, and no WGMMA reads data an
  earlier turn or kernel left.
- **Prefetch.** A block's next WGMMA is the guess `current + stride` (the
  descriptor step between its last two WGMMAs of the turn) while its batch is
  open, and otherwise the turn's first WGMMA from the `WG_ARRIVE` descriptors
  (`VX_tcu_turn`'s prefetch, with the grant's epoch). A wrong guess only
  wastes reads: its slots never match. The B ring prefetches the next WGMMA
  of the lowest block that has one.
- **Policy.** One allocation per buffer per cycle, in priority: a micro-op's
  own unit, which may take an idle slot that is no micro-op's own; the window
  `[u + 1, u + SLOTS)` of the WGMMA; the next WGMMA's first units. A slot
  that is neither at or after a block's position in its turn nor the next
  WGMMA's is dropped with its unsent reads, and is free once its reads in
  flight return. Reads go out lowest (not current, unit) first.
- **Port.** The streaming buffers are `Q + 1` more masters of the LMEM read
  port, after the A and B buffers, at fixed priority: stream B, then stream A.
  The `Q` stream A buffers compete on their next read's (not current, unit)
  key, ties to the lower block: the blocks fire a turn together, so every
  block's first unit of the next turn is read before any block's second.
- **SimX** models the same slots, keys, prefetch and policy
  (`TcuUnit::sa_step`, `sb_step`; `TcuTbuf::stream_*`).

## 7. The metadata path — `TCU_LD`

### 7.1 Address generation — `VX_tcu_agu`

[`VX_tcu_agu.sv`](../../hw/rtl/tcu/VX_tcu_agu.sv) issues **one warp-wide
fetch per `TCU_LD`**: lane `T` loads word `T` of the metadata tile at the
base address in `rs1`. The kernel pre-advances the base per slot, so a
multi-slot load is several instructions. An LSU narrower than the warp
takes the fetch in `NUM_THREADS / NUM_LSU_LANES` passes of consecutive
words, as the LSU splits a warp into packets; each request carries its pass
in its tag, so the responses can return in any order.

The generator is **client 1 of the core's LSU scheduler** on block 0. It
owns no memory port; it reuses the LSU's staging, outstanding pool and cache
port. Metadata is read as a linear tile, which an interleaved per-thread
stack cannot provide, so the generator asserts that the tile does not lie
inside the stack window.

On a 64-bit build each memory word carries two 32-bit metadata words, and a
per-lane selector picks the half.

### 7.2 Storage — `VX_tcu_meta`

[`VX_tcu_meta.sv`](../../hw/rtl/tcu/VX_tcu_meta.sv) is one warp-indexed RAM
per block holding three regions, of which only the enabled ones exist:

| `rd[4]` | `rd[3:0]` | region |
|---|---|---|
| 0 | column-group index | sparse lane-validity |
| 1 | 0 | MX scales for A |
| 1 | 1 | MX scales for B |

The write is **broadcast to every block**, so a later MMA reads its metadata
whichever block the warp lands on. The read address is the micro-op's warp
id, already registered, so the RAM is read combinationally in the issue
cycle and the gather and scale logic consume it in that cycle.

The load commits with the scoreboard bit set, which releases the dependent
MMA (§2.2).

---

## 8. FEDP backends

`VX_CFG_TCU_TYPE` selects one implementation of the dot product. Each asserts
the configured latency against its own stage structure. They agree up to
rounding, not bit for bit: `TFR` rounds once over a fixed window, the others
round each multiply and add.

| backend | implementation | latency |
|---|---|---|
| `TFR` — default | fixed-point reduction tree: multiply, align to the largest exponent, accumulate, normalize and round | 4; 5 on an FPGA flow, where the multiply takes two stages |
| `DPI` | C soft-float through DPI; simulation only | 4 |
| `BHF` | Berkeley HardFloat multipliers and adders | `4 + 3 × ⌈log2(2·TC_K + 1)⌉` |
| `DSP` | vendor floating-point operators, converted to fp32 first | `9 + 11 × ⌈log2(2·TC_K + 1)⌉` |
| `FPNEW` | CVFPU multipliers and adders | `14 + 7 × ⌈log2(2·TC_K)⌉` |

`TFR` is the universal default. It is the only backend that does not pay a
full floating-point rounding per tree level: it aligns every product to one
exponent and adds them as integers, rounding once. The alignment keeps a
25-bit window below the largest product's exponent field, with a sticky bit
for what falls out of it. A row of subnormals, or products that nearly cancel,
can therefore round a few ULP away from the exact sum.
[`sw/common/fedp.h`](../../sw/common/fedp.h) (`TfrFedp`) models it bit for
bit. On an FPGA its multipliers map onto DSP blocks through
`VX_CFG_TCU_USE_DSP`.

---

## 9. SimX model and performance counters

[`sim/simx/tcu/`](../../sim/simx/tcu/) mirrors the RTL structure:

| RTL | SimX |
|---|---|
| `VX_tcu_uops` | `TcuUopGen` — same order, same setup predicate |
| `VX_tcu_core`, `VX_tcu_agu` | `TcuUnit` |
| `VX_tcu_tbuf`, `abuf`, `bbuf` | `TcuTbuf` — `Q` A line caches and one B, over one local-memory channel |
| `VX_tcu_lockstep` | the same per-block ownership rule |
| `VX_tcu_meta` | separate sparse and MX metadata stores |

Operand loads go through simulation channels; the tensor path never reads
memory directly.

Timing: a compute micro-op leaves the input `VX_CFG_TCU_PE_RATIO` admissible
cycles after it arrives (output space free, tile buffers ready, no result
waiting on a stalled commit), and its result is due `FEDP latency + 1`
cycles after it leaves, as in `VX_tcu_core`.

Numerics follow the configured backend for fp32 results from float and
block-scaled (MX, NVFP4) sources. Under `TFR`, each dot product is the
`TfrFedp` model, the same one the RTL is checked against bit for bit in
`hw-tcu-unit`. Otherwise it is a discrete fp32 multiply-add: in the DPI
backend's order for unscaled formats, and per element for block-scaled ones.
C and D are fp32 (int32 for integer inputs) in both models; see §2.

Perf: MPM class `TCU` — `TCU_TBUF_STALLS` (0xB03, cycles a WGMMA micro-op
waited on tile-buffer data), `TCU_TBUF_CACHE_HITS` (0xB04, B rows reused),
`TCU_LMEM_READS` (0xB05).

---

## 10. Configuration

[`VX_config.toml`](../../VX_config.toml) `[tcu]`:

| knob | default | meaning |
|---|---|---|
| `VX_CFG_EXT_TCU_ENABLE` | false | the extension |
| `VX_CFG_TCU_TYPE` | `TFR` | FEDP backend |
| `VX_CFG_TCU_USE_DSP` | 1 on FPGA synthesis | multipliers on DSP blocks |
| `VX_CFG_NUM_TCU_BLOCKS` | issue width | `Q` |
| `VX_CFG_NUM_TCU_LANES` | `NUM_THREADS` | lanes per block |
| `VX_CFG_TCU_LATENCY` | from the backend | FEDP pipeline depth |
| `VX_CFG_TCU_WGMMA_ENABLE` | false | WGMMA, the tile buffers, the lockstep gate |
| `VX_CFG_TCU_FEDP2K_ENABLE` | false | dense WGMMA dot product of `2 × TC_K`, one K step |
| `VX_CFG_TCU_ASYNC_ENABLE` | false | async WGMMA, `WG_COMMIT`, `WG_WAIT`, `WG_ARRIVE` (§6.6); needs `TCU_WGMMA_ENABLE` |
| `VX_CFG_TCU_SWIZZLE_ENABLE` | false | the 128-byte shared-memory swizzle: descriptor mode field, DXA swizzled writes, gather reads (§6.1); 1 KB CTA slots; needs `TCU_WGMMA_ENABLE` and a 128-byte LMEM bank row |
| `VX_CFG_TCU_STREAM_ENABLE` | false | streaming tile buffers for async WGMMA, with prefetch across WGMMAs and turns (§6.7); needs `TCU_ASYNC_ENABLE` and `TCU_SWIZZLE_ENABLE` |
| `VX_CFG_TCU_PE_RATIO` | 1 | cycles per micro-op; the grid holds `TC_M × TC_N / R` FEDPs (§5.3). A power of two dividing `NUM_THREADS` |
| `VX_CFG_TCU_SPARSE_ENABLE` | false | 2:4 sparsity |
| `VX_CFG_TCU_DSM_ENABLE` | false | dynamic sparsity mask |
| `VX_CFG_TCU_MX_ENABLE` | false | block-scaled formats |
| `VX_CFG_TCU_{FP16,TF32,FP8,FP4,INT8,INT4,MXFP4,NVFP4}_ENABLE` | fp16 only | per-format datapaths |

The metadata path — `TCU_LD`, the address generator, the metadata RAM and
the second LSU-scheduler client — exists when either sparsity or MX is
enabled. That condition is the internal flag `TCU_META_ENABLE`, derived in
[`VX_define.vh`](../../hw/rtl/VX_define.vh).

`NUM_THREADS` must be a power of two. The application must be compiled with
the same `CONFIGS` as the driver: the tile geometry is a compile-time
constant on both sides.

---

## 11. Software surface

[`vx_tensor.h`](../../sw/kernel/include/vx_tensor.h):

| API | purpose |
|---|---|
| `wmma_context`, `wgmma_context` | compile-time tile geometry and the instruction emitters for a given pair of formats |
| `wgmma_arrive`, `wgmma_async<commit>`, `wgmma_commit`, `wgmma_wait<N>(frag)` | async WGMMA (§6.6); `wgmma_arrive` passes its descriptors in `a0`/`a1` (`x10`/`x11`), where the batch's first WGMMA reads them, so no move sits between the two |
| `vx_make_smem_desc(ptr, leading_bytes, swizzle)` | build a shared-memory descriptor; a zero stride selects block-major; `ptr` and `leading_bytes` follow the alignment rule of §6.1; `swizzle` names the slab's `smem_swizzle_mode` (knob on) |
| `load_sp_metadata`, `load_mx_metadata` | emit the `TCU_LD` instructions for a fragment |
| `a_blockmajor_idx`, `b_blockmajor_idx`, `a_sp_blockmajor_idx` | where element `(r, c)` lives in a block-major slab |

[`tensor_cfg.h`](../../sw/common/tensor_cfg.h) holds the format structs and
the geometry templates shared with the simulator;
`sw/runtime/include/tensor_sp.h` and `tensor_mx.h` hold the host-side
packing helpers.

---

## 12. Verification

| category | covers |
|---|---|
| `tensor` | WMMA across thread counts, issue widths and formats |
| `tensor_wg` | WGMMA, register- and memory-sourced, with and without FEDP2K |
| `dxa` `sgemm_tcu_wg_async-*`, `model_parity-wgmma-async` | async WGMMA over a DXA stage ring: NT8/16/32, the release merge, a two-entry dispatch queue, sync WGMMA on an async core, the epilogue read after `WG_WAIT 0`, two warpgroups per CTA and two persistent CTAs, a stage refilled right after `WG_WAIT 0`, SimX/rtlsim cycle parity; `-swz*` the 128-byte swizzle with DXA-written K-major stages, sync and async, one and two LSU blocks; `-stream*`, `model_parity-wgmma-async-stream` the streaming tile buffers at NT16 / XLEN 64 and NT32 / XLEN 32, with FEDP2K, and sync WGMMA beside them; `-wgn2` two warpgroups along N, whose turns of one stage stream different B slices |
| `tensor_sp`, `tensor_mx`, `tensor_sp_mx` | sparsity, block-scaled formats, and both together |
| `unittest`, `hw-tcu` | the FEDP datapath per format, against a windowed reference |
| `fpga_gate`, `asic_gate`, `tensor` device | timing and area of the unit |

Test definitions are in [`ci/testcases/`](../../ci/testcases/).

---

## 13. Not implemented

- **Async WGMMA prefetch** without `VX_CFG_TCU_STREAM_ENABLE`. The buffers
  of §6.2–§6.3 fetch a WGMMA's tiles when its first micro-op arrives. The
  streaming buffers (§6.7) serve only swizzled slabs with a 128-byte stride.

- **Retiring the block-major B path.** Both layouts are implemented in the
  B buffer, which roughly doubles it. Block-major is kept as the default
  while producers move to row-major slabs.
- **Latency hiding across `k`** in the buffers of §6.2–§6.3. There is no
  prefetch of the next stripe and no ping-pong B buffer; a `k` transition
  pays a refill (the streaming buffers, §6.7, prefetch it).
- **A general metadata loader.** One fetch per instruction, single-buffered
  metadata, and the tensor unit is the only second client of the LSU
  scheduler.
- **A third descriptor layout** and bank-conflict swizzling of shared
  memory.
- **MX integer formats.** The supported MX formats use the floating-point
  conversion path.
