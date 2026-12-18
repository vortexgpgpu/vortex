# Tensor Core Unit (TCU)

**Scope:** the matrix-multiply-accumulate unit behind WMMA and WGMMA (warp and
warpgroup MMA), 2:4 structured sparsity, block-scaled (MX) formats and the
metadata loads that feed them. RTL: [`hw/rtl/tcu/`](../../hw/rtl/tcu/). SimX:
[`sim/simx/tcu/`](../../sim/simx/tcu/). Software:
[`sw/kernel/include/vx_tensor.h`](../../sw/kernel/include/vx_tensor.h) (which
includes `vx_tensor_common.h`, `vx_tensor_wmma.h` and `vx_tensor_wgmma.h`),
[`sw/common/tensor_cfg.h`](../../sw/common/tensor_cfg.h),
[`sw/common/fedp.h`](../../sw/common/fedp.h). The micro-op sequencer and the
rules every extension follows are in
[custom_accelerator_isa_extensions.md](custom_accelerator_isa_extensions.md);
the copy engine that fills shared memory for WGMMA is in
[dxa_async_copy_multicast.md](dxa_async_copy_multicast.md); the LSU scheduler
the metadata loads share is in [lsu_pipeline_design.md](lsu_pipeline_design.md);
the dot-product unit of the grid, its backends and numerics are in
[tensor_core_fused_dot_product_unit.md](tensor_core_fused_dot_product_unit.md).
Hub: [microarchitecture.md](microarchitecture.md).

![Tensor core unit architecture](../assets/img/tcu_architecture.svg)

## 1. What does it do

One tensor instruction computes `C += A · B` over an `M × N × K` tile. Decode
expands it into micro-ops, one per register-sized **block**; the unit in the
execute stage runs each block on a grid of fused element dot products (FEDP)
and writes the accumulator registers like any other instruction.

| Feature | Knob |
|---|---|
| WMMA: A, B, C in registers | `VX_CFG_EXT_TCU_ENABLE` |
| WGMMA: a warpgroup of `Q` warps shares B from shared memory; A from registers or shared memory | `VX_CFG_TCU_WGMMA_ENABLE` |
| asynchronous WGMMA: the warp's slice stays open to other warps, and barriers report when a warp's WGMMAs have read or produced their data | `VX_CFG_TCU_ASYNC_ENABLE` |
| 2:4 structured sparsity of A | `VX_CFG_TCU_SPARSE_ENABLE` |
| block-scaled formats (mxfp8, mxbf8, mxfp4, nvfp4) | `VX_CFG_TCU_MX_ENABLE` |
| dynamic masking of zero operands | `VX_CFG_TCU_DSM_ENABLE` |

The extension is reported as `VX_ISA_EXT_TCU` (bit 9 of `VX_CFG_MISA_EXT`) in
the device ISA caps.

## 2. How do you use it

### 2.1 Instructions

All tensor instructions are R-type on opcode `0x0B` (custom-0) with
`funct7 = 2` ([`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv)). The `rd`,
`rs1`, `rs2` fields are immediates except where marked **register**:

| `funct3` | instruction | `rd` | `rs1` | `rs2` |
|---|---|---|---|---|
| 0 | WMMA | output format `fmt_d` | input format `fmt_s` | flags |
| 1 | WGMMA | `fmt_d` | `fmt_s` | flags |
| 2 | TCU_LD | metadata slot | **register**: base address | `fmt_s` |
| 3 | WG_COMMIT | 0 | **register**: barrier id | **register**: bit 31 = expected phase, bits 30:0 = arrivals |
| 4 | WG_WAIT | 0 | **register**: barrier id | **register**: phase |

Any other `funct3`, WGMMA on a core built without it, WG_COMMIT and WG_WAIT on
a core built without `VX_CFG_TCU_ASYNC_ENABLE`, an MMA with the sparse
flag on a core built without sparse and TCU_LD on a core with neither sparse nor
MX formats raise an illegal-instruction exception.

| flag bit | meaning |
|---|---|
| `rs2[0]` | sparse: selects the `_SP` operation (`VX_CFG_TCU_SPARSE_ENABLE`) |
| `rs2[2:1]` | `cd_nregs`, accumulator registers: 0 = 8, 1 = 16, 2 = 32 |
| `rs2[3]` | `a_from_smem`: A from shared memory (WGMMA B always is) |
| `rs2[4]` | WGMMA only: asynchronous (`VX_CFG_TCU_ASYNC_ENABLE`, ignored without it) |

Op types ([`VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv)): `INST_TCU_WMMA` 0,
`INST_TCU_WGMMA` 1, `INST_TCU_WMMA_SP` 3, `INST_TCU_WGMMA_SP` 4,
`INST_TCU_LD` 5, `INST_TCU_WG_COMMIT` 6. WG_WAIT is decoded to the SFU's barrier
wait.

`fmt_d` is fp32 for float and MX inputs and int32 for integer inputs; there is
no other output format. `vx_tensor.h` rejects any other output type with a
`static_assert`; an encoded one trips an assertion in `VX_tcu_core` and in
SimX.

### 2.2 Formats

A format is a 5-bit id ([`VX_tcu_pkg.sv`](../../hw/rtl/tcu/VX_tcu_pkg.sv),
[`tensor_cfg.h`](../../sw/common/tensor_cfg.h)):

| class | formats | id |
|---|---|---|
| float | fp32, tf32, fp16, bf16, fp8 (e4m3), bf8 (e5m2) | 0–5 |
| block-scaled (MX) | mxfp8, mxbf8, mxfp4, nvfp4, lnsf4 | 8–12 |
| integer | i32, i8, u8, i4, u4 | 16–20 |

Bit 3 marks an MX format, bit 4 an integer one. Scales follow OCP MX and
NVFP4:

- mxfp8, mxbf8, mxfp4: one E8M0 scale per 32 elements, worth 2^(e−127);
  0xFF is NaN. A product of two scales spans 2^−254 to 2^254.
- nvfp4: one UE4M3 scale per 16 elements (bit 7 is padding, 0x7F is NaN). A
  zero exponent field is read as a normal.
- lnsf4: E2M1 elements with one LNS8 scale per 16 elements. Bits 6:0 hold
  log2(scale) as signed Q4.3, worth 2^(e/8) for e in −64..63; bit 7 is
  padding and there is no NaN. The native datapath adds the two scales as
  fixed point, sends the integer octave to the exponent, and approximates
  2^(k/8) of the 3-bit fraction with a table of
  `VX_CFG_TCU_LNSF4_ANTILOG_BITS` fraction bits.
- A NaN scale makes its block NaN. A product scaled below the datapath's
  exponent range reaches only the sticky bit (and is dropped under RTZ).

### 2.3 Register and metadata operands

| operand | WMMA | WGMMA |
|---|---|---|
| C, accumulator | from `f0` | from `f0`, 8 / 16 / 32 registers |
| A | from `f10` | `f24`–`f27` (sparse: `f24`, `f25`), or shared memory |
| B | from `f24` or `f28` | shared memory only |

`TCU_LD` loads metadata, which is not an architectural register. `rd[4]`
selects the namespace and the scoreboard tracks each with an extra bit:

| `rd[4]` | `rd[3:0]` | region | scoreboard bit | read by |
|---|---|---|---|---|
| 0 | column-group index | sparse lane validity | `XREG_0` | every sparse MMA |
| 1 | 0 / 1 | MX scales for A / B | `XREG_1` | every MMA with an MX input |

A sparse or MX MMA issued right after its `TCU_LD` waits for the load's
writeback. `TCU_LD` writes no general register.

### 2.4 Shared-memory descriptors

`x10` carries the A descriptor and `x11` the B descriptor:

| bits | field |
|---|---|
| `[17:0]` | byte offset of the slab in shared memory |
| `[31:18]` | row stride in 4-byte words; **0 selects block-major** |

The 18-bit offset limits the shared memory WGMMA can address to 256 KB.

| layout | slab | fetch |
|---|---|---|
| block-major (stride 0) | blocks in micro-op order, each contiguous | adjacent bank rows, a whole stripe at once |
| row-major (stride ≠ 0) | row `r` at `r × stride`; the layout DXA writes | one read per row; dense B reads consecutive rows in one bank row at once |

**Alignment.** Each local-memory access returns one bank row
(`NUM_THREADS × XLEN/8` bytes), and a fetch must stay inside it:

| layout | rule |
|---|---|
| block-major | offset is a multiple of a bank row |
| row-major | offset (bytes) and stride (words) are multiples of the operand's **K-slice**: `fedpK` words, or for sparse `tcK` words of A and `2·tcK` of B |

The K-slice divides a bank row in every configuration, and one tile row is a
multiple of it, so a descriptor stepped along K by `tileK` stays legal.
`smem_desc_check` in [`tensor_cfg.h`](../../sw/common/tensor_cfg.h) states the
rule; SimX aborts on a descriptor that breaks it and `mma_async` asserts it
in debug kernel builds.

### 2.5 Kernel API

| API ([`vx_tensor.h`](../../sw/kernel/include/vx_tensor.h)) | purpose |
|---|---|
| `wmma_context`, `wgmma_context` | tile geometry and instruction emitters for a format pair |
| `vx_make_smem_desc(ptr, leading_bytes)` | build a descriptor (§2.4); zero stride = block-major |
| `wmma_context::mma_sync` | WMMA: the result is in D when D is read |
| `wgmma_context::mma_async`, `groups<Depth>`, `commit`; `make_arrival`, `barrier_wait`, `barrier_init` | asynchronous WGMMA and its completion (§2.6) |
| `load_sp_metadata`, `load_mx_metadata` | emit the `TCU_LD`s for a fragment |
| `a_blockmajor_idx`, `b_blockmajor_idx`, `a_sp_blockmajor_idx` | position of element `(r, c)` in a block-major slab |

Host packing helpers are `sw/runtime/include/tensor_sp.h` and `tensor_mx.h`.
The application must be built with the driver's `CONFIGS`: the tile geometry
is a compile-time constant on both sides.

### 2.6 Asynchronous WGMMA

Every WGMMA is asynchronous, as on Hopper: `wgmma_context::mma_async` takes
the operands of `wmma_context::mma_sync` (A from registers or shared memory, B
from shared memory) and leaves the issue slot open to the slice's other
warps. Its shared-memory operands are released through commits on local
barriers, with these members and helpers of
[`vx_tensor.h`](../../sw/kernel/include/vx_tensor.h):

| API | effect |
|---|---|
| `ctx::groups<Depth> g(first_bar, members, num_warps)` | PTX `wgmma.commit_group` / `wait_group<N>` on a ring of `Depth` local barriers from `first_bar`: `g.commit_group()` commits the warp's WGMMAs since its last one, `g.wait_group<N>()` waits until at most `N` of its groups have not read their operands, and `g.wait(i)` lets a warp that does not commit, such as a producer, wait for group `i`. Every one of the `num_warps` warps constructs it once. |
| `barrier_init(bar, n)` | completes one generation and returns the phase `p` the next one opens in, as a barrier keeps its phase between CTAs; every warp calls it once |
| `make_arrival(bar, n, phase)` | a commit's operands: one of `n` arrivals on `bar`, open in `phase` |
| `ctx::commit(arrival)` | arrives, without blocking, when the warp's earlier WGMMAs have read their operands |
| `barrier_wait(bar, phase)` | blocks until the generation opened in `phase` completes; unlike `vx_barrier_wait` it does not wait for the warp's own instructions |

A synchronous use is `mma_async`, then `g.commit_group()` and
`g.wait_group<0>()` before the operands are overwritten. A pipelined kernel
commits one group per K stage and waits only before that stage's shared
memory is refilled:

```cpp
ctx::groups<STAGES> g(kEmpty, consumers, num_warps);
...
barrier_wait(full[s], phase);         // stage s has landed
ctx::mma_async(C, a0, b0, C);
ctx::mma_async(C, a1, b1, C);
g.commit_group();                     // the producer may refill stage s once it completes
g.wait_group<STAGES - 1>();
```

One commit covers every WGMMA before it. In a shared-memory ring that a
producer warp fills with DXA, the consumers run one stage as:

```cpp
auto release = make_arrival(empty[s], consumers, phase);
barrier_wait(full[s], phase);         // stage s has landed
ctx::mma_async(C, a0, b0, C);
ctx::mma_async(C, a1, b1, C);
ctx::commit(release);                 // the producer may refill stage s
```

- **Phase.** It is `p ^ (n & 1)` for the barrier's `n`-th generation, here
  `n = g / STAGES` at step `g`.
- **No arrive.** A warpgroup's warps need not line up before a WGMMA: the B
  buffer keeps the blocks together (§3.10).
- **Operands first.** A warp reaches the code after a WGMMA once its last
  micro-op has issued. A commit's operands are therefore made before the
  WGMMAs, and no branch stands between the last one and the commit.
- **Accumulators** stay scoreboarded registers: reading one waits for its
  result, so a commit marks only the operands read. Hopper's
  `wgmma.wait_group` also covers the results, because its accumulators are not
  scoreboarded.

A program must wait for each generation of a barrier before it opens the next
and before the CTA exits: a warp's exit does not wait for its commits, and an
arrival that comes later counts for the slot's next CTA. It must not write an
operand before a completed commit covers it. Simulation reports
a commit in the wrong phase, on a global or out-of-range barrier, or on a
barrier whose transactions are still pending.

## 3. How does it work

The figure at the top shows the tensor core unit between the decode stage, the LSU, local memory and commit; the steps below walk one micro-op through it.

### 3.1 ① Expand

![Tile geometry](../assets/img/tcu_tile_geometry.svg)

Geometry comes from `NUM_THREADS` in
[`VX_tcu_pkg.sv`](../../hw/rtl/tcu/VX_tcu_pkg.sv), counted in 32-bit words (a
narrower format packs `32 ÷ bits` elements per word):

| quantity | value |
|---|---|
| block capacity | `NUM_THREADS` words, one register |
| block `TC_M × TC_N` | most nearly square power-of-two split, `M ≥ N` |
| `TC_K` | `1 << (clog2(NUM_THREADS) / 2)` |
| WMMA tile | `NUM_THREADS × 8` words, split the same way |
| steps | tile ÷ block per axis |

[`VX_tcu_uops.sv`](../../hw/rtl/tcu/VX_tcu_uops.sv) emits micro-ops
k outer: WGMMA runs n middle, m inner
(`ctr = k·N_STEPS·M_STEPS + n·M_STEPS + m`); WMMA runs m middle, n inner (§4.1
and §4.3 give the reasons). Sparse instructions take
half the micro-ops (2:4 halves the stored `K`), except a symmetric WMMA block
(`TC_M = TC_N`), which keeps the count and changes the lane layout. The A, B
and C register offsets are a fixed function of `(m, n, k)` that software
shares (`mtx_ra_off`, `mtx_rb_off`, `mtx_rc_off` in
[`VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv); §4.2).

A micro-op carries `step_m/n/k`, `fmt_s`, `fmt_d`, `cd_nregs`, `a_from_smem`,
`is_first_uop`/`is_last_uop` (first and last **compute** micro-op) and
`fu_lock`/`fu_unlock`, which hold the unit for the whole sequence so another
warp's tensor instruction cannot interleave. The two flag pairs differ only
when the sequence starts with a setup micro-op (§3.5). An asynchronous WGMMA
leaves `fu_lock` clear and holds only the slice's TCU (§3.10).

### 3.2 ② Dispatch and split

[`VX_tcu_unit.sv`](../../hw/rtl/tcu/VX_tcu_unit.sv) has `Q = NUM_TCU_BLOCKS`
blocks ([`VX_tcu_block.sv`](../../hw/rtl/tcu/VX_tcu_block.sv)), one per issue
slot. `VX_lane_dispatch` feeds each block; inside it, `op_type` steers
`TCU_LD` to the block's address generator and every MMA micro-op to its
`VX_tcu_core`, and muxes `ready` accordingly. Each block also holds its A
buffer (§3.5). `VX_tcu_shared` (in `VX_core`) holds `VX_tcu_wgmma`, which
**observes** every block's execute interface, builds the B-buffer requests and
returns the B operand, a ready and the CTA lock, but never drives the
handshake. `VX_lane_gather` merges both consumers' results.

### 3.3 ③ Metadata load

[`VX_tcu_agu.sv`](../../hw/rtl/tcu/VX_tcu_agu.sv), one per block, issues one
warp-wide fetch per `TCU_LD`: lane `T` loads word `T` of the metadata tile at
`rs1`. A multi-slot load is several instructions, the kernel advancing the
base. An LSU narrower than the warp takes `NUM_THREADS / NUM_LSU_LANES`
passes; the pass rides in the tag, so responses may return in any order. The
AGU is the second client of the LSU scheduler of the same slot (with fewer LSU
blocks than TCU blocks, all AGUs share LSU block 0's client through a
round-robin arbiter, the block index in the tag). It owns no memory port, and
asserts that the tile is not inside the interleaved stack window. On a 64-bit
build a per-lane selector picks the 32-bit half.

The AGU writes the block's [`VX_tcu_meta`](../../hw/rtl/tcu/VX_tcu_meta.sv)
inside `VX_tcu_core`: one warp-indexed RAM per block with the enabled regions
of §2.3. A warp always reaches the same block, so a later MMA of that warp
reads its metadata there; the read address is the registered warp id, so the
RAM is read combinationally in the issue cycle. The load commits with its
scoreboard bit, releasing the dependent MMA.

### 3.4 ④ CTA lock

A warpgroup is `Q` warps, one per block, issuing the same micro-ops; the
blocks issue them independently, so one can run ahead of another. Each warp
has its own A and all share one B. `VX_tcu_cta_lock` (in `VX_tcu_wgmma`) lets one
CTA at a time own the shared B buffer: a block records its CTA on its first
compute micro-op and releases on its last, across memory-stall gaps. A block
of another CTA is deferred (`cta_conflict`) while an expansion is in
progress. The consumer ANDs `cta_conflict` into the buffer request and the
downstream ready; a simulation assertion catches a missing mask.

### 3.5 ⑤ Tile-buffer fetch

![WGMMA operand sourcing](../assets/img/tcu_wgmma_operands.svg)

- **⑤a `VX_tcu_abuf`, one per block, in `VX_tcu_block`:** one k-stripe (the
  `M_STEPS` A blocks of the current `k`), keyed `{descriptor, step_k}`,
  serving the block selected by `step_m`. It refetches on the first compute
  micro-op of every WGMMA, because a K-tile loop rewrites the slab in place
  and reissues the same descriptor.
- **⑤b `VX_tcu_bbuf`, one per unit, in
  [`VX_tcu_tbuf.sv`](../../hw/rtl/tcu/VX_tcu_tbuf.sv):** the B row holding
  block `(k, n)`, keyed
  `{descriptor, B-row index}`, driving all `Q` cores from the same storage. A
  B row is one TCU block (`TCU_BLOCK_CAP` words) of `B_SUB_BLOCKS`
  consecutive blocks; a bank row (`NUM_BANKS × XLEN` bits) carries
  `ROW_RATIO` B rows. Each core's `b_off` selects its block. A request whose
  row is resident is served without a refill, except on a WGMMA's first
  micro-ops, which always refetch.

The lowest block with a micro-op drives the B buffer (with asynchronous
issue, the block furthest behind, §3.10); a block whose key differs waits.
A K-major row also matches its descriptor's local-memory word address and
row stride, the bits its fetch reads: blocks in consecutive WGMMAs of a CTA
can meet at one `(k, n)` of different tiles. Each block's key is compared
with the resident row's before the driving block is chosen, and a block on
a different K-major tile waits.

The `Q + 1` buffers share one bank-parallel local-memory read port through a
fixed-priority arbiter in `VX_tcu_tbuf`, A buffers first. Only an A buffer's
refill leaves its block. Sub-word extraction happens in the core.

Descriptors are latched when the first compute micro-op fires, so the refill
starts without a bubble. One case needs a **setup micro-op**, which has no
FEDP result and only latches the descriptor and resets the buffer
transaction: `FEDP2K ∧ register-sourced A ∧ dense`, where the upper half of A
and the B descriptor would both need `rs2`.

| mode | first micro-op | compute `rs1` | compute `rs2` |
|---|---|---|---|
| register A, dense | compute, `x11` fused | A | `x11` on the first only |
| register A, dense, FEDP2K | setup, carries `x11` | lower A | upper A |
| register A, sparse | compute, `x11` fused | compressed A (`TC_K` words even with FEDP2K) | `x11` on the first only |
| memory A | compute, `x10` and `x11` fused | `x10` on the first only | `x11` on the first only |

### 3.6 ⑥ Operand select

[`VX_tcu_core.sv`](../../hw/rtl/tcu/VX_tcu_core.sv) resolves every WMMA/WGMMA
difference here; nothing downstream tests which it is.

| operand | WMMA | WGMMA, register A | WGMMA, memory A |
|---|---|---|---|
| A | `rs1` | `rs1` (and `rs2` with FEDP2K) | the block's A buffer |
| B | `rs2` | the B buffer | the B buffer |
| C | `rs3` | `rs3` | `rs3` |

The register arm of B is padded to the B buffer's width.

### 3.7 ⑦ Lane conditioning

| stage | knob | does |
|---|---|---|
| sparse gather (`VX_tcu_sp_sel` in the core, `VX_tcu_sp_mux` per element) | `TCU_SPARSE_ENABLE` | picks, per dot product, the two of every four B candidates the validity metadata marks |
| MX scale addressing (in `VX_tcu_core`) | `TCU_MX_ENABLE` | addresses the scale byte of each lane's block for A and B |
| dynamic sparsity mask (`VX_tcu_dsm`) | `TCU_DSM_ENABLE` | masks a lane whose A or B element is zero |

Sparse WGMMA reads B K-major from shared memory and sparse WMMA reads it
N-major from registers; each has its own gather-index formula.

### 3.8 ⑧ FEDP grid

`TC_M × TC_N` elements ([`VX_tcu_pe.sv`](../../hw/rtl/tcu/VX_tcu_pe.sv)), each
`d[i,j] = c[i,j] + Σ_k a[i,k]·b[k,j]` over `TC_K` words, or `2 × TC_K` for a
dense WGMMA with `TCU_FEDP2K`.

`TCU_PE_RATIO` (`R`) builds `TC_M × TC_N / R` elements; a micro-op occupies
them for `R` cycles, one output slice per cycle, splitting `TC_N` first and
`TC_M` only when `R > TC_N`. The micro-op holds the execute interface while
its leading slices enter and fires with the last; its result completes
`FEDP latency + 1` cycles after the fire, and earlier slices wait in one
register each (`(R − 1) × TC_M × TC_N / R` words).

Each element is one fused dot-product unit (FEDP), fully pipelined with no
stall input. `TCU_TYPE` selects its backend: the default `TFR` multiplies
exactly, aligns to the largest exponent, adds as integers and rounds once, in
`TCU_LATENCY` = 4 cycles in simulation, 5 on ASIC and 5 or 6 on FPGA; `DPI`,
`BHF`, `DSP` and `FPNEW` round every multiply and add. `TfrFedp` in
[`fedp.h`](../../sw/common/fedp.h) models `TFR` bit for bit. The backends,
the `TFR` datapath, its numerics contract and its per-target depth are in
[tensor_core_fused_dot_product_unit.md](tensor_core_fused_dot_product_unit.md).

### 3.9 ⑨ Landing queue

The grid has no back-pressure enable (§4.11). Instead admission reserves a
slot in a result landing queue, so a completing result always lands:

| mechanism | role |
|---|---|
| credits | bound outstanding results to the landing capacity |
| landing queue | parks a result whose consumer stalls; an unblocked result bypasses it with no added latency |
| header queue | carries each micro-op's header beside the grid, popped with its result |
| admission stall | holds new micro-ops while a completed result waits, so a chained MMA never queues behind other warps |

An fp32 result on a 64-bit build is NaN-boxed. `VX_lane_gather` returns the
result to commit.

### 3.10 ⑩ Asynchronous issue and commits

A synchronous WGMMA takes the slice's FU lock, so no other warp of the slice
issues anything until its last micro-op. An asynchronous one takes only the
**TCU lock** in [`VX_scoreboard.sv`](../../hw/rtl/core/VX_scoreboard.sv): the
slice's other warps issue to every unit, and to the TCU only `WG_COMMIT`s, which
use no WGMMA state. A block therefore still runs one WGMMA at a time, and
nothing in §3.2 to §3.9 is duplicated: one descriptor, one A buffer and one B buffer serve both forms, and
the CTA lock is held for one WGMMA at a time as before.

[`VX_tcu_wg_bar.sv`](../../hw/rtl/tcu/VX_tcu_wg_bar.sv), one per block, turns a
`WG_COMMIT` into a barrier arrival. A
block takes micro-ops in order, reads their tile-buffer operands as it takes
them, and returns results in order. The commit travels among them as a
micro-op without a writeback, so its own position marks the WGMMAs before it:
it arrives as the array takes it, when their operands have been read. No
per-warp count of outstanding WGMMAs exists. The module queues the arrivals of
two commits, in order; a third commit waits at the block's input until one has
left.

The arrivals of the `Q` blocks are arbitrated in `VX_tcu_shared`, join the copy
engine's completions on the `VX_txbar_bus_if` path behind them, as those cannot
wait, and reach the barrier unit
([`VX_bar_unit.sv`](../../hw/rtl/core/VX_bar_unit.sv)) as ordinary arrivals.
`WG_WAIT` is a barrier wait that skips the drain of the warp's pipeline
([`VX_wctl_unit.sv`](../../hw/rtl/core/VX_wctl_unit.sv)).

**Forward progress.** The FU lock, the TCU lock and the CTA lock are each
released by later micro-ops of the warp that holds them, and those wait only
for that warp's registers, the tile buffers and free slots downstream. None
waits for another warp. Blocks of one CTA never exclude each other, so a warp
that starts late delays only itself. An arrival needs only a free cycle of the
barrier unit.

**Sharing B.** Without the FU lock and the warps' barriers, the blocks start a
few micro-ops apart, and WGMMAs of one warpgroup overlap. With the lowest block
always first, its next row would evict the one the others still read, and the
blocks would run one after another. Two rules keep one B fetch serving all of
them (§4.3):

- The block furthest behind in a B tile chooses the row; blocks on different B
  tiles take turns, one B block each. The order is one registered flag per block
  in [`VX_tcu_tbuf.sv`](../../hw/rtl/tcu/VX_tcu_tbuf.sv), and it only ranks
  blocks that have a micro-op waiting, so it never holds them all.
- The K-major residency check compares the descriptor key, as it does
  without asynchronous issue (§3.5).

## 4. How is it made fast and efficient

Worked numbers use the gated configuration, `NUM_THREADS = 16`: blocks of
`TC_M = TC_N = TC_K = 4`, a WMMA tile of `M_STEPS × N_STEPS × K_STEPS =
4 × 2 × 2` = 16 micro-ops, and a WGMMA tile of `2 × (cd_nregs ÷ 2) × 2`
micro-ops (16 at 8 accumulator registers, 64 at 32), from
[`VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv) and
[`VX_tcu_pkg.sv`](../../hw/rtl/tcu/VX_tcu_pkg.sv).

### 4.1 Accumulator reuse spaced by the micro-op order

- **Problem:** a micro-op reads the accumulator the previous micro-op of the
  same `(m, n)` writes. Back to back, each would wait the full FEDP latency.
- **Mechanism:** expansion (①, §3.1) puts `k` outermost, so the same
  accumulator comes back only `M_STEPS × N_STEPS` micro-ops later, and the
  micro-ops in between fill the FEDP pipeline
  ([`VX_tcu_uops.sv`](../../hw/rtl/tcu/VX_tcu_uops.sv)).
- **Gain:** not measured as an A/B. Basis: WMMA revisits an accumulator 8
  micro-ops later; the result is due `FEDP latency + 1` = 6 cycles after the
  fire on ASIC and 7 on FPGA (`TFR` at `TC_K = 4`), so the chain never waits.
  With `k` innermost, each of the `K_STEPS` dependent micro-ops would wait
  about 6 to 7 cycles.
- **Cost:** none in hardware; software and SimX (`TcuUopGen`) follow the same
  order.

### 4.2 Register offsets that avoid bank conflicts

- **Problem:** the operand collector reads one register per bank per cycle;
  the bank is the low bits of the register number
  ([`VX_opc_unit.sv`](../../hw/rtl/core/VX_opc_unit.sv)). Three operands in
  one bank take three read cycles.
- **Mechanism:** expansion (①) picks the A, B and C register offsets with
  `mtx_ra_off`, `mtx_rb_off` and `mtx_rc_off`, so the three reads of a
  micro-op land in different banks.
- **Gain:** not measured. Basis: with the default `NUM_GPR_BANKS = 4`, each
  micro-op collects its operands in one bank cycle instead of up to three.
- **Cost:** the fragment layout is a fixed permutation that `vx_tensor.h`, the
  load helpers and SimX must share.

### 4.3 One B fetch for the whole warpgroup

- **Problem:** in WGMMA every warp of a warpgroup multiplies the same B. If
  each block fetched its own B, local-memory reads for B would grow with `Q`.
- **Mechanism:** the CTA lock (④, §3.4) keeps one CTA's warps on the B
  buffer, and the single B buffer (⑤b, §3.5) drives every block whose key
  matches the driving block's from one fetch; a block a few micro-ops or a
  WGMMA away waits. WGMMA expansion runs `m` innermost, so `M_STEPS` consecutive
  micro-ops use the same B block, and one bank-row refill holds `ROW_RATIO`
  B rows ([`VX_tcu_bbuf.sv`](../../hw/rtl/tcu/VX_tcu_bbuf.sv)).
- **Gain:** not measured as an A/B. Basis: B reads fall by a factor of `Q`
  across blocks and by `M_STEPS` across micro-ops. `Q = ISSUE_WIDTH` is 1 at
  16 warps or fewer, where only the micro-op reuse applies.
  `TCU_TBUF_CACHE_HITS` (0xB04) counts the cycles a request was served by a
  resident row.
- **Cost:** one CTA at a time owns the buffer (§5); the gate's comparators,
  and with several blocks one K-major key comparator per block; the B buffer
  stores both layouts.

### 4.4 Descriptor carried by the first compute micro-op

- **Problem:** a separate micro-op to deliver the shared-memory descriptors
  would take an issue slot and delay the first refill.
- **Mechanism:** the first compute micro-op carries `x10`/`x11` in the
  register slots it does not need, and the tile buffers latch them when it
  fires (⑤, §3.5). A setup micro-op is added only for
  `FEDP2K ∧ register A ∧ dense`, where both source slots hold A.
- **Gain:** one micro-op saved per WGMMA: 1 of 17 issue slots at 8
  accumulator registers, 1 of 65 at 32 (micro-op counts above).
- **Cost:** a mux on `rs1`/`rs2` selection for the first micro-op, and the
  setup case in both RTL and `TcuUopGen`.

### 4.5 Metadata loads without a memory port

- **Problem:** sparse and MX instructions need per-warp metadata; a private
  memory path would add a port to the cache or local memory.
- **Mechanism:** the AGU (③, §3.3) is a second client of its slot's LSU
  scheduler, and the metadata RAM is read in the issue cycle, so the MMA adds
  no pipeline stage ([`VX_tcu_agu.sv`](../../hw/rtl/tcu/VX_tcu_agu.sv),
  [`VX_tcu_meta.sv`](../../hw/rtl/tcu/VX_tcu_meta.sv)).
- **Gain:** not measured. Basis: no new memory port and no added MMA latency.
- **Cost:** a `TCU_LD` competes with ordinary loads for the LSU; one fetch per
  instruction, single-buffered (§5).

### 4.6 One rounding per dot product (`TFR`)

- **Problem:** the FEDP latency bounds the accumulator chain of §4.1 and the
  landing-queue depth; a tree of IEEE adders grows it with `TC_K`.
- **Mechanism:** the default `TFR` backend of the FEDP grid (⑧, §3.8) rounds
  once per dot product
  ([tensor_core_fused_dot_product_unit.md](tensor_core_fused_dot_product_unit.md)).
- **Gain:** FEDP latency at `TC_K = 4`, from the `VX_config.toml` formulas:
  `TFR` 4 cycles in simulation, 5 on ASIC, 6 on FPGA; `BHF` 16, `FPNEW` 35,
  `DSP` 53.
- **Cost:** results differ from per-operation rounding; `TfrFedp` in
  `fedp.h` is the bit-exact reference.

### 4.7 Twice the K per dense WGMMA micro-op (`TCU_FEDP2K`)

- **Problem:** a dense WGMMA micro-op covers `TC_K` words of K, so a tile
  takes `K_STEPS = 2` micro-ops per `(m, n)`.
- **Mechanism:** each FEDP element (⑧) takes `2 × TC_K` words for a dense
  WGMMA, so `K_STEPS = 1` ([`VX_tcu_pkg.sv`](../../hw/rtl/tcu/VX_tcu_pkg.sv)
  `TCU_WG_FEDP_K`).
- **Gain:** half the micro-ops per dense WGMMA (64 → 32 at 32 accumulator
  registers), from the step counts. Throughput per block doubles for dense
  WGMMA.
- **Cost:** twice the multipliers and a wider reduction per element (one
  more adder bit, at most 8 words per element:
  [FEDP limits](tensor_core_fused_dot_product_unit.md#5-what-are-its-limits));
  the setup micro-op of §4.4 for register-sourced A. Off by default.

### 4.8 Multipliers on DSP blocks (`TCU_USE_DSP`)

- **Problem:** `TC_M × TC_N × TC_K` multipliers per block are LUT-heavy on
  FPGA.
- **Mechanism:** on FPGA synthesis the `TFR` multipliers of the grid (⑧) map
  onto DSP blocks, two small products per DSP where they fit
  ([FEDP §4.6](tensor_core_fused_dot_product_unit.md#46-multipliers-on-dsp-blocks-tcu_use_dsp)).
- **Gain:** DSP and LUT counts of the `tcu` `fpga_gate` entry are in the FEDP
  doc; the LUT count without DSP mapping is not measured.
- **Cost:** the DSP budget of the device.

### 4.9 Fewer elements, more cycles (`TCU_PE_RATIO`)

- **Problem:** a full `TC_M × TC_N` grid per block is the largest part of the
  unit; small configurations need less throughput.
- **Mechanism:** the grid (⑧) builds `TC_M × TC_N / R` elements and runs a
  micro-op over `R` cycles, one slice per cycle (§3.8).
- **Gain:** FEDP element count ÷ `R`; area not measured per ratio.
- **Cost:** throughput ÷ `R`, plus `(R − 1) × TC_M × TC_N / R` words of slice
  registers.

### 4.10 Zero-operand masking (`TCU_DSM_ENABLE`)

- **Problem:** activations and pruned weights hold many zeros; their products
  still switch the multipliers and the reduction.
- **Mechanism:** `VX_tcu_dsm` (⑦, §3.7) flags each element whose A or B is
  zero, and the `TFR` datapath drops those terms
  ([`VX_tcu_pe.sv`](../../hw/rtl/tcu/VX_tcu_pe.sv),
  [FEDP §4.8](tensor_core_fused_dot_product_unit.md#48-masked-lanes-tcu_dsm_enable)).
- **Gain:** dynamic energy only; not measured (no gate measures power).
  Cycles do not change.
- **Cost:** zero detectors and one register of `FEDP_K × 8` mask bits per
  element; `TFR` only. Off by default.

### 4.11 A landing queue instead of a grid-wide enable

- **Problem:** a stall signal that freezes the FEDP grid must reach every
  pipeline register of `TC_M × TC_N` elements in one cycle, which limits
  timing.
- **Mechanism:** the grid runs freely; credits, a landing queue and an
  admission stall (⑨, §3.9) make sure a completing result always has a slot
  ([`VX_tcu_core.sv`](../../hw/rtl/tcu/VX_tcu_core.sv)).
- **Gain:** timing; not measured as an A/B. The `tcu` `fpga_gate` entry
  reaches 297.2 MHz against its 300 MHz target (WNS −0.032 ns,
  `ci/baselines/synthesis/xilinx/tensor.json`, 2026-11-09), with its critical
  path inside a DSP multiplier rather than on a stall net.
- **Cost:** a landing queue of `2^clog2(FEDP latency + 1)` results per block;
  an unblocked result bypasses it, so no latency is added.

### 4.12 Performance model

- **Peak per block:** `TC_M × TC_N × TC_K` word-MACs per `R` cycles
  (`2 × TC_K` for dense WGMMA with FEDP2K), times `32 ÷ element bits`
  elements per word. At `NUM_THREADS = 16`, fp16: 128 MACs per cycle.
- **Latency:** `FEDP latency + 1` cycles from fire to result (§3.8).
- **Area and timing** are gated in
  [`ci/testcases/fpga_gate.yaml`](../../ci/testcases/fpga_gate.yaml) and
  [`asic_gate.yaml`](../../ci/testcases/asic_gate.yaml): `tcu` (the unit;
  FPGA 300 MHz, ASIC 1000 MHz) and `tensor` (TCU with WGMMA and MX plus DXA
  behind a shared L2). Baselines are in
  `ci/baselines/synthesis/*/tensor.json`.
- **Cycles:** `ci/baselines/perf/tensor*.json` hold the rtlsim baselines of
  the `tensor*` categories.
- **Counters** (MPM class `TCU`, 11):
  - `TCU_TBUF_STALLS` (0xB03): cycles a WGMMA micro-op waited on tile-buffer
    data;
  - `TCU_TBUF_CACHE_HITS` (0xB04): cycles a B request was served by a
    resident row;
  - `TCU_LMEM_READS` (0xB05);
  - core counters `STALL_TCU` (0xB10) and `INSTR_TCU` (0xB17).

### 4.13 Asynchronous issue (`TCU_ASYNC_ENABLE`)

- **Problem:** a synchronous WGMMA holds its issue slot for every micro-op,
  so the slot's other warps cannot set up the next stage meanwhile.
- **Mechanism:** the TCU lock and `WG_COMMIT` on event barriers (§3.10); the
  block furthest behind picks the B row.
- **Gain:** SimX, one core with 8 threads, 16 warps and 4 slices, running
  `sgemm_tcu_wg_async` with a producer warp, 8 consumer warps (two per slice)
  and a 2-stage DXA pipeline; geomean of 3 sizes, against `wgmma_sync` with the
  same staging:

  | `TCU_PE_RATIO` | async issue, draining arrive | async issue, `WG_COMMIT` + `WG_WAIT` |
  |---|---|---|
  | 1 | -14.6% | -9.2% |
  | 4 | -10.7% | -10.2% |

  In this kernel the commits gain nothing over a draining arrive: a warp
  that does not drain runs into its next stage while its partner is still on
  the last one, and their WGMMAs then use different B tiles.
- **Cost:** Beacon, 4-slice core with WGMMA and DXA: +628 LUTs, +129 FFs, +37
  LUTRAM, 22 levels as without the knob, measured with a second, results
  milestone in the commit path that has since been removed, so an upper bound.
  The predicted Fmax drops from 244.5 to 238.4 MHz (-2.5%): the worst path
  moves to the TCU dispatch buffers, through the commit's ready and the B-row
  rule. Per-warp counters of outstanding WGMMA groups, the alternative to the
  barriers, cost +1015 LUTs and +1029 FFs and put their registers 18 levels
  deep.
- **Limit:** a warp's exit does not wait for its commits' arrivals (§2.6). One
  that arrives after its CTA has exited counts for the barrier slot's next CTA,
  which a correct program never allows. DXA completions have the same window on
  the same port; no barrier clear at CTA launch or exit closes it, as the late
  arrival comes after the clear.

## 5. What are its limits

- Output formats: fp32 or int32 only.
- WGMMA shared memory: 256 KB (18-bit offset); descriptors must meet §2.4.
- One CTA at a time owns the B buffer. Blocks on different B tiles at one
  `(k, n)` take turns refetching it.
- No prefetch of the next k-stripe and no ping-pong B buffer: a `k`
  transition pays a refill.
- The B buffer implements both layouts (block-major and row-major), roughly
  doubling it.
- Metadata: one fetch per `TCU_LD`, single-buffered; the tile must not lie in
  the interleaved stack window.
- MX formats use the floating-point path; there are no MX integer formats.
- No bank-conflict swizzling of shared memory.
- `NUM_THREADS` must be a power of two; `TCU_PE_RATIO` a power of two
  dividing it.

## 6. How is it checked and configured

[`VX_config.toml`](../../VX_config.toml) `[tcu]`:

| knob | default | meaning |
|---|---|---|
| `VX_CFG_EXT_TCU_ENABLE` | false | the extension |
| `VX_CFG_TCU_TYPE` | `TFR` | FEDP backend ([FEDP doc](tensor_core_fused_dot_product_unit.md)) |
| `VX_CFG_TCU_USE_DSP` | 1 on FPGA synthesis | multipliers on DSP blocks |
| `VX_CFG_NUM_TCU_BLOCKS` | `ISSUE_WIDTH` | `Q` |
| `VX_CFG_NUM_TCU_LANES` | `NUM_THREADS` | lanes per block |
| `VX_CFG_TCU_LATENCY` | per backend | FEDP depth |
| `VX_CFG_TCU_WGMMA_ENABLE` | false | WGMMA, tile buffers, CTA lock |
| `VX_CFG_TCU_ASYNC_ENABLE` | false | asynchronous WGMMA, WG_COMMIT and WG_WAIT (needs `TCU_WGMMA`) |
| `VX_CFG_TCU_FEDP2K` | false | dense WGMMA dot product of `2 × TC_K` |
| `VX_CFG_TCU_PE_RATIO` | 1 | cycles per micro-op (§3.8) |
| `VX_CFG_TCU_SPARSE_ENABLE` | false | 2:4 sparsity |
| `VX_CFG_TCU_DSM_ENABLE` | false | dynamic sparsity mask |
| `VX_CFG_TCU_MX_ENABLE` | false | block-scaled formats |
| `VX_CFG_TCU_{FP16,TF32,FP8,FP4,INT8,INT4,MXFP4,NVFP4,LNSF4}_ENABLE` | FP16 only | per-format datapaths |
| `VX_CFG_TCU_LNSF4_ANTILOG_BITS` | 5 | fraction bits of the LNSF4 antilog table (2..8) |

The metadata path exists when sparsity or MX is enabled (`TCU_META_ENABLE`,
derived in [`VX_define.vh`](../../hw/rtl/VX_define.vh)).

| test ([`ci/testcases/`](../../ci/testcases/)) | covers |
|---|---|
| `tensor` | WMMA across thread counts, issue widths and formats |
| `tensor_wg` | WGMMA, register and memory A, with and without FEDP2K |
| `dxa` (`model_parity-wgmma-dxa-late`) | asynchronous WGMMA: a late warp per K tile, a released buffer overwritten before its reload, `groups` |
| `tensor_sp/`, `tensor_mx` | sparsity, block-scaled formats, both together |
| `hw-tcu`, `hw-tcu-dsp` (`unittest.yaml`) | FEDP datapath per format, native TFR and DSP mapping, vs a windowed reference |
| `hw-tcu-unit` | `VX_tcu_unit` end to end, bit-exact against `TfrFedp` |
| `fpga_gate`, `asic_gate` `tcu`, `tensor` | timing and area |

## Appendix: SimX model

[`sim/simx/tcu/`](../../sim/simx/tcu/):

| RTL | SimX |
|---|---|
| `VX_tcu_uops` | `TcuUopGen`, same order and setup predicate |
| `VX_tcu_core`, `VX_tcu_agu` | `TcuUnit` |
| `VX_tcu_tbuf`, `abuf`, `bbuf` | `TcuTbuf`: `Q` A buffers and one B over one local-memory channel |
| `VX_tcu_cta_lock` | the same ownership rule |
| `VX_tcu_wg_bar` | `TcuUnit`: a commit's arrival follows its acceptance or its result |
| `VX_tcu_meta` | separate sparse and MX metadata stores |

Operand loads go through simulation channels. A compute micro-op leaves the
input `TCU_PE_RATIO` admissible cycles after it arrives (output space free,
tile buffers ready, no result waiting on a stalled commit) and its result is
due `FEDP latency + 1` cycles later. Under `TFR` each dot product is
`TfrFedp`; otherwise it is a discrete fp32 multiply-add, in the DPI backend's
order for unscaled formats and per element for block-scaled ones.
