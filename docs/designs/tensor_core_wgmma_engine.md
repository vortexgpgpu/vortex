# Tensor Core Unit (TCU)

**Scope:** the matrix-multiply-accumulate unit behind WMMA and WGMMA (warp and
warpgroup MMA), 2:4 structured sparsity, block-scaled (MX) formats and the
metadata loads that feed them. RTL: [`hw/rtl/tcu/`](../../hw/rtl/tcu/). SimX:
[`sim/simx/tcu/`](../../sim/simx/tcu/). Software:
[`sw/kernel/include/vx_tensor.h`](../../sw/kernel/include/vx_tensor.h),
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
| 2:4 structured sparsity of A | `VX_CFG_TCU_SPARSE_ENABLE` |
| block-scaled formats (mxfp8, mxbf8, mxfp4, nvfp4) | `VX_CFG_TCU_MX_ENABLE` |
| dynamic masking of zero operands | `VX_CFG_TCU_DSM_ENABLE` |

The extension is reported as `VX_ISA_EXT_TCU` (bit 9 of `VX_CFG_MISA_EXT`) in
the device ISA caps.

## 2. How do you use it

### 2.1 Instructions

All tensor instructions are R-type on opcode `0x0B` (custom-0) with
`funct7 = 2` ([`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv)). The `rd`,
`rs1`, `rs2` fields are immediates except `rs1` of `TCU_LD`:

| `funct3` | instruction | `rd` | `rs1` | `rs2` |
|---|---|---|---|---|
| 0 | WMMA | output format `fmt_d` | input format `fmt_s` | flags |
| 1 | WGMMA | `fmt_d` | `fmt_s` | flags |
| 2 | TCU_LD | metadata slot | **register**: base address | `fmt_s` |
| 3 | WG_COMMIT | — | — | — |
| 4 | WG_WAIT | group count `N` | — | — |
| 5 | WG_ARRIVE | — | **register**: the batch's first A descriptor | **register**: its first B descriptor |
| 6 | WGMMA.ASYNC.STEP | `fmt_d` | `fmt_s` | flags: `rs2[0]` commit, `rs2[2:1]` `cd_nregs`, `rs2[4:3]` 0 |

`funct3` 3 to 6 and the async WGMMA flags exist under
`VX_CFG_TCU_ASYNC_ENABLE` (§4.13).

| flag bit | meaning |
|---|---|
| `rs2[0]` | sparse: selects the `_SP` operation |
| `rs2[2:1]` | `cd_nregs`, accumulator registers: 0 = 8, 1 = 16, 2 = 32 |
| `rs2[3]` | `a_from_smem`: A from shared memory (WGMMA B always is) |
| `rs2[4]` | async WGMMA (`funct3` 1 only, §4.13). The other bits then read: `rs2[0]` commit, `rs2[2:1]` `cd_nregs`, `rs2[3]` ZC (D = A×B, no C read); A and B come from shared memory |

Op types ([`VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv)): `INST_TCU_WMMA` 0,
`INST_TCU_WGMMA` 1, `INST_TCU_WMMA_SP` 3, `INST_TCU_WGMMA_SP` 4,
`INST_TCU_LD` 5; with async WGMMA `INST_TCU_WG_COMMIT` 6, `INST_TCU_WG_WAIT` 7
(`N` in `fmt_d`), `INST_TCU_WG_ARRIVE` 8, `INST_TCU_WGMMA_STEP` 10–11 (bit 0
commit) and `INST_TCU_WGMMA_ASYNC` 12–15 (bit 0 commit, bit 1 ZC).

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
rule; SimX aborts on a descriptor that breaks it and `wgmma_sync` asserts it
in debug kernel builds.

**Shared-memory swizzle — `VX_CFG_TCU_SWIZZLE_ENABLE`.** A row-major slab
with a 128-byte row stride puts the K-slice of rows `r` and `r + 1` in the
same banks, so the tile buffers (§3.5) read one row per access: 16 reads for an A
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
  `SWIZZLE` field is 3 permutes the chunks of each LMEM-row beat by the
  beat's 128-byte row index (`VX_dxa_smem_wr`). A kernel may also store the
  layout itself.
- **Narrower bank rows.** The chunk is one TCU K-slice of at most 16 bytes
  (`LMEM_SWZ_SEG_BYTES`), and its position inside its LMEM bank row is XORed
  with the 128-byte row index's low bits, so a bank row of `R` bytes holds
  `R / chunk` rows' slices (`LMEM_SWZ_ROWS`): 8 × 16 B on a 128-byte row
  (Hopper's mode), 4 × 16 B at NT=16 and 4 × 8 B at NT=8 (XLEN 32). Rows stay
  128 bytes apart at every NT (`tensor_cfg.h` `smem_swizzle`).
- **The gather.** A swizzled dense row-major operand whose rows are 128 bytes
  apart and whose K-slice is one chunk has `LMEM_SWZ_ROWS` consecutive rows'
  slices in distinct chunk columns. The A buffer reads them with one **gather
  read**: a row read on the TCU's LMEM read port (`dma_rd_if`) with byte
  enables set, whose data carries one row address per bank (`VX_lmem_unit`).
  The bank holding chunk `p` reads row `j = (p ^ c0) − t0` of the read, at LMEM
  row `R + j · 128 / R_bytes`, where `R` is the read's first LMEM row, `t0` its
  128-byte row index and `c0` the slice's unswizzled chunk. An A stripe takes
  `M_STEPS·tcM / LMEM_SWZ_ROWS` reads, and a K-major B block its `tcN` rows in
  one.
- **Otherwise** a swizzled operand (FEDP2K's 32-byte slice, another stride)
  is read one row per access, and the buffer unswizzles the chunks of each
  row. An unswizzled descriptor is read as before. The streaming tile
  buffers (§4.14) also gather 32-byte slices on a 128-byte row.
- **Limits.** The knob needs an LMEM bank row of at most 128 bytes holding at
  least two chunks; FEDP2K needs the 128-byte row, and so does a swizzled DXA
  tensor store (static asserts in the A buffer, the DXA writer and SimX).
  Only the 128-byte mode of a dense row-major operand (K-major for B) is
  implemented; the buffers, DXA and SimX assert anything else. Sync and async
  WGMMA both use it.

### 2.5 Kernel API

| API ([`vx_tensor.h`](../../sw/kernel/include/vx_tensor.h)) | purpose |
|---|---|
| `wmma_context`, `wgmma_context` | tile geometry and instruction emitters for a format pair |
| `wgmma_arrive`, `wgmma_async<commit>`, `wgmma_commit`, `wgmma_wait<N>(frag)` | async WGMMA (§4.13); `wgmma_arrive` passes its descriptors in `a0`/`a1` (`x10`/`x11`), where the batch's first WGMMA reads them, so no move sits between the two |
| `vx_make_smem_desc(ptr, leading_bytes, swizzle)` | build a descriptor (§2.4); zero stride = block-major; `swizzle` names the slab's `smem_swizzle_mode` (knob on) |
| `load_sp_metadata`, `load_mx_metadata` | emit the `TCU_LD`s for a fragment |
| `a_blockmajor_idx`, `b_blockmajor_idx`, `a_sp_blockmajor_idx` | position of element `(r, c)` in a block-major slab |

Host packing helpers are `sw/runtime/include/tensor_sp.h` and `tensor_mx.h`.
The application must be built with the driver's `CONFIGS`: the tile geometry
is a compile-time constant on both sides.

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
when the sequence starts with a setup micro-op (§3.5).

### 3.2 ② Dispatch and split

[`VX_tcu_unit.sv`](../../hw/rtl/tcu/VX_tcu_unit.sv) has `Q = NUM_TCU_BLOCKS`
blocks ([`VX_tcu_block.sv`](../../hw/rtl/tcu/VX_tcu_block.sv)), one per issue
slot. `VX_lane_dispatch` feeds each block; inside it, `op_type` steers
`TCU_LD` to the block's address generator and every MMA micro-op to its
`VX_tcu_core`, and muxes `ready` accordingly. `VX_tcu_shared` (in `VX_core`)
holds `VX_tcu_wgmma`, which **observes** every block's execute interface,
builds the tile-buffer requests and returns operand data and a ready, but
never drives the handshake. With async WGMMA the observed ready leaves out the
tile buffers' ready, which `VX_tcu_wgmma` combines with the gang check (§4.13).
`VX_lane_gather` merges both consumers' results.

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

### 3.4 ④ Lockstep gate

A warpgroup is `Q` warps issuing the same micro-op in the same cycle; each has
its own A and all share one B. `VX_tcu_lockstep` (in `VX_tcu_wgmma`) lets one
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
- **Symmetric sparse WMMA** (`TC_M = TC_N`: 4 and 16 threads) keeps the dense
  micro-op count, and two half-lane micro-ops write each accumulator register.
  Expansion issues every low-half micro-op before any high-half one (the
  counter rotated left by one bit), so the two halves are `M_STEPS × N_STEPS`
  micro-ops apart, as in the dense order; issued back to back, the high half
  would wait at the scoreboard, which tracks whole registers, for the low
  half's writeback. Gain (SimX, `gemm_baselines` `sparse-2to4` cells at 4 and
  16 threads, 2026-12-17): the sparse kernel takes 1.15–1.23× fewer cycles;
  dense and asymmetric sparse WMMA are unchanged.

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
- **Symmetric sparse WMMA:** micro-op `(m, n, half)` reads A[m], B[2n + half]
  and C[m, n]. A and B each span the four banks, so one A/B pair per `m`
  shares a bank whatever the layout; `mtx_rc_off_sym` puts C in a bank that
  neither A[m] nor B[2n], B[2n + 1] uses, which cuts a 16-micro-op macro from
  10 to 4 bank-conflict passes, the minimum. Gain (SimX, same cells as §4.1,
  2026-12-17): 1.01–1.11× fewer cycles on top of the issue order. Cost:
  `vx_tensor.h` places the sparse C fragment with the inverse map.

### 4.3 One B fetch for the whole warpgroup

- **Problem:** in WGMMA every warp of a warpgroup multiplies the same B. If
  each block fetched its own B, local-memory reads for B would grow with `Q`.
- **Mechanism:** the lockstep gate (④, §3.4) keeps the `Q` warps on the same
  micro-op, and the single B buffer (⑤b, §3.5) drives all `Q` cores from one
  fetch. WGMMA expansion runs `m` innermost, so `M_STEPS` consecutive
  micro-ops use the same B block, and one bank-row refill holds `ROW_RATIO`
  B rows ([`VX_tcu_bbuf.sv`](../../hw/rtl/tcu/VX_tcu_bbuf.sv)).
- **Gain:** not measured as an A/B. Basis: B reads fall by a factor of `Q`
  across blocks and by `M_STEPS` across micro-ops. `Q = ISSUE_WIDTH` is 1 at
  16 warps or fewer, where only the micro-op reuse applies.
  `TCU_TBUF_CACHE_HITS` (0xB04) counts the cycles a request was served by a
  resident row.
- **Cost:** one CTA at a time owns the buffer (§5); the gate's comparators;
  the B buffer stores both layouts.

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

### 4.13 Asynchronous WGMMA (`TCU_ASYNC_ENABLE`)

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
WGMMA (§3.1) in groups of up to three fragments (below).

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

**Expansion.** Fragment order is that of §3.1 (m inner, then n, then k).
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
The grant releases the four warps and, with the streaming buffers (§4.14),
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
that result parks in the landing queue (§3.9) instead of stalling admission.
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

### 4.14 Streaming tile buffers (`TCU_STREAM_ENABLE`)

The buffers of §3.5 hold one stripe and one B row, fetch them one read
at a time, and start fetching when a micro-op asks. With the knob (which
needs `TCU_ASYNC_ENABLE` and `TCU_SWIZZLE_ENABLE`), an async WGMMA micro-op
whose operand is a dense slab in the 128-byte swizzle with a 128-byte row
stride (`tcu_stream_ok`; K-major for B, shared memory for A) reads it from
the streaming buffers in `VX_tcu_tbuf`. Sync WGMMA, sparse WGMMA, register A
and every other layout keep the buffers of §3.5, which stay beside them.

- **Slots.** `VX_tcu_abuf_stream`, one per block, has
  `TCU_STREAM_ASLOTS` (2) slots of one k-stripe. `VX_tcu_bbuf_stream`, one
  ring for the unit, has `TCU_STREAM_BSLOTS` (2) slots of one **unit**:
  `LMEM_SWZ_ROWS` K-major rows (8 on a 128-byte bank row, 4 at NT=16 and
  NT=8), the `LMEM_SWZ_ROWS / tcN` consecutive `(k, n)` blocks from block
  `u · LMEM_SWZ_ROWS / tcN`, where block `(k, n)` is `k · N_STEPS + n`. Each block reads
  the ring through its own port, so blocks may be at different units; a
  block's words go out where the B row of §3.5 holds them.
- **Reads.** All of a slot's reads may be in flight; they carry `{read, slot}`
  in their tag. A read is a gather (§2.4): `LMEM_SWZ_ROWS` rows' one-chunk
  slices, or with
  FEDP2K's 32-byte slices the 4 rows of one parity in an 8-row group (the
  swizzle keeps a 32-byte pair in column `(c >> 1) ^ (r >> 1)`, halves swapped
  on odd rows). An A stripe takes `M_STEPS·tcM / LMEM_SWZ_ROWS` reads, or `/ 4` with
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

## 5. What are its limits

- Output formats: fp32 or int32 only.
- WGMMA shared memory: 256 KB (18-bit offset); descriptors must meet §2.4.
- One CTA at a time owns the B buffer.
- No prefetch of the next k-stripe and no ping-pong B buffer in the buffers
  of §3.5: a `k` transition pays a refill (the streaming buffers, §4.14,
  prefetch it). Async WGMMA without `VX_CFG_TCU_STREAM_ENABLE` fetches a
  WGMMA's tiles when its first micro-op arrives; the streaming buffers serve
  only swizzled slabs with a 128-byte stride.
- The B buffer implements both layouts (block-major and row-major), roughly
  doubling it.
- Metadata: one fetch per `TCU_LD`, single-buffered; the tile must not lie in
  the interleaved stack window.
- MX formats use the floating-point path; there are no MX integer formats.
- Shared-memory swizzle: the 128-byte mode only (§2.4).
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
| `VX_CFG_TCU_WGMMA_ENABLE` | false | WGMMA, tile buffers, lockstep gate |
| `VX_CFG_TCU_FEDP2K` | false | dense WGMMA dot product of `2 × TC_K` |
| `VX_CFG_TCU_ASYNC_ENABLE` | false | async WGMMA, `WG_COMMIT`, `WG_WAIT`, `WG_ARRIVE` (§4.13); needs `TCU_WGMMA_ENABLE` |
| `VX_CFG_TCU_SWIZZLE_ENABLE` | false | the 128-byte shared-memory swizzle: descriptor mode field, DXA swizzled writes, gather reads (§2.4); 1 KB CTA slots; needs `TCU_WGMMA_ENABLE` and an LMEM bank row of 2 to 128 / K-slice K-slices |
| `VX_CFG_TCU_STREAM_ENABLE` | false | streaming tile buffers for async WGMMA, with prefetch across WGMMAs and turns (§4.14); needs `TCU_ASYNC_ENABLE` and `TCU_SWIZZLE_ENABLE` |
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
| `dxa` `sgemm_tcu_wg_async-*`, `model_parity-wgmma-async` | async WGMMA over a DXA stage ring: NT8/16/32, the release merge, a two-entry dispatch queue, sync WGMMA on an async core, the epilogue read after `WG_WAIT 0`, two warpgroups per CTA and two persistent CTAs, a stage refilled right after `WG_WAIT 0`, SimX/rtlsim cycle parity; `-swz*` the 128-byte swizzle with DXA-written K-major stages, sync and async, one and two LSU blocks; `-stream*`, `model_parity-wgmma-async-stream` the streaming tile buffers at NT16 / XLEN 64 and NT32 / XLEN 32, with FEDP2K, and sync WGMMA beside them; `-wgn2` two warpgroups along N, whose turns of one stage stream different B slices |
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
| `VX_tcu_lockstep` | the same ownership rule |
| `VX_tcu_meta` | separate sparse and MX metadata stores |

Operand loads go through simulation channels. A compute micro-op leaves the
input `TCU_PE_RATIO` admissible cycles after it arrives (output space free,
tile buffers ready, no result waiting on a stalled commit) and its result is
due `FEDP latency + 1` cycles later. Under `TFR` each dot product is
`TfrFedp`; otherwise it is a discrete fp32 multiply-add, in the DPI backend's
order for unscaled formats and per element for block-scaled ones.
