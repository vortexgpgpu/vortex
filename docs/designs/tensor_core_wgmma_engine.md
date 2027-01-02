# Tensor Core Unit (TCU)

**Scope:** the matrix-multiply-accumulate unit behind WMMA and WGMMA (warp and
warpgroup MMA), the asynchronous issue of WGMMA and its commits, 2:4
structured sparsity, block-scaled (MX) formats and the metadata loads that
feed them. RTL: [`hw/rtl/tcu/`](../../hw/rtl/tcu/), plus the TCU lock in
[`VX_scoreboard.sv`](../../hw/rtl/core/VX_scoreboard.sv) and the barrier path
in [`VX_warp_shared_unit.sv`](../../hw/rtl/core/VX_warp_shared_unit.sv). SimX:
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
The [UMMA engine and tensor memory](tensor_memory.md) reuse the tile
buffers and dot-product arrays. An issuing thread starts an asynchronous
matrix operation across blocks and each block keeps its results in tensor
memory. The rest of this document covers the warp-issued paths.

Hub: [microarchitecture.md](microarchitecture.md).

![Tensor core unit architecture](../assets/img/tcu_architecture.svg)

## 1. What does it do

One tensor instruction computes `C += A · B` over an `M × N × K` tile. The
instruction buffer expands it into **micro-ops**, one per **block**, the
`TC_M × TC_N × TC_K` piece whose A, B and C each fit one register. The unit in
the execute stage runs each micro-op on a grid of fused element dot products
(**FEDP**) and writes the accumulator registers like any other instruction.

### 1.1 Two engines: WMMA and WGMMA

A **warpgroup** is `Q = ISSUE_WIDTH` consecutive warps. Warp `w` issues on
issue slice `w % ISSUE_WIDTH`, so a warpgroup has one warp on each slice, and
each slice owns one TCU block.

| | WMMA | WGMMA |
|---|---|---|
| scope | one warp | a warpgroup; each warp computes its own rows of C |
| A | registers | registers (`cd_nregs ≤ 16`) or shared memory |
| B | registers | shared memory, one copy for the whole warpgroup |
| C, D | registers | registers, 8, 16 or 32 per warp |
| issue | each micro-op issues alone | asynchronous (§1.2): the warp goes on after the last micro-op issues |
| when may the operands change | when the instruction has issued | after a commit covering it completes (§2.6) |
| when is D ready | the scoreboard holds a read of D until written | the same |
| knob | `VX_CFG_EXT_TCU_ENABLE` | `VX_CFG_TCU_TYPE_WGMMA` |

### 1.2 Asynchronous WGMMA

![Asynchronous WGMMA: one issue slice, three milestones](../assets/img/tcu_async_concept.svg)

A WGMMA of `cd_nregs = 8` at `NUM_THREADS = 16` is 16 micro-ops; at 32
accumulator registers it is 64. They reach a TCU block faster than the block
can take them: the block waits for its tile-buffer refills, and the dispatch
queue in front of it holds 4 micro-ops.

Meanwhile the WGMMA holds only the **TCU lock** of its slice (②): from its
first micro-op to its last, no other warp of the slice issues to the TCU, but
every other unit stays open to them. In the figure, the producer w0 issues its
DXA copies at cycles 7 and 14 while w4's WGMMA is still issuing. The lock keeps one WGMMA at a time
in each block, because the block's tile buffers and descriptor serve one
WGMMA.

A WGMMA then passes three milestones, and each has its own signal:

| milestone | what then holds | signal | who waits for it |
|---|---|---|---|
| A, **issued** | every micro-op has left the scoreboard | the warp's next instruction issues; the TCU lock opens | nothing |
| B, **operands read** | the A and B tiles in shared memory may be overwritten | a `WG_COMMIT` arrival on a local barrier | `wait_group`, `wait`, a producer's refill |
| C, **result written** | the accumulator registers hold D | writeback clears the registers in the scoreboard | any instruction that reads D |

A **commit** (`WG_COMMIT`, ⑩) is an instruction that arrives on a local
barrier once the warp's earlier WGMMAs have read their operands. A **local
barrier** is a per-CTA barrier of the [barrier unit](barrier_unit.md); a
**generation** of it completes when its expected arrivals are in, and then its
**phase** bit flips.
A program waits for milestone B with `WG_WAIT` (⑫), a barrier wait that does
not drain the warp's pipeline. Milestone C needs no instruction: accumulators
are ordinary scoreboarded registers.

### 1.3 Features

| Feature | Knob |
|---|---|
| WMMA: A, B, C in registers | `VX_CFG_EXT_TCU_ENABLE` |
| WGMMA: B from shared memory, A from registers or shared memory, asynchronous issue, `WG_COMMIT`, `WG_WAIT` | `VX_CFG_TCU_TYPE_WGMMA` |
| 2:4 structured sparsity of A | `VX_CFG_TCU_SPARSE_ENABLE` |
| block-scaled formats (mxfp8, mxbf8, mxfp4, nvfp4, lnsf4) | `VX_CFG_TCU_MX_ENABLE` |
| zero gate: a dot-product term whose A or B element is zero is dropped, to save dynamic energy (`TFR` backend only) | `VX_CFG_TCU_ZERO_GATE_ENABLE` |

The extension is reported as `VX_ISA_EXT_TCU` (bit 9 of `VX_CFG_MISA_EXT`) in
the device ISA caps.

## 2. How do you use it

### 2.1 Instructions

All tensor instructions are R-type on opcode `0x0B` (custom-0)
([`decode.cpp`](../../sim/simx/decode.cpp),
[`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv)). The two MMAs name their
register groups and carry the input format in `funct7 = {1, sparse, fmt_s}`
(64 to 127); the other tensor instructions use `funct7 = 2`, where `rd`,
`rs1`, `rs2` are immediates except where marked **register**:

| `funct7` | `funct3` | instruction | `rd` | `rs1` | `rs2` |
|---|---|---|---|---|---|
| `{1, sp, fmt_s}` | 0 | `vx_wmma` | **register**: C/D group | **register**: A group | **register**: B group |
| `{1, sp, fmt_s}` | 1 | `vx_wgmma` | **register**: C/D group | 0 | flags |
| 2 | 2 | TCU_LD | metadata slot | **register**: base address | `fmt_s` |
| 2 | 3 | WG_COMMIT | 0 | **register**: barrier id | **register**: bit 31 = expected phase, bits 30:0 = arrivals |
| 2 | 4 | WG_WAIT | 0 | **register**: barrier id | **register**: phase |

`sp` selects the `_SP` operation (`VX_CFG_TCU_SPARSE_ENABLE`). The output
format `fmt_d` is not encoded: it follows `fmt_s` (below). `vx_wgmma`'s flags:

| `rs2` bit | meaning |
|---|---|
| 0 | reserved, 0 |
| 2:1 | `cd_nregs`, accumulator registers: 0 = 8, 1 = 16, 2 = 32 |
| 3 | `a_from_smem`: A from shared memory (B always is) |
| 4 | reserved, 0 |

Raising an illegal-instruction exception: `funct7 = 2` with `funct3` 0 or 1
(reserved and never reassigned: a binary built for the fixed-register MMAs of
toolchains before v3.0.14 traps instead of computing on other registers), any
other `funct3`; `vx_wgmma`, WG_COMMIT
and WG_WAIT on a core built without WGMMA; an MMA with `sp` set on a core
built without sparse, with an `fmt_s` no format has, or with a group that
breaks §2.3's placement rules; a `vx_wgmma` with a reserved field set; and
TCU_LD on a core with neither sparse nor MX formats.

Op types ([`VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv)): `INST_TCU_WMMA` 0,
`INST_TCU_WGMMA` 1, `INST_TCU_WMMA_SP` 3, `INST_TCU_WGMMA_SP` 4,
`INST_TCU_LD` 5, `INST_TCU_WG_COMMIT` 6. WG_COMMIT goes to the TCU; WG_WAIT is
decoded to the SFU's barrier wait with the drain skipped (⑫).

`fmt_d` is fp32 for float and MX inputs and int32 for integer inputs; there is
no other output format, so decode derives it. `vx_tensor.h` rejects any other
output type with a `static_assert`.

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

| operand | `vx_wmma` | `vx_wgmma` |
|---|---|---|
| C/D, accumulator | `rd`: 8 registers, first at 0 mod 4 | `rd`: 8 / 16 / 32 registers, first aligned to the count |
| A | `rs1`: 8 registers, first at 2 mod 4 | `x56`–`x59` (sparse: `x56`, `x57`), or shared memory |
| B | `rs2`: 4 or 8 registers (`NRB`), first at 0 mod 4 | shared memory only |

The fragments are x registers (the FPU is Zfinx). A group field names its
first register, which the field's window places in the register file
([register_windows.md](register_windows.md)), and the group lies inside that
32-register window. No group holds `x0`, and `vx_wmma`'s residues put the
three operands of every micro-op in different register banks. The compiler
allocates the groups: `vx_tensor_wmma.h` and `vx_tensor_wgmma.h` call the
`__builtin_riscv_vx_wmma_*` and `__builtin_riscv_vx_wgmma_*` builtins
(LLVM feature `xvortextcu`), so fragments that are live together get
different groups and need no copies. The tensor core needs at least 64
registers (64 by default; a 32-register build has no register windows and
refuses the tensor core; `VX_tcu_uops` asserts the count). A `vx_wgmma` with
A in registers needs `cd_nregs ≤ 16`; `vx_tensor_wgmma.h` rejects 32 with a
`static_assert`. Its accumulator must not overlap `x56`–`x59`: the result of
such an instruction is undefined, and the hardware does not check (the
compiler never allocates one there).

**Packed fragments at XLEN 64.** A 64-bit register holds two 32-bit fragment
words, word 0 in bits 31:0 and word 1 in bits 63:32, so every dense fragment
takes half the registers. Sparse fragments (`vx_wmma_sp`, `vx_wgmma_sp`) and
UMMA/TMEM transfers stay one word a register, sign-extended. Which two words
share a register is fixed by the thread count:

| instruction | pairs along | used on | C/D | A | B |
|---|---|---|---|---|---|
| `vx_wmma` | K | 32, 8 or 2 threads (two B sub-blocks a register), non-MX formats | 4 | 4 | 4 |
| `vx_wmma` | M | 16, 4 or 64 threads, and every MX format | 4 | 4 | 4 (32/8/2 threads) or 2 |
| `vx_wgmma` | M | every shape | `cd_nregs / 2`, first aligned to that count | `x56`, `x57` | shared memory |

The packed offsets inside each group (`mtx_pa_off_m` … `mtx_pc_off_k` in
[`VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv), `fragment_layout.h` in SimX)
keep A at 2 mod 4 and B and C at 0 mod 4, so a micro-op's operands meet at
most two to a register bank, and never under K pairing. `vx_ldm`/`vx_stm`
move the packed layout: a fragment whose register words are adjacent in
memory moves as `LD`/`SD`, and one whose words are rows `m` and `m + 1` moves
as word loads and stores that write or read only their half of the register.
At XLEN 64, shape codes 6 and 7 (illegal at XLEN 32) are the MX A and B
fragments on 32, 8 and 2 threads, and shape 6 with `imm[3]` set is a
register-A WGMMA fragment (two registers, offset `imm[11:4]`).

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
| `[17:0]` | byte offset of the slab in shared memory; bit 0 marks a swizzled operand, bit 1 is zero |
| `[31:18]` | row stride in 4-byte words; **0 selects block-major** |

Every legal offset is a multiple of 4 bytes, so the two flag bits cost no
address range, and the layout is the same whether the swizzle is built or not.

The 18-bit offset limits the shared memory WGMMA can address to 256 KB.

| layout | slab | fetch |
|---|---|---|
| block-major (stride 0) | blocks in micro-op order, each contiguous | adjacent bank rows, a whole stripe at once |
| row-major (stride ≠ 0) | row `r` at `r × stride`; the layout DXA writes | one read per row; dense B reads consecutive rows in one bank row at once |
| swizzled row-major (bit 0) | row-major, each K-slice moved within its bank row (below) | one read per `P` rows |

**Alignment.** Each local-memory access returns one bank row
(`NUM_THREADS × XLEN/8` bytes), and a fetch must stay inside it:

| layout | rule |
|---|---|
| block-major | offset is a multiple of a bank row |
| row-major | offset (bytes) and stride (words) are multiples of the operand's **K-slice**: `fedpK` words, or for sparse `tcK` words of A and `2·tcK` of B |

The K-slice divides a bank row in every configuration, and one tile row is a
multiple of it, so a descriptor stepped along K by `tileK` stays legal.

**Swizzle** (`VX_CFG_TCU_SWIZZLE_ENABLE`). A bank row of `R = LMEM_NUM_BANKS ×
XLEN/8` bytes holds `P = R / C` K-slices of `C = fedpK × 4` bytes, so `P`
follows from the bank count, XLEN and FEDP2K: 4 on `h100` (16 banks × 8 B,
32-byte slices), 2 in the default configuration (4 banks × 4 B, 8-byte slices).

![Shared-memory swizzle and gather reads](../assets/img/tcu_swizzle_gather.svg)

The slice in column `c` of bank row `q` is stored in column `c ^ (q mod P)`
(`smem_swizzle`, ①). In the plain layout the slice one micro-op needs from
`P` consecutive rows sits in the same banks, one access per row (②). Swizzled,
those slices sit in distinct columns, and one local-memory access with a row
address per bank (`VX_tcu_swizzle`, carried in the read's data lanes) reads
all of them (③); the tile buffer puts row `i` back from column `i ^ k` (④).
The DXA writes the layout itself (⑤, ⑥; [DXA doc §4.3](dxa_async_copy_multicast.md)),
and bit 0 of the descriptor offset marks the operand (⑦): a plain offset is
word aligned, so the descriptor layout is the same with the extension or
without it.

Where `P` is 1 (a slice fills the bank row, as with 4 threads at XLEN 32 and
FEDP2K, or is narrower than a bank word), the layout is the plain one and the
flag changes nothing. A swizzled operand must be dense and row-major, with a
stride of `2^j` slices up to one bank row. Below a bank row, the slices a
WGMMA reads from its first row stay below the stride:
`offset mod (P × stride) + k_steps × C ≤ stride`, where `k_steps` is the
micro-op's K steps (each gather starts `step_k` slices in). Each group of `P`
rows then takes `P` distinct columns. The flag without the extension, or on a
sparse or block-major operand, is an error in SimX and an assertion in the RTL.
With the extension each CTA slot starts a period of the permutation:
`LMEM_SLOT_ALIGN` is `P` bank rows. Software stores an element at
`wgmma_context::swizzle(ptr)`; a row-major DXA copy with
`dxa::Swizzle::Wgmma` writes the layout.
`smem_desc_check` in [`tensor_cfg.h`](../../sw/common/tensor_cfg.h) states the
rule; SimX aborts on a descriptor that breaks it and `mma_async` asserts it
in debug kernel builds. A UMMA `tc.mma` reads the same layouts under the
same rules, one K step at a time ([tensor_memory.md §2](tensor_memory.md)).

### 2.5 Kernel API

| API ([`vx_tensor.h`](../../sw/kernel/include/vx_tensor.h)) | purpose |
|---|---|
| `wmma_context<…>`, `wgmma_context<NT, It, Ot, is_sparse, NRC, ldst_matrix>` | tile geometry and instruction emitters for a format pair; `NRC` is `cd_nregs` |
| `vx_make_smem_desc(ptr, leading_bytes, swizzled)` | build a descriptor (§2.4); zero stride = block-major |
| `wgmma_context::swizzle(ptr)`, `swizzle_columns` | where the swizzled layout stores the element at row-major `ptr`, and `P` |
| `wmma_context::mma_sync(D, A, B, C)` | WMMA, all operands in registers |
| `wgmma_context::mma_async(D, A, B, C)` | WGMMA: A a register fragment or a descriptor, B a descriptor |
| `commit_groups<Depth>`, `commit`, `make_arrival`, `barrier_wait`, `barrier_init` | completion of asynchronous WGMMAs (§2.6) |
| `load_sp_metadata`, `load_mx_metadata` | emit the `TCU_LD`s for a fragment |
| `a_blockmajor_idx`, `b_blockmajor_idx`, `a_sp_blockmajor_idx` | position of element `(r, c)` in a block-major slab |

Host packing helpers are `sw/runtime/include/tensor_sp.h` and `tensor_mx.h`.
The application must be built with the driver's `CONFIGS`: the tile geometry
is a compile-time constant on both sides.

### 2.6 Asynchronous WGMMA

`mma_async` returns once the WGMMA's last micro-op has issued (milestone A of
§1.2). Its shared-memory operands may change only after a commit that covers it
has completed (milestone B). These helpers, in
[`vx_tensor_common.h`](../../sw/kernel/include/vx_tensor_common.h), build the
commits; `ctx` is a `wgmma_context`:

| API | effect |
|---|---|
| `ctx::commit_groups<Depth> g(first, cta, members, num_warps)` | a ring of `Depth` local barriers `first … first + Depth − 1` (1 ≤ `Depth` ≤ 32) of CTA slot `cta` (the kernel's `get_local_group_id()`), PTX `wgmma.commit_group` / `wait_group` on them. `members` warps commit; all `num_warps` warps that use the ring, members and waiting-only warps such as a producer, construct it once |
| `g.commit_group()` | closes the warp's **group**: the WGMMAs it issued since its previous `commit_group`. One `WG_COMMIT`; does not block |
| `g.wait_group<N>()` | waits until at most `N` of the warp's groups have not read their operands (`N < Depth`) |
| `g.wait(i)` | waits until group `i`, counted from 0, has read its operands; for any warp of the ring, while `i` is one of the last `Depth` groups |
| `make_arrival(bar, n, phase)` | the operands of one commit: one of `n` arrivals on `bar`, whose open generation is in `phase` |
| `ctx::commit(arrival)` | a single `WG_COMMIT` on any local barrier |
| `barrier_wait(bar, phase)` | `WG_WAIT`: blocks until the generation opened in `phase` completes; unlike `vx_barrier_wait` it does not wait for the warp's own instructions |
| `barrier_init(bar, n)` | completes one generation with `n` warps and returns the phase `p` the next one opens in; generation `g` then opens in `p ^ (g & 1)` |

The ring puts group `g` on slot `g % Depth`. A slot's barrier completes a
generation when all `members` warps' group `g` have arrived, so a wait covers
the whole warpgroup, as in PTX. Figure §3.10 (b) works an example.

**Synchronous use.** One group per K tile, waited at once
([`sgemm_tcu_wg`](../../tests/regression/sgemm_tcu_wg/kernel.cpp)):

```cpp
ctx::commit_groups<1> cg(1, get_local_group_id(), num_warps, num_warps);
for (each K tile) {
  // fill the tile, barrier
  ctx::mma_async(fragC, desc_a, desc_b, fragC);
  cg.commit_group();
  cg.wait_group<0>();               // the tile may be refilled
}
```

**Pipelined use.** A producer warp fills a ring of shared-memory stages with
DXA; consumer warpgroups release each stage with one group per K step
([`sgemm_tcu_wg`](../../tests/regression/sgemm_tcu_wg/kernel.cpp) with
`USE_DXA=1`, the figure below):

```cpp
// consumer warp
ctx::commit_groups<STAGES> ring(kBarRing, get_local_group_id(), kWG, kWG + 1);
for (each k-step g) {
  barrier_wait(full[g % STAGES], phase);   // the stage has landed
  for (k in KSUB) ctx::mma_async(fragC, desc_a[k], desc_b[k], fragC);
  ring.commit_group();                     // releases the stage once read
  ring.wait_group<1>();                    // at most one stage held besides
}
// producer warp, constructs the same ring
for (each k-step g) {
  if (g >= STAGES) ring.wait(g - STAGES);  // the stage's last reader is done
  vx_barrier_expect_tx(full[s], 2);
  vx_barrier_arrive(full[s], 1);
  vx_dxa_issue_2d_wg(A → stage s);  vx_dxa_issue_2d_wg(B → stage s);
}
```

![A pipelined WGMMA GEMM](../assets/img/tcu_wgmma_pipeline.svg)

**A single arrival.** `ctx::commit(make_arrival(bar, n, phase))` arrives once
on any barrier, as `sgemm_tcu_wg` does on its order barriers to let the other
consumer warpgroup start its next tile.

Rules:

- **Operands first.** A warp reaches code after a WGMMA only once its last
  micro-op has issued, so the commit's operands are made before the WGMMAs:
  `commit_groups` builds the next arrival at the previous `commit_group`.
- **No warpgroup arrive.** The warps of a warpgroup need not line up before a
  WGMMA. The blocks run independently, and the B buffer serves whichever block
  is furthest behind (§3.6).
- **A ring holds `Depth` groups.** Group `g` must complete before group
  `g + Depth` is committed: `wait_group<N>` after each `commit_group`, or a
  wait on another barrier that implies it.
- **Accumulators** need no commit: reading one waits in the scoreboard for its
  result. A commit marks only the operands read. Hopper's `wgmma.wait_group`
  also covers the results, because its accumulators are not scoreboarded.
- **CTA exit.** A program waits for every group, and for every generation of a
  barrier it opened, before the CTA exits. A warp's exit does not wait for its
  commits, and an arrival that comes later counts for the barrier slot's next
  CTA.
- Simulation reports a commit in the wrong phase, on a global or out-of-range
  barrier, with 0 or more than `NUM_WARPS` arrivals, and an arrival on a
  barrier whose previous generation still waits for transactions.

## 3. How does it work

The figure at the top shows the unit between the issue slice, local memory,
the copy engine and the barrier unit. The steps below follow one WGMMA in the
figure's order. A WMMA takes the steps without the WGMMA tag, with all
operands from registers; a `TCU_LD` takes ① to ④.

### 3.1 ① VX_ibuffer: micro-op expansion

![Tile geometry](../assets/img/tcu_tile_geometry.svg)

Each warp's instruction buffer
([`VX_ibuffer.sv`](../../hw/rtl/core/VX_ibuffer.sv)) holds a
`VX_uop_sequencer` with the TCU expander
[`VX_tcu_uops.sv`](../../hw/rtl/tcu/VX_tcu_uops.sv). Geometry comes from
`NUM_THREADS` in [`VX_tcu_pkg.sv`](../../hw/rtl/tcu/VX_tcu_pkg.sv), counted in
32-bit words (a narrower format packs `32 ÷ bits` elements per word):

| quantity | value |
|---|---|
| block capacity | `NUM_THREADS` words, one register |
| block `TC_M × TC_N` | most nearly square power-of-two split, `M ≥ N` |
| `TC_K` | `1 << (clog2(NUM_THREADS) / 2)` |
| WMMA tile | `NUM_THREADS × 8` words, split the same way |
| WGMMA tile per warp | `M = 2 · TC_M`, `K = 2 · TC_K` words, `N` from `cd_nregs` |
| steps | tile ÷ block per axis |

The expander emits micro-ops `k` outer: WGMMA runs `n` middle, `m` inner
(`ctr = k·N_STEPS·M_STEPS + n·M_STEPS + m`); WMMA runs `m` middle, `n` inner
(§4.1 and §4.3 give the reasons). Sparse instructions take half the micro-ops
(2:4 halves the stored `K`), except a symmetric WMMA block (`TC_M = TC_N`),
which keeps the count and changes the lane layout. The A, B and C register
offsets are a fixed function of `(m, n, k)` that software shares
(`mtx_ra_off`, `mtx_rb_off`, `mtx_rc_off` in
[`VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv); §4.2), added to the bases the
instruction names; a register A fragment starts at `x56`.

At XLEN 64 a dense micro-op computes both words of its C register in two
FEDP passes, so WMMA and WGMMA emit half the micro-ops (a quarter for a
K-paired WMMA with `TCU_FEDP2K`, whose passes each take both k-steps on the
FEDP's two K halves):

| pairing | order (outer → inner) | micro-op steps | pass `p` |
|---|---|---|---|
| WMMA, M | `k`, `n`, `m'` | `step_m = 2m'` | m-step `2m' + p`: A and C word `p`, B word `k[0]` |
| WMMA, K | `k`, `n'`, `m` (with FEDP2K `k'`, `n'`, `m`) | `step_n = 2n'` | n-step `2n' + p` (B sub-block `p`): C word `p`, A and B word `k[0]` (with FEDP2K both, one per K half) |
| WGMMA | `k`, `n` | `step_m = 0` | m-step `p`: A word `p` (register or A buffer), C word `p` |

The word selects come from registers: the dispatch buffer decodes a WMMA's
pairing and `k[0]` words (`tcu_pe_sel`) into each FEDP row's control copy,
and the core's pass register supplies `p`. B's selects are the array's, not
a row's, since every row reads the same B words.

A register-A WGMMA at XLEN 64 always starts with the setup micro-op, which
carries the B descriptor (`x11`): its compute micro-ops read A from `x56 + k`,
and with FEDP2K from `x56` and `x57`.

A micro-op carries `step_m/n/k`, `fmt_s`, `fmt_d`, `cd_nregs`, `a_from_smem`,
`is_first_uop` / `is_last_uop` (first and last **compute** micro-op; they
differ from the sequence's ends only when it starts with a setup micro-op,
§3.6) and two issue hints for the scoreboard:

| instruction | `fu_lock` | `fu_unlock` | effect at ② |
|---|---|---|---|
| WGMMA | 0 on every micro-op | 1 on the last | holds the slice's TCU from the first to the last |
| WMMA, TCU_LD | 1 | 1 | each micro-op issues alone; nothing is held |
| WG_COMMIT, other instructions | 1 | 1 (the buffer's default) | one micro-op |

The sequencer holds the warp's next instruction until the last micro-op has
left: milestone A of §1.2.

### 3.2 ② VX_scoreboard: TCU lock

The scoreboard ([`VX_scoreboard.sv`](../../hw/rtl/core/VX_scoreboard.sv))
grants one warp of the slice per cycle. With WGMMA built
(`TCU_ISSUE_LOCK_ENABLE` in [`VX_define.vh`](../../hw/rtl/VX_define.vh)), a
warp's TCU micro-op without `fu_unlock` closes the slice's TCU to the other
warps until that warp's micro-op with `fu_unlock` issues.

- Other warps keep issuing to every other unit: the ALU, FPU, LSU, SFU and the
  DXA.
- Their WMMA, WGMMA and `TCU_LD` micro-ops wait. `WG_COMMIT` passes, as it
  uses no WGMMA state.
- The per-warp wait is registered, decided one cycle ahead. A simulation
  assertion catches a TCU micro-op issued inside another warp's WGMMA.
- Accumulators are ordinary registers: a WGMMA micro-op marks its accumulator
  in use, and an instruction that reads it waits for the writeback
  (milestone C).

The lock keeps one WGMMA at a time per block, so each block needs one
descriptor, one A buffer and one CTA-lock entry.

### 3.3 ③ VX_lane_dispatch

[`VX_operands.sv`](../../hw/rtl/core/VX_operands.sv) gives each warp a fixed
operand collector, so a warp's micro-ops reach the dispatcher in program
order. The dispatcher's TCU queue holds `VX_CFG_DISPATCH_QUEUE_SIZE` = 4
credits; a `WG_COMMIT` takes one like a micro-op.

[`VX_tcu_unit.sv`](../../hw/rtl/tcu/VX_tcu_unit.sv) has `Q = NUM_TCU_BLOCKS`
blocks ([`VX_tcu_block.sv`](../../hw/rtl/tcu/VX_tcu_block.sv)), one per issue
slice. `VX_lane_dispatch` feeds each block its slice's micro-ops through a
3-entry output buffer. Under WGMMA that buffer is
[`VX_tcu_dispatch_buf.sv`](../../hw/rtl/tcu/VX_tcu_dispatch_buf.sv) (in
`VX_tcu_unit`, and in `VX_execute_slice` on the GPU path). Beside the
micro-op it keeps one copy of the control fields (`op_type`, `op_args`) per
PE-array row, loaded by the same handshake. Each row of `VX_tcu_core` decodes
its own A-operand selects, step and formats from its copy, so no control
register fans out across the whole array. The copies add no cycle. Inside the
block, `op_type` steers `TCU_LD` to the address
generator (④) and every other micro-op, `WG_COMMIT` included, to its
`VX_tcu_core`. `VX_tcu_shared` (in `VX_core`) holds `VX_tcu_wgmma`, which
**observes** every block's execute interface, builds the B-buffer requests and
returns the B operand, a ready and the CTA lock, but never drives the
handshake. `VX_lane_gather` (output buffer of 3) returns the blocks' results
to commit.

### 3.4 ④ Metadata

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

### 3.5 ⑤ CTA lock

The warps of a warpgroup issue the same micro-ops, one warp per block, but the
blocks take them independently, so one block can run ahead of another. Each
warp has its own A and all share one B. `VX_tcu_cta_lock` (in
`VX_tcu_wgmma`) lets one CTA at a time own the shared B buffer: a block
records its CTA when its first compute micro-op fires and releases it on its
last, across memory-stall gaps. A block of another CTA is deferred
(`cta_conflict`) while an expansion is in progress. The block ANDs
`cta_conflict` into its A-buffer request, the B-buffer request and the
downstream ready; a simulation assertion catches a missing mask. The state is
registered.

### 3.6 ⑥a VX_tcu_abuf and ⑥b VX_tcu_bbuf

![WGMMA operand sourcing](../assets/img/tcu_wgmma_operands.svg)

- **⑥a `VX_tcu_abuf`, one per block, in `VX_tcu_block`:** one k-stripe (the
  `M_STEPS` A blocks of the current `k`), keyed `{descriptor, step_k}`,
  serving the block selected by `step_m`. It refetches on the first compute
  micro-op of every WGMMA, because a K-tile loop rewrites the slab in place
  and reissues the same descriptor.
- **⑥b `VX_tcu_bbuf`, one per core, in
  [`VX_tcu_tbuf.sv`](../../hw/rtl/tcu/VX_tcu_tbuf.sv):** the B row holding
  block `(k, n)`, keyed `{descriptor, B-row index}`, driving all `Q` cores
  from the same storage. A B row is one TCU block (`TCU_BLOCK_CAP` words) of
  `B_SUB_BLOCKS` consecutive blocks; a bank row (`NUM_BANKS × XLEN` bits)
  carries `ROW_RATIO` B rows. Each core's `b_off` selects its block. A request
  whose row is resident is served without a refill, except on a WGMMA's first
  micro-ops, which always refetch.

**Which block drives the B buffer.** Blocks of one warpgroup start a few
micro-ops apart, and consecutive WGMMAs of one warpgroup overlap. If the
lowest block always chose the row, its next row would evict the one the others
still read, and the blocks would run one after another. Instead the block
furthest behind chooses: among blocks with a micro-op waiting, a registered
flag per block marks those **ahead** (on the same B tile, at a later `(k, n)`;
on different B tiles, the blocks take turns one B block each), and the lowest
block not ahead drives. When every waiting block is ahead, the order is
dropped, so the rule never holds them all. A block whose key differs from the
resident row waits. A K-major row also matches its descriptor's local-memory
word address and row stride, the bits its fetch reads: blocks in consecutive
WGMMAs of a CTA can meet at one `(k, n)` of different tiles.

A swizzled operand is gathered: `VX_tcu_swizzle` gives each bank the bank row
of the slice it holds for the `P` rows, sent in the read's data lanes, and the
buffer puts each row's slice back in column order. The A buffer reads a
k-stripe in `2·tcM / P` gathers; the B buffer reads a block in `tcN / P`, or,
where all its blocks' rows fit in one gather, the whole B row, as block-major
does.

The `Q + 1` buffers share the local memory's DMA row-read port through a
fixed-priority arbiter in `VX_tcu_tbuf`, A buffers first. The copy engine
writes through the separate DMA row-write port. When both ports
have work, [`VX_lmem_unit.sv`](../../hw/rtl/mem/VX_lmem_unit.sv) alternates
reads and writes, since the banks have one port.
Only an A buffer's refill leaves its block. Sub-word extraction happens in the
core.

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

A compute micro-op fires only when its A and B buffers are ready and no CTA
conflict holds it; it reads both buffers as it fires.

### 3.7 ⑦ Operand select, lane conditioning

[`VX_tcu_core.sv`](../../hw/rtl/tcu/VX_tcu_core.sv) resolves every WMMA/WGMMA
difference here; nothing downstream tests which it is.

| operand | WMMA | WGMMA, register A | WGMMA, memory A |
|---|---|---|---|
| A | `rs1` | `rs1` (and `rs2` with FEDP2K) | the block's A buffer |
| B | `rs2` | the B buffer | the B buffer |
| C | `rs3` | `rs3` | `rs3` |

The register arm of B is padded to the B buffer's width. The operands then
pass the enabled conditioning stages:

| stage | knob | does |
|---|---|---|
| sparse gather (`VX_tcu_sp_sel` in the core, `VX_tcu_sp_mux` per element) | `TCU_SPARSE_ENABLE` | picks, per dot product, the two of every four B candidates the validity metadata marks |
| MX scale addressing (in `VX_tcu_core`) | `TCU_MX_ENABLE` | addresses the scale byte of each lane's block for A and B |
| zero gate (`VX_tcu_tfr_zero_gate`, in `VX_tcu_pe`) | `TCU_ZERO_GATE_ENABLE`, `TFR` only | marks each term whose A or B element is zero, so the `TFR` datapath drops it |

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

A packed micro-op (XLEN 64) runs its two passes back to back, `2R` cycles:
the array takes pass 0's slices, then pass 1's, the micro-op firing with
pass 1's last slice. Pass 0's results wait in one 32-bit register per
element, and the result leaves as one 64-bit word per lane (pass 0 in
word 0). At `R = 1` a packed micro-op is two single-slice passes, two
cycles; the slice counters then stay at slice 0, so a one-slice micro-op
between packed ones (a commit, a sparse WMMA or WGMMA) leaves the next
packed micro-op's pass 0 in step. At `R > 1` they wrap at `R` by their
width, which is why `R` is a power of two.

Each element is one fused dot-product unit (FEDP), fully pipelined with no
stall input. `TCU_FEDP_TYPE` selects its backend: the default `TFR` multiplies
exactly, aligns to the largest exponent, adds as integers and rounds once, in
`TCU_LATENCY` = 4 cycles in simulation, 5 on ASIC and 5 to 10 on FPGA by tile size and format mix; `DPI`,
`DSP` and `FPNEW` round every multiply and add. `TfrFedp` in
[`fedp.h`](../../sw/common/fedp.h) models `TFR` bit for bit. The backends,
the `TFR` datapath, its numerics contract and its per-target depth are in
[tensor_core_fused_dot_product_unit.md](tensor_core_fused_dot_product_unit.md).

A `WG_COMMIT` enters the array's input like a micro-op and is taken under the
same admission rule, without waiting for the tile buffers: `commit_fire` is
the cycle the array takes it (⑩).

### 3.9 ⑨ Landing queue

The grid has no back-pressure enable (§4.11). Instead admission reserves a
slot in a result landing queue, so a completing result always lands:

| mechanism | role |
|---|---|
| credits | bound outstanding results to the landing capacity |
| landing queue | parks a result whose consumer stalls; an unblocked result bypasses it with no added latency |
| header queue | carries each micro-op's header beside the grid, popped with its result |
| admission stall | holds new micro-ops while a completed result waits, so a chained MMA never queues behind other warps |

A `WG_COMMIT` takes a result slot like a micro-op, carries no data and writes
no register, so results still leave in order. On a 64-bit build the queue
holds 64-bit lanes: a packed result carries both words, an unpacked (sparse)
fp32 or int32 result is sign-extended into its x register. `VX_lane_gather` returns the result to commit, whose
writeback releases the accumulator in the scoreboard (milestone C).

### 3.10 ⑩ VX_tcu_wg_bar

![WG_COMMIT hardware path and the commit-group ring](../assets/img/tcu_commit_groups.svg)

A block takes micro-ops one at a time, in the order its slice issued them, and
a compute micro-op reads its tile-buffer operands as the array takes it. A
`WG_COMMIT` travels in the same stream, so when the array takes it, every
earlier WGMMA micro-op of that warp in this block has read its operands. That
moment is milestone B, and the commit's position in the stream is the only
record: no per-warp count of outstanding WGMMAs exists. Panel (a) of the
figure shows the path.

[`VX_tcu_wg_bar.sv`](../../hw/rtl/tcu/VX_tcu_wg_bar.sv), one per block, turns
the commit into one posted barrier update (`txbar_t` in
[`VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv)), from the operands of the last
active lane:

| field | value |
|---|---|
| `addr` | the barrier: CTA slot `rs1[NW_BITS−1:0]`, id `rs1[8 +: NB_BITS]` |
| `is_arrive` | 1: an arrival |
| `is_done` | 0 (1 marks a copy engine's transaction completion) |
| `phase` | `rs2[31]`, the phase the program expects |
| `size_m1` | the arrivals of `rs2` minus one, in `BAR_SIZE_W` bits: the arrivals that complete the generation (at most `1 << BAR_SIZE_W`; a warp may arrive more than once) |

The updates wait in a 2-entry FIFO. While it is full, the next `WG_COMMIT`
waits at the block's input, and the micro-ops behind it with it. A simulation
assertion checks the operands: a local barrier (`rs1[31] = 0`), a slot below
`NUM_WARPS`, an id below `NUM_BARRIERS`, and 1 to `1 << BAR_SIZE_W` arrivals.

### 3.11 ⑪ WG_COMMIT arrivals

The arrival travels as a posted update to the barrier unit:

1. `VX_txbar_arb` in `VX_tcu_shared` takes the `Q` blocks' FIFOs round-robin
   into one output register.
2. The barrier unit takes it as a posted update: the core's `VX_txbar_arb`
   merges it with the copy engine's completions, completions first, and the
   shared unit applies it as an ordinary arrival in a cycle with no warp
   barrier request ([barrier unit ①b, ②](barrier_unit.md#32-b-vx_txbar_arb)).

The barrier sees the arrival 3 cycles after the array takes the commit: one in
the block's FIFO, one in the shared arbiter's register, one in the request
register. How the arrival completes a generation is in the
[barrier unit §3.5](barrier_unit.md#35--update). Simulation reports an arrival
whose phase differs from the barrier's, and an arrival on a barrier whose
previous generation still waits for transactions.

### 3.12 ⑫ VX_wctl_unit

`WG_WAIT` is the SFU's barrier wait with the drain skipped
([`VX_wctl_unit.sv`](../../hw/rtl/core/VX_wctl_unit.sv)): `vx_barrier_wait`
first waits until the warp's own instructions have finished, which would wait
for its WGMMAs' results; `WG_WAIT` does not. If the barrier's phase already
differs from the one given, the generation has completed and the warp goes on
at once; otherwise the warp joins the wait mask and stalls until the
generation completes.

`commit_groups` (§2.6) is software over ⑩ to ⑫; panel (b) of the figure above
shows a ring of depth 3 after a warp's fifth commit. Group `g` uses slot
`s = g % Depth` in generation `n = g / Depth`, whose phase is `p[s] ^ (n & 1)`,
`p[s]` being the phase `barrier_init` returned for the slot.
`wait_group<N>()` waits on the slot of the group committed `N + 1` commits
ago; `wait(g)` computes the slot and phase from `g` alone, so a producer that
never commits can wait for the stage it wants to refill.

### 3.13 Forward progress

The TCU lock and the CTA lock are each released by later micro-ops of the warp
that holds them, and those wait only for that warp's registers, the tile
buffers and free slots downstream. None waits for another warp. Blocks of one
CTA never exclude each other, so a warp that starts late delays only itself.
A `WG_COMMIT` waits only for its block's 2-entry FIFO, which drains as the
barrier unit has free cycles, and an arrival needs no barrier state to be
free. A completion from the copy engine never waits behind a commit.

### 3.14 Decisions

| decision | chosen | alternative | why |
|---|---|---|---|
| how to signal operands read | a `WG_COMMIT` marker in the block's stream, arriving on a local barrier | per-warp counters of outstanding WGMMA groups | no per-warp state; reuses the barrier unit and its waits |
| how to signal results | the scoreboard, as for any register | a commit milestone for results | the scoreboard already orders every read of D; a second milestone would add a result-tracking path to every block |
| who drives the B buffer | the block furthest behind | the lowest block | blocks a few micro-ops apart keep sharing one B fetch (§3.6) |
| warpgroup synchronization before a WGMMA | none | a warpgroup arrive or fence, as `wgmma.fence` | the B rule above keeps the blocks together without one |
| WG_WAIT | the SFU barrier wait without the drain | `vx_barrier_wait` | the drain waits for the warp's own WGMMA results, milestone C |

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
- **Mechanism:** the CTA lock (⑤, §3.5) keeps one CTA's warps on the B
  buffer, and the single B buffer (⑥b, §3.6) drives every block whose key
  matches the driving block's from one fetch; the block furthest behind
  drives. WGMMA expansion runs `m` innermost, so `M_STEPS` consecutive
  micro-ops use the same B block, and one bank-row refill holds `ROW_RATIO`
  B rows ([`VX_tcu_bbuf.sv`](../../hw/rtl/tcu/VX_tcu_bbuf.sv)).
- **Gain:** not measured as an A/B. Basis: B reads fall by a factor of `Q`
  across blocks and by `M_STEPS` across micro-ops. `Q = ISSUE_WIDTH` is 1 at
  16 warps or fewer, where only the micro-op reuse applies.
  `TCU_TBUF_CACHE_HITS` (0xB04) counts the cycles a request was served by a
  resident row.
- **Cost:** one CTA at a time owns the buffer (§5); the CTA lock's
  comparators, one registered order flag and, with several blocks, one
  K-major key comparator per block; the B buffer stores both layouts.

### 4.4 Descriptor carried by the first compute micro-op

- **Problem:** a separate micro-op to deliver the shared-memory descriptors
  would take an issue slot and delay the first refill.
- **Mechanism:** the first compute micro-op carries `x10`/`x11` in the
  register slots it does not need, and the tile buffers latch them when it
  fires (⑥, §3.6). A setup micro-op is added only for
  `FEDP2K ∧ register A ∧ dense`, where both source slots hold A.
- **Gain:** one micro-op saved per WGMMA: 1 of 17 issue slots at 8
  accumulator registers, 1 of 65 at 32 (micro-op counts above).
- **Cost:** a mux on `rs1`/`rs2` selection for the first micro-op, and the
  setup case in both RTL and `TcuUopGen`.

### 4.5 Metadata loads without a memory port

- **Problem:** sparse and MX instructions need per-warp metadata; a private
  memory path would add a port to the cache or local memory.
- **Mechanism:** the AGU (④, §3.4) is a second client of its slot's LSU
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
  `TFR` 4 cycles in simulation, 5 on ASIC, 6 to 10 on FPGA by format mix
  ([FEDP §4.10](tensor_core_fused_dot_product_unit.md#410-fpga-latency-by-format-mix)); `FPNEW` 35,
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

### 4.10 Zero gate (`TCU_ZERO_GATE_ENABLE`)

- **Problem:** activations and pruned weights hold many zeros; their products
  still switch the multipliers and the reduction.
- **Mechanism:** `VX_tcu_tfr_zero_gate` (⑦, §3.7) marks each term whose A or
  B element is zero, and the `TFR` datapath drops those terms
  ([`VX_tcu_pe.sv`](../../hw/rtl/tcu/VX_tcu_pe.sv),
  [FEDP §4.8](tensor_core_fused_dot_product_unit.md#48-masked-lanes-tcu_zero_gate_enable)).
- **Gain:** dynamic energy only; not measured (no gate measures power).
  Cycles do not change.
- **Cost:** zero detectors and one register of `FEDP_K × 8` mask bits per
  element. `TFR` backend only: `VX_define.vh` stops the build if the knob is
  set without `TCU_FEDP_TYPE_TFR`.
- **Status:** a study feature no product GPU builds: off by default and in
  every profile, and no gate measures it (FEDP §4.8).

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
- **Latency:** `FEDP latency + 1` cycles from fire to result (§3.8); a commit
  reaches its barrier 3 cycles after the array takes it (§3.11).
- **Bottleneck of a pipelined WGMMA kernel:** the tile-buffer refills, which
  share one local-memory read port among the `Q + 1` buffers and alternate
  with the copy engine's writes (§3.6). `TCU_TBUF_STALLS` adds up, over the
  buffers, the cycles a request waits on them.
- **Area and timing** are gated in
  [`ci/testcases/fpga_gate.yaml`](../../ci/testcases/fpga_gate.yaml) and
  [`asic_gate.yaml`](../../ci/testcases/asic_gate.yaml): `tcu` (the unit;
  FPGA 300 MHz, ASIC 1000 MHz) and `tensor` (TCU with WGMMA and MX plus DXA
  behind a shared L2). Baselines are in
  `ci/baselines/synthesis/*/tensor.json`.
- **Cycles:** `ci/baselines/sim_gate/sim_tensor.json` and `sim_variants.json`
  hold the rtlsim baselines of the tensor suites (WGMMA on the shared image,
  UMMA as a variant).
- **Counters** (MPM class `TCU`, 11):
  - `TCU_TBUF_STALLS` (0xB03): cycles a tile buffer held a request it could
    not serve yet, summed over the A buffers and the B buffer;
  - `TCU_TBUF_CACHE_HITS` (0xB04): cycles a B request was served by a
    resident row;
  - `TCU_LMEM_READS` (0xB05);
  - core counters `STALL_TCU` (0xB10) and `INSTR_TCU` (0xB17).

### 4.13 Asynchronous issue

- **Problem:** a WGMMA's micro-ops wait for TCU dispatch credits and
  tile-buffer refills for many cycles, while the same issue slice holds the
  producer and other consumers that have work for other units (§1.2).
- **Mechanism:** the TCU lock (②, §3.2) closes only the slice's TCU, so the
  other warps keep issuing to every other unit; `WG_COMMIT` arrivals on local
  barriers (⑩ to ⑫) tell a producer when a stage's operands have been read,
  and the B buffer is driven by the block furthest behind (⑥b, §3.6).
- **Gain:** during a WGMMA the slice issues DXA copies, barrier operations,
  stores and the next WGMMA's setup (figure, §1.2); the kernels' cycle counts
  are the `sim_gate` baselines (§6).
- **Cost:** Beacon, `tcu` entry (one block, `NUM_THREADS = 16`, `TFR`):
  `VX_tcu_wg_bar` takes 99 LUTs, 9 LUTRAM and 7 FFs per block, and the
  `VX_txbar_arb` output register in `VX_tcu_shared` 11 LUTs and 32 FFs:
  0.1% of the unit's 116,183 LUTs. The predicted clocks are 283.0 MHz (FPGA)
  and 1026 MHz (ASIC). The TCU lock lives in `VX_scoreboard`, outside this
  entry.

## 5. What are its limits

- Output formats: fp32 or int32 only.
- WGMMA shared memory: 256 KB (18-bit offset); descriptors must meet §2.4.
- A WGMMA with A in registers needs `cd_nregs ≤ 16` (§2.3).
- One WGMMA at a time per block: the TCU lock holds a slice's other warps'
  tensor instructions until the WGMMA's last micro-op has issued.
- One CTA at a time owns the B buffer. Blocks on different B tiles at one
  `(k, n)` take turns refetching it.
- No prefetch of the next k-stripe and no ping-pong B buffer: a `k`
  transition pays a refill.
- The B buffer implements both layouts (block-major and row-major), roughly
  doubling it.
- A block queues the arrivals of 2 commits; a third waits at its input.
- A commit ring of depth `Depth` uses `Depth` local barriers of the CTA, out of
  `NUM_BARRIERS` (default 8). `sgemm_tcu_wg` needs 15 and builds with 16.
- A warp's exit does not wait for its commits' arrivals; an arrival after its
  CTA has exited counts for the barrier slot's next CTA (§2.6). Copy-engine
  completions have the same window on the same path.
- Metadata: one fetch per `TCU_LD`, single-buffered; the tile must not lie in
  the interleaved stack window.
- MX formats use the floating-point path; there are no MX integer formats.
- Swizzle: one pattern (XOR by bank row over `P` columns) for dense row-major
  operands with a power-of-two stride of at most a bank row; a wider stride
  (a stage row longer than a bank row) stays linear.
- `NUM_THREADS` must be a power of two (`VX_config.toml` rejects any other);
  `TCU_PE_RATIO` a power of two dividing it.

## 6. How is it checked and configured

[`VX_config.toml`](../../VX_config.toml) `[tcu]`:

| knob | default | meaning |
|---|---|---|
| `VX_CFG_EXT_TCU_ENABLE` | false | the extension |
| `VX_CFG_TCU_FEDP_TYPE` | `TFR` | FEDP backend ([FEDP doc](tensor_core_fused_dot_product_unit.md)) |
| `VX_CFG_TCU_USE_DSP` | 1 on FPGA synthesis | multipliers on DSP blocks |
| `VX_CFG_NUM_TCU_BLOCKS` | `ISSUE_WIDTH` | `Q` |
| `VX_CFG_NUM_TCU_LANES` | `NUM_THREADS` | lanes per block |
| `VX_CFG_TCU_LATENCY` | per backend | FEDP depth |
| `VX_CFG_TCU_TYPE` | `WMMA` | `WMMA` for register fragments, `WGMMA` adds warpgroup issue, `UMMA` selects the [asynchronous engine](tensor_memory.md) |
| `VX_CFG_TCU_WMMA_ENABLE` | true | Include warp WMMA. Only UMMA builds can omit it. |
| `VX_CFG_TCU_FEDP2K` | false | dense WGMMA dot product of `2 × TC_K` |
| `VX_CFG_TCU_PE_RATIO` | 1 | cycles per micro-op (§3.8) |
| `VX_CFG_TCU_SPARSE_ENABLE` | false | 2:4 sparsity |
| `VX_CFG_TCU_ZERO_GATE_ENABLE` | false | zero gate, `TFR` only (§4.10) |
| `VX_CFG_TCU_MX_ENABLE` | false | block-scaled formats |
| `VX_CFG_TCU_{FP16,TF32,FP8,FP4,INT8,INT4,MXFP4,NVFP4,LNSF4}_ENABLE` | FP16 only | per-format datapaths |
| `VX_CFG_TCU_LNSF4_ANTILOG_BITS` | 5 | fraction bits of the LNSF4 antilog table (2..8) |

Derived in [`VX_define.vh`](../../hw/rtl/VX_define.vh): the metadata path
(`TCU_META_ENABLE`) exists when sparsity or MX is enabled; the TCU lock
(`TCU_ISSUE_LOCK_ENABLE`) with WGMMA; the posted barrier path
(`VX_TXBAR_ENABLE`) with WGMMA or DXA. The barrier count is
`VX_CFG_NUM_BARRIERS`, per CTA.

| test ([`ci/testcases/`](../../ci/testcases/)) | covers |
|---|---|
| `tensor` | WMMA across thread counts, issue widths and formats |
| `tensor_wg` | WGMMA (`sgemm_tcu_wg`, one commit group per K tile), register and memory A, with and without FEDP2K, K-major B, across thread counts and issue widths |
| `dxa` `perf_gate-sgemmx-tcu-wg` | the pipelined kernel of §2.6: a DXA producer warp, two consumer warpgroups alternating tiles, 4 stages released by `commit_groups<4>` alone, the producer's `wait(g)`, persistent CTAs; rtlsim cycles against its baseline, and SimX against rtlsim in the same run |
| `dxa` `sgemm_tcu_wg-x-late` | the same kernel with one warp of each consumer warpgroup late per k-step, and each released stage poisoned before its reload: a stage released before every reader has read it gives a wrong result, a lost arrival hangs; simx and rtlsim |
| `dxa` `sgemm_tcu_wg-x-late-split-tx` | the same, the producer registering a stage's transfers and arriving in separate instructions (`VX_CFG_BAR_ARRIVE_TX_DISABLE`); simx and rtlsim |
| `dxa` `sgemm_tcu_wg-dxa-late` | the same lateness and poisoning at M = 64; simx and rtlsim |
| `dxa` `sgemm_tcu_wg-dxa-pe2` | asynchronous WGMMA with commit groups at `TCU_PE_RATIO = 2`, 32 accumulator registers |
| `tensor_sp/`, `tensor_mx` | sparsity, block-scaled formats, both together |
| `hw-tcu`, `hw-tcu-dsp` (`unittest.yaml`) | FEDP datapath per format, native TFR and DSP mapping, vs a windowed reference |
| `hw-tcu-unit` | `VX_tcu_unit` end to end, bit-exact against `TfrFedp` (both words of packed fragments at XLEN 64); `tcu_uops`: the TCU and `vx_ldm`/`vx_stm` micro-op expanders against SimX's fragment layout and micro-op order |
| `fpga_gate`, `asic_gate` `tcu`, `tensor` | timing and area |

## Appendix: SimX model

[`sim/simx/tcu/`](../../sim/simx/tcu/):

| RTL | SimX |
|---|---|
| `VX_tcu_uops` | `TcuUopGen`, same order, setup predicate and lock hints |
| TCU lock in `VX_scoreboard` | the same rule at issue (`core.cpp`) |
| `VX_tcu_core`, `VX_tcu_agu` | `TcuUnit` |
| `VX_tcu_tbuf`, `abuf`, `bbuf` | `TcuTbuf`: `Q` A buffers and one B over one local-memory channel |
| `VX_tcu_cta_lock` | the same ownership rule |
| `VX_tcu_wg_bar`, `VX_txbar_arb` | `TcuUnit`: the arrival is queued when the commit is accepted, 2 per block, sent round-robin one per cycle, and reaches `BarrierUnit` 3 cycles after acceptance; `BarrierUnit` takes it only in a cycle with no warp-control request |
| `VX_tcu_meta` | separate sparse and MX metadata stores |

Operand loads go through simulation channels. A compute micro-op leaves the
input `TCU_PE_RATIO` admissible cycles after it arrives (output space free,
tile buffers ready, no result waiting on a stalled commit) and its result is
due `FEDP latency + 1` cycles later. Under `TFR` each dot product is
`TfrFedp`; otherwise it is a discrete fp32 multiply-add, in the DPI backend's
order for unscaled formats and per element for block-scaled ones.

Rejected alternatives are in §3.14, with the reasons.
