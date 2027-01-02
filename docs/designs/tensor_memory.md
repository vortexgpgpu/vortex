# UMMA and tensor memory

**Scope.** The [tensor core](tensor_core_wgmma_engine.md) can run an
asynchronous matrix multiply-accumulate (UMMA) engine with per-core tensor
memory (TMEM). The engine is in [RTL](../../hw/rtl/tcu/VX_tcu_umma.sv) and
[SimX](../../sim/simx/tcu/tcu_unit.cpp). Its blocks use the same [dot-product
units](tensor_core_fused_dot_product_unit.md) and rounding rules as WGMMA.
See also the [core architecture](microarchitecture.md).

![The path from issuing warp to per-block tensor memory and back](../assets/img/tcu_umma.svg)

## 1. What does UMMA do?

One thread issues a matrix instruction for all TCU blocks. Each block
updates its own rows of the result. The accumulator stays in TMEM between
K steps, so the issuing warp can use its registers for other work. The
warp that reads the result can be different from the one that issued the
operation. The two synchronize through a barrier.

UMMA is today a build option. The default tensor core (WMMA and WGMMA)
keeps the accumulators in the register file and expands each warp-group MMA
into micro-ops at issue.
UMMA keeps the accumulator in memory private to the TCU and walks the
steps in a sequencer inside the TCU. That gives three things the
register-file design does not have:

- one thread starts the whole tile operation, so the other warps keep
  their issue slots;
- the accumulator tile is not limited by a thread's registers (the
  register windows of `VX_CFG_NUM_RV_REGS`, shared with the rest of the
  kernel);
- a warp other than the issuing one reads the result after a barrier.

The price is a second step walk beside WGMMA's (a build has one or the
other), the TMEM RAMs, and two paths outside the TCU: the barrier unit
takes the engine's commits, and the kernel launch unit counts each CTA's
TMEM budget when it places CTAs on a core. An asynchronous WGMMA that
keeps the accumulators in registers, with one step walk shared by both,
could give the first gain without TMEM. That design is not built, so how
much of UMMA's gain it would keep is not known. §4 compares UMMA with
today's WGMMA.

## 2. Software interface

### Launch and allocation

Query `VX_CAPS_TMEM_COLS` for the number of 32-bit columns per lane. Zero
means that the device has no tensor memory. To reserve a per-CTA budget,
chain a [runtime extension](../../sw/runtime/include/vortex2.h) to a launch.
For example, given an initialized `vx_launch_info_t launch` in C++, set its budget as follows.

```cpp
vx_launch_tmem_t budget{};
budget.struct_size = sizeof(budget);
budget.type = VX_STRUCT_TYPE_LAUNCH_TMEM;
budget.tmem_cols = 128;
budget.next = launch.next;
launch.next = &budget;
```

The runtime programs `VX_DCR_KMU_TMEM_COLS` on each launch on a device
with TMEM. Omitting the extension requests zero. A nonzero budget rounds
up to a power of two, with a minimum of 32 columns. The cluster's CTAs must
fit together. A single CTA must also fit. The [KMU](../../hw/rtl/VX_kmu.sv)
uses the budget when it computes occupancy.

The budget reserves capacity. The kernel still calls `tmem::alloc` to
obtain a column index. One warp shares thread 0's result with the CTA.
Use `tmem::warp_lane()` for the issuing warp's first hardware lane.
Wait for all users to finish and call `tmem::dealloc` before CTA exit.

### Instructions

[Kernel helpers](../../sw/kernel/include/vx_umma.h) use three namespaces.
`vortex::umma` provides `mma`, `cp` and `commit`. Use `vortex::tensor` to build
descriptors and `vortex::tmem` for storage, including `load`, `store` and `wait_st`.
All encodings use [custom-0](custom_accelerator_isa_extensions.md).
The allocation and asynchronous instructions consume thread 0's operands.
Loads and stores require all threads of the warp.

| Operation | funct7 | funct3 | Fields and effect |
|---|---|---|---|
| `tmem.alloc` | 0x05 | 6 | rs1 column count. Wait for a free run and return its first column in thread 0's rd. |
| `tmem.dealloc` | 0x05 | 7 | rs1 first column, rs2 count. Release the CTA's run. |
| `tmem.ld` | 0x05 | 0, 4 | rs1 address, rd first destination register, rs2 field register count minus one. Read a lane or fragment layout. |
| `tmem.st` | 0x05 | 1, 5 | Same fields as load; the rd field names the first source register. Write the registers to TMEM. |
| `tc.mma` | 0x06 | 4 | rs1 instruction descriptor, rs2 A, rd field B. Compute one K step. |
| `tc.cp` | 0x06 | 2 | rs1 count in bits 31:16 and first column in 15:0, rs2 shared-memory byte offset. Copy packed rows to TMEM. |
| `tc.commit` | 0x06 | 1 | rs1 barrier, rs2 arrival count. Signal completion of prior matrix and copy operations. |

`tensor::make_idesc` packs the instruction descriptor. Results are FP32 for
floating-point inputs or INT32 for integer inputs. Accumulate by issuing
one instruction per K step, setting `acc_init` only on the first step.
For shared memory, use `tensor::smem_matrix_desc` with a nonzero byte stride.
A is row-major and B is K-major. To read A from TMEM pass `tmem::tmem_col`.
With `VX_CFG_TCU_SWIZZLE_ENABLE`, `smem_desc(offset, stride, true)` marks a
dense operand stored in the [swizzled layout](tensor_core_wgmma_engine.md#24-shared-memory-descriptors),
whose rows the tile buffers gather `P` at a time. A `tc.mma` is one K step, so
below a bank row its slice may start anywhere under the stride. Each TCU block
reads its own `xtileM` rows of A, so there each block's first row must start a
group of `P` rows. Where `P` is larger than `xtileM`, no stride below a bank row
does that for more than one block, and A needs whole bank rows: with 8 threads,
16 banks, XLEN 64 and no FEDP2K, `P` is 16 and a block has 8 rows. SimX models
such a shape; the RTL builds none, with or without the swizzle, because its A
blocks must fill whole rows of banks. Sparse operands stay linear.

| Bits | Meaning |
|---|---|
| 4:0 | Source format |
| 5 | A uses 2:4 sparsity |
| 6 | rs2 holds the first TMEM column of A |
| 7 | Initialize D instead of adding the old accumulator |
| 14:8 | Number of N fragments minus one |
| 22:15 | First destination column divided by the fragment width |
| 31:23 | First metadata or scale column. Above 512 columns, bit 23 holds column bit 9 and bits 31:24 hold bits 8:1. Alignment supplies bit 0. |

### Packed data

Let NT be the thread count per warp. A fragment spans NT words in
`tcM` rows and `tcN` columns, where `tcN = tmem::frag_cols()` and
`tcM = NT / tcN`. Each block has `xtileM = 2 * tcM` lanes.
A column group is `tcN` consecutive columns. For `tc.cp`, pack data in
column group, block, M step, row, column order, with the column varying
fastest. Start on a shared-memory bank row and copy whole bank rows.

**Sparse metadata.** For each K step a lane holds one fragment group of
selector bits starting at the metadata column. Pack selectors for the
lower `TC_K` words first, then the upper `TC_K` words.

**MX scale factors.** MX formats use the side column for scales. Let
`SF = tensor::mx_max_fedp_sf(fedpK)` be the number of scales per A row
or B column. Scale `s` starts at K element `s * step_elems / SF`.

- For A, lane `l` holds the scales of row `l`. Store scale `s` in byte
  `s % 4` of column `side + s/4` using integer division.
- For B, pack the scales in rows of `NT * 4` bytes. The byte index is
  `column * SF + s`. Store row `r` in M step 1 of block
  `r % NUM_TCU_BLOCKS` at group `side/tcN + 1 + floor(r / NUM_TCU_BLOCKS)`.
  All blocks consume the same B scales.

## 3. How a matrix operation runs

### ① Queue

A two-entry input buffer per block separates admission from downstream
ready signals. The central arbiter sends `tc.mma` and `tc.cp` to a four-entry
in-order queue. A commit attaches to the youngest outstanding operation
(up to two commits per operation) or takes a queue entry of its own.
An allocation that cannot fit can wait in a separate register per block.
While it waits, an operation that fits can still proceed. The search for the
lowest free run of each size is registered, so an allocation is not served
in the cycle after another allocation or a free. A second request
that cannot fit blocks later requests on that block, including frees.
For guaranteed progress, allocate the whole rounded budget once per CTA
and divide it into tiles in software. A kernel that mixes run sizes must
ensure that fragmentation cannot block the frees it needs.

### ② UMMA engine

The engine decodes the head descriptor and fills A stripes for each block
and a B tile shared across blocks. The prologue can also fetch A, metadata
and scales from TMEM. It waits until the previous operation releases the
step register before replacing its operands. A copy waits for earlier
steps to write back, then uses the tile buffers' shared-memory read port.

### ③ FEDP array

The engine presents one M and N step to every block. A block takes each
step once, when its operands and fused dot-product (FEDP) pipeline are
ready. The engine advances when all blocks have accepted the step.
At best it advances once per cycle. A read of an accumulator waits for
an outstanding write to the same fragment.

Steps take a block's core ahead of a warp MMA. The warp MMA gets the
core only in a cycle with no step presented, which, behind a stream of
`tc.mma`, comes once per operation, as each operation starts. Its wait is
therefore bounded but long: one micro-op per operation. In
`tensor_wg:umma_ops-contend`, one warp MMA of 32 micro-ops behind 1,024
`tc.mma` waits 7,145 cycles on RTL and 7,140 on SimX (RV32).

### ④ TMEM

Each block stores the two M steps in separate RAMs. Row `g` in RAM `m`
holds column group `g` of step `m`. Word `i * tcN + j` maps to local lane
`m * tcM + i`, column `g * tcN + j`. Each block writes results in order.
Once all blocks have written through a commit's step count, the engine
can signal the [barrier](barrier_unit.md). An accumulator write has first
claim on a write port, followed by a copy and then a warp store.

### ⑤ Warp port

After the barrier wait, a warp reads its own block's lanes. The transfer
address packs the first lane in bits 31:16 and the first column in 15:0.
Each micro-op moves one register per thread. FP values live in x registers
(Zfinx), so on RV64 a load sign-extends each 32-bit cell. A transfer read
takes priority over the engine.

- **Lane layout** (funct3 0 or 1). With `TPL = NT / xtileM`, thread `t`
  holds local lane `t % xtileM`. Register `r` holds relative column
  `r * TPL + floor(t / xtileM)`.
- **Fragment layout** (funct3 4 or 5). Register `r` holds step `r % 2`
  at relative column `floor(r / 2) * tcN` in WGMMA accumulator order.

## 4. Throughput and counters

`VX_CFG_TCU_UMMA_B_AHEAD` fetches dense K-major B blocks ahead of the
current N step, which hides the LMEM latency of B. Each block ahead adds a
B buffer, and the match against the buffered blocks sits on the B
operand's ready path. Two blocks gave the whole gain in every measured
case, so the setting stops at 3. A fresh instruction starts a new walk even
if its address matches the previous one.

`VX_CFG_TCU_UMMA_A_BANKROW` reads every row of a row-major A that starts in
one LMEM bank row with a single access, instead of one access per row. It
pays only where a bank row holds several A rows, as the 128-byte rows of
16 banks at XLEN 64 (`h200s`) do, and A reads limit the step rate; on the
DXA-bound `sgemm_tcu_umma` 64×64×256 with 32 threads, 8 warps and 16 banks
at XLEN 64 it saved 1.8%. With narrower rows it still saves cycles (4.3%
on the 8-thread row below), but its row selection costs 10.2% of the
core's LUTs and becomes the core's deepest path: it does not pay for its
area there.

`VX_CFG_TCU_SWIZZLE_ENABLE` reads `P` rows of a swizzled A or B with one
gather (the [figure](../assets/img/tcu_swizzle_gather.svg) in the WGMMA
document). Where a stage row is one K-slice, a bank row already holds `P`
matrix rows and `A_BANKROW` saves the same A reads; the gather saves more
once a stage row is longer, up to a bank row. A longer stage row cannot be
swizzled, and a small GEMM can be faster with one: `sgemm_tcu_umma` 64×64×256
with 8 threads and 8 banks at XLEN 32 takes 13,368 cycles with one plain stage
of 64-byte rows and 14,773 at its best swizzled setting (rtlsim, 2027-01-01).
Software picks per operand. The two settings exclude each other, so
in a swizzle build an unmarked A is read one row per access, without
`A_BANKROW`'s merging.

Measured on one commit (2027-01-01) on the same input in rtlsim and SimX
(XLEN 64 unless noted, issue width 4, FEDP2K), and with Beacon on the core DUT
at the same shape with the TFR dot product (LUTs and logic levels on the FPGA
platform, cells and stages on ASIC):

| Change | Configuration and kernel | Cycles, rtlsim / SimX | Beacon |
|---|---|---|---|
| B_AHEAD 0 → 2 | 8 threads, 8 warps, `umma_ops -n128 -i64` | 35,405 → 19,277 / 35,399 → 19,271 | +0.6% LUT, 16 → 15 levels; ASIC +0.3% cells, 36 → 34 stages |
| A_BANKROW 0 → 1 | 32 threads, 16 banks, `umma_ops -n128 -i64` | 24,342 → 21,270 / 24,336 → 21,264 | not built at this shape |
| A_BANKROW 0 → 1 | 8 threads, 8 warps, `umma_ops -n128 -i64` | 35,405 → 33,869 / 35,399 → 33,863 | +10.2% LUT, 16 → 25 levels; ASIC +6.1% cells, 36 → 38 stages |
| SWIZZLE off → on | XLEN 32, 8 threads, 8 warps, 16 banks, B_AHEAD 2, `sgemm_tcu_umma` 512³ with 64-byte stage rows (`-DKB=4 -DPIPE_N=3 -DTMEM_NCHUNK=4`) | 1,091,001 → 864,522 / 1,090,274 → 864,687 | +1.1% LUT, 15 levels; ASIC +0.8% cells, 36 stages; the DXA's swizzled writes add 0.1% LUT and 0.08% cells more |

On one `h200s` core, B_AHEAD=2 adds 0.3% to the core's LUTs and 0.1% to its
ASIC cells, A_BANKROW 3.5% and 1.8%, and the swizzle 0.1% and 0.07%. The
swizzle also builds the DXA's swizzled writes, outside the core: on the
sixteen workers of `h200s`'s DXA they add 7,047 LUTs and 41,536 cells, so
swizzled operands cost 9,641 LUTs (0.36% of the core) and 62,514 cells (0.20%)
in all, against A_BANKROW's 95,693 and 554,516. None changes the core's depth
(26 levels; ASIC 44 stages).

The TCU class in [VX_types.toml](../../VX_types.toml) defines these
`VX_CSR_MPM_TCU_*` counters per core.

| Suffix | What it counts |
|---|---|
| `MMA_BUSY` | Block-cycles that accepted a UMMA step. Divide by cycles times the TCU block count for utilization. |
| `OPND_WAITS` | Cycles with an active MMA or pending step but no block accepting a step. Includes admission stalls. |
| `JOB_OTHER` | Other active cycles, including copies and queue activity. |
| `IDLE` | Remaining cycles. |
| `TMEM_XFERS` | Warp transfer micro-ops accepted across blocks, counted independently. |

### UMMA against WGMMA

Both GEMM tests ([WGMMA](../../tests/regression/sgemm_tcu_wg),
[UMMA](../../tests/regression/sgemm_tcu_umma)) were run on one machine with
the same staging: RV32, one core, 8 threads, 4 issue slices and 4 TCU
blocks, TFR dot-product units, FP16 inputs and FP32 accumulation. One
producer warp stages A and B through DXA without swizzle, 32 K values per
stage and 4 stages, for a 32×32 CTA tile
(`-DUSE_DXA=1 -DSWIZZLE=0 -DKSUB=4 -DSTAGES=4 -DWGMMA_NRC=32` and
`-DKB=4 -DPIPE_N=4 -DWGMMA_NRC=32`). The multiply differs: WGMMA warps
accumulate in their registers, while one UMMA thread issues MMAs that
accumulate in TMEM. The two kernels also launch differently; two launch
shapes were measured:

- One tile in flight: 8 warps, 32 KB shared memory. WGMMA runs one
  consumer warpgroup per CTA (`-DWG_CONS=1 -DPERSIST=0`); one UMMA CTA
  fills the shared memory.
- Several tiles in flight: 16 warps, 64 KB. One persistent WGMMA CTA's two
  consumer warpgroups take alternate tiles; UMMA runs a CTA per tile, as
  many at once as the shared memory holds.

| M×N×K | Shape | RTL cycles WGMMA / UMMA | SimX cycles WGMMA / UMMA | Instructions WGMMA / UMMA |
|---|---|---|---|---|
| 128×128×128 | one tile | 115,211 / 97,371 (1.18×) | 115,169 / 97,321 | 95,472 / 15,424 |
| 128×128×512 | one tile | 404,833 / 329,646 (1.23×) | 405,163 / 329,385 | 340,336 / 31,136 |
| 128×128×128 | several tiles | 108,143 / 82,004 (1.32×) | 108,123 / 83,892 | 92,612 / 15,456 |
| 128×128×512 | several tiles | 398,875 / 314,973 (1.27×) | 399,189 / 312,069 | 340,388 / 31,168 |

The WGMMA instruction count includes every micro-op a warp-group MMA
expands into. Beacon (FPGA) area of the whole core in each shape's build:

| Shape | LUTs WGMMA / UMMA | Flip-flops | Block RAMs | DSPs | Deepest path (levels) |
|---|---|---|---|---|---|
| one tile | 277,299 / 280,490 (+1.2%) | 294,882 / 296,647 (+0.6%) | 76 / 108 | 322 / 322 | 22 / 20 |
| several tiles | 289,296 / 292,653 (+1.2%) | 302,238 / 304,031 (+0.6%) | 84 / 116 | 322 / 322 | 23 / 20 |

The 32 extra block RAMs match the TMEM: two 256-bit RAMs in each of the
four blocks.

## 5. Ordering and limits

Software orders accesses to overlapping columns. Use `tc.commit` and a
barrier wait before reading D with a warp load or reusing D as A or
metadata. Stores are posted. Each writing warp calls `tmem::wait_st()`
before a barrier hands its columns to an asynchronous operation. SimX
checks for races with outstanding operations. Hardware has no general
range interlock.

Allocate powers of two from 32 columns up to the per-core capacity.
Use fragment-aligned columns within the CTA's allocation. Keep A and
side data separate from D, and keep a transfer's registers within one
32-register window: the first register's field plus the count is at most 32,
and a transfer that would leave it traps as an illegal instruction. A group at
`x0` names `x0` for each register, as the wide loads and stores do: a load
writes no register and a store stores zeros. `vx_umma.h` calls the `__builtin_riscv_vx_tmem_*`
builtins, and the compiler allocates the group inside one window
([register_windows.md](register_windows.md)). Passing invalid descriptors,
using another CTA's columns or exiting with live allocations gives undefined
results.

## 6. Configuration and checks

Enable `VX_CFG_EXT_TCU_ENABLE` and `VX_CFG_EXT_DXA_ENABLE`, then select
`-DVX_CFG_TCU_TYPE_UMMA`. The configuration derives `VX_CFG_TCU_WGMMA_ENABLE`
for the shared tile buffers and `VX_CFG_TCU_UMMA_ENABLE` for the engine.
Each issue slice needs one TCU block and one fetch lane. The PE ratio must
be one. A bank row must hold whole fragment rows and a column group must
hold whole bank rows. A dense block of A (`NUM_THREADS` words, twice that
with FEDP2K) must be a multiple of `LMEM_NUM_BANKS` words: eight threads
without FEDP2K build with 8 banks and not with 16.
UMMA drives the tile buffers, so warp-issued WGMMA is unavailable. WMMA
remains available by default. The [configuration reference](../configuration_reference.md) lists the
settings generated from [VX_config.toml](../../VX_config.toml).

| Setting | Default | Purpose |
|---|---|---|
| `VX_CFG_TCU_TMEM_COLS` | 128 | Columns per lane. Storage bytes per core = blocks × xtileM × columns × 4. |
| `VX_CFG_TCU_UMMA_B_AHEAD` | 0 | Dense B blocks to prefetch beyond the current step, 0 to 3. |
| `VX_CFG_TCU_UMMA_A_BANKROW` | 0 | Combine A reads in one bank row; for 128-byte bank rows. |
| `VX_CFG_TCU_SWIZZLE_ENABLE` | false | Gather reads of dense operands marked as swizzled. |
| `VX_CFG_TCU_WMMA_ENABLE` | true | Set false only with UMMA to omit the warp WMMA path. |

The [tensor test cases](../../ci/testcases/tensor_wg.yaml) check numerical
results and compare RTL and SimX instruction counts and cycles. The
[SimX model](../../sim/simx/tcu/tcu_unit.cpp) tracks queue admission,
operand readiness, per-block progress and completion.

Two regressions check how one operation hands data to the next.

- [umma_ops](../../tests/regression/umma_ops/kernel.cpp) runs the same
  multiply with A in shared memory or copied into TMEM by `tc.cp`. Varying
  the copy batch while reusing the same slabs isolates copy ordering.
  [sgemm_tcu_umma](../../tests/regression/sgemm_tcu_umma/kernel.cpp) needs
  its DXA pipeline to test the handoff between successive K tiles.
- [flashattention4](../../tests/regression/flashattention4/kernel.cpp) alternates
  two query tiles. Separate warp groups read scores from TMEM, apply softmax
  and return probabilities for the next multiply. Replacing the register
  path in [flash_attn_tcu_wg](../../tests/regression/flash_attn_tcu_wg/kernel.cpp)
  would lose coverage of warp-group accumulation.
