# Per-Operand Register Windows

Status: SimX, LLVM and RTL prototype with measurements (branch
`feature/register-windows`; LLVM branch `feature/register-windows` on the fork).

## Goal

Give each thread up to 256 registers without widening the 32-bit RISC-V
instruction, and keep the instruction stream as dense as today's. Register-heavy
kernels (FlashAttention softmax, GEMM epilogues, FFT) spill or run small tiles
today; more registers per thread trade occupancy for fewer spills and larger
tiles.

## Design

### One register file (Zfinx)

FP instructions read and write the x registers (Zfinx; no Zdinx, since RV32
Vortex has no D). There are no f registers, FP loads and stores, or FP/integer
moves. It is the only FP model: there is no F-register option. One file means
one register budget per kernel instead of two padded halves, and one class for
the compiler. With `VX_CFG_EXT_ZFHMIN_ENABLE`, Zfinx gives Zhinxmin: the fp16
conversions on x registers, half results sign-extended and the upper input bits
ignored (no NaN-boxing); half loads, stores and moves are the integer ones.

### Windows

Each warp holds `W = {W.rd, W.rs1, W.rs2, W.rs3}`, log2(R) - 5 bits per
instruction field for R registers (`VX_CFG_NUM_RV_REGS`): 4, 8 or 12 bits per
warp at 64, 128 or 256 registers. `vx_rwin` always encodes 3 bits per field. A register operand in field `p` with 5-bit value `f` names

```
reg = (W[p] << 5) | f
```

The field is the bit position the operand is encoded in (`rd` [11:7], `rs1`
[19:15], `rs2` [24:20], `rs3` [31:27]), not its role: `amocas` reads its `rd`
field through `W.rd`. x0 is the only zero register: field value 0 names it in
window 0 and x32, x64, ... in the others, so every register is reachable and a
block of consecutive registers has no holes (as instructions that name a
register range, such as TMEM loads, need). An instruction that uses x0 (`j`,
`bnez`, `li`, ...) needs window 0 in that field. `VX_CFG_NUM_RV_REGS` (32, 64, 128 or 256) sets the registers
per thread; a window beyond it is illegal.

### `vx_rwin`

| Instruction | opcode | funct7 | rd | rs1 | rs2 | funct3 |
|---|---|---|---|---|---|---|
| `vx_rwin w.rd, w.rs1, w.rs2, w.rs3` | custom-2 `0x5B` | `0x01` | `W.rd` | `W.rs1` | `W.rs2` | `W.rs3` |

The windows are immediates in the low 3 bits of each field (upper 2 bits zero);
nothing is read from a register, so decode applies `vx_rwin` without a hazard.
`funct7 0x00` stays the TFU.

### State lifetime

- **Launch.** Zero when a warp is activated (CTA dispatch, `wspawn`).
- **Calls, traps, divergence.** Zero at function entry and return, at `ecall`
  and `ebreak` (Vortex traps are synchronous only), and at `vx_split`,
  `vx_split_n`, `vx_join`, `vx_pred`, `vx_pred_n` and `vx_tmc`. The compiler
  guarantees it; hardware saves nothing. Vortex runs the two sides of a split in
  turn, so with zero state at split and join one copy per warp suffices.
  Asynchronous preemption would save the window bits with the register file.
- **Implicit FP operands.** TCU fragments and the RTU ray window move to the
  fixed block x32 up under Zfinx (they used f0 up).

### Pipeline: fused fetch

Decode applies the windows, so everything after decode sees 8-bit register
numbers. `vx_rwin` and `vx_rpfx` take no issue slot, and decode fuses each with
the instruction after it: it applies the windows and decodes that instruction in
the same step, so the pair costs one fetch, like one 64-bit instruction, while
the code keeps 32-bit density. With the L0 (below) the pair may sit anywhere in
the fetched line; one in the last word of a line goes through alone and costs
its warp a fetch slot. Without the L0 (RVC builds) fetch reads 8-byte words and
only a pair in one word fuses. Decode applies each field's window as it extracts
the field, beside the opcode decode, so the windows add no logic depth after it.

### Dispatch credits

Each execution unit gives its issue slice `VX_CFG_DISPATCH_QUEUE_SIZE` credits,
one held by each op from issue until the unit takes it from its dispatch queue
(about 6 cycles, through operand collection), so that an issued op never waits
in the shared collector. At 4 the slice could use 3, which capped any one unit
at about 0.5 ops a cycle whatever the warp count, and register-rich kernels run
almost everything on the ALU. An 8-entry queue lifts the cap: in RTL
simulation keccak, the 32-key sort and `rp_bigmul` at 4 warps x 128 registers
run 38%, 37% and 27% faster, and on FPGA the queues are LUTRAM, so it costs 0.1%
of the core's LUTs at the same logic depth. It is not the default yet: at 8,
SimX and RTL disagree by 6% to 11% on WGMMA with DXA multicast (4 slices, one
TCU block), where the deeper TCU queue interleaves more warps' uops and SimX's
tile buffer then refills a third more often than RTL's. The TCU model has to
track that first.

### Fetch L0

A warp fetches again only after decode has seen its instruction, so each warp
gets one instruction per round trip: about 9 cycles, 6 of them in the icache
path. A slice whose ready warps cannot cover that leaves its issue slot idle,
and that is where windows put a register-heavy kernel. Each fetch slice
therefore has an L0 (`VX_CFG_ICACHE_L0_LINES`, 4 with windows; off without
them, so other configurations do not change):

- **Lines.** 4 whole icache lines, fully associative, replaced round-robin; the
  data sits in one LUTRAM per instruction word, indexed by way, so a read is a
  RAM read rather than a line-wide multiplexer, and the word after it (for
  fusion) is a read of the next RAM. The DCR flush that invalidates the icache
  clears it.
- **Hits.** A fetch that hits goes into a 2-entry registered output buffer and
  reaches decode the next cycle, with no icache request.
- **Multi-delivery.** While the instruction at the front of the buffer is
  delivered, the front is rewritten in place with the next instruction, up to
  16 per fetch, so a warp gets a run of straight-line code per round trip. A
  run continues into the next line when the L0 holds it, and asks for the line
  after it as a fetch would. Whether the next line is held, and in which way, is
  looked up when an entry enters the output buffer and kept with it (cleared
  when that way is replaced), so the run decision has no tag compare; an entry
  from an icache response does not look ahead, keeping the response tag off
  that path. A run continues only while the warp's instruction buffer has a
  free slot, and takes it as the run is made, as a scheduled fetch does, so a run
  instruction never waits at decode: there it would hold the output buffer, the
  icache responses of every slice behind it, and through the stalled icache the
  memory responses a stalled warp waits for. A run also stops at the end of a
  line the L0 does not hold, and when another warp's fetch hit and waited the
  cycle before (so at high occupancy the L0 serves plain hits). Decode drops the one run instruction
  behind an instruction that stalls the warp (branch, barrier, divergence),
  which gives its slot back; the warp then fetches the right PC as before.
- **Prefetch.** One line ahead: when a fetch hits and its next line is neither
  present nor in flight, the slice asks for it once it has no fetch miss
  waiting.
- **Icache prefetch.** Straight-line code larger than the icache (a 64-key
  sorting network is 35 KB against 16 KB) misses there on every pass, and one
  line of lookahead cannot hide a memory round trip. A slice therefore also asks
  the icache for the line 4 past the one a fetch or run enters, at the lowest
  priority, and drops the response. It does so only while its prefetches come
  back late (two or more 16-cycle ticks, from a 4-bit tick in the tag): one late
  response turns it on for the next three, so code that fits in the icache
  sends none, and the icache port stays free for the L0 at 8 warps. The last two
  lines sent are not asked for again.
- **Cost of the runs and the icache prefetch** (Beacon, 4 warps x 128
  registers): the fetch unit grows from 1,260 to 1,484 LUTs and from 445 to 556
  flip-flops per slice, +0.7% of the core's LUTs; the deepest path stays at 14
  levels on 1 and 4 slices.
- **Icache port.** With the L0 the icache word is the line, and the slices share
  one icache port (round-robin, the slice index in the tag) and one bank, so a
  core keeps a single 512-bit response path however many slices it has.

Measured on `feature/register-windows`, before the port to this branch's
front end (SimX and RTL agree within 0.5% on the window cases after it).
SimX, Zfinx, against the same configuration without the L0 (cycles). Each
configuration holds 512 register rows per slice, as an NVIDIA SM partition does
(16K registers over 32 lanes):

| Issue slots | Warps x registers per slice | Cycles |
|---|---|---|
| 1 | 2 x 256 | -58% to -69% |
| 1 | 4 x 128 | -20% to -41% |
| 4 | 4 x 128 | -29% to -42% |

With the L0, windows run within 0.9% of ideal 64-bit fetch (a prefix fused with
every instruction that needs one, at any alignment) on all four kernels at
2 x 256 and 4 x 128. RTL parity: exact instruction counts; cycles within 0.8%
at 2 x 256 and 4 x 128 on 1 slice, and within 0.4% at 4 x 128 and 8 x 64 per
slice on 4 slices.
FPGA logic depth (Beacon) stays at 14 levels on a 1-slice core and falls from
17 to 14 on a 4-slice core; area +5.4% LUTs and +3.8% flip-flops on 1 slice,
+4.5% and +1.9% on 4.

Per-warp state grows by 4 x (log2(R) - 5) bits, 12 at 256 registers. Register numbers widen from 6 to 8 bits through
the pipeline. The scoreboard keeps a busy bit per register row, so it grows with
the rows: against the same Zfinx core at 32 registers and the same warps,
without the L0, 128 registers cost +5.7% LUTs and +1.9% flip-flops on 1 slice
(4 warps) and +6.0% and +2.2% on 4 slices (16 warps), with the same block RAM.
About 82% of those LUTs are the scoreboard (828 to 2,230 per slice); decode,
fetch and the instruction buffer take about 300. Without the L0 the path from
the icache response through decode to the instruction buffer sets a 4-slice
core's depth at 17 levels (14 at 32 registers); the L0's registered output
buffer cuts it.

## Compiler (LLVM)

- **Registers.** x32 to x255 are added to the GPR class (and to the Zfinx f16
  and f32 sub-register classes) and reserved unless `-riscv-vortex-max-regs`
  allows them. Inline asm and the operands of
  the divergence instructions stay in x1 to x31. With the default of 32,
  generated code matches the shipped compiler apart from register-choice noise
  in two of six kernels checked (same instruction and spill counts).
- **Registers per thread.** A warp holds its registers in one partition of the
  register file while it runs, so the count sets how many warps are resident.
  The build passes the partition size, partitions, warps and warp size
  (`-riscv-vortex-gpr-rows`, `-reg-parts`, `-num-warps`, `-warp-size`). A kernel
  declared `__launch_bounds__(threads[, blocks])` gets the most registers that
  keep that many blocks resident, as in CUDA. Everything else keeps half of each
  partition's warps resident: 64 registers at 512 rows and 16 warps per
  partition, the best budget for all four kernels measured. `REG_BUDGET`
  replaces that default. A function takes the smallest count among the kernels
  that reach it.
- **Window placement** (post-RA, after pseudo expansion; branch relaxation runs
  again after it). Each instruction's requirement per field is found by encoding
  the instruction with probe registers. Placement is exact within a block
  (dynamic programming over the window states); across blocks a forward dataflow
  fixes entry states, and a block with one successor prefers to end in the state
  its successor wants, which moves loop-entry switches into the preheader. A
  final check replays every block.
- **One-shot prefixes** (on by default, `-riscv-vortex-rwin-prefix`). Where a
  `vx_rpfx` on one instruction is cheaper than switching the warp's windows and
  back, the pass uses it. Both fuse, so the choice only saves code bytes.
- **Reordering** (post-RA, in the same pass; off by default,
  `-riscv-vortex-rwin-reorder`). Within a region between calls, divergence
  instructions and other zero-window points, a list scheduler takes the earliest
  ready instruction the current windows already satisfy, so a phase whose
  operands span several blocks switches once per block, not once per element.
  With fused switches that saves little, and it pulls apart the independent
  instructions that hide a dependency chain's latency: with 8 dispatch credits,
  on `rp_bigmul` at 2 warps x 256 registers it cost 18% against ideal 64-bit
  fetch, and with prefixes and no reordering windows ran 2.7% faster than ideal
  64-bit fetch on geometric mean over the four kernels (within 0.9% on each at
  the default 4).
- **Level-order scheduling** (pre-RA). Unrolled code holds many independent
  copies of one computation; scheduling one step of every copy before the next
  keeps each field in one block across a phase. It yields when the register file
  is three quarters full. It also cuts spills in register-rich code under any
  encoding (on the epilogue, 65% fewer instructions than LLVM's default
  schedule), so the 64-bit comparison uses it too.
- **Allocation.** Plain low-first. Block-choosing allocation orders and hints
  were tried (`-riscv-vortex-window-hints`) and never helped: on the epilogue
  they doubled the window switches.

## Evaluation

SimX, one core, 4 threads per warp, issue width 1, 16 KB I-cache, measured
before the fetch L0 and line fusion (their sections give the current
numbers). Equal register-file bytes at 1,024 rows, twice the 512 per slice the
fetch L0 section uses: F (32 x + 32 f) and 64 registers run 16 warps, 128
registers 8 warps, 256 registers 4 warps. Each kernel exposes the tile it holds
in registers (`rp_softmax` CHUNK, `rp_epilogue` CHUNK, `rp_fft` RADIX); every
model is reported at its best tile.

| Kernel | What lives in registers |
|---|---|
| `rp_softmax` | FlashAttention-style online softmax: a chunk of a score row, the running max and sum, unnormalized P; the output row (as tensor memory holds it) is rescaled per chunk, so larger chunks rescale less |
| `rp_epilogue` | GEMM epilogue on a 128-column accumulator row: bias, GELU, row absmax, int8 quantization; a row held in registers takes one pass instead of two |
| `rp_fft` | batched 4096-point FFT, one transform per thread, interleaved batch; a larger radix means fewer passes over memory |

The 64-bit encodings are modelled with a one-instruction prefix (`vx_rpfx`,
study only) fetched together with its instruction: "mixed 32/64-bit" prefixes
only instructions that name a register above x31, "all 64-bit" prefixes every
instruction (`-riscv-vortex-rwin-mode=1/2`). Code layout and I-cache behaviour
are therefore real.

### Speedup over F's best

Windows use the fused fetch the RTL implements (an 8-byte fetch word: a
`vx_rwin` in the first word fuses with the second). "Unfused" and "line fused"
(a `vx_rwin` fuses with the next word anywhere in the 64-byte line) bound it.

| Registers (warps) | Model | Softmax | Epilogue | FFT | Raycast |
|---|---|---|---|---|---|
| 64 (16) | windows | 1.082 | **1.228** | 1.008 | 0.958 |
| | windows, unfused | 1.083 | 1.227 | 0.941 | 0.953 |
| | windows, line fused | 1.082 | 1.227 | 1.007 | 0.958 |
| | mixed 32/64-bit | 1.075 | 1.226 | 1.007 | 0.958 |
| 128 (8) | windows | **1.087** | 1.203 | 1.010 | 0.794 |
| | mixed 32/64-bit | 1.086 | 1.198 | 1.009 | 0.810 |
| | all 64-bit | 1.085 | 1.195 | 1.010 | 0.794 |
| 256 (4) | every model | 0.91 to 0.93 | 0.90 to 0.96 | 0.72 to 0.81 | not run |
| 32 (32) | Zfinx without windows | 0.994 | 1.026 | 0.957 | not run |

### Instruction bytes relative to windows (same budget)

| Registers | Model | Fetched bytes | Code (text) |
|---|---|---|---|
| 64 | mixed 32/64-bit | +3% to +11% | +5% to +11% |
| 128 | mixed 32/64-bit | +8% to +35% | +8% to +36% |
| 128 | all 64-bit | +33% to +74% | +37% to +74% |

With an 8 KB I-cache, all-64-bit softmax loses 4.9% of its cycles to misses;
windows and the mixed encoding lose under 0.5%. The epilogue streams more code
than either cache holds and FFT fits in both, so neither changes.

### Findings

1. More registers pay up to 128 per thread: up to 1.23 times F at equal
   register-file bytes. At 256, four warps cannot hide latency under any
   encoding; the latency-bound raycast already loses at 128.
2. With fused fetch, windows match the 64-bit encodings within 1% on softmax,
   epilogue and FFT at 64 and 128 registers, from 8% to 74% fewer fetched bytes
   and 5% to 74% less code.
3. Irregular code (raycast) needs branchless selects. Its ray-box test used
   `std::min`/`std::max` on floats, which compiled to a divergent split/join
   around one move; windows are zero at split and join, so each select cost
   about four `vx_rwin` (2.6 M for 5.6 M instructions) and windows trailed the
   64-bit encodings by 3.6%. Under Zfinx an f32 select is an integer select, so
   the compiler now uses Zicond for it, and the test uses `fminf`/`fmaxf` (one
   `fmin.s`/`fmax.s` under F too). Windows and the mixed encoding then tie
   (5,435,069 and 5,433,910 cycles); 71% of the remaining 0.83 M `vx_rwin`
   fuse. Both run at 0.958 times F: raycast gains nothing from 64 registers
   (same instruction count as F) and loses SIMT utilization (63% against 67%),
   not yet explained. At 128 registers raycast loses to occupancy (8 warps, same
   code as at 64) under every encoding: 0.79 to 0.81 times F.
4. Fusing about half the `vx_rwin` (8-byte word) gives the same cycles as fusing
   almost all of them on the three phase-structured kernels.
5. The compiler matters more than the encoding: level-order scheduling is worth
   up to 30% on the epilogue under every encoding; block-choosing allocation
   hints never helped and are off.

### RTL

Implemented in `hw/rtl` (decode, fetch, warp scheduler): Zfinx as one register
type, windows applied as each field is extracted (in parallel with opcode
decode), `vx_rwin` consumed in decode with its instruction-buffer slot
released, and fusion with the next word of the line in the fetch L0. The scoreboard, register file
and operand collector take the wider register numbers unchanged; the register
file grows with the register count (dynamic warp allocation is not merged here).

- **Regression suite** (SimX, Zfinx with windows at 64 registers): 68 of 81
  pass; F passes all 81. The rest are the 12 TCU tests and `ldst_matrix`
  (inline asm pinned to f registers; the implicit block at x32 must also move),
  which are out of scope here: the tensor path
  of interest keeps its operands in TMEM. `ldst_wide` and `zfhmin` (as
  Zhinxmin) pass in SimX and rtlsim. Two bugs found and fixed: mask-changing instructions were
  not scheduling boundaries (`diverge` miscompiled under level-order
  scheduling), and the packed loads let their destination alias the base
  address, which Zfinx permits.
- **Correctness and parity.** The `rwin` test and the Zfinx `rp_softmax`,
  `rp_epilogue` and `rp_fft` pass in rtlsim, with the same instruction counts as
  SimX and cycles within 0.0002% to 2.3%.
- **Cost** (Beacon, ASAP7, core DUT at 8 warps, against master, 64 registers so
  the register file matches F's 32 x + 32 f): Fmax 1,052 MHz and the deepest path
  (30 stages) unchanged, no register deeper, cells +0.01%, flip-flops +98 (12
  window bits per warp). Applying the windows after the opcode decode instead
  made the instruction-buffer inputs 6 to 10 stages deeper.
- **At equal register-file capacity** (against F at 8 warps x 64 registers):
  4 warps x 128 registers has 6.1% fewer cells and 15% fewer flip-flops, and
  2 warps x 256 registers 8.5% and 20% fewer, with the depth unchanged; per-warp
  state shrinks with the warp count and the scoreboard (one bit per register per
  warp) stays the same size. Keeping 8 warps at 256 registers (four times the
  register state) costs 6.2% cells, mostly that scoreboard; the scoreboard only
  needs a new design with dynamic warp allocation, where every warp slot must
  cover the largest register count.

### Limits

- Four kernels, one core configuration, SimX timing (RTL parity on small runs).
- The fetch-energy advantage depends on the I-cache: from 0% to 10% if each
  access reads a whole line, to 8% to 74% if it reads only the instruction's
  bytes. The characterized 28 nm macros do not cover a 16 KB I-cache.
- The 64-bit models give the wider encoding only its register reach, not
  predication or 32-bit immediates.
- The TMEM FlashAttention kernel is not included: its register-group TMEM loads
  are inline asm pinned to f registers and need compiler intrinsics before
  windows can place them.
- 256-register runs of the 64-bit models on the epilogue and FFT used LLVM's
  default scheduler.

## Plan

1. Rebase on dynamic warp allocation, so a kernel's register count sets its
   warps; a tag-based scoreboard for 256 registers.
2. TMEM intrinsics with register-group operands, then the TMEM FlashAttention
   kernel.
3. Write-up.
