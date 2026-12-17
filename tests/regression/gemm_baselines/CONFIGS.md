# Evaluation configurations

How to run the evaluation sweeps of [`run.sh`](run.sh) so that everyone gets
the same cycles: the memory configurations, the core configurations, the
kernels with their options, and one command per sweep with its expected
cycles.

## Three memory configurations

`MEM` selects one; `run.sh` appends its settings to every `CONFIGS`. The core
(threads, warps, issue width, tensor core, DXA, local memory) is the same in
all three.

- **`default`**: the platform's reference configuration, untouched (no
  settings added).
- **`h1sm`**: one H100 SM's share of DRAM (3.35 TB/s / 132 SMs = 12.8
  B/cycle at 1980 MHz), no L2, L1 size and banking and latencies from
  [`profiles/h100.json`](../../../profiles/h100.json).
- **`l2share`**: one SM fed from its share of the H100 L2 (4,096 B/cycle / 132
  ≈ 31 B/cycle, 273-cycle L2 hit, from `profiles/h100.json`), with the same L1
  as `h1sm`, because these GEMMs' re-reads would hit a large L2.

Evidence for `l2share`: with the profile's 50 MB L2 enabled on one core, 83–90 %
of the r64 GEMMs' L1 misses hit in the L2 and the DRAM reads equal the
compulsory traffic, so a core running these kernels sees L2 rather than DRAM
bandwidth and latency.

## Settings

Values marked *derived* are computed by `ci/gen_config.py` from the others;
the rest are set by `MEM`.

| setting | `default` | `l2share` | `h1sm` |
|---|---|---|---|
| L2 (`VX_CFG_L2_ENABLE`) | off | off | off |
| L1 size (`VX_CFG_DCACHE_SIZE`) | 16 KB | 256 KB | 256 KB |
| L1 banks (`VX_CFG_DCACHE_NUM_BANKS`) | 1 (derived) | 4 | 4 |
| L1 line | 64 B | 64 B | 64 B |
| L1 link latency (`VX_CFG_L1_LINK_LATENCY`) | 0 | 2 | 2 |
| L1 MSHRs per bank (`VX_CFG_DCACHE_MSHR_SIZE`) | 16 (derived) | **32** (set) | 32 (derived) |
| memory (`VX_CFG_PLATFORM_MEMORY_TYPE`, `_NUM_BANKS`) | HBM2, 2 channels | HBM3, 2 channels | HBM3, 2 channels |
| core clock (`VX_CFG_PLATFORM_CLOCK_RATE`) | 400 MHz | 1980 MHz | 1980 MHz |
| data rate (`VX_CFG_PLATFORM_MEMORY_DATA_RATE`) | 800 MT/s | 1920 MT/s | 793 MT/s |
| nominal bandwidth (2 x 16 B x data rate / clock) | 64 B/cycle | 31.0 B/cycle | 12.8 B/cycle |
| `VX_CFG_PLATFORM_MEMORY_PEAK_BW` | 460,000 MB/s | 61,440 MB/s | 25,379 MB/s |
| added memory latency (`VX_CFG_PLATFORM_MEMORY_LATENCY`) | 0 | 126 | 490 |
| DXA requests in flight (`VX_CFG_DXA_MAX_INFLIGHT`) | 8 | 128 | 128 |
| pointer chase: L1 hit | – | 36 cycles | 32–36 cycles |
| pointer chase: miss (L1 to memory) | 89 cycles | 273 cycles | 658 cycles |
| vecadd stream at r64 | 28.4 B/cycle | 13.1 B/cycle | 6.3 B/cycle |

- **Calibration.** The two latencies were set so that a dependent-load pointer
  chase (256 loads, 128-byte stride, `(cycles(2N) - cycles(N)) / N`) gives the
  profile's reference: 273 cycles (L2 hit) for `l2share`, 658.7 (DRAM) for
  `h1sm`; L1 link 2 gives the profile's ~35-cycle L1 hit. The added latency is
  in core cycles but the DRAM timings are in ns, so it is calibrated per clock
  and data rate, not copied.
- **MSHR 32 in `l2share`** (hand-set). The derived value is 16 per bank,
  which keeps 4 x 16 x 64 B = 4 KB of misses in flight; over a ~273-cycle
  round trip that is 15 B/cycle, half the 31 B/cycle the memory delivers. By
  Little's law 31 B/cycle x 273 cycles = 8.5 KB needs 32 per bank (8 KB).
  `h1sm` derives 32 by itself (12.8 B/cycle x 658 cycles = 8.4 KB).
- **DXA_MAX_INFLIGHT 128** (both): the default 8 line requests per DXA worker
  carry 8 x 64 B per round trip, under 1 B/cycle at these latencies;
  `profiles/h100.json` sets 128.
- **Lines stay 64 B**: 128-byte L1 lines need `MEM_BLOCK_SIZE=128`, which
  fails the host checks of these kernels on this tree.
- The derived sizes depend on the core too (LSU pending limits follow the warp
  count); `CONFIGS=` in each log's build line shows the values compiled.

## Core configurations

`TCU_BASE` = `-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_SPARSE_ENABLE
-DVX_CFG_TCU_TYPE_TFR -DVX_CFG_TCU_TF32_ENABLE -DVX_CFG_TCU_INT8_ENABLE
-DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE`; `PP_HW` =
`-DVX_CFG_TCU_ASYNC_ENABLE -DVX_CFG_TCU_SWIZZLE_ENABLE
-DVX_CFG_TCU_STREAM_ENABLE -DVX_CFG_DXA_CONTEXTS=2`. One core, 32-bit.

| name | threads | warps | issue width | other |
|---|---|---|---|---|
| `e<NT>` | NT (4, 8, 16, 32) | 4 | 1 | `TCU_BASE`, FP8, wide loads, `-DPERF_ENABLE`; in `sparse-2to4` also `-DVX_CFG_DISPATCH_TCU_QUEUE_SIZE=6` |
| `p<NT>i<IW>w<NW>` | NT | NW | IW | `TCU_BASE`, `PP_HW`, FP8, wide loads, 64 KB local memory (`l17` suffix: 128 KB) |
| `r64` | 32 | 64 | 4 | `TCU_BASE`, `PP_HW`, 4 DXA cores, 64 KB local memory |
| `r64f` | 32 | 64 | 4 | `r64` + `-DVX_CFG_TCU_FEDP2K` (2K-wide dot product) |

`sgemmx_nosmem` runs without wide loads in every configuration (`run.sh`
drops `-DVX_CFG_EXT_LDST_WIDE_ENABLE` from its hardware string); the wide flag
does not change the code or cycles of the three tensor-core kernels.

## Kernels and options

| kernel | class | arguments | options |
|---|---|---|---|
| `sgemmx_nosmem` | SIMT, FP32 | `-M -N -K` | generator defaults (4 x 4 thread tile, UK 8); scalar fragment loads (no wide loads) |
| `sgemm_tcu_x` | WMMA, dense | `-m -n -k` | `-DITYPE=<tf32/bf16/fp16/fp8> -DOTYPE=fp32` |
| `sgemm_tcu_x_sp` | WMMA, 2:4 sparse A | `-m -n -k` | as `sgemm_tcu_x` |
| `sgemm_tcu_wg_pp` | WGMMA, warp-specialized ping-pong | `-m -n -k` | `PP(NRC)` below, plus the switches |

`PP(NRC)` = `-DWGMMA_NRC=<NRC> -DWGMMA_SS -DB_KMAJOR=1 -DSTAGES=4 -DKSUB=<KSUB>
-DPERSIST=1 -DSWZ=1 -DS2G=0`, KSUB 8 at 4 and 8 threads, 4 at 16 and 32.

| flag | meaning |
|---|---|
| `WGMMA_NRC` | accumulator registers per warp: 8, 16, 32 |
| `WGMMA_SS` | A and B from shared-memory descriptors |
| `B_KMAJOR=1` | B staged K-major (a TN GEMM) |
| `STAGES`, `KSUB` | shared-memory ring depth; WGMMAs per stage (K must be a multiple of STAGES x 64) |
| `PERSIST=1` | persistent CTAs |
| `SWZ` | 1 = 128-byte swizzled stages |
| `S2G=0` | epilogue with thread stores |
| `PP_SYNC=1` | synchronous WGMMA on the same schedule (default async) |
| `PP_RS=1` | with `PP_SYNC=1`, `SWZ=0` and NRC <= 16: A from registers (RS) |

## Sweeps

Use branch `perf/wgmma` of `https://github.com/vortexgpgpu/vortex`, at or
after the commit that adds this file. The expected cycles are those of the
simulator and kernels of commit d42c4c706, except `sparse-2to4`; a later commit
that changes SimX or these kernels can move them, and `run.sh --sweep` reports
exactly which cells moved. `run.sh` prints the commit it ran.

`sparse-2to4` runs the dense and the sparse kernel with one setting, a 6-entry
TCU dispatch queue (`-DVX_CFG_DISPATCH_TCU_QUEUE_SIZE=6`, added by `run.sh`; the
default is 4), and its cycles are those of the three symmetric 2:4 sparse WMMA
changes listed in `CHANGELOG.md`: at 4 and 16 threads the two half-lane
micro-ops of an accumulator issue half a macro apart, the accumulator registers
avoid the banks of A and B, and the TCU queue has its own depth. Only symmetric
sparse cells and, through the queue depth, the rest of `sparse-2to4` moved; the
other sweeps keep their cycles.

Toolchain: the expected cycles were measured with the prebuilt toolchain
**v3.0.1** (its LLVM is `vortexgpgpu/llvm` 4c836512a); see "Toolchain" below.

From the repository root, with the third-party libraries built
([docs/install_vortex.md](../../../docs/install_vortex.md)):

```bash
export TOOLDIR=$HOME/tools                 # the toolchain directory
for mem in default l2share h1sm; do
  MEM=$mem JOBS=8 tests/regression/gemm_baselines/run.sh --sweep threads-per-warp
  MEM=$mem JOBS=8 tests/regression/gemm_baselines/run.sh --sweep issue-width
  MEM=$mem JOBS=8 tests/regression/gemm_baselines/run.sh --sweep wgmma-mode
  MEM=$mem JOBS=8 tests/regression/gemm_baselines/run.sh --sweep sparse-2to4
  MEM=$mem JOBS=6 tests/regression/gemm_baselines/run.sh --sweep roofline
done
```

| sweep | cells | what | CPU time per memory configuration | wall time at `JOBS` |
|---|---:|---|---|---|
| `threads-per-warp` | 64 | `sgemmx_nosmem` fp32, `sgemm_tcu_x` tf32/bf16/fp8 on `e4`–`e32`, 128 x 128 x K, K 128–1024 | ~1 h | ~10 min at 8 |
| `issue-width` | 64 | `sgemm_tcu_wg_pp` bf16 on `p<NT>i<IW>w<4 IW>`, NT 4–32, IW 1–8, 128 x 128 x K (K 128 with `-DSTAGES=2`) | ~1.3 h | ~15 min at 8 |
| `wgmma-mode` | 33 | `sgemm_tcu_wg_pp` fp16 on `p8i4w16`, `p16i4w16`, `p32i4w16`, NRC 8/16/32: SS async, SS sync, SS sync unswizzled, RS sync (NRC 8/16), 256 x 256 x 1024 | ~1.3 h | ~15 min at 8 |
| `sparse-2to4` | 96 | `sgemm_tcu_x` and `sgemm_tcu_x_sp` tf32/bf16/fp8 on `e4`–`e32`, 128 x 128 x K | ~1.4 h | ~15 min at 8 |
| `roofline` | 6 | the four kernels on `r64` (`sgemm_tcu_wg_pp` async and `PP_SYNC=1`) and `sgemm_tcu_wg_pp` on `r64f`, 512 x 512 x 512 | ~15 min | ~3 min at 6 |

CPU time includes one SimX build (~1.5 min) per build directory; a sweep's
wall time is bounded by its slowest build directory. Each `JOBS` slot is one
single-threaded process.

**Comparing.** Each cell's cycles are compared with
[`expected_cycles.csv`](expected_cycles.csv) (`MEM=default`),
[`expected_cycles_l2share.csv`](expected_cycles_l2share.csv) or
[`expected_cycles_h1sm.csv`](expected_cycles_h1sm.csv): one line per cell with
`match` = `yes` when the cycles are equal and the host check passed. The last
line gives the count, e.g. `64 of 64 cells match expected_cycles.csv`; the
exit status is 0 only if all match. Results are in
`$BUILD_DIR/logs/<sweep>[-<mem>]/results.csv`, one log per cell beside it.
SimX is deterministic: the same commit, toolchain and flags give the same
cycles, so any difference is a real change.

**Quantities.** Speedups are cycle ratios of two cells of the same memory
configuration. FLOP = 2 x M x N x K (also for the sparse kernel). A roofline
point's arithmetic intensity is 2 x M x N x K / (64 B x (reads + writes)) from
the `PERF: memory` line; the bandwidth roof is the nominal bandwidth above.

## Toolchain

- Prebuilt toolchain v3.0.1 (LLVM, `libcrt32`, `libc32`, `riscv32` GNU
  toolchain), installed with `TOOLCHAIN_REV=v3.0.1 ./ci/toolchain_install.sh
  --llvm --libcrt32 --libc32 --riscv32` from a configured build directory.
  The repository's `VERSION` pins v3.0.8, whose LLVM (a0df07abb) compiles
  these kernels to different code: all 34 kernel builds compared
  (`sgemmx_nosmem`, `sgemm_tcu_x`, `sgemm_tcu_wg_pp`) differ. For example
  `sgemm_tcu_x` tf32 on `e4` at 128 x 128 x 128 takes 705,539 cycles instead
  of 711,792, and `sgemmx_nosmem` on `r64` 1,819,002 instead of 1,821,051
  (both pass their host checks), so with v3.0.8 the cycles do not match the
  CSVs.
- A 32-bit build: `run.sh` configures each build directory with
  `configure --xlen=32 --tooldir=$TOOLDIR`.
- The third-party libraries (`softfloat`, `ramulator`) built as for any SimX
  build; Python 3 for `ci/gen_config.py`.
