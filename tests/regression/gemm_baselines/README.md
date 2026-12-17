# Baseline GEMM kernels: SIMT, WMMA, WGMMA

One baseline GEMM per kind of compute unit, for comparing a SIMT core, the
warp-level tensor core (dense and 2:4 sparse) and the warpgroup tensor core
on the same SimX configuration. `run.sh` builds SimX, runs all four and prints
cycles, FLOP/cycle and the host check of each. [CONFIGS.md](CONFIGS.md) gives
the evaluation configurations and the command for each sweep.

| kernel | class | why it is the baseline of its class |
|---|---|---|
| [`sgemmx_nosmem`](../sgemmx_nosmem/README.md) | SIMT, FP32 | generated 4x4 register tiling (fixed, bank-aware FP registers, double-buffered fragments) loaded straight from global memory; on one core it is faster than `sgemmx`, with or without a shared-memory stage |
| [`sgemm_tcu_x`](../sgemm_tcu_x/README.md) | WMMA, dense | the plain WMMA pattern of `sgemm_tcu` (one warp, one tile, one accumulator, fragments from global memory, lane offsets hoisted), so it measures the tensor core rather than kernel tricks |
| [`sgemm_tcu_x_sp`](../sgemm_tcu_x_sp/README.md) | WMMA, 2:4 sparse | the same loop as `sgemm_tcu_x` with compressed A and one metadata load per K tile, so dense vs sparse differs only by the sparsity |
| [`sgemm_tcu_wg_pp`](../sgemm_tcu_wg_pp) | WGMMA | the in-tree warp-specialized ping-pong kernel (DXA producer warpgroup, two consumer warpgroups with async WGMMA, 4-stage shared-memory ring), the fastest of the tree's WGMMA GEMMs at r64; `PP_SYNC=1` / `PP_RS=1` (off by default) switch it to synchronous WGMMA and to A from registers |

## Build and run

Prerequisites as for any build ([docs/install_vortex.md](../../../docs/install_vortex.md)):
the toolchain and the built third-party libraries. From the repository root:

```bash
# all four kernels at both configurations; or: run.sh r64 | run.sh small [kernel...]
TOOLDIR=$HOME/tools tests/regression/gemm_baselines/run.sh
```

`run.sh` configures one 32-bit build directory per configuration under
`BUILD_DIR` (default `<repo>/build-gemm-baselines`), runs each kernel with
`ci/blackbox.sh --driver=simx --perf=7` (which rebuilds SimX when `CONFIGS`
changes), prints the commit, cycles, FLOP/cycle and host check of each, and
keeps the logs in `$BUILD_DIR/logs`. It takes a few minutes. One kernel by
hand, from a configured build directory (`../configure --xlen=32 --tooldir=...`):

```bash
CONFIGS="<hardware string> -DITYPE=fp16 -DOTYPE=fp32" \
  ./ci/blackbox.sh --driver=simx --app=sgemm_tcu_x --args="-m512 -n512 -k512" --perf=7
```

The kernel arguments are `-m M -n N -k K` for the three tensor-core kernels and
`-M M -N N -K K` (or `-n size`) for `sgemmx_nosmem`. `sgemm_tcu_wg_pp` runs with
`CONFIGS += -DITYPE=fp16 -DOTYPE=fp32 -DWGMMA_NRC=32 -DWGMMA_SS -DB_KMAJOR=1
-DSTAGES=4 -DKSUB=4 -DPERSIST=1 -DSWZ=1 -DS2G=0` (swizzled, K-major B, 4 stages
of 4 WGMMA K steps, persistent CTAs); with `STAGES=4` it needs K to be a
multiple of 4 x 64. `sgemmx_nosmem` and the WMMA kernels take their defaults.

## Hardware settings

One core, 32-bit, the tensor core with the TFR datapath (sparse, TF32, INT8,
WGMMA), the DXA, and the tensor-core features `sgemm_tcu_wg_pp` uses (async
WGMMA, 128-byte swizzle, streaming tile buffers, 2 DXA contexts), 64 KB local
memory. `-DVX_CFG_EXT_DXA_ENABLE` is required: SimX on this base does not
compile without it. The extra features do not change the cycles of the other
three kernels (checked at both configurations). `sgemmx_nosmem` runs without
wide loads (`run.sh` drops `-DVX_CFG_EXT_LDST_WIDE_ENABLE` for it): its scalar
fragment loads are the faster form at r64.

- **r64** (512 x 512 x 512): 32 threads, 64 warps, issue width 4, 4 DXA cores.

  ```
  -DVX_CFG_NUM_THREADS=32 -DVX_CFG_NUM_WARPS=64 -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_NUM_CORES=1 -DVX_CFG_NUM_DXA_CORES=4
  -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_SPARSE_ENABLE -DVX_CFG_TCU_TYPE_TFR -DVX_CFG_TCU_TF32_ENABLE -DVX_CFG_TCU_INT8_ENABLE
  -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_TCU_ASYNC_ENABLE -DVX_CFG_TCU_SWIZZLE_ENABLE
  -DVX_CFG_TCU_STREAM_ENABLE -DVX_CFG_DXA_CONTEXTS=2 -DVX_CFG_LMEM_LOG_SIZE=16
  ```

- **small** (128 x 128 x 256): 16 threads, 4 warps, issue width 1, wide loads,
  FP8. A quick configuration; `sgemm_tcu_wg_pp` runs there with one-warp
  warpgroups, which is not its intended operating point.

  ```
  -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=4 -DVX_CFG_ISSUE_WIDTH=1 -DVX_CFG_NUM_CORES=1 -DVX_CFG_TCU_FP8_ENABLE
  -DVX_CFG_EXT_LDST_WIDE_ENABLE -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_SPARSE_ENABLE -DVX_CFG_TCU_TYPE_TFR
  -DVX_CFG_TCU_TF32_ENABLE -DVX_CFG_TCU_INT8_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE
  -DVX_CFG_TCU_ASYNC_ENABLE -DVX_CFG_TCU_SWIZZLE_ENABLE -DVX_CFG_TCU_STREAM_ENABLE -DVX_CFG_DXA_CONTEXTS=2
  -DVX_CFG_LMEM_LOG_SIZE=16
  ```

## Expected results

Measured on commit d42c4c706 with toolchain v3.0.1, the hardware strings
above, the kernel options of `run.sh` and `--perf=7`: SimX cycles of the whole
launch; FLOP = 2 x M x N x K (also for the sparse kernel); every row passed its
host check. The `sgemm_tcu_x_sp` rows of the small configuration (16 threads:
the symmetric 2:4 layout) were measured again after the symmetric sparse WMMA
changes (issue order, accumulator banks; see `CHANGELOG.md`); the other rows
did not move. SimX is deterministic, so the same commit and flags give the same
cycles.

| configuration | kernel | type | M x N x K | cycles | instructions | FLOP/cycle |
|---|---|---|---|---:|---:|---:|
| r64 | `sgemmx_nosmem` | fp32 | 512 x 512 x 512 | 1,821,051 | 6,905,088 | 147.4 |
| r64 | `sgemm_tcu_x` | fp16 | 512 x 512 x 512 | 830,274 | 969,984 | 323.3 |
| r64 | `sgemm_tcu_x_sp` | fp16 | 512 x 512 x 512 | 734,452 | 729,344 | 365.5 |
| r64 | `sgemm_tcu_wg_pp` | fp16 | 512 x 512 x 512 | 284,951 | 265,578 | 942.0 |
| small | `sgemmx_nosmem` | fp32 | 128 x 128 x 256 | 600,036 | 435,088 | 14.0 |
| small | `sgemm_tcu_x` | fp16 | 128 x 128 x 256 | 120,699 | 84,496 | 69.5 |
| small | `sgemm_tcu_x_sp` | fp16 | 128 x 128 x 256 | 142,715 | 89,232 | 58.8 |
| small | `sgemm_tcu_wg_pp` | fp16 | 128 x 128 x 256 | 64,887 | 20,325 | 129.3 |

At 16 threads (small) the 2:4 sparse WMMA kernel is slower than the dense one;
at 32 threads (r64) it is faster. Other data types (both configurations; FP8
only at small, which enables it), all passing their host checks:

| configuration | kernel | type | cycles | FLOP/cycle |
|---|---|---|---:|---:|
| r64 | `sgemm_tcu_x` | bf16 | 830,274 | 323.3 |
| r64 | `sgemm_tcu_x` | tf32 | 1,711,429 | 156.8 |
| r64 | `sgemm_tcu_x_sp` | bf16 | 734,452 | 365.5 |
| r64 | `sgemm_tcu_x_sp` | tf32 | 1,514,309 | 177.3 |
| small | `sgemm_tcu_x` | bf16 | 120,699 | 69.5 |
| small | `sgemm_tcu_x` | tf32 | 213,274 | 39.3 |
| small | `sgemm_tcu_x` | fp8 | 64,181 | 130.7 |
| small | `sgemm_tcu_x_sp` | bf16 | 142,715 | 58.8 |
| small | `sgemm_tcu_x_sp` | tf32 | 266,368 | 31.5 |
| small | `sgemm_tcu_x_sp` | fp8 | 77,146 | 108.7 |

## Evaluation sweeps

`run.sh --sweep <name>` runs the cells of one sweep listed in
[`expected_cycles.csv`](expected_cycles.csv) (configuration, kernel, type,
kernel options, M x N x K, cycles): one build directory per configuration,
kernel, type and options, `JOBS` of them at a time, each cell's cycles compared
with the CSV. `DRY_RUN=1` prints every command instead. `MEM=l2share` or
`MEM=h1sm` adds a memory configuration to every cell and compares with
`expected_cycles_l2share.csv` or `expected_cycles_h1sm.csv`; see
[CONFIGS.md](CONFIGS.md). The cycles are those of the simulator and kernels of
commit d42c4c706 with toolchain v3.0.1, except the `sparse-2to4` cells, which
are those of the symmetric sparse WMMA changes in `CHANGELOG.md` with a 6-entry
TCU dispatch queue (see below).

```bash
JOBS=8 TOOLDIR=$HOME/tools tests/regression/gemm_baselines/run.sh --sweep issue-width
```

Every cell is one launch, from its build directory:

```bash
CONFIGS="<hardware> -DITYPE=<type> -DOTYPE=fp32 <options>" \
  ./ci/blackbox.sh --driver=simx --app=<kernel> --args="-m<M> -n<N> -k<K>" --perf=7
# sgemmx_nosmem: CONFIGS="<hardware>" and --args="-M<M> -N<N> -K<K>"
```

Hardware, with `TCU_BASE` = `-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_SPARSE_ENABLE
-DVX_CFG_TCU_TYPE_TFR -DVX_CFG_TCU_TF32_ENABLE -DVX_CFG_TCU_INT8_ENABLE
-DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE` and `PP_HW` =
`-DVX_CFG_TCU_ASYNC_ENABLE -DVX_CFG_TCU_SWIZZLE_ENABLE -DVX_CFG_TCU_STREAM_ENABLE
-DVX_CFG_DXA_CONTEXTS=2`:

- `e<NT>`: `-DVX_CFG_NUM_THREADS=<NT> -DVX_CFG_NUM_CORES=1 -DVX_CFG_NUM_WARPS=4
  -DVX_CFG_ISSUE_WIDTH=1 $TCU_BASE -DVX_CFG_TCU_FP8_ENABLE -DVX_CFG_EXT_LDST_WIDE_ENABLE -DPERF_ENABLE`
  (`sgemmx_nosmem` without `-DVX_CFG_EXT_LDST_WIDE_ENABLE`)
- `p<NT>i<IW>w<NW>`: `-DVX_CFG_NUM_THREADS=<NT> -DVX_CFG_NUM_WARPS=<NW>
  -DVX_CFG_ISSUE_WIDTH=<IW> -DVX_CFG_NUM_CORES=1 -DVX_CFG_TCU_FP8_ENABLE
  -DVX_CFG_EXT_LDST_WIDE_ENABLE $TCU_BASE $PP_HW -DVX_CFG_LMEM_LOG_SIZE=16`;
  suffix `l17`: `-DVX_CFG_LMEM_LOG_SIZE=17` (32 threads at issue width 8,
  whose 96 KB stage ring does not fit in 64 KB)
- `r64` as above; `r64f`: r64 plus `-DVX_CFG_TCU_FEDP2K`

`sgemm_tcu_wg_pp` options: `PP(NRC)` = `-DWGMMA_NRC=<NRC> -DWGMMA_SS -DB_KMAJOR=1
-DSTAGES=4 -DKSUB=<KSUB> -DPERSIST=1 -DSWZ=1 -DS2G=0`, KSUB = 8 at 4 and 8
threads, 4 at 16 and 32 (one 128-byte stage row = 64 16-bit elements of K).

| sweep | hardware | kernel: types | options | M x N x K | cells |
|---|---|---|---|---|---:|
| `threads-per-warp` | `e4` `e8` `e16` `e32` | `sgemmx_nosmem`: fp32; `sgemm_tcu_x`: tf32 bf16 fp8 | | 128 x 128 x 128, 256, 512, 1024 | 64 |
| `issue-width` | `p<NT>i<IW>w<4 IW>`, NT 4 8 16 32, IW 1 2 4 8 | `sgemm_tcu_wg_pp`: bf16 | `PP(32)`; K 128 with `-DSTAGES=2` | 128 x 128 x 128, 256, 512, 1024 | 64 |
| `wgmma-mode` | `p8i4w16` `p16i4w16` `p32i4w16` | `sgemm_tcu_wg_pp`: fp16 | NRC 8 16 32: `PP(NRC)` (SS, async); `+ -DPP_SYNC=1` (SS, sync); same with `-DSWZ=0` (SS, sync, no swizzle); `-DSWZ=0 ... -DPP_SYNC=1 -DPP_RS=1` (RS, sync; NRC 8 16) | 256 x 256 x 1024 | 33 |
| `sparse-2to4` | `e4` `e8` `e16` `e32`, each with `-DVX_CFG_DISPATCH_TCU_QUEUE_SIZE=6` | `sgemm_tcu_x`, `sgemm_tcu_x_sp`: tf32 bf16 fp8 | | 128 x 128 x 128, 256, 512, 1024 | 96 |
| `roofline` | `r64`; `r64f` | `sgemmx_nosmem`: fp32; `sgemm_tcu_x`, `sgemm_tcu_x_sp`, `sgemm_tcu_wg_pp` (async; `-DPP_SYNC=1`): fp16; on `r64f`: `sgemm_tcu_wg_pp` (async) | as `run.sh r64` | 512 x 512 x 512 | 6 |

- `sparse-2to4` runs both kernels with a 6-entry TCU dispatch queue
  (`run.sh` adds `-DVX_CFG_DISPATCH_TCU_QUEUE_SIZE=6` to every cell of the
  sweep; the default depth is 4). Three changes to symmetric 2:4 sparse WMMA
  (4 and 16 threads) set these cells: the two half-lane micro-ops of an
  accumulator issue half a macro apart, the accumulator registers avoid the
  banks of A and B, and the TCU queue depth is its own knob. Of the expected
  cycles, only the symmetric sparse cells (this sweep's 4- and 16-thread
  `sgemm_tcu_x_sp` cells and the small configuration's `sgemm_tcu_x_sp` rows)
  and, through the queue depth, the rest of this sweep moved.
- `issue-width` uses 4 x IW warps: a `sgemm_tcu_wg_pp` CTA is three
  warpgroups of IW warps, and 3 x IW warps give the same cycles. K = 128 needs
  `STAGES=2` because K must be a multiple of STAGES x 64.
- Async WGMMA is SS only; RS needs NRC <= 16.
- Quantities derived from the cycles: speedups are cycle ratios, MAC/cycle per
  thread is M x N x K / cycles / (IW x NT), and a roofline point's
  arithmetic intensity is 2 x M x N x K / (64 B x (memory reads + writes)) from
  the `PERF: memory` line.

## Notes

- `sgemmx_nosmem` copies code from the generated, pipelined `sgemmx` of pull
  request #633 (kernel structure, host, and `gen_tile.py`'s tiling rule and
  register allocation), which is not merged into this branch. Once that pull
  request merges, the shared parts exist twice.
- These directories are intentionally not in `tests/regression/Makefile` or any
  CI list: they are reference kernels to run by hand with `run.sh`.
- `sgemm_tcu_x` checks `tf32` results with a 1 % relative bound instead of the
  10-ULP bound of `sgemm_tcu` (see its README); the sparse kernel and the
  other types keep their hosts' checks.
