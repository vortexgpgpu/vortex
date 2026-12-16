# Baseline GEMM kernels: SIMT, WMMA, WGMMA

One baseline GEMM per kind of compute unit, for comparing a SIMT core, the
warp-level tensor core (dense and 2:4 sparse) and the warpgroup tensor core
on the same SimX configuration. `run.sh` builds SimX, runs all four and prints
cycles, FLOP/cycle and the host check of each.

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
three kernels (checked at both configurations).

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

Measured on commit a77a8dc18 (this branch's base) with the hardware strings
above, the kernel options of `run.sh` and `--perf=7`: SimX cycles of the whole
launch; FLOP = 2 x M x N x K (also for the sparse kernel); every row passed its
host check. SimX is deterministic, so the same commit and flags give the same
cycles.

| configuration | kernel | type | M x N x K | cycles | instructions | FLOP/cycle |
|---|---|---|---|---:|---:|---:|
| r64 | `sgemmx_nosmem` | fp32 | 512 x 512 x 512 | 1,821,051 | 6,905,088 | 147.4 |
| r64 | `sgemm_tcu_x` | fp16 | 512 x 512 x 512 | 830,274 | 969,984 | 323.3 |
| r64 | `sgemm_tcu_x_sp` | fp16 | 512 x 512 x 512 | 734,452 | 729,344 | 365.5 |
| r64 | `sgemm_tcu_wg_pp` | fp16 | 512 x 512 x 512 | 284,951 | 265,578 | 942.0 |
| small | `sgemmx_nosmem` | fp32 | 128 x 128 x 256 | 600,036 | 435,088 | 14.0 |
| small | `sgemm_tcu_x` | fp16 | 128 x 128 x 256 | 120,699 | 84,496 | 69.5 |
| small | `sgemm_tcu_x_sp` | fp16 | 128 x 128 x 256 | 179,721 | 89,232 | 46.7 |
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
| small | `sgemm_tcu_x_sp` | bf16 | 179,721 | 46.7 |
| small | `sgemm_tcu_x_sp` | tf32 | 339,664 | 24.7 |
| small | `sgemm_tcu_x_sp` | fp8 | 93,245 | 90.0 |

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
