# sgemmx_nosmem: SIMT baseline GEMM without shared memory

FP32 C = alpha * A * B + beta * C on the SIMT cores. It is the generated,
pipelined `sgemmx` of pull request #633 without its shared-memory pipeline:
the register tiling and the generated main loop are kept (each thread a
4 x 4 tile of C; 16 accumulators and two buffers of 4 + 4 fragments in fixed
FP registers, bank-aware; the next k's fragment loads issued between this k's
FMAs; the last iteration peeled), but the fragments
come straight from global memory through the L1. The host stores A K-major
(`At[k][m]`, before the launch), so A's fragment loads like B's: contiguous
per lane group, one pointer add per k. No barrier, no shared memory.

`gen_tile.py` generates the tiling and the main loop for the build's
configuration (`sgemmx_nosmem_tile.h`); knobs come in `CONFIGS` and every
knob left unset takes the default below:

| knob | default |
|---|---|
| `WARPS`, `WARPS_M` | the most warps, from 4 up to 8, that leave room for a second CTA; the squarest CTA tile |
| `UK` | 8 k steps per loop iteration (even) |
| `LM` | lane rows per warp: 8 at 32 threads, else 2^(log2(threads)/2) |
| `QUAD` | with `VX_CFG_EXT_LDST_WIDE_ENABLE`: quad fragment loads at 8 and 32 threads, scalar loads otherwise (the faster form at each thread count) |
| `GEN=0` | the same loop in C++ (compiler-allocated registers), for any `TYPE` |

- Host options: `-n size` (M = N = K), `-M -N -K` (override one), `-a alpha`,
  `-b beta`. Matrices are zero-padded to whole CTA tiles and UK steps.
- Check: 6 ULP against a CPU loop (the `sgemmx` check).

```bash
CONFIGS="-DVX_CFG_NUM_THREADS=16 -DVX_CFG_EXT_DXA_ENABLE" \
  ./ci/blackbox.sh --driver=simx --app=sgemmx_nosmem --args="-M128 -N128 -K256" --perf=7
```

The kernel, host and generator are adapted from that `sgemmx` (not on this
branch's `tests/regression/sgemmx`, which is the earlier version); see
[../gemm_baselines/README.md](../gemm_baselines/README.md) for the
configurations, the expected cycles and a note on the duplication.
