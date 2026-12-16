# sgemm_tcu_x_sp: 2:4 sparse WMMA baseline GEMM

The 2:4 structured-sparse twin of [sgemm_tcu_x](../sgemm_tcu_x/README.md):
the same one-warp, one-tile, one-accumulator loop with fragments straight from
global memory, on the sparse WMMA. A is pruned 2:4 and stored compressed (K/2
per row); per K tile the warp loads the compressed A fragment, then that tile's
metadata (one `load_sp_metadata`), then the B fragment, and issues one sparse
WMMA. The host (data, pruning, compression, metadata packing and the
bit-exact check) is the `sgemm_tcu_sp` host.

- Data types: `ITYPE` / `OTYPE` in `CONFIGS` (default `fp16` -> `fp32`);
  checked: `fp16`, `bf16`, `tf32`, `fp8`. Needs `-DVX_CFG_TCU_SPARSE_ENABLE`
  (the Makefile adds it).
- Host options: `-m M -n N -k K`, as `sgemm_tcu_sp`.

```bash
CONFIGS="-DVX_CFG_NUM_THREADS=16 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DITYPE=bf16 -DOTYPE=fp32" \
  ./ci/blackbox.sh --driver=simx --app=sgemm_tcu_x_sp --args="-m128 -n128 -k256" --perf=7
```

The configurations and expected cycles are in
[../gemm_baselines/README.md](../gemm_baselines/README.md).
