# sgemm_tcu_x: dense WMMA baseline GEMM

C = A x B on the tensor core with warp-level WMMA. Each CTA is one warp that
computes one `tileM x tileN` tile of C: per K tile it loads the A fragment
(row-major A) and the B fragment (B stored column-major) straight from global
memory and issues one WMMA into its single accumulator; the lane offsets of
the fragments are computed once, outside the K loop. There is no shared
memory and no software pipelining. This is the structure of `sgemm_tcu`.

- Data types: `ITYPE` / `OTYPE` in `CONFIGS`, as for `sgemm_tcu` (default
  `fp16` -> `fp32`); checked: `fp16`, `bf16`, `tf32`, `fp8`.
- Host options: `-m M -n N -k K` (multiples of the WMMA tile), `-r repeat`,
  `-z` (bf8 zero pairs), `-u` (fp16 subnormals).
- Check: the `sgemm_tcu` host check. `tf32` uses the 1 % relative bound of
  the other reduced-precision inputs instead of the 10-ULP bound: the TFR
  datapath truncates each product term to its aligned fraction bits, so at
  K >= 128 the result is more than 10 ULP from the host's FP32/double
  reference for every WMMA kernel, `sgemm_tcu` included.

```bash
CONFIGS="-DVX_CFG_NUM_THREADS=16 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DITYPE=bf16 -DOTYPE=fp32" \
  ./ci/blackbox.sh --driver=simx --app=sgemm_tcu_x --args="-m128 -n128 -k256" --perf=7
```

The configurations and expected cycles are in
[../gemm_baselines/README.md](../gemm_baselines/README.md).
