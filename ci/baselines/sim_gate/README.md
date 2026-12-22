# sim_gate baselines

One JSON file per `sim_gate` suite (`sim_simt.json`, `sim_tensor.json`,
`sim_graphics.json`, `sim_variants.json`, `sim_parts.json`), holding each
case's rtlsim instructions, cycles and `config_hash` per XLEN.

Written only by `pytest ci -m sim_gate --update-baselines` or
`python3 ci/sim_baseline.py merge <gate_results/sim_gate dir>`, with the
toolchain pinned in `VERSION` (X-EV-1). See
[continuous_integration.md §3.4](../../../docs/designs/continuous_integration.md#34-baselines).
