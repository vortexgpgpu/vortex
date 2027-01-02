# Continuous Integration — Design

**Scope:** the Vortex test architecture — the declarative test catalog, the
pytest harness that runs it, the cross-driver and baseline check
(`sim_gate`), the synthesis gates (`fpga_gate`,
`asic_gate`), and the GitHub workflows that fan the catalog out. Covers the
catalog ([`ci/testcases/`](../../ci/testcases/)), the harness
([`ci/testcase.py`](../../ci/testcase.py),
[`ci/conftest.py`](../../ci/conftest.py),
[`ci/test_runner.py`](../../ci/test_runner.py)), the gates
([`ci/sim_baseline.py`](../../ci/sim_baseline.py),
[`ci/synth_gate.py`](../../ci/synth_gate.py)), the golden data
([`ci/baselines/`](../../ci/baselines/)), and the workflows
([`.github/workflows/`](../../.github/workflows/)).

How to run a test by hand — drivers, `blackbox.sh` flags, rebuilding an
application for a non-default configuration — is in
[`testing.md`](../testing.md) and [`simulation.md`](../simulation.md). This
document is the architecture underneath.

![CI engine](../assets/img/ci_engine.svg)

---

## 1. Overview

> **CI tests ensure correctness; gates ensure quality.**

- A **test** checks behaviour against its specification. A failed test is a
  bug.
- A **gate** measures what the design costs and how faithfully SimX models it:
  cycles and SimX against the RTL (`sim_gate`), logic depth and area
  (`logic_gate`, `asic_gate`), whole images on the card (`fpga_gate`). It compares each
  number with a reference, either a recorded baseline or the other model. A
  red gate means a number moved: fix it in the culprit, or accept it and
  re-record it with evidence (X-EV-1).

Vortex tests are **declarative data run by pytest**.

1. A **catalog** of YAML files describes every test case — what to run, on
   which driver, with which configuration, at which tier.
2. A **harness** of three Python files turns the catalog into pytest tests,
   with one marker per value, so that any slice is a marker expression.
3. The **executors** are unchanged: `ci/blackbox.sh`, the test suites' `make`
   targets, and a few host scripts. The harness shells out and asserts a
   clean exit.
4. A **planner** reads the same catalog, with no build environment, and
   emits the matrix of cells a GitHub workflow runs.

The catalog holds 2113 cases in 32 categories. It is the single source of
truth: the same files drive a developer's local run and every CI cell, so the
two cannot drift.

### 1.1 Why the tests are data

The previous engine was about 1400 lines of bash with the driver hard-coded
into each of some 400 invocations. Every limitation followed from that one
fact:

| limitation of tests-as-code | what tests-as-data gives |
|---|---|
| the driver is baked into every line | a driver is a marker: `-m simx` |
| three execution styles, no single seam | one `via` field, one place to filter, time and report |
| coverage cannot be queried | `--collect-only` lists what would run |
| build and run are entangled | a fixture builds each `(driver, CONFIGS)` once |
| `CONFIGS` repeated as an environment prefix | one `configs` field per case builds the application and the driver alike |
| a category is one job | a category is a set of cells |
| no metadata | `tier`, `needs`, `touches`, `xlen` are first-class |

---

## 2. The test-case model

A case is a point in a space of eight axes. Keeping them explicit is what
lets any one become a filter or a matrix dimension.

| axis | values | role |
|---|---|---|
| `category` | `amo`, `cache`, `tensor`, `graphics`, … | what is exercised |
| `driver` | `simx`, `rtlsim`, `xrt`, `opae` — selected by the markers `simx`, `rtlsim`, `xrtsim`, `opaesim` | cost |
| `xlen` | 32, 64 | which build tree |
| `configs` | `-DVX_CFG_…` | what must be rebuilt |
| `shape` | cores, warps, threads, L2, L3; `args` | the hardware shape and the workload |
| `tier` | `smoke`, `full`, `nightly`; opt-in `fpga`, `asic`, `timing_gpu`, `apps`, `long` | when it runs |
| `needs` | `mpi`, `sst`, `gem5`, … | what the environment must provide |
| `touches` | source paths | which changes it covers |

`xlen` is an **outer** dimension. It is a collection-time filter against the
ambient build tree and is never expanded inside a run: `build32/` and
`build64/` are separate trees.

---

## 3. Engine

### 3.1 The catalog

A category is one file, [`ci/testcases/<category>.yaml`](../../ci/testcases/),
or a directory of files, `ci/testcases/<category>/*.yaml`. Each file has its own
defaults, and a directory runs as one cell per driver and XLEN. Small suites
share a directory so that each does not pay a cell's setup alone: `isa` (tfu,
zfhmin, rvc, riscv, amo), `sw` (opencl, hip, kernel, runtime), `integration`
(gem5, sst, dtm, cupbop, mpi) and `tensor_sp` (sparse, and sparse with MX). A
cell runs the cases of its category on its driver at the tiers the run plans
(`cell_expr`), so a smoke run does not run a category's full and nightly
cases. A file in a directory is
also a marker named after the file, so `-m tfu` or `--test gem5` still selects
one suite. A case id is unique within its category. Fields map one to one onto
`blackbox.sh` flags.

```yaml
category: isa                               # ci/testcases/isa/amo.yaml
defaults:
  configs: "-DVX_CFG_EXT_A_ENABLE"
  xlen: [32, 64]
  tier: nightly
  touches: [hw/rtl/cache, sim/simx/amo, sim/simx/mem]
tests:
  - id: base
    app: amo
    drivers: [simx, rtlsim]                 # two cases

  - id: mc-l3
    app: amo
    drivers: [simx, rtlsim]
    configs+: "-DVX_CFG_L2_WRITEBACK=0"     # appended to the default
    shape: {cores: 4, l2cache: true, l3cache: true}
    args: "-n8"
    tier: full
```

| field | meaning |
|---|---|
| `drivers` | the entry expands to one case per driver |
| `configs` / `configs+` | replace, or append to, the category default |
| `sweep` | a map of `VX_CFG_` knobs to value lists: one case per point of their cartesian product, in map order; each point adds its `-D` flags to the configs, sets the shape of a shape knob (`NUM_WARPS`, …) and suffixes the id with each knob's last-word letter and value (`rp_sortnet-r64-w16`) |
| `via` | how the case executes (below) |
| `check` | a cross-driver or baseline assertion (§3.3, §3.4) |
| `known_issue` | a reason string; the case becomes a tracked expected failure |

| `via` | executes | used by |
|---|---|---|
| `blackbox` (default) | `ci/blackbox.sh --driver=… --app=…` | most categories |
| `make-run` | `make -C <dir> run-<driver>`, with `{driver}` and `{xlen}` substituted | ISA tests, Vulkan, HIP |
| `script` | an arbitrary command | unit tests, synthesis, the host flows |

**Every knob carries the `VX_CFG_` prefix.** The configuration generator does
not reject a `-D` it does not recognize, so an un-prefixed or misspelled
knob changes nothing and the case silently runs the default
([`build_configuration_system.md`](build_configuration_system.md) §4.4).

#### Expected failures

A case with `known_issue:` still builds and runs. `conftest.py` marks it
`xfail`, so its failure does not fail the run; if it starts passing it
surfaces as `XPASS`. Reserve it for triaged, documented breakage.
`needs:` does not skip either — it records what a cell must provision, and a
missing dependency is a real failure. A cell's `needs` cover every case its
`-m` expression selects, and the workflow provisions per-case tools (the
foldsim prebuilt) from them rather than from the cell's name, because a
check's cell gathers cases from every category.

#### Lint rules

`ci/testcase.py lint` runs in every plan, and `ci/smoke_budget.py` beside it,
both before the plan restores the times a master run recorded, on the committed
table.
Three of their rules exist because of a specific failure:

| rule | what it prevents |
|---|---|
| a file's name equals its `category:` | a renamed file silently changing which cell a case lands in |
| a file may not be named after a check | the planner once emitted the check's cell as a side effect of a category *named* after it; renaming that category deleted the cell and every `check:` case with it, and the gate went away **green** |
| each driver's smoke tier fits its runner-hours in `ci/smoke_budget.py` (about 20 runner-h in all), weighed as the planner weighs cells, on the committed `ci/runtimes.json`; its docstring says which cases the tier holds, and every other case is nightly | the smoke tier growing with every case; recorded times that grow count too, when a re-record commits them. The times one run recorded never fail the plans after it: a cold class store's builds once failed every plan |

### 3.2 The harness

Three files in `ci/`, and no configuration file: markers are registered from
the data, the test module is discovered by its `test_` prefix, and the run
passes `ci` as the path.

| file | role |
|---|---|
| [`testcase.py`](../../ci/testcase.py) | the `Spec` model, the loaders, and the planner CLI. No pytest dependency, so the plan job imports it freely. |
| [`conftest.py`](../../ci/conftest.py) | registers one marker per value in the data; parametrizes one test per case; filters by the ambient XLEN; provides the `sim_build` fixture |
| [`test_runner.py`](../../ci/test_runner.py) | the single test function: run the case, assert a clean exit |

| need | pytest mechanism |
|---|---|
| case → test matrix | `pytest_generate_tests` parametrizes from the data |
| selection | one marker per value, `-m "cache and simx and smoke"` |
| build once, run many | a fixture keyed on `(driver, CONFIGS, engine)` |
| report | `--junitxml` |
| dry run | `--collect-only` |
| typo protection | `--strict-markers` — markers come from the data, so an unknown one is an error |

| planner command | output |
|---|---|
| `lint` | validates the catalog |
| `matrix` | the cells for a driver and tier selection, as JSON: each cell carries its tiers, and the small cells of one driver and XLEN are packed into shared jobs (below) |
| `drivers` | the drivers a diff plans (`_PATH_ROWS`, §4.1) |
| `select` | the categories whose `touches` a diff hits |
| `engines` | the cases that stay on Verilator, and why (§4.1) |
| `rtl-lint` | Verilator's lint (`make -C sim/<driver> lint`) of each distinct RTL build the cases run on fsim; `--runner hosted` (the default) lints every build but the `sim_gate` images' and those of the cases marked `lint_self_hosted: <reason>`, `--runner self-hosted` those (`SELF_HOSTED_LINT`, §4.1), with `--lint-self-hosted-only` only the latter; `--list` prints them, `--shard i/n` takes every n-th, `--report` writes each lint's seconds and memory; each lint prints a line (seconds, peak memory) as it ends, and a build rerun alone is named before it starts |
| `lint-scope` | what of `rtl-lint` a diff needs: `full` (it changes an RTL input, a `_PATH_ROWS` row marked so, the harness, the toolchain or a file no row names, or is indeterminate), `changed` (test cases or test Makefiles alone) or `none` |
| `lint-plan` | the `rtl-lint` jobs as JSON, one per shard of a full lint or one per XLEN for the builds new since a base: `--full`, from one diff (`--changed-from`) or from each XLEN's and shard's own base (`--cell-bases`, §4.1) |
| `cell-keys` | every cell and `rtl-lint` key a push reads a base for (`ci/last_green.py --want`) |
| `perf-varies` | the cases whose PERF totals vary from run to run on any engine (`perf_varies: <reason>`), and why |

Selection is ordinary pytest:

```bash
VX_XLEN=32 pytest ci -m "cache and simx and smoke" --strict-markers
pytest ci --collect-only -q -m "simx"          # what would run
```

`VX_XLEN` must name the XLEN the build tree is configured for (`config.mk`):
pytest stops at once on a mismatch, instead of running every case against the
other width's build.

#### Serial within a cell

Successive `CONFIGS` build into the same `sim/` output, so two build keys
built concurrently in one tree clobber each other. **Cases run serially
within a cell**, and parallelism is taken across GitHub matrix cells, each
its own runner and build tree. An in-tree `pytest -n auto` was tried and
raced the Verilator builds.

### 3.3 `sim_gate`

A check is an assertion across runs rather than a clean exit. Vortex has one
simulation check, `sim_gate`: it runs a case on SimX and on rtlsim as two legs
of one execution and asserts, on the same pair of runs,

| | rule |
|---|---|
| instructions | SimX and rtlsim equal, and rtlsim equal to the baseline |
| model cycles | SimX within the case tolerance of rtlsim (5 %, overridable per case; 0 for Foldsim: cycle-exact) |
| baseline cycles | rtlsim within 2 % of `ci/baselines/sim_gate/<suite>.json` |
| counters | the `parity_counters`, `parity_geom` rules where the case names them |
| driver | rtlsim, which elaborates the RTL |

**One image, few suites.** The PR-gating cases live in three suite files, each
a category and a cell, all built on one image: the `fullgpu64` profile at XLEN
64 with one cluster, one core and `SOCKET_SIZE` 1, so every advanced feature
the image enables is under test and the build is shared by every case
(Foldsim's class cache makes the later builds warm):

| suite | file | content |
|---|---|---|
| `sim_simt` | `ci/testcases/sim_simt.yaml` | SIMT kernels: GEMM, GEMV, stencil, softmax, atomics, shuffles, the global barrier, pointer chase |
| `sim_tensor` | `ci/testcases/sim_tensor.yaml` | WMMA, WGMMA (fp16, int8, MX, sparse), DXA copy and multicast |
| `sim_graphics` | `ci/testcases/sim_graphics.yaml` | the fixed-function pipeline (draw3d, TEX, raster, OM) and ray tracing |
| `sim_variants` | `ci/testcases/sim_variants.yaml` | the image plus one mutually exclusive choice it cannot hold (UMMA), a memory mechanism it leaves off (the LMEM row engines; DXA ports and row packing through SM groups to a slice-bound L2), one opt-in mode it leaves off (`VX_CFG_BAR_DRAIN_SCOPE`), or a register file it does not build (256 registers in 512 rows) |

A suite runs when the diff touches what its cases name (`--gate-changed-from`
on a push or pull request), whole when a `_PATH_ROWS` row plans `sim_gate`
(§4.1), and always on the weekly smoke leg. `testcase.py
lint` holds the layout (`lint_sim_gate`): a `sim_gate` case lives in a suite;
it names `PROFILE`; it adds only shape knobs (and, in `sim_variants`, the
variant's own knobs); every PR suite resolves to the same image; and a
variant is that image plus its choice. Three kinds of case are exempt: an
`expect_fail` negative control (a SimX-only fault the check must catch, which
stays beside the feature it tests), and the engine-parity cases of
`ci/testcases/engine.yaml` and `foldsim.yaml`, which compare two RTL engines
and carry no baseline.

**The profiles themselves** run nightly in `sim_parts`
(`ci/testcases/sim_parts.yaml`, `.github/workflows/sim_parts.yml`, tier
`parts`): one tensor benchmark per data-center generation (v100, a100, h100,
h200s) and the rtx5080 graphics pipeline, at 4 SMs so the L2 is shared, on a
self-hosted runner. Their cases carry the same check. After them, its `lint`
job runs Verilator's lint of every `sim_gate` image, the suites' and the
parts', and of every `lint_self_hosted` case, one at a time (`testcase.py
rtl-lint --runner self-hosted --jobs 1`): a lint of these images takes 25-81 GB,
more than `ci.yml`'s hosted `rtl-lint` has (§4.1). The cases, and with them the
images' lint, run on schedule only once the repository variable
`SIM_PARTS_RUNNER` is `true`. Until then a night lints only the
`lint_self_hosted` cases (`--lint-self-hosted-only`), whose builds lint nowhere
else, one build per job, each under a 98 GB `RLIMIT_DATA` (15 % over the
largest's data), so one that outgrows its measured peak fails alone. The
jobs run one at a time on the one runner, so a night takes what fits 3 h in
series (`testcase.py parts-plan`): one case of the rotation and one XLEN's
lint of every image, or, without the cases, two of the `lint_self_hosted`
lints; every case runs once a week and every lint within two nights
(`ci/test_workflow_budget.py`). A dispatch of one case fits too. The
runner keeps fsim's class store in its tool cache across
nights, trimmed by size as a cell's is below, so only a night whose RTL,
configuration or tools changed recompiles classes. The suite builds without
Foldsim's batched form (`FSIM_BATCH_MIN=0` in the yaml's defaults): its
generated check of a part's top class compiles for hours in one serial compile,
and the form changes no cycle.

**Every verdict, failed once.** A check case evaluates all of its verdicts —
the model instructions, cycle gap and counters, and the baseline configuration,
instructions and cycles — even after one fails, prints a `VERDICT:` line for
each, and fails once listing every failed one (`ci/gate_report.py`). A first
failure therefore never hides a second. At the end of the session the
verdicts are written as a table to `gate_results/summary.md`, which CI appends
to the job summary. Every case prints a `PARITY:` line with both counts and
the gap, so a green run still leaves a trend in the log.

- **Instructions must match exactly.** Both drivers are deterministic
  ISA-level executions, so any difference is functional divergence.
- **Cycles must agree within the tolerance.** SimX is the RTL's timing model,
  not only a functional oracle.

A case's `legs:` names its two drivers, the model and then the reference;
the default is `[simx, rtlsim]`. `ci/testcases/foldsim.yaml` runs
`[foldsim, xrt]` at tolerance 0: both legs simulate the same top, the XRT
`vortex_afu` -> `Vortex_gpu` with its command processor, and xrtsim runs each
device port as Foldsim's memory endpoint (`XRTSIM_MEM_MODEL=bank`, the
shell's DRAM bank model behind an AXI4 port with bursts) at the Foldsim
flow's AXI id width (`PLATFORM_MEMORY_ID_WIDTH`, 7 at one port). Instructions
and cycles must be identical. The cycles are the cores' busy cycles, so the
host's side (host thread against simulated host, host-memory latency, AXI4-Lite
handshakes) does not reach them. A tiny configuration is enough there. A case's
host program must issue its copies in one order: an app that queues an upload
and then loads its module synchronously races the two on the command ring,
which leaves the DRAM rows in a state that changes run to run, and its cycles
with it; the regression apps, `demo` included, load their module first.

**Never widen a tolerance to absorb a divergence.** Model the behavior, or
mark the case `known_issue` while it is investigated. A measured, triaged
model failure is named in `parity_known_issue:`: its verdicts still run and
are reported, as known issues, but do not fail the case, and the entry is
removed with the fix.

**Feature cases outside the image.** A category file's functional cases run
on rtlsim alone at the configuration they pin; cycle accuracy at that
configuration is not asserted. The lint rejects two `sim_gate` cases that
resolve to the same run.

#### `release_parity`

A debug build must not change timing. A debug build widens the RTL UUID to 44
bits and enables assertions and traces. A blackbox case run with `--debug` can
set `release_parity: true`. The runner then reruns it built release, at
xlen 32, and requires identical instructions and cycles; it reads the debug
run's counts from its `--log` file. This is a case field, not a check, so the
case stays in its category cell and costs one extra run there, with no new
cell. `debug:sgemm_tcu-2` carries it. That case is shaped to keep the data
cache under pressure, with two channels whose same-word reads merge; a
debug-only tag width reaching the read merge would show there.

### 3.4 Baselines

rtlsim cycle counts are deterministic and host-independent, so the threshold
absorbs only benign micro-changes; there is no noise to handle.

| aspect | rule |
|---|---|
| staleness guards | a baseline entry carries, per XLEN, a `config_hash` of the case and the workload's instruction count. An instruction mismatch is an error asking for regeneration. A `config_hash` mismatch fails only when the run moved too (instructions differ or cycles fall outside the tolerance); otherwise it passes, noting the change had no effect on that case |
| `config_hash` | the app, its arguments, the profile, the XLEN, the toolchain (`TOOLCHAIN_REV` in `VERSION`) and the configuration in effect: every resolved knob of `VX_config.toml` and `VX_types.toml`, without a feature that is off (`X_ENABLE = false`), the knobs of a feature that is off (named `X_*`, `VX_CFG_Y_*` for `VX_CFG_EXT_Y_ENABLE`, or listed under `[[part_of]]` in `VX_config.toml`), and the CSR and DCR numbers. A feature added off, a comment or a reordered flag keep it; switching a feature, or changing a knob in effect, moves it ([ci/test_perf_fingerprint.py](../../ci/test_perf_fingerprint.py)) |
| regression | cycles above the baseline by more than the tolerance — fails |
| improvement | cycles **below** by more than the tolerance — **also fails**, asking for the baseline to be updated, so that the gain is locked in and a later regression back to the old number is still caught |
| missing | a case without a baseline at its XLEN fails, naming the measured numbers |
| updating | `pytest ci -m sim_gate --update-baselines`, run by a human or a delegated agent (X-EV-1), reviewed as a diff |

**CI never passes `--update-baselines`.** An automatically updated baseline
would absorb every regression. The same discipline applies to image goldens.

**Every run publishes its numbers.** Each case's rtlsim measurement is
written, in the baseline format, to `gate_results/sim_gate/<suite>.json` in
the build tree, whether it passed or not; CI uploads `gate_results/` as the
cell's `gate-results-*` artifact. `python3 ci/sim_baseline.py merge <dir>
[case ids]` folds such a directory into `ci/baselines/sim_gate`, so recording
a baseline — a new case's first one, or a re-record — needs no second run.

### 3.5 Synthesis gates

![Synthesis gates](../assets/img/ci_synth_gate.svg)

`sim_gate` catches a change that costs cycles. The synthesis gates catch one
that costs **timing closure or area**. `asic_gate` synthesizes a catalog of
designs and asserts the results against the target clock and area budget each
build declares, recording every run's metrics in golden baselines;
`fpga_gate` builds two whole GPUs as U55C images and runs them on the card.
`logic_gate` catches one that makes a unit **deeper** or the design
**larger**, in seconds and without synthesis.

| | `fpga_gate` | `asic_gate` | `logic_gate` |
|---|---|---|---|
| flow | the whole GPU through v++ (Vivado place and route) into an xclbin, then workloads on the U55C | Yosys (slang frontend) → ABC → OpenSTA, on ASAP7 | CIRCT → Beacon (`beacon-estimate-timing`) (`fpga` platform: logic levels as Vivado counts them on the part's family; `asic` platform, `--tool beacon_asic`: ASAP7 cell stages) and `foldsim-estimate-area` (its cells, memories and DSPs) |
| design tree | `hw/syn/foldsim` (the folded image), `hw/syn/xilinx/xrt` (the flat one) | `hw/syn/yosys/dut` | each platform's `flow` (`hw/syn/xilinx/dut`, `hw/syn/yosys/dut`), target `beacon`, for the builds that list the platform |
| gated | the kernel clock met, every workload passing, its card cycles against the baseline | `fmax_mhz` against the target clock, `cell_area_um2` against `area_budget_um2`, `aux_wns_ns` ≥ 0 | FPGA: `max_levels` against the baseline, the deepest end point of every RTL unit, and `lut`, `ff`, `lutram`, `bram`, `uram`, `dsp` against the baseline. ASIC: `ff` and `cells` against the baseline, predicted `fmax_mhz` against the target clock (wide band). Both: the harness's tied bits against the baseline, and on a pull request every register and resource against the merge base |
| also recorded | the kernel clock slack, the config hash | `wns_ns`, `tns_ns`, `seq_area_um2`, `sram_area_um2`, `cell_count`, `power_mw`, and, where GNU time is installed, the peak memory of Yosys (`yosys_peak_mb`, the largest of Yosys and its ABC children; the two overlap, so their sum can be higher) and OpenSTA (`sta_peak_mb`), which decides whether a design fits a 16 GB hosted runner | end point bits at ≥ 12 and ≥ 8 levels, the deepest paths, the calibrated `p_fmax`; ASIC: stages, period, SRAM macros and their estimated area (`sram_area_um2`) |
| comparable when | same profile (config hash) | same PDK, VT, corner, xlen | same CIRCT, foldsim, device or PDK, xlen |
| runner | self-hosted, licensed Vivado and the U55C card | hosted, one job per design | hosted, one `ci.yml` cell for both platforms, planned with `sim_gate`; the opt-in `gpu` and `split` groups self-hosted |
| default tolerance | card cycles 5 % | Fmax 2 %, cell area 5 % | the `platforms:` manifest's: depth none (Beacon is deterministic); area 5 %; ASIC predicted Fmax 32 % |

The synthesis gates are not pytest cells. A cell is a build tree plus a driver;
a synthesis build is neither, and it is hours long. They are standalone scripts
driven by their own workflows, and their tiers are **opt-in**: an empty tier
selection means "everything a cell can run", which excludes them.

`logic_gate` is a cell, because it guards what `sim_gate` guards from the
other side: sim_gate catches a change that costs cycles, logic_gate one that
costs depth or area. Its `gate` (`fpga` platform) and `gate_asic` (`asic`
platform) cases are driverless script cases at tier smoke with `trigger: rtl`:
the planner schedules a triggered case with the cells of the driver its
trigger names (`TRIGGERS` in `ci/testcase.py`; `rtl` follows rtlsim, and
`profile`, §3.6, follows none), and its `touches` narrow it to the diffs that
reach its inputs: the RTL, the configuration and profiles, the synthesis
flows and DUT wrappers, the gate and its Beacon baselines. A change to the
flows or baselines alone plans `rtl` without any simulator (`_PATH_ROWS`,
§4.1). The cell installs Beacon and pyslang (`needs: beacon`).
Only its `gpu` and `gpu_asic` cases stay opt-in, in tier `timing_gpu`. The
cases set `stream`, so their output, the verdict table among it, is in the job
log rather than in pytest's capture, which shows a passing case's output
nowhere.

The opt-in tier `long` covers cases that exceed the hosted time or memory
budget. The Vulkan software rasterizer scenarios in `ci/testcases/vulkan_long.yaml`
take 9.6 h of SimX in all (measured 2026-12-29), so each test's cases run in
pieces of at most 1.5 h. `ci/testcases/h200.yaml` runs a GEMM fed by DXA
copies and a UMMA GEMM on RTL on one `h200s` core, with no SimX comparison,
and the DXA GEMM across both `h200g2` groups on SimX.
The tier also takes the XLEN-64 RTL leg of a case whose cost there is a
wide-lane fsim build and whose fault is not XLEN-specific, as the case's
`-rv64` entry; its XLEN-32 RTL leg and its SimX legs stay nightly.
The profile smoke tests separately run vecadd and sgemm.
`.github/workflows/long_tier.yml` runs one job per case, with the case's
profile set before configure and its own timeout, every case each Saturday
from 12:00 UTC in one run, longest first. A weekly run has a 7 h wall budget
(§4): a workflow whose one automatic trigger is a weekly cron sets
`VX_CI_WEEKLY=true`, which `ci/run_deadline.py` counts the run's time against,
and each case stops where the budget ends, read again where the case starts so
the job's setup counts. The tier's hosted jobs take at most 14 of the 20 slots
(`testcase.py` `LONG_HOSTED_SLOTS`), in a window no `ci.yml` leg, ASIC nightly
or `sim_parts` run meets: from the 12:00 slot, its 60 min starting deadline
and the 7 h, it ends by 20:00, before `nightly-rtlsim-64` (20:07), and starts
after the ASIC nightly's latest end (12:00). `ci/schedules.py` dispatches the
slot from orcas1's crontab, as it does the legs; the workflow's own schedule
runs only within the deadline and when no dispatch ran. `ci/wall_budget.py`
estimates the run at 356 of its 400 min and checks the window. A
case whose build's lint was measured over a hosted runner's 16 GB
(`lint_self_hosted`) runs on the self-hosted runner with the FPGA gate's
labels, in a scheduled run only once the repository variable
`LONG_TIER_RUNNER` is `true`; the others run hosted. A dispatch names cases.

#### One implementation, two adapters

[`ci/synth_gate.py`](../../ci/synth_gate.py) holds everything that is not
tool-specific — catalog loading, the config hash, threshold resolution,
`known_issue`, the resumable session, the scheduler, the gate and the report.
A tool adapter supplies only what differs: metric names, how the flow is
invoked, what its log looks like, which environment fields make two runs
comparable, and any assertion beyond the per-metric check (`logic_gate`'s
per-unit depths). `asic_gate.py` and `logic_gate.py` are entry points that
pin the tool. Every tool reads one spec, `logic_gate.yaml`: each measures the
builds that list its platform (`yosys`, `fpga`, `asic`). `fpga_gate` is not
one of them: [`ci/fpga_image_gate.py`](../../ci/fpga_image_gate.py) builds
whole images, not catalog builds.

#### Spec and baseline

| file | written by | holds |
|---|---|---|
| `ci/testcases/logic_gate.yaml` | a person | the `platforms:` manifest; per build: the platforms it runs on, a design, a target clock, an area budget per synthesis platform (`lut_budget`, `area_budget_um2`), `configs`, optional `variants`, a group, optional `thresholds`, `known_issue`, `xlen`, `profile`, `interfaces` and `opt_in` |
| `ci/testcases/{fpga,asic}_gate.yaml` | a person | only the cases that run the gates; `fpga_gate.yaml` also the U55C images (`images:`) and their workloads (`workloads:`) |
| `ci/baselines/synthesis/{yosys,beacon,beacon_asic}/<group>.json` | the gate | measured metrics, the resolved configuration, the config hash, the tool versions and environment; `--update-baseline` removes the entries of builds the catalog no longer has in that group |
| `ci/baselines/fpga_image/<image>.json` | `ci/fpga_image_gate.py --update-baseline` | the image's card cycles per workload, its kernel clock slack and config hash |

Groups are `core`, `tensor`, `graphics`, `display`, `dxa`, `tfu`, `cp` and
`vm`, plus the opt-in `gpu` and the `split` builds. Beacon and
`asic_gate` measure the same builds at the same resolved configuration, so a
divergence between the tools on one module is a finding, not noise. The
Beacon platforms build only component DUTs, each at the
`fullgpu64` profile (XLEN 64), the every-feature machine the `gpu` group
builds whole: `core`, `fpu` (the core's FPU unit, STD FPU), `cache` (L1), `llc` (a
cluster's L2 with every port it serves), `lmem`, `vm` (TLB and page walker),
`dxa`, `tfu`, `tcu`, `rtu`, `raster`, `om`, `tex`, `geom`, `cp` (the command
processor), `kmu` (the kernel launch unit) and `display`. A unit is measured
at the width and with the features the GPU has, and one profile, not
per-build flags, says what "every feature" is. Two builds narrow it:
`tcu`, whose wrapper is one TCU block at issue width one, takes the profile's
tensor settings without the profile, and `vm` builds a cluster's MMU network
without its L1 caches and L2, which `cache` and `llc`
measure. What joins the units (socket and cluster networks, the graphics and
tensor subsystems) is the `gpu` group's: it needs the self-hosted machine, so
a pull request's gate does not see it.

The synthesis platforms build the units at the same width, but the whole core
does not fit the U55C at `fullgpu64` (Beacon: 810 % of the device), so they
measure it split, group `split`. Each split build turns off a unit, or narrows
it, only where another build on the platform measures it:

| build | DUT | measures |
|---|---|---|
| `core_simt` | `core` | the SIMT pipeline at issue width 2, with the tensor core, TFU, local memory, DXA and M off and 4 FPU lanes per block |
| `fpu_block` | `fpu_unit` | one FPU block at 32 lanes, at the target's own FPU type (vendor IP on Vivado, STD on Yosys) |
| `lmem_multi` | `lmem` | the multi-request local memory, the other side of the row engines' exclusive choice |
| `tcu_arch_wmma`, `tcu_arch_wgmma` | `tcu` | the tensor unit, one block, FP16 |
| `tcu_umma` | `tcu_umma` | UMMA's control and tensor memory (`VX_tcu_umma_top`) |
| `tcu_umma_tbuf`, `tcu_umma_tbuf_opts` | `tcu_umma_tbuf` | the UMMA engine with its A and B tile buffers and their ready signals, tile-buffer options off and on (`VX_tcu_umma_tbuf_top`); `tcu_umma_tbuf_opts` on Vivado and Beacon only |
| `tcu_fedp` | `tcu_fedp` | the dot-product datapath, every format, at `TCU_PE_RATIO=4` (`VX_tcu_core_top`) |
| `gpu_shell` | `gpu_shell` | `Vortex_gpu` at `fullgpu64` with the units black-boxed; Vivado and Beacon only |

The split builds also run on Beacon's `fpga` platform, opt-in there (case
`split`), so the pull request's cell keeps its component DUTs. The unit
builds (`cache`, `kmu`, `lmem`, `dxa`, `tfu`, `rtu`, `raster`, `om`, `tex`,
`geom`, `cp`, `display`) run on all four platforms; `llc` and `vm` are opt-in
on the synthesis platforms, where they have not been fitted. A build that
black-boxes modules lists them in `interfaces`: Vivado marks each
declaration `black_box` (`<dut>_BLACKBOX` in the catalog), Beacon keeps its
ports.

`ci/config_lint.py`, run by `ci/testcase.py lint`, holds the list to the
configuration rules: every feature knob, and every integer knob that switches
a feature (`FEATURE_VALUES`, with the value that leaves it off), is on in
`fullgpu64` or excluded with a category and a reason (a width, simulation only,
an exclusive choice with the build that measures the other side, a feature the
`sim_gate` image leaves off with what measures it and the change that turns it
on, a target, a topology, no RTL); a platform
`shape` sets shape knobs only; a variant takes one side of one exclusive
choice; a split build turns off only what another build measures; and the
`u55c` profile pins no value the toml derives.

#### Platforms

`logic_gate.yaml` states everything the gate runs. Its `platforms:` manifest
holds each platform's attributes, which `ci/synth_gate.py` reads instead of
constants of its own:

| | `fpga` (`--tool beacon`) | `asic` (`--tool beacon_asic`) | `yosys` (`--tool yosys`) |
|---|---|---|---|
| `flow` | `hw/syn/xilinx/dut` | `hw/syn/yosys/dut` | `hw/syn/yosys/dut` |
| device | `part`: `xcu55c-fsvh2892-2L-e` | `pdk`: `asap7` (Beacon's 7.5-track RVT TT model) | `pdk`: `asap7` |
| `clock_mhz` | 300 | 1000 | 1000 |
| depth | `depth`: watch 8, fix 12 levels | the stages that fit 90 % and 100 % of the period | - |
| `gated`, `thresholds` | `max_levels` 0, `lut` `ff` `lutram` `bram` `uram` `dsp` 5 % | `ff`, `cells` 5 %; `fmax_band` 0.32 | `cell_area_um2` 5 % over `area_budget_um2`, Fmax 2 % |
| `baselines` | `ci/baselines/synthesis/beacon` | `ci/baselines/synthesis/beacon_asic` | `ci/baselines/synthesis/yosys` |

Every build lists its `platforms`, and runs on each with the same DUT and
configuration through that platform's flow. Its clock is the platform's unless
the build overrides it under a key named after the platform
(`fpga: {clock_mhz: 250}`), which may also carry `known_issue`,
`thresholds`, `opt_in`, `impl_strategy` and the area budget. A build with
`variants:` stands for one build per variant, `<id>_<variant>`; a variant is
a flag string, or `{configs, <platform>: {overrides}}`. `ci/config_lint.py`
holds every build to a non-empty platform list of manifest platforms, and
every override to a platform the build lists.

A build's configuration resolves in one order, lowest first: its `profile`,
the flow's `<dut>_CFG` in `dut/catalog.mk` (the defines that enable the DUT's
unit), the platform's `shape`, the variant, the build's `configs`, and a
command line's `--configs`. The Yosys flow puts the profile over its catalog
entry, since that catalog also shapes builds without a profile. The layers
merge through `ci/gen_config.py --merge-configs`, one flag per knob, the
last winning, in the gate and in both DUT flows. `--show-config <build>
[--platform <p>]` prints each layer and the resolved flags; the gate writes
the resolved flags next to the build's results and in its baseline.

A build may pin its own `xlen`, and runs in that width's build tree
(`build<xlen>_<gate>`). The resolved configuration and the xlen are in the
config hash, so a change to any layer reads `STALE`. An `opt_in` build runs
only when selected by id or group.

The config hash ties the two files together: edit the spec, and the gate
refuses to compare against numbers recorded for the old one. It matters only
for a metric gated against its baseline (`--gate`); the default assertions
read the target clock and the budget, which are not part of the hash. Its
tool-specific half is the device and optimization level for Vivado and the
PDK, VT and corner for Yosys.

Each flow declares its designs once, in `dut/catalog.mk`. A developer and the
gate both build through it, so the command CI runs and the command a
developer runs cannot diverge.

A design with clocks besides `clk` names them there (`<dut>_CLOCKS`, as
`<port>=<MHz>`: the display's pixel clock is `vid_clk=148.5`). Both flows
constrain each one at that fixed frequency and asynchronous to `clk` (the
design crosses through its own synchronizers; Vivado writes `cdc.rpt` to
review them). `fmax_mhz` and `wns_ns` stay `clk`'s; `aux_wns_ns` is the worst
slack of the other clocks, and fails below 0, since an interface clock is a
requirement, not a target to approach.

#### What is asserted

| assertion | reason |
|---|---|
| Fmax no more than its tolerance **below the target clock** | the design meets the clock it is built for; a faster result never fails, since placement noise alone moves Fmax by more than 2 % |
| area no more than its tolerance **over the build's budget** | the budget is fixed in the catalog, so re-recording a baseline cannot creep area upward; raising it is a reviewed edit |
| any other metric gated with `--gate`: within tolerance of its baseline, both ways | an improvement beyond tolerance must be recorded |

Thresholds resolve most-specific first: a build's own `thresholds`, then a
global per-metric threshold, then the global default.

**Fmax means different things on the two flows.** Vivado's router reports
what the implemented design achieved. ABC maps to the target period and
stops, so a Yosys design that closes does so with picoseconds of margin and
its Fmax sits just above its clock by construction. On the ASIC side
**cell area is the sensitive metric** and Fmax is mostly met-or-missed —
which is what the target-clock assertion checks. Above the target, ABC spends
the slack recovering area, so where Fmax lands moves with everything else in the
design; the ASIC gate therefore holds Fmax to the target and not to a baseline.
It also makes the slack source matter: worst *negative* slack clamps at zero,
so the flow reports the signed worst slack instead.

| verdict | meaning | fails the run |
|---|---|---|
| `PASS` | within tolerance | no |
| `FAIL` | Fmax below target, area over budget, or a baseline-gated metric worse | yes |
| `IMPROVED` | a baseline-gated metric got better; record it | yes |
| `STALE` | the spec or the tool changed since the baseline | yes |
| `BUILD-FAIL` | the build produced no metrics | yes |
| `KNOWN-ISSUE` | a tracked expected failure | no |
| `XPASS` | a known issue stopped reproducing; clear the flag | no |
| `RECORDED` | a baseline was written | no |

#### What `logic_gate` asserts

Beacon ([beacon.md](https://github.com/orcaslab/beacon/blob/main/docs/beacon.md)) counts logic levels, not
slack: it does not see wires, so it gates depth, which it predicts (Spearman
0.50–0.93 against Vivado per register on the V80 gates), and leaves Fmax to
place and route. It counts them for the family of
the `fpga` platform's `part` (the U55C), which
`gen_platform.py --emit=family` reads from `hw/syn/xilinx/platforms`; the
part is part of the baseline fingerprint.
Beacon has a profile for every Xilinx family (Versal and the UltraScale+
families) and for ASAP7, and fails on any other target; the learned
calibration exists for the U55C only. A
**unit** is an end point's instance path with generate indices folded
(`g_banks_3_bank` → `g_banks_*_bank`).

| assertion | reason |
|---|---|
| no unit deeper than its baseline | the change that adds a level is named, by unit |
| no new unit at the fix threshold (12 levels at 300 MHz) | a new deep cone is a regression even with no baseline to compare |
| a shallower unit, or one that drops below the watch threshold (8), reads `IMPROVED` | the gain must be recorded |
| no output of a build's `interfaces` modules reached combinationally from outside the instance in more bits than its baseline | modules register their outgoing interfaces: a path that runs through a core, socket or cluster boundary is what fails routing across SLRs, and Beacon names it by port |
| no resource of the design (`lut`, `ff`, `lutram`, `bram`, `uram`, `dsp`) more than 5 % above its baseline | area found in minutes, not in a nightly Vivado run; a memory that moves between distributed and block RAM moves two columns, and `beacon_area.txt` names each memory's placement |
| the harness ties as many instance-input bits to constants as at its baseline (`tied`) | synthesis folds the logic behind a tied input and Beacon does not, so a harness edit makes `asic_gate` measure a different design while Beacon's numbers stay put; the change needs a reviewed budget, then a re-record |
| ASIC (`gate_asic`): flip-flops and cells within 5 % of the baseline | a memory that leaves its SRAM macro, or one Yosys must build from flip-flops, found before the nightly `asic_gate` |
| ASIC: predicted Fmax no more than 32 % below `clock_mhz` | a backstop for a path far too deep to close; Beacon's period runs 0.59–1.05 × OpenSTA's, so a tighter band fails designs that close ([beacon.md §6.2](https://github.com/orcaslab/beacon/blob/main/docs/beacon.md)) |
| on a pull request: no register at or above the watch threshold (8 levels; ASIC: the stages that fit 90 % of the period, 28 at 1 GHz) 4 or more levels (stages) deeper than on the merge base, none newly at the fix threshold, no resource past 5 %, the same tied bits; a reference that failed fails (`REF-FAIL`) | a baseline the pull request re-records cannot hide the pull request's own deltas |

Beside the assertions, each build reports what levels miss: the learned
calibration ([beacon.md §7.1](https://github.com/orcaslab/beacon/blob/main/docs/beacon.md)) scores every register from its
levels, width, fan-out and span, and `beacon_risk.txt` lists the slowest
predicted, with the design's predicted Fmax and its count of likely failures
as the `p_fmax` and `risk` columns. They are recorded, not gated: held out,
the ranking finds Vivado's near-critical registers far better than levels,
but the Fmax is within about 7 %. A wide enable driven across an instance by
a same-cycle lookup (the 250 MHz misses of `tensor` and `top`) ranks first
there and in the hundreds by levels. A Vivado run of the DUT flow writes
every build's end point table (`ep.csv`), which retrains it.

`interfaces` lists modules by name; their instances keep their ports through
Beacon's mapping (`BEACON_INTERFACES` in the DUT flow), and `ports.csv`
counts, per output port, the bits a combinational path from outside the
instance reaches.

#### Against the merge base

On a pull request, `ci.yml` computes `git merge-base HEAD origin/<target>`
(the checkout is the merge commit, so that is the target's head it merged
into) and passes it as `BEACON_AGAINST_REV`, the default of
`ci/logic_gate.py --against-rev`. The gate then stages the merge base's
design (`hw/rtl`, `hw/unittest`, `hw/dpi`, `hw/syn/libs/no_mem`, the
configuration TOMLs, the submodules it pins, and the generators of the RTL
and headers `configure` writes: `configure` itself, `ci/gen_config.py`,
`profiles/` and the `hw/scripts` generators it runs) under the pull request's own
flow, measures the same builds there, and compares each build register by
register (`beacon_diff.txt`). A DUT the merge base does not have, neither
in its catalog nor as a top module, reads `NO-REFERENCE` and is judged
against its baseline alone; any other
build the reference could not measure is `REF-FAIL`, and the cell fails
as on a build error.

A flow change the merge base's RTL cannot elaborate under (a new source
generation step, an include list, a pyslang rule) reads `REF-FAIL` on every
push. For that case a maintainer may grant the pull-request label
`beacon-skip-reference`; granting it is a reviewed maintainer action, like
a `known_issue`. `ci.yml` reads it from the event's payload, so it takes
effect on the next push: the merge base is not passed, and the cell prints
a warning in its log and job summary that its verdict is against the
baselines alone. Without it the gate compares a head with
baselines the same head may have recorded; that is how Beacon passed the
RTL it arrived with at +0 %. The reference's builds are cached by the merge
base's SHA and a fingerprint of the flow, so the pull request's next push
reuses them; the first run of a pull request costs about twice the cell.
The cache is saved even when the cell fails, without the builds that did
not finish, which rerun clean.

The rule: **a baseline re-record in a pull request ships its `beacon_diff`
against the merge base.** `--update-baseline --against-rev <merge base>`
writes the regressions against it into each baseline entry (`accepted`), so
the reviewed baseline diff names every register and resource it accepts,
and the cell reads them as `ACCEPTED`. Anything the re-record did not see
still fails; a re-record without `--against-rev` accepts nothing. The
acceptance lapses once it lands: when the merge base's own baseline carries
it, the regression is part of the merge base.

The cell writes `logic_gate.json` and `logic_gate_asic.json`, renders them
into the job summary, and uploads per build its log, `beacon_diff.txt`,
`beacon_area.txt`, `beacon_risk.txt` and `beacon_paths.txt` (the ASIC
flow's `beacon/report.txt` and `beacon/area.txt`) as the
`logic-gate-<cell>` artifact.

Depth has no tolerance: the same RTL and tools give the same levels. Area is
as deterministic, but a feature adds some by design, so it has a 5 %
LUT tolerance; its LUTs are the area mapping's scaled to Vivado's average
([beacon.md §4.5](https://github.com/orcaslab/beacon/blob/main/docs/beacon.md)), so it gates their change, not a budget. A new CIRCT
or foldsim can map the same RTL differently, so both versions are in the config
hash and a tool change reads `STALE`. `make -C hw/syn/xilinx/dut <dut>-beacon`
runs Beacon on one DUT by hand; its `beacon_paths.txt` lists every deep path op by op,
by unit, with source lines, and a failing build names it.

#### Full-GPU builds

The `gpu` group runs Beacon on the whole GPU at its shipping top (`top` DUT,
Vortex_gpu: Vortex with the command processor and, when on, the display
engine): the every-feature machines of the `fullgpu64` and `fullgpu32`
profiles, and the `rtx5080` profile, the reference part. Each runs on both
platforms (cases `gpu` and `gpu_asic`). It catches
what the per-unit DUTs cannot: the cluster, socket and L2 crossbars at full
width, the kernel launch path into every core, and every extension at once.
Vivado needs 48 hours and more on these designs; Beacon needs about 30 minutes.

| build | time | peak memory | end points |
|---|---|---|---|
| `gpu_rtx5080` | 53 min | 20.4 GiB | 12.6 M |
| `gpu_full64` | 50 min | 28.9 GiB | 13.1 M |
| `gpu_full32` | 37 min | 25.1 GiB | 9.7 M |

The `gpu_full*` rows were measured when the fullgpu profiles put the LLC in an L3; they now have
a 16 MB L2 per cluster and no L3, and are re-measured with the gpu group's re-record.

Measured at the `top` DUT, 4 cores each, one build at a time on a loaded
machine (Beacon bf6d2b5ac); none fits a 16 GB hosted runner. The builds use 4
cores: the core count widens only the arbiters and crossbars, and in an
earlier sweep of 1 to 8 cores the deepest path was the same at every count,
while memory grows with it.
The group also holds the H200 memory system. `gpu_h200s` is one SM of the
`h200s` profile at the `top` DUT. `gpu_h200g2` is four SMs of `h200g2` in two
groups with two uplinks each and the profile's 32 L2 slices. The AFU tops
refuse slice binding, so it builds the `vortex` DUT, without the command
processor. `llc_h200g2` and `noc_h200g2` build the full `h200g2` L2, whose
bypass crossbars take the uplinks of 32 SMs, and one group's 64-port switch:
the networks the four SMs narrow. Each was measured once on each platform
(Beacon bf6d2b5ac, one build per job; peak is the job's):

| build | fpga time | fpga peak | asic time | asic peak | fpga end points |
|---|---|---|---|---|---|
| `gpu_h200s` | 10 min | 13.3 GiB | 14 min | 11.9 GiB | 3.1 M |
| `gpu_h200g2` | 15 min | 16.7 GiB | 16 min | 23.7 GiB | 10.2 M |
| `llc_h200g2` | 38 min | 20.4 GiB | 36 min | 20.4 GiB | 2.9 M |
| `noc_h200g2` | 1 min | 6.6 GiB | 1 min | 7.7 GiB | 0.8 M |

The group is opt-in in the gate (`ci/logic_gate.py -b gpu -j 1`) and its own
tier, `timing_gpu`, in the catalog, so no CI sweep picks it up.

#### Running a multi-hour sweep

| mechanism | what it does |
|---|---|
| scheduling | longest build first, from the recorded build times, so the longest is in flight from the start; `-j` caps parallel builds and each build's tool threads are derived from it |
| isolation | every build gets a unique `PREFIX`, hence its own tree and log. On the Yosys flow this is load-bearing: its Makefile caches generated sources and does not regenerate them when the include set changes, so two designs sharing a tree would synthesize the first one's sources |
| early-failure watch | the runner follows each log and announces the point past which a front-end error can no longer occur — the end of RTL elaboration for Vivado, the end of source generation for Yosys, whose slang frontend elaborates inside synthesis. A build that fails before it is reported as failed before synthesis, with its error lines quoted |
| resumable sessions | each build directory carries a stamp of config hash, status and metrics. `--resume` reuses a build finished for this config, lets an unfinished one continue from its checkpoint, and rebuilds one whose config changed |
| progress | phase transitions as they land, with a heartbeat between; `-v` streams the raw log |

State lives beside the build tree it describes, not in a central session
file, so it survives a kill and cannot desynchronize from what is on disk.

Metrics come from one `synth_summary.csv` per build, written by the flow
itself, so the gate needs no report parser. Build time is recorded and never
gated: it is too host-dependent to assert, and it is what the scheduler
orders the queue by.

#### Critical paths

On the Vivado flow each build also records its ten worst unique critical
paths — slack, logic levels, clock group, start and end point — whether or
not timing closed. A design that meets its target still has a worst path,
and watching where it sits across commits turns an Fmax regression from a
number into a location. They are never gated.

### 3.6 Hardware profiles

A hardware profile (`profiles/<name>.json`) is a full configuration of the
machine: core count, warps, threads, issue width, caches and memory. Most
cases build the default machine, so a profile can stop building, or its
geometry can break a kernel, with every other cell green. The `profiles`
category ([`ci/testcases/profiles.yaml`](../../ci/testcases/profiles.yaml))
holds one case per profile. Each builds SimX with the profile on one SM (one
cluster of one socket of one core) and runs two kernels that fill it:
`vecadd -n4096` and `sgemm` at its default `-n64`, 4096 threads each, twice
the largest profile's 2048 per core.

| aspect | rule |
|---|---|
| driver | SimX only. A profile's rtlsim model needs 17-29 GiB and 30-55 minutes to build, more than a hosted runner has |
| shape | one SM whatever the part's core count, so a case fits a hosted runner: 1.7 GiB at most and about 3.5 minutes (measured on 4 cores: SimX build 1-2 minutes, both runs about 2) |
| width | the XLEN the profile models (`fullgpu32` and `tinygpu` 32, the others 64), in that width's build tree |
| when | `trigger: profile`, which follows no driver: the cells run when a diff plans it through `_PATH_ROWS` (`profiles/`, `VX_config.toml`, `VX_types.toml`, `sim/simx/`) or reaches the category's file, when the diff is indeterminate (a new toolchain among them), in the weekly integration leg, and on a dispatch that names it |
| coverage | `ci/testcase.py lint` requires exactly one case per profile file, named after it, at its XLEN: a profile added without a case fails the plan |

The cases are driverless `script` cases, so a cell rebuilds SimX once per
case, as the profile requires; `est_s` weighs the build and both runs.

---

## 4. Workflows

**Every run fails at its wall budget: 3 h, 7 h for the ASIC gate and a weekly run, 12 h for the FPGA gate.** A pull
request, a push and a `ci.yml` nightly leg have 180 min. `asic_gate.yml` and every weekly run (a `ci.yml` weekly leg,
`long_tier.yml`, the scheduled `apptainer-ci.yml`) have 420 min, `fpga_gate.yml` 720 min (§4.4). Each job states
`timeout-minutes` within its workflow's budget, and within GitHub's 360 min on a hosted runner; along any chain of
`needs` the timeouts add up to at most the budget. A budget counts from the run's first job start (the earliest
`started_at` of the jobs that got a runner, else `run_started_at`): the time a run waits in its concurrency group or
for its first runner does not count, its setup does. A job over 30 min first runs `ci/run_deadline.py`, which stops it
once the run has spent its budget (a job that waited for a runner) and bounds the job's own command by what is left:
the ASIC gate passes `--budget 420` and the FPGA gate `--budget 720`, a weekly run sets `VX_CI_WEEKLY=true`, and
every other run takes the default 180. A case's `timeout` fits the job that runs its tier.
`ci/test_workflow_budget.py` enforces all of it. A gate or tier that cannot fit is split or loses coverage; it does not
get a longer timeout.

**Every plan fits the budget too.** `ci/wall_budget.py` estimates each run `ci.yml` can make from the planner's own
jobs and the recorded runtimes: plan, setup and build (20 min), then the jobs in matrix order on the 20 hosted slots,
each paying 3 min around its cases; a cell's cases end 20 min before the budget (its deadline step's reserve and the
pytest margin). It checks a push and a pull request at their largest (an indeterminate diff: every driver at the
event's tiers) and each leg, and that no escalation plans every tier; it fails on a nightly plan over 160 min or a
weekly leg over 400. The ASIC nightly holds 4 of the 20 slots from 04:00 for up to 7 h, so a run that can overlap it
is checked on the 16 left: a push or a pull request at any hour, and every leg whose window meets it. A scheduled run's
window is its slot, the 60 min it may start late (`schedules.LEG_DEADLINE_S`) and its budget, so `nightly-rtlsim-32`
(until 04:07), `nightly-simx-32` (until 06:07) and the Sunday weekly legs plan on 16; their plans are cells only, at most
16, so their walls do not move. Its shards take only the slots a leg's 16 cells leave. `long_tier.yml` is modelled the
same way (its 14 hosted slots, its window, its 7 h), and its window meets no leg (§3.5).
Each leg plans beside the slots the previous leg's tail still holds at its start, both started at their slots
(`leg_walls`), and a tail may not reach the leg after next. `rtlsim-64` (154 min) still holds 15 slots at 22:07, all but
2 freed within `simx-64`'s 20-min head, so `simx-64` keeps its 121.
The planner lists the jobs longest first, as GitHub starts them in matrix order.

![ci.yml](../assets/img/ci_workflow.svg)

### 4.1 `ci.yml`

| job | does |
|---|---|
| `plan` | applies the event policy and the path table (below), runs `testcase.py matrix` and `lint`, emits the cells; on a push to master that touches a synthesis input, arms the ASIC gate (§4.5) |
| `boundaries` | the source-layering guards (`ci/check_config_boundary.sh`, `check_sw_sim_boundary.sh`, `check_simx_mt_boundary.sh`, the pipeline-isolation lint `check_pipeline_isolation.sh`, which fails on an extension knob in a shared stage that has none and reports the files still pending, `check_geom_setup_gen.sh`, which regenerates the checked-in geometry setup engine and fails on a difference, and `check_foldsim_discovery.sh`, which fails on a Foldsim manifest, class list or lift list coming back: Foldsim discovers the classes in the RTL) on every event; static greps, so no build and no tier: a guard that ran only inside a test cell would run only when that cell's tier is planned |
| `setup` | warms the toolchain and third-party caches once; a no-op on a cache hit |
| `build` | one build tree per XLEN, uploaded as an artifact |
| `rtl-lint` | two shards per XLEN, `testcase.py rtl-lint --shard i/2` in the build tree: Verilator's lint of every build the cells run on fsim, which does not lint (a Verilator build stops on any `-Wall` warning), but the `sim_gate` images': images too large for hosted runners lint on the self-hosted job (`--runner hosted`; `testcase.py` `SELF_HOSTED_LINT` names the suites, whose lints take 25-81 GB against a hosted runner's 16 GB, and a case of another category whose lint peaks over 12 GB says so with `lint_self_hosted: <reason>`; `sim_parts.yml` lints them nightly, §3.3); four lints at a time, each under a quarter of the runner's memory, one over it again alone; all of it on a full run and a change to an RTL input or the planner, only the builds new since the base (`--changed-from`, one job per XLEN) for a change to the test cases or test Makefiles alone, and no job for an XLEN whose test cases, before their Makefiles resolve CONFIGS, have no build the base lacked and no test Makefile changed (`lint_adds_builds`), none otherwise, a SimX-only change included (`testcase.py lint-scope`); a push plans each XLEN and each shard from its own last pass (`testcase.py lint-plan`, §4.1), so a red shard runs again alone |
| `tests` | one job per cell, shard or pack: `pytest ci -m "<expression>"` (`testcase.py expr`: the cell's categories, driver and tiers), JUnit out; a gate cell also publishes its verdicts and measurements (§3.3, §3.4) |
| `caches` | the run's runtimes record and build-store merges in one job after its cells, so they wait for one hosted slot behind other runs' cells, not one per store. On a push or a scheduled leg (a dispatch) of the default branch it merges the case times this run's cells measured (`ci/record_runtimes.py --junit-dir`), with the sim builds held apart, and a failed case only raising its time, into the newest recorded table and saves it as the cache entry `runtimes-<committed table hash>-<run id>`. After a default-branch run's cells it merges each shared build store (the fsim class store of each XLEN, the SimX ccache) one at a time (`.github/actions/merge-store`): what the cells packed goes into the store, which is trimmed to its limit and saved as one cache entry, and the entries it superseded are deleted. Once per run it also deletes the toolchain entries of another release (once the current one is saved), the copies other branches hold of the default branch's entries, and the toolchain and Beacon reference entries of closed pull requests (`ci/cache_store.py prune`). Advisory: a failed write turns the job red, not the run, and no job needs it |
| `complete` | the single required check; fails when any job it needs fails, `boundaries` included |
| `change-impact` | advisory: classifies the diff R0..R3 with the base revision's `ci/change_impact.py` and policy ([code-review-policy.md](../review/code-review-policy.md)), writes the class to the job summary; read-only, never fails, and no job needs it |

`setup` exists so that a cold cache prepares the toolchain once, not once per
XLEN.

**The RTL engine of a case.** The cases on rtlsim, xrtsim and opaesim run on
fsim, Foldsim's cycle-based engine, which runs the same harness and RTL as
Verilator and gives the same instructions and cycles
([simulation.md](../simulation.md), "The engine: `SIM_TOOL`"). The `tests` job
sets `VX_SIM_TOOL=fsim` (the dispatch input `sim_tool`, else the repository
variable `VX_SIM_TOOL`, can set `verilator` for a whole run), and
`Spec.sim_tool()` hands it to each case's driver as `SIM_TOOL`; a driver
without an engine (SimX, kriasim, the Foldsim leg of a parity case) gets
nothing. Verilator stays where fsim cannot serve, an explicit list:

- a case run with `--debug` (the debug trace) or on the scope analyzer carries
  `verilator_only: <reason>`; `testcase.py lint` fails such a case without one,
  so the list is complete, and `testcase.py engines` prints it; the 64-thread
  cases carry it too, since fsim's elaboration of a 64-thread core peaks at
  about 25 GB and a hosted runner with 16 GB shuts down under it;
- the engine-parity cases (`ci/testcases/engine.yaml`, `check: sim_gate`
  without a baseline) run the same app on `rtlsim:verilator` and `rtlsim:fsim` and require
  identical instructions and cycles (xrt's two engines: identical instructions,
  cycles reported only, `parity_cycles: report`, as xrtsim's free-running
  ticker moves them from run to run on either engine), so every run
  still builds Verilator's models and checks the engines against each other;
- the lint: an fsim build does not lint, so the `rtl-lint` job runs Verilator's
  `--lint-only` on each distinct RTL build the cells run on fsim (top, `CONFIGS`,
  case environment), apart from the builds, which stay free of any Verilator
  elaboration. The `CONFIGS` are those the driver is really built with: the
  case's, the shape's defines and `-DPERF_ENABLE` for `--perf` (as blackbox.sh
  adds them), as the app's Makefile then resolves them (a profile merged in, a
  test's own `CONFIGS +=`, `PERF`), read from that Makefile with `make --eval`.
  With `--changed-from`, a changed test Makefile or include counts the cases
  under its directory as new.
- a case whose PERF totals differ from run to run on either engine carries
  `perf_varies: <reason>` and is compared on its result only; lint forbids a
  `sim_gate` check on it. `vulkan:rt-rtquery-full-rtl` is
  one: its host side (the llvmpipe acceleration-structure build, or a table
  keyed by pointer) makes a device program that depends on where the host's
  allocations land, so its instructions move by up to 0.5% between any two
  runs (exact only with ASLR off).

fsim needs no install step: the Foldsim prebuilt, which carries fsim, is in
the lite toolchain. The cells share two kinds of build store across runs:
fsim's class store (`FOLDSIM_CPU_CACHE`, one directory of compiled classes
keyed on their prepared IR and the tools' digests), one per XLEN, and the
ccache of the SimX and harness objects (`CCACHE_DIR`), one in all. Each is one
cache entry, written once per default-branch run:

| step | where | what |
|---|---|---|
| restore | every cell | the newest `fsim-store-<os>-<tools>-x86-64-v3-<xlen>-*` and `ccache-<os>-*`, where `<tools>` is the digest of fsim's install, `tools/foldsim` (`cache_store.py tools-id`, in `setup`); without an fsim store on these tools, the newest `fsim-store-<os>-<toolchain>-x86-64-v3-<xlen>-*` |
| pack | every default-branch cell | the files the cell wrote into each store after its restore (what it compiled, and the entries it used), as a tar in a 1-day artifact, which counts against no cache budget (`cache_store.py pack`) |
| merge | `caches` | the tars into the restored store; a tar of other tools or another XLEN is skipped. A file is replaced by a newer one, but an fsim entry is taken whole from one build: its objects carry the unit index that build gave it, which its `meta.json` records. An entry the store lacks comes from the tar with its newest `meta.json`; one it holds keeps its files, and a newer `meta.json` (a hit) only refreshes its last use; a `meta.json` without its files is dropped (`cache_store.py merge`) |
| trim | `caches` | fsim's store to 3 GB (xlen 32) or 4 GB (xlen 64), over one run's classes (2.5 GB, 3.7 GB), least recently used first by size alone (`fsim cache prune --max`); the ccache to 3 GB, over one run's SimX objects (`ccache --cleanup`). A store left over its limit is not saved |
| save | `caches` | the store under a new key; the entries it superseded, those of other tools or another branch, and any legacy per-cell `fsim-classes-*` entry are deleted (`cache_store.py entries`). An fsim store deletes only its own XLEN's entries of other tools: the other XLEN's store restores its own as its base |

- one store per XLEN, not per cell: per-cell entries of about 480 MB, one per
  cell per run, would overflow the repository's 10 GB cache budget within a
  run, so a cell would mostly restore another cell's store and compile cold. Three
  entries (3 GB + 4 GB + 3 GB, about 4.8 GB compressed: ccache's objects are
  compressed already) leave the toolchain
  (1.4 GB), third_party and the runtimes their share;
- fsim checks every entry against the tools that read it, so a store
  decides only how much is reused, never what is built. ccache is content
  addressed, so a union of its directories is a valid cache;
- the stores are keyed on what their entries depend on, not on the toolchain
  release: the fsim store on fsim's own files, the ccache on nothing beyond the
  OS (SimX builds with the runner's compiler). A release that leaves fsim as
  it was keeps both warm;
- every class compiles for `x86-64-v3` (`FOLDSIM_CPU_MARCH`), so runners of
  different CPUs share entries. A cell's `FOLDSIM_CPU_CACHE_MAX` (4.5 GB) is over
  the merged store's limit by one cell's classes, so a cell never trims what it restored;
- the trim is by size alone: a model taken whole from the store does not touch
  the classes it was built from, so a trim by last use would drop the classes
  the next RTL change needs;
- a pull request restores the default branch's stores and packs nothing: what
  it compiled serves that pull request alone;
- nothing that changes per run is set in an `FSIM_*` or `FOLDSIM_*` variable:
  fsim takes those as build settings and keys its models on them, so a per-run
  value would miss the model cache every time. `FSIM_THREADS=2`: a hosted runner's 4 vCPUs are 2 cores,
one of which rtlsim's host thread holds. Every cell writes its driver builds
to `build-times-<cell>.tsv` (uploaded with its JUnit report) and their count
and time per engine to the job summary. `ci/mem_sampler.sh` samples the
runner's memory every 10 s (`free -m` and the 10 largest processes) into
`mem-<cell>.log`, which the JUnit artifact carries only when the cell fails:
the evidence for a cell the runner's OOM killer or the timeout ended.

**Shards are balanced on recorded times.** `plan` splits a cell whose recorded
time exceeds its budget into shards (`testcase.py shard_plan`), on the newest
`runtimes-<table>-*` cache entry, or on the committed `ci/runtimes.json` until one
exists. `<table>` is the committed table's git hash, so committing a new table
starts the recorded chain over from it. `plan` uploads the table it split on as
the run's `runtimes` artifact, and a sharded cell downloads it before `pytest
--shard`, so the plan and the shards split identically. Not the cache entry:
GitHub can evict it while the shards wait in the queue, which takes hours on a
busy day, and a shard that read another table would split its cell
differently from its siblings. A cell's
pytest is interrupted at 130 minutes at most (less when the run's budget has
less left), before the job's timeout, so it still writes its junit report and a shard that ran too long records what it
finished. A failed case only raises its recorded time: a case that fails in
seconds says nothing about how long it runs when it passes, and recording that
time would plan its cell as if it did.

**Small cells share a job.** Each job pays its own setup (checkout,
toolchain and store restores, the build tree's download: a median of 1.5 to 1.9
minutes in the December 2026 runs), and the cells of
one driver often build the same sim (every xrtsim and opaesim cell builds the
default driver). So `plan` packs every single-shard cell planned under
`PACK_BELOW_S` (30 minutes) with the other small cells of its driver and XLEN,
longest first, into jobs of at most `SHARD_BUDGET_S`. A packed job is named by
its categories joined with `+` (`tests (debug+scope+stress, opaesim, 32)`), runs
their cases in one `-m` expression, and provisions the union of their needs.
The `sim_gate` suites, `vulkan` and `logic_gate` are never packed: each has a
job, a budget or steps of its own (`PACK_EXEMPT`).

**A hung case fails alone.** Each case is killed (its whole process group)
after `VX_CI_CASE_TIMEOUT_FACTOR` (4) times the wall time CI recorded for it,
plus its sim group's build, never under `VX_CI_CASE_TIMEOUT_MIN` (1800 s), or
under that plus `COLD_BUILD_S` (2400 s) for a case that builds an RTL engine's
model: on fsim a 32-thread core compiles cold for 1400 to 2200 s on a hosted
runner, and a build killed part way leaves nothing in the class store; Verilator
keeps nothing between runs and took about 2000 s for a 64-thread core
(`verilator_only` cases). A lower limit would fail the case on every run. A
case with neither a recorded time nor an `est_s` gets no limit but the job's
interrupt: nothing bounds its runtime, and a floor under it would fail it on
every run. A case's own `timeout:` wins
(`testcase.case_timeout`). Under that limit the case
also gets `VORTEX_CP_POLL_TIMEOUT_S` of half of it, so a device command the CP
leaves unretired aborts with the driver's queue and CP diagnostic instead of
spinning until the kill.

A shard compiles a sim once for the cases that share it, in the first of them
it runs, so the planner weighs a sim build once per shard, not per case. The
cases of one sim stay in one shard; a group over the budget is cut into pieces
that each carry the build. Each case reports the seconds its own sim builds
took (`blackbox.sh` and the `sim_build` fixture append them to
`VX_BUILD_TIMES`; conftest writes their sum as the case's junit property
`build_s`), and the recorder records that build apart from the case's time,
at what a warm cell measured. A cell is warm when it restored a class store
saved on its fsim tools (`VX_STORE_WARM`, written beside `build_s` as
`store_warm`); a cold one compiles every class, so its build (or one from a
report without `store_warm`) only seeds a case with none recorded, and a cold
run never raises the table. The recorder holds a cold cell's build apart, as
the case's cold cost (`build_cold`), the last one a cold cell measured. The
plan job plans twice, on warm and on cold builds (`testcase.py matrix
--builds=cold`), and the setup job looks up a class store on the run's fsim
tools for each XLEN: when either has none (a new fsim), or was saved at a
commit whose RTL inputs (`hw/`, `VX_config.toml`, `VX_types.toml`,
`profiles/`) differ from the run's, or that commit cannot be resolved
(`ci/cache_store.py plan-builds`), the tests job runs the cold plan: a changed
module compiles its classes anew. The cold plan's jobs hand their shards
`VX_PLAN_BUILDS` so each splits its
cell as planned. `ci/wall_budget.py` checks both plans of each event and leg,
and no job of either over the cell's 130-minute interrupt. A case recorded with its build in its time seeds
the build with the difference. A report without `build_s`
falls back to the order its shard ran the cases in: the first of each sim
group paid the build. A shard holds at most 72 minutes of cases with each
sim build at its recorded cost, the 130-minute interrupt over 1.8 (the same cases
run up to 1.8 times slower on one runner than on another), and at most 60 minutes of the cases' own time, the
job's length once the class store is warm: the longest job bounds a run's
wall time. Small cells pack into jobs of at most 60 minutes. A case no run has recorded on its XLEN weighs
its `est_s`, else its time on the other XLEN, else 120 seconds; if no run has
timed it at either XLEN nor recorded its sim's build, the build weighs the upper
quartile of its driver's recorded builds on that XLEN. A run whose setup planned
cold builds records its cells' builds as cold (`store_warm` 0), as a store saved
before an RTL change recompiles the changed classes.

**The default branch goes first on the hosted runners.** The org's
workflows share 20 hosted job slots, and GitHub starts queued jobs in the order
they were queued, whatever their branch. These rules keep the default branch's
runs from waiting behind pull requests and behind each other:

| rule | where | effect |
|---|---|---|
| a push runs CI on the default branch only | `ci.yml` `on.push.branches` | a pull request's commit runs once (its `pull_request` run), not twice; a branch without a pull request runs CI by dispatch |
| a new push supersedes the previous run on the same pull request or branch, which is cancelled | `ci.yml` `concurrency` | a superseded commit frees its slots at once |
| the default branch's pushes share one concurrency group that never cancels the run in flight | `ci.yml` `concurrency` | GitHub keeps that run and only the newest push waiting, and cancels a waiting run a newer push replaces: a merge waits for at most one master run, never for a backlog. The newest run covers the skipped commits, as a push plans each cell from its last pass (below). The default branch's schedule and dispatch runs keep a group per commit |
| any run but a pull request's starts at most 16 cells at a time (`ci/wall_budget.py` `CELL_SLOTS`, which models it) | `ci.yml` `tests.strategy.max-parallel` | a pull request finds 4 slots free while a master run or a scheduled leg is in flight. The cells start longest first, so the cap lengthened neither of the measured runs: the cells of master run 52655911876 and of nightly leg 52664851105, replayed in plan order with their measured times, take 78 and 81 min on 16 slots or 20, against 97 and 88 min on 14 |
| optional: a pull request's `tests` run at most `CI_PR_MAX_PARALLEL` cells at a time (repository variable; unset, no cap) | `ci.yml` `tests.strategy.max-parallel` | one large pull request cannot hold the slots |
| a close cancels its pull request's CI run through the run's concurrency group, and a sweep on the close and every 10 minutes force-cancels the unfinished runs of closed pull requests | `cancel-closed-pr.yml` (§4.7) | a closed pull request's run, which nothing will merge, frees its slots |

The first rule costs a branch without a pull request its automatic run.
The cap is off by default because it is static: GitHub holds a capped run's
cells back even while the other slots sit idle, so a lone large pull request
would take up to 2.5 times longer (8 of 20 slots) with no default-branch run to
make room for. Set `CI_PR_MAX_PARALLEL` in the repository's variables (8
leaves 12 slots to the default branch) only when its runs still wait behind
pull requests; unset it again to remove the cap. Neither needs a change to the
workflow.

| event | drivers | tiers |
|---|---|---|
| `push` | the diff's (path table, below) | `smoke` |
| `pull_request` | the diff's (path table, below) | `smoke` |
| nightly legs (dispatches) | `rtlsim` and `simx`, one leg per driver and XLEN | `full`, `nightly` |
| weekly legs, Sundays (dispatches) | `xrtsim`, `opaesim`, `kriasim`, `host`, `profile`; `simx`, `rtlsim` (with `rtl`) | all, and all of `rtl-lint`; `smoke` |
| `workflow_dispatch` | the inputs | the inputs |

A push and a pull request plan only what their diff reaches: a diff of docs
runs no test cell. The scheduled runs are dispatches of `ci.yml`, one per
leg of `ci/schedules.py`, from `.github/workflows/ci_schedule.yml`: every
driver at every tier is 115 runner-hours, which no run fits in three hours on
20 slots, so the nightly and weekly coverage runs as legs that each do, two
hours apart, clear of `sim_parts` (05:00): `rtlsim-64` at 20:07, `simx-64` at
22:07, `rtlsim-32` at 00:07 and `simx-32` at 02:07, so a long rtlsim leg's tail
meets a lighter simx leg. Together
they plan every case the single weekly run did (`ci/test_wall_budget.py`). A
dispatch's `xlen` input narrows it to one build tree; its concurrency group carries its inputs, so two legs on one commit
never replace each other. A weekly leg (a cron on one day of the week) dispatches with `weekly=true`, which sets
`VX_CI_WEEKLY`: its run budget is 7 h rather than 3 (`ci/run_deadline.py`), and each job keeps its own timeout. GitHub can deliver a cron hours late (the 02:07 leg arrived at 09:20 on 2026-12-30), and a late leg would
share the slots with the next leg and the default branch's runs. A leg delivered more than `LEG_DEADLINE_S` (60 min)
after its cron is therefore not dispatched: the dispatch step warns and the next night's leg runs the same cases. The
deadline is at most the shortest gap between two legs (`ci/wall_budget.py`). A late leg capped at the 4 slots a master
run leaves free would take 5-6 h on the model, past the run budget.

GitHub has created every scheduled run of this repository 6.5-8.5 h late since 2026-12-18, so the legs are dispatched
on time from orcas1, the way the FPGA gate is (§4.4). `ci/schedule_dispatch.sh` runs `schedules.py --dispatch` from the
user's crontab every 15 minutes, from a clone of master it pulls first:

```
*/15 * * * * cd $HOME/dev/vortex_schedule_dispatch && git pull -q --ff-only && ci/schedule_dispatch.sh >> $HOME/.cache/vortex/schedule_dispatch.log 2>&1
```

It reads the slots in UTC, whatever the host's time zone. It dispatches each leg whose slot is within the deadline
and has no run yet, and the ASIC gate's nightly (04:00) while that workflow is armed. A leg's run is named
`CI leg <name>` (the dispatch input `leg`, ci.yml's `run-name`). A slot with a `workflow_dispatch` run of that name
since its time is done, whichever path dispatched it, and so is one whose leg
ran within 20 h before it (`LEG_REPEAT_S`): on the night a reorder moves a leg
later, it does not run twice. `ci_schedule.yml`'s crons stay as the fallback and dispatch the
same way, so a slot runs once. Two paths checking within seconds of each other could both dispatch; the second run
then waits behind the first in their shared concurrency group.

#### Selection by path

A push and a pull request plan no driver of their own. Each changed file plans
what the rows of `_PATH_ROWS` (`ci/testcase.py`) that name it give, at the
smoke tier, and every case it reaches by its `touches` or own sources on that
case's driver (`_reached`):

| changed file | plans |
|---|---|
| `sim/simx/` | simx, the `sim_gate` suites, `profile` |
| `hw/rtl/`, `hw/dpi/`, `sim/rtlsim/`, `hw/scripts/`, `third_party/cvfpu/` | rtlsim, the logic gate, the `sim_gate` suites; the AFU adds xrtsim, opaesim and kriasim, the display kriasim |
| `VX_config.toml`, `VX_types.toml`, `profiles/` | simx, rtlsim, the logic gate, the `sim_gate` suites, `profile` |
| `sim/common/`, `sim/foldsim/`; `sim/xrtsim/`, `sim/opaesim/`, `sim/kriasim/` | both engines and the suites; their shell's driver |
| `sw/`, `tests/` | simx and rtlsim, path-scaled; a `sim_gate` suite when it reaches one of its cases |
| a build file: `Makefile.in`, `configure`, `config.mk.in`, `VERSION`, any other `Makefile` or `*.mk` but a test app's, `ci/toolchain*`, the install scripts, `ci.yml`, `.github/actions/` | every smoke case of simx and rtlsim, the suites among them, with no path scaling |
| the harness (`HARNESS_PATHS`) | every driver and every smoke case, and all of `rtl-lint` |
| `hw/syn/`, `hw/unittest/`, `ci/synth_gate.py`, `ci/logic_gate.py`, the Beacon baselines | the logic gate alone |
| a catalog file, `.github/workflows/`, the planner's and gates' scripts with unit tests (`wall_budget.py`, `schedules.py`, `run_deadline.py`, ...) | only the cases that name them |
| docs and non-code: `docs/`, `*.md`, `LICENSE`, images, the FPGA and ASIC baselines | no test cell; `boundaries` and `complete` still run |
| any other file | every driver and every case (fail-safe) |

The last row keeps the allowlist safe: a new path is over-tested until a row
names it. `testcase.py lint` fails on a smoke case without `touches` (every
diff that plans its driver runs it) and on one whose own sources no row names;
it warns on a row of the cases that name it that no smoke case names. A plan with no
cell still runs a red `rtl-lint` shard.
A new toolchain (`VERSION`'s `TOOLCHAIN_REV` differs from the base's: a
cell's last pass, a pull request's base) is an indeterminate diff: every
driver at the event's tiers and all of `rtl-lint`, as the new prebuilts
rebuild every driver's sims and kernels. A toolchain cache miss alone (GitHub
evicted the entry) rebuilds the cache and plans as usual. A cell with no
passing run to compare against plans as an indeterminate diff too.

A push plans each cell from the newest commit where that cell passed
(`ci/last_green.py`), not from the previous push, nor from the newest commit
where the whole run passed. A cell is a (category, driver, XLEN), read from
the run's job names (a packed job carries several, a sharded cell passes when
all its shards do), or an `rtl-lint` key: an XLEN (all its lint jobs passed)
or one shard of a full lint. A cell that failed, was cancelled, or never ran
verified nothing, so the changes it carried stay in its diff until it passes.
Diffing from the previous push lets an RTL change escape: its own run fails
before rtlsim, the next push touches only SimX, plans simx alone and passes,
and master reads green over RTL that never elaborated. Diffing every cell from
the last whole-run pass keeps that property but lets one red cell drag every
cell's diff back with it: each push then plans every driver, takes hours, and
is red again. Per cell, a red cell re-runs alone: `matrix --cell-bases` plans
a cell when its own diff plans its driver or reaches its cases (or its
`sim_gate` suite), and `lint-plan --cell-bases` leaves out a shard whose own diff needs
no lint. A cell with no pass among the newest 100 runs, or any API failure,
has an indeterminate diff and is planned as one. A cell counts only when it
ran the smoke tier at least: a cell planned without it (a nightly leg's) names
its tiers in its job name, `tests (vulkan, simx, 32, 1/7, full,nightly)`, and
counts for nothing, as does a cell a dispatch ran on another engine than
fsim. Pull-request runs do not count (they tested a merge commit), nor do runs
on commits whose `ci/last_green.py` reads another `JOB_NAMES` (an older run
named a leg's cells without their tiers). The scan reads at most 40 counted
runs' jobs, and only the keys of the push's tier (`cell-keys --tier`), so its
API cost is bounded; a key no run in that window passed is indeterminate.

The same diff path-scales the cases (`testcase.py path_selected`). A pull
request diffs from its base (`matrix --changed-from`), a push cell from its
own last pass. A case that declares `touches` runs when the diff reaches one
of them or its own sources (`own_paths`: its catalog file, the app or make
directory that builds it, the scripts its `run` names); a case without
`touches` runs whenever its driver is planned. An
indeterminate diff, one that reaches a build file or the harness every case
runs through (`HARNESS_PATHS`: `testcase.py`, `conftest.py`, `test_runner.py`
and the modules and scripts it runs cases through), or one no row names, runs
every case of the drivers it plans. A narrowed cell's job names its cases (matrix `cases`,
pytest `--cases`) and is sized and sharded on them. A `sim_gate` suite's
cell runs whole, as the gate ledger selects it. A red cell runs whole too, whatever its
diff (`last_green.py --red`, `matrix --cell-red`): its failing case may declare
no `touches` the next diff reaches, and scaling it away would read green
over a failure that never re-ran.

### 4.2 `setup-vortex`

The cache and dependency boilerplate is one composite action,
parameterized by a profile — `lite`, or `full` when a cell needs SST or
gem5. It installs the baseline and Vulkan apt groups (`--all` for `full`):
`make tests` builds `unittest/gfx_tex_fmt`, which takes Vulkan's format enums
from `tests/vulkan/tex_fmt`. On a hosted runner the packages come from a
cache of their `.deb` files (`ci/apt_debs.sh`, about 150 MB), keyed on the
image's installed package set, so a job installs offline what an online
install gives that image (in run 52564600707 of 2026-12-29, the mirror's tail
fetches took 3.3 of the 4.2 runner-hours that went to apt). A new image misses and installs from the mirror; the `setup` job of a
push, schedule or dispatch run then saves its entry. A `prepare` input, true only in the
`setup` job, makes it populate the
caches on a miss; every other job only restores the toolchain, and fails at
once on a miss rather than running its tests against an empty `tools`. A job
that misses the third-party cache builds `third_party` itself from the pinned
submodules (about four minutes): matrix jobs can start hours after `setup`
saved the entry, and the repository's 10 GB budget may have evicted it by then.
Only the prepare job
saves, and only after its build succeeded: a combined restore-and-save step
would let any job that missed publish its unbuilt tree under the shared key,
which every later job then restores.

The toolchain cache key carries the commit the prebuilt tag resolves to. The
tag can be force-moved while a run is in flight, so a workflow resolves it once
(`ci/toolchain_rev.sh`, in its first job) and passes that identity to every
`setup-vortex` through the `toolchain` input; the prepare job installs from
that commit, not from the tag. A job that re-resolved the tag on its own would
look up a key the prepare job never saved.

### 4.3 `apptainer-ci.yml`

Validates that the build and a test slice work **inside the container** — an
environmental signal, not functional coverage. It is deliberately not folded
into `ci.yml`. It reuses `setup-vortex`, runs a SimX slice, and its weekly
run is offset from the host's so that a failure is attributable to the
container.

### 4.4 `fpga_gate.yml`

On the self-hosted runner with Vivado and the U55C card. It gates master's
head. One job, `images`, builds two whole GPUs as U55C images in parallel,
then runs the `workloads:` of `fpga_gate.yaml` on the card, one image after
the other. The job takes the toolchain `VERSION` pins through `setup-vortex`,
as every other job does: its `TOOLDIR` reaches the image trees over the one
their `config.mk` names.

| image | profile | flow | kernel clock |
|---|---|---|---|
| `fold` | `fullgpu64` with the image's `configs` (4 cores, the narrow TCU formats off) | Foldsim, the GPU RAM-folded into `bin/foldsim.xclbin` | 250 MHz |
| `flat` | `u55c_gate` (`fullgpu32` at 2 cores of 8 threads, issue width 1, small L1 caches, no L2, no ray tracing) | the native XRT image, `FREQ_SCALING=0` | 300 MHz |

Both cover the core, the tensor core (warp MMA, 2:4 sparsity on `fold`,
WGMMA), DXA and graphics: the workloads are `demo`, `vecadd`, `sgemm`,
`sgemm_tcu`, `sgemm_tcu_sparse`, `sgemm_tcu_wg`, `dxa_copy`, `gfx_tex`,
`gfx_raster` and `gfx_draw3d`, each with its card cycles against
`ci/baselines/fpga_image/<image>.json`. A workload's `configs` builds a
kernel variant (`-DSPARSE=1`) over its image's CONFIGS. Ray tracing runs on
`fold` alone (`rt_raycast`, a workload's `images:`): `flat` leaves the RTU
out to fit, so the folded image keeps it in coverage.

Ahead of the images, `ci/interface_gate.sh` (the catalog's `interface` case)
runs the module-interface check (V-IF-2) on the full-system top
(`Vortex_gpu`): a Vivado `-rtl` elaboration of `fullgpu64` at one cluster,
socket and core with `u55c_gate`'s core and cache sizes, with its L2 and
without, about 11 minutes each (17 GB). The XRT image runs the same check
beside its v++ build; this one fails in minutes, ahead of the images, and on
configurations neither image builds. Its verdict joins the run's, and a run
where it reached none records no SHA.

A run fails at 12 h (`timeout-minutes: 720`); an image build can take longer
(the October U55C builds took 19-20 h). The 12 h cap is provisional: it is set
again from the wall time of the first green image. The build trees live outside
the checkout, under `~/.cache/vortex/fpga_image/<image>`, so a checkout's clean
does not delete their checkpoints. The image gate never restarts a build.
The run's deadline interrupts it with SIGINT, which reaches make, v++ and
Vivado together; the gate waits for them to stop rather than killing make,
and reports a build error naming the step it resumes from. The next run
continues it with `--from_step` from the step after the last one Vivado
finished (its `<run>/.<step>.end.rst` marker, written once the step's
checkpoint is on disk), after copying its `prj.runs` aside as the one restore
point (the copy completes before the older one is removed); the dispatch
input `resume` (`--resume <image>=<vpl step>`) names the step instead.

A build records in its stamp the image's configuration (flags, flow, clock;
the toolchain is the baseline's identity, not the tree's), the commit it
started from, the hash of its RTL inputs (`hw/` but the ASIC flows and the
unit testbenches, `VX_config.toml`, `VX_types.toml`), the toolchain and its
source: a clone of the checkout pinned at that commit, `<tree>.src`, its
submodules linked to the checkout's, so a build resumed nights later reads
the RTL, scripts and runtime it began with. A finished image is reused while
its RTL and toolchain match HEAD's. When they differ, the gate moves its
tree aside (one previous tree kept) and builds the image again from HEAD's
pinned source; the XRT flow's `sources.txt` does not depend on the RTL, so
only a fresh tree sees the change. A finished image whose workloads never ran
runs them first, at its own commit. An unfinished build is never restarted
for an RTL or toolchain change that lands while it builds: the report, the
summary ("image built from <sha>, resumed at <step>"), a baseline and the
SHA the workflow records are that commit's (the older one, of two images;
an image of HEAD's RTL stands for HEAD), so the changes since stay ungated
and dispatch the next run. Each build is finished as its make returns; at
the deadline, a make the signal killed resumes in the next run, and one that
had returned keeps its result. It refuses to start
while another run holds the card, and every refusal exits 2, a build error,
so the run is not recorded as a verdict. Its verdicts are `BUILD-FAIL`,
`TIMING` (the kernel clock check), `RUN-FAIL`, `FAIL` (cycles out of the
band, or a workload with none recorded), `STALE`, `IMPROVED`, `NO-BASELINE`
and `PASS`.

Component synthesis on the U55C is gone: the component designs are measured
by `asic_gate` (Yosys) and `logic_gate` (Beacon).

GitHub cannot condition a schedule on the repository: a cron workflow that
checks for changes leaves an empty run behind on every quiet night. So the
workflow has **no schedule**. `ci/schedule_dispatch.sh` (cron on the
runner's host, every 15 min) runs
[`ci/fpga_gate_dispatch.sh`](../../ci/fpga_gate_dispatch.sh), which goes on
only within the gate's slot, 10:00 UTC Sunday to Friday (`schedules.FPGA_GATE`,
read in UTC whatever the host's time zone), and
dispatches when the runner is up, no gate run is queued or in progress, and
either master received an RTL update since the last gated commit (the state
file `fpga_gate.<repo>.sha`) or an image is still owed
(`fpga_image_gate.py --pending`): an interrupted build, which the night's
run resumes, or a built image whose workloads never ran. So an image that
needs 20 h takes two nights, each run ending at its 12 h cap, and a night
with no new RTL still resumes it.

**The runner is shared**, one job at a time: `sim_parts.yml` nightly from
05:00 UTC (dispatched on time, `schedules.SIM_PARTS`: GitHub delivered its cron
at 11:30-14:00, into the gate's window), the long tier's `lint_self_hosted`
cases on Saturdays from 12:00, and `logic_gate.yml`'s `gpu` and `split` groups
on demand. A gate run starts within an hour of its slot and ends by 23:00, so
it meets neither sim_parts (05:00-09:00 at the latest) nor the long tier (12:00
to 20:00; so no gate run on Saturday); `ci/wall_budget.py` checks both
windows. A `gpu` or `split` dispatch waits for the gate's run, up to 12 h, and
its 3 h deadline step stops it once it has waited 2.5 h: dispatch it outside
10:00-23:00 UTC, Sunday to Friday.

| behavior | detail |
|---|---|
| when it runs | an RTL update: the dispatcher found a change under `hw/` (but the ASIC flows `hw/syn/yosys`, `hw/syn/synopsys` and the testbenches `hw/unittest`), in the configuration TOMLs, in `profiles/u55c_gate.json` or the profiles the images build on (`fullgpu32`, `fullgpu64`), in `fpga_gate.yaml` (the fold image's configs), or in `ci/interface_gate.sh`. Or a manual dispatch |
| when the SHA is recorded | once the gate reaches a verdict, pass or regression. A red master is not rebuilt every night — the failed run is the record. A build error or an interrupted build does not record: the next night's dispatcher retries it, or resumes it with no new RTL |
| host setup | the crontab line in the script's header, and `gh` authenticated with a token that can dispatch workflows |
| diagnosis | the workflow summary is the gate's table: every image's clock check and every workload's cycles against its baseline, with the reason behind each verdict that is not a pass |
| artifacts | the report JSON; every image's build logs, timing reports and `xclbin.info` as one archive |

### 4.5 `asic_gate.yml`

Nightly, on hosted runners. It needs no license and no dedicated machine;
what it needs is time — from a minute to hours per design — so its
builds, the `yosys` builds of `logic_gate.yaml`, **fan out over four shards,
packed by measured time**. The run's budget is 7 h (`--budget 420`): `plan`
(25 min), a shard of at most 355 min (a hosted job stops at 360) and `report`
(10 min).

| job | does |
|---|---|
| `plan` | disarms the nightly, packs the builds into shards (`synth_gate.py --matrix --shards`), warms the toolchain cache |
| `synth` | one shard per job, its builds one after another, `fail-fast: false` — each design is an independent measurement |
| `report` | joins the per-build reports into one summary; re-arms the nightly after a build error |

The packing is longest first onto the least-loaded shard, by each build's
`build_time_s` in the last run's joined report (`ci/last_report.py`), else
by the per-DUT estimate. A long design runs alone and the short ones share
the rest. Four shards, the matrix's `max-parallel`, all start at once, so no
shard waits for a slot an earlier one frees. Four is what the 20 hosted slots
leave beside a `ci.yml` leg's 16 cells (the run overlaps `nightly-simx-32`
and, on Sunday, the weekly legs; §4), and it gives the longest build,
`core_simt`, a shard of its own: the 2026-12-30 builds that finished took
207 min together, `core_simt` timed out at the old 130-minute shard limit. A shard's peak memory is its
largest build's. Each build gets its own gate invocation, report and
`--timeout`: the shard's 345 minutes still left, less the estimates of the
builds after it, so a hung build cannot starve them. A build its shard has no time
left to start is reported as a build error, and a build that errored weighs
a whole shard the next night.

It pins master. The nightly **arms and disarms itself**. The workflow stays disabled between
qualifying pushes, and a disabled workflow's schedule never fires:

| step | where |
|---|---|
| arm | `ci.yml`'s `plan` job enables it on a push to master that touches `hw/`, `profiles/`, the configuration TOMLs, `VERSION`, `ci/gen_config.py`, the gate's scripts, `logic_gate.yaml`, `asic_gate.yaml` or baselines, or the workflow; an indeterminate diff arms it too. The diff runs from the newest earlier master push whose run reached the arming step: a push whose run a newer one replaced while waiting (§4.1) never armed, so its changes stay in the diff. It does not run from the last green commit: a red master would re-arm the same inputs on every push |
| disarm | the nightly run disables it as its first step, so a push that lands while it synthesizes re-arms the next night. The nightly is the 04:00 dispatch with `nightly=true` from `ci/schedule_dispatch.sh` (§4.1; GitHub delivers the schedule hours late), or the schedule as the fallback; a hand dispatch, without the input, leaves it armed. GitHub decides the schedule run at 04:00, while the workflow is still armed, and creates it hours late: when the night's dispatch (named `ASIC Gate nightly`) exists, that run stops before it disarms or synthesizes (`schedules.py --asic-nightly-done`) |
| retry | a build error, or a build that did not run (`NOT-RUN`: the run's 7 h budget expired while its shard queued), re-enables it; a pass or a regression is a verdict, and its run is the record. A build that did not run is reported apart, as a warning, never as a regression; a run in which no build ran fails its report job |

A quiet night creates no run. A manual run needs the workflow enabled first
(`gh workflow enable asic_gate.yml`).

`plan` warms the toolchain cache because the cache key carries the commit
the toolchain pin resolves to: refreshing the prebuilt toolchain misses it by
construction, and without the warm step a toolchain bump would surface as
every design failing at once. It does so in `plan` rather than a job of its
own, to save a queue hop on the saturated hosted pool.

**A hosted runner's 16 GB of memory bounds the build list, not its clock.**
Yosys holds the whole elaborated netlist in memory and offers no cap, so a
design that needs more does not fail — the VM is killed under it, and the
job ends with no report, indistinguishable from an infrastructure outage.
The whole GPU and the whole core are not on the `yosys` platform, and `llc`
and `vm` are opt-in there. The split builds run at `fullgpu64`'s 32 warps
x 32 threads, and their peak memory is not yet measured: a whole core at
16 x 16 already peaked at 20.7 GB. A build that does not fit is killed
silently rather than failing red, so a build found over budget moves to the
self-hosted runner.

### 4.6 `logic_gate.yml`

Manual dispatch only: the gate itself runs in `ci.yml` as the `logic_gate`
cell (§3.5). A dispatch runs Beacon on the catalog, or on the builds it names,
in one hosted job: it restores the toolchain, installs Beacon
(`ci/toolchain_install.sh --beacon`), runs the catalog's `run:` command
(`gate`, or `gate_asic` with `asic: true`; `against` adds `--against-rev`),
and renders its report with
[`synth_report.py`](../../ci/synth_report.py) into the workflow summary. The
artifacts are the report and, per design, the build log, the summary,
Beacon's deepest paths and the diff against the reference.

A manual dispatch with `gpu: true` runs the catalog's `gpu` case instead
(`gpu_asic` with `asic: true`), on the self-hosted machine: one build at a
time, up to two hours each, since each needs 36-43 GB of memory.

---

### 4.7 `cancel-closed-pr.yml`

Closing a pull request cancels nothing: a run started before the close keeps
its jobs on the hosted slots until it ends, and the `ci.yml` concurrency group
cancels a run only for a newer push. Two jobs free them.

| job | when | what |
|---|---|---|
| `release` | the pull request's `closed` event | joins the pull request's `ci.yml` concurrency group (`ci-pull_request-refs/pull/<n>/merge`) with cancel-in-progress, so GitHub cancels that run as the job is queued, before a runner takes the job |
| `sweep` | the `closed` event of a pull request of this repository, every 10 minutes, and on dispatch (`dry_run` lists without cancelling) | force-cancels each unfinished (`queued`, `in_progress`, `waiting`, `pending`, `requested`) `pull_request` run, of any workflow, whose commit is not the head of an open pull request: its pull request was closed, merged or not, or a newer push superseded the commit |

`release` needs no free slot: a concurrency cancel is GitHub's, made when the
job is queued, so a full queue cannot delay it. Its group must stay equal to
the one `ci.yml`'s `concurrency:` gives a `pull_request` event. A plain cancel
still runs the job that asks for `always()` (`complete`), and it waits for a
slot; the sweep's force-cancel stops it too. A reopened pull
request is open again, so its runs stay. The sweep lists the runs before the
open pull requests, so a run's pull request, if open, is always in the list;
any API failure cancels nothing. It skips its own run, itself a `pull_request`
run of a closed pull request.

The sweep's job waits for a hosted slot in the same queue as every other job,
and GitHub runs a 10-minute schedule hours late under load, which is why the
close cancels the CI run itself. A fork's `pull_request` run gets a read-only
token that cannot cancel, so on a fork's close only `release` runs (it needs no
token) and the fork's other runs wait for the schedule, which has the
repository's own token. Neither job checks out or runs pull request code. One
scheduled sweep runs at a time (a sweep whose job waits for a slot counts); the
next waits behind it and a newer one replaces that waiting run. A close has a
group of its own, so it never waits behind a sweep.

## 5. Running locally and coverage

`ci/regression.sh` is the local entry point into the same catalog:

```bash
./ci/regression.sh --all                      # every category, this tree's XLEN
./ci/regression.sh --test tensor              # a category
./ci/regression.sh --test "tensor and simx"   # any marker expression
```

Both wrap `pytest [-m …] ci`. The script also holds the four host flows that
do not fit the common shape — `dtm`, `sst`, `gem5`, `cupbop`. They are
multi-step flows with special builds, so they stay as shell functions that
the catalog's `via: script` cases call through an internal `--run <flow>`.
Users reach them like any other category, with `--test <flow>`.

### 5.1 Graphics and Vulkan coverage

The graphics stack is swept along the **fixed-function axis** — each of TEX,
RASTER and OM either present in hardware or emulated in SIMT software —
because that boundary is the recurring graphics bug surface.

| coverage | category | cases |
|---|---|---|
| each fixed-function unit alone, and all three | `graphics` | `gfx_tex`, `gfx_raster`, `gfx_om`, `gfx_draw3d` |
| early-Z | `graphics` | `gfx_earlyz-*` |
| every hardware/software combination | `vulkan` | `ff-*`, from all-hardware to `ff-all-sw` |
| ray tracing and hybrid frames | `vulkan` | `rt-*`, `gfx-rt-*`, `gfx-multidraw` |

Combinations that need a software stage the driver does not yet route are
`known_issue`. They still build and run, so the coverage is tracked rather
than absent, and an `XPASS` announces when the support lands.

### 5.2 Adding a case

A new case in a catalog file is included in the plan automatically. No
workflow edit is needed; a new category needs only its file.

---

## 6. Design decisions

| decision | reason |
|---|---|
| pytest, not a custom runner | load, select, run and report is a solved problem; Python is already on the CI path |
| not `ctest` | it is CMake's, and Vortex builds with GNU Make only |
| YAML for the catalog | a list of records with comments; TOML is awkward for record arrays and JSON has no comments |
| baselines are checked in and updated only by the update command (X-EV-1) | a regenerated baseline is a reviewed diff; an auto-updated one hides regressions |
| an improvement fails a gate | it forces the gain to be recorded, so it can be defended |
| gates diagnose from the GitHub page | a nightly that needs a login to the runner to read is not read |
