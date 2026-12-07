# AGENTS Guide for Vortex GPGPU Development

This is the canonical entry point for **both human contributors and AI coding agents** working on Vortex. It captures the *rules* — invariants, conventions, and footguns — that every change should respect. Build/test/debug *recipes* live in the topic docs linked below.

---

## 1. Documentation Map

### Setup & build
- [docs/install_vortex.md](docs/install_vortex.md) — initial install + build setup
- [docs/building_toolchain.md](docs/building_toolchain.md) — building Verilator, RISC-V GNU, LLVM, compiler-rt, musl, POCL, CIRCT, Foldsim from source
- [docs/environment_setup.md](docs/environment_setup.md) — environment variables and toolchain layout
- [docs/fpga_setup.md](docs/fpga_setup.md) — FPGA target setup

### Codebase orientation
- [docs/codebase.md](docs/codebase.md) — repo file-tree map
- [docs/designs/microarchitecture.md](docs/designs/microarchitecture.md) — pipeline & cache architecture
- [docs/designs/cache_subsystem.md](docs/designs/cache_subsystem.md) — cache subsystem details
- [docs/hardware_library.md](docs/hardware_library.md) — `hw/rtl/libs/` reference

### Coding conventions
- [docs/guidelines/](docs/guidelines/README.md) — the rule set: [principles](docs/guidelines/principles.md), [hard rules](docs/guidelines/hard_rules.md) and per-topic modules (shared, Verilog, C++). Rules are cited by ID (`V-IF-2`, `C-SIM-1`, …)
- [docs/coding_guidelines_cpp.md](docs/coding_guidelines_cpp.md), [docs/coding_guidelines_verilog.md](docs/coding_guidelines_verilog.md) — section indexes into the modules

### Simulation & test
- [docs/simobject.md](docs/simobject.md) — SimX framework: units, ports, timing rules, library units
- [docs/simulation.md](docs/simulation.md) — driver modes (simx, rtlsim, opae, xrt) and blackbox usage
- [docs/testing.md](docs/testing.md) — test and regression flow
- [docs/debugging.md](docs/debugging.md) — debug traces (`--debug`), VCD (`--vcd`), scope, trace_csv
- [docs/kernel_debugging.md](docs/kernel_debugging.md) — debug-mode hardware support (GDB/OpenOCD)
- [docs/perfetto_analysis.md](docs/perfetto_analysis.md) — Perfetto trace and analysis
- [docs/synthesis_analysis.md](docs/synthesis_analysis.md) — synthesis/PPA analysis

### Process
- [CONTRIBUTING.md](CONTRIBUTING.md) — public fork/PR contribution flow and the `<type>/<name>` branch naming types
- [docs/bug_fixes.md](docs/bug_fixes.md) — bug-fix discipline (root-cause vs patch)
- [docs/review/code-review-policy.md](docs/review/code-review-policy.md) — change-impact classes (R0-R3), review obligations and waivers
- [docs/continuous_integration.md](docs/continuous_integration.md) — CI pipeline
- [docs/designs/](docs/designs/) — accepted designs (implemented)

---

## 2. Build & Toolchain Rules

See [docs/install_vortex.md](docs/install_vortex.md) for the full recipe. The non-negotiable rules:

- **Out-of-tree.** From the repo root:
  ```bash
  mkdir -p build && cd build
  ../configure --xlen=32 --tooldir=$HOME/tools   # or --xlen=64
  ./ci/toolchain_install.sh                # first time only
  make -s
  ```
- **Separate build dirs per major variant** (`build32/`, `build64/`, `build_fpga64/`, ...) to avoid config/tool contamination. Never reuse one build dir for incompatible configurations.
- **`configure` generates a runnable tree** by copying and instantiating `ci/`, `runtime/`, `sim/`, and `tests/` into `build/`. For execution and test automation, *always* prefer the generated scripts/Makefiles under `build/` over the source-tree `.in` files.
- **Re-`../configure` from `build/`** whenever you `git pull`, edit source Makefiles, edit `VX_config.toml` / any `*.toml`, or add/remove a build-participating directory. Symptom of forgetting this: stale binaries, missing targets, or "I edited this Makefile and nothing happened."
- **Always ensure the build is current before running any test or app** — re-run `../configure` from `build/` first. `configure` regenerates `<build>/sw/VX_config.h` and `<build>/hw/*.vh` from `VX_config.toml`, but only when the toml is newer (it guards on mtime). The simx/RTL **cores `#include` this generated header**, so a stale header makes a core compile against old config values and silently diverge from the toml — and from the runtime/RTL, which re-expand the config every build. This is a real footgun: a stale `VX_config.h` once made SimX run a write-back D-cache while the toml/RTL were write-through, producing SimX-only wrong results. **Never** work around such a divergence by injecting `-DVX_CFG_*` overrides into a Makefile — that masks the stale artifact and fights the config system. The toml is the single source of truth; fix it by re-`configure`-ing.
- **`ccache` can serve stale objects on `fmt`-version mismatches** (typical symptom: `fmt::v8` undefined-reference link errors in sim builds). Before deep-diving, retry with `CCACHE_DISABLE=1`.
- **Toolchain changes must ship through `vortex-toolchain-prebuilt`.** Vortex never builds its toolchain components from source: `ci/toolchain_install.sh` (used by CI and by every fresh `TOOLDIR`) downloads prebuilt binary tarballs from the `vortex-toolchain-prebuilt` repository at the tag pinned in `VERSION` (`TOOLCHAIN_REV`), resolved at run time. So any change to a component packaged there (mesa, pocl, LLVM, RISC-V GNU, libc/libcrt, Verilator, ...) is invisible to Vortex until the corresponding tarball is repackaged, committed to `vortex-toolchain-prebuilt`, and the pinned tag is moved — pushing the component's source repo alone does nothing for CI. Landing order for a coupled change: component source repos first, then the prebuilt refresh (tarballs + tag push), then the Vortex push **last, immediately after**, so the CI run the Vortex push triggers already downloads matching binaries.

---

## 3. Bug-Fix Rules

See [docs/bug_fixes.md](docs/bug_fixes.md) for the full rationale and examples. The rules:

- **Fix root causes, not symptoms** (B-1). Diagnose before patching.
- **Don't paper over upstream regressions** or mask bugs with fallback paths and suppressed warnings.
- **A perf, area or timing regression is fixed in the commit that caused it** (B-3), or justified on that commit's terms with proof that the cost is inherent; never by improving another part of the system (whole-design congestion: docs/bug_fixes.md §6 step 6). Attribute every regressed case to a commit before writing any fix (docs/bug_fixes.md §6).
- **Don't add legacy API compatibility or fallback code** unless it is explicitly required for the change.
- **If a patch is genuinely unavoidable** (e.g. blocked by an external dep), label it as a patch explicitly *in the commit message* and pair it with a follow-up to do the proper fix.

---

## 4. Testing & Verification Rules

See [docs/testing.md](docs/testing.md) and [docs/debugging.md](docs/debugging.md) for recipes. The rules:

- **All test commands run from `build/`.** The generated `ci/` scripts assume it.
- **`CONFIGS` must match on both sides.** `blackbox.sh` only rebuilds the driver. If your test was compiled with `-DVX_CFG_NUM_THREADS=4`, blackbox can't fix that — rebuild the app first:
  ```bash
  make -C tests/regression/<app> clean
  CONFIGS="-DVX_CFG_NUM_THREADS=8 -DVX_CFG_EXT_TCU_ENABLE" make -C tests/regression/<app>
  CONFIGS="-DVX_CFG_EXT_TCU_ENABLE" ./ci/blackbox.sh --driver=simx --app=<app> --threads=8
  ```
- **`make tests` / `make -C tests/regression` build with *default* macros.** Use `CONFIGS` + explicit per-app rebuild for non-default configurations.
- **There is no `--rebuild` option.** `blackbox.sh` re-makes the driver on every run, and make rebuilds it on any source or flag change.
- **Keep smoke/regression runs lean.** Don't enable debug or perf collection unless the run is explicitly for debug or measurement.
- **xrt is the canonical path for the integration layer (CP, AFU, host memory); unit RTL breadth runs on rtlsim.**
- **`ci/regression.sh` is the canonical source of tested configurations.** Use it to discover supported parameter combinations before inventing ad hoc ones.
- **CI tests ensure correctness; gates ensure quality.** A failed test is a bug; a red gate (`perf_gate`, `model_parity`, `logic_gate`, `fpga_gate`, `asic_gate`) is a measured change in cost or model fidelity ([continuous_integration.md §1](docs/designs/continuous_integration.md#1-overview)).
- **Golden data** (perf, synthesis and Beacon baselines, reference images) is regenerated only by its update command, with the CI toolchain, by a human or an agent the maintainer delegated that re-record to, never hand-edited (X-EV-1); a red gate means real cycles, Fmax or area moved — root-cause it ([B-3](docs/bug_fixes.md#6-performance-and-area-regressions)). See [shared/evidence.md](docs/guidelines/shared/evidence.md).
- **Beacon first for RTL that can move timing; synthesis only to confirm** (X-EV-4): `ci/logic_gate.py -b <dut> --against-rev HEAD` after each edit; a red `logic_gate` is a regression: fixed, or proven inherent per B-3 before it is re-recorded per X-EV-1 (X-EV-5). Recipes: [continuous_integration.md §3.5](docs/designs/continuous_integration.md), [Beacon's docs/beacon.md §6.3](https://github.com/orcaslab/beacon/blob/main/docs/beacon.md).
- **SimX is the RTL's timing model — keep them in lockstep** (X-EV-3, C-SIM-3): a cycle-moving change on either side lands with the other, and a `model_parity` case (`ci/testcases/core.yaml` + per-extension parity categories) shows it. Never widen a parity tolerance to absorb a divergence.
- **When RTL debugging stalls, switch to the SimX-as-oracle pattern.** For numerical bugs, deep pipeline races, or any failure mode where rtlsim is "close but wrong": (1) build/extend the SimX C++ model so it mirrors the *new* RTL architecture and gets to PASS; (2) add matching trace dumps to both SimX and RTL (cycle, FU events, SRAM addresses+data, hazards) — same CSV format on both sides; (3) diff trace files — the first divergence is the bug. Don't keep guessing from output values; localize via trace diff. See [docs/debugging.md](docs/debugging.md#simx-as-oracle-for-rtl-debug).

### Smoke tests

```bash
./ci/blackbox.sh --driver=simx --app=demo
./ci/blackbox.sh --driver=simx --app=sgemm --args="-n16"
```

### Regression suites

```bash
make -C tests/regression run-simx
make -C tests/regression run-rtlsim
make -C tests/opencl     run-simx
make -C tests/opencl     run-rtlsim
```

### Architecture overrides

`blackbox.sh` exposes the common knobs directly: `--clusters=`, `--cores=`, `--warps=`, `--threads=`, `--l2cache`, `--l3cache`, `--debug=`, `--vcd`, `--perf=`. For anything not exposed as a flag, use `CONFIGS="-D..."` (all parameters take the `VX_CFG_*` prefix — e.g. `-DVX_CFG_NUM_THREADS=8`, `-DVX_CFG_EXT_TCU_ENABLE`). Baseline parameters live in `VX_config.toml` and `VX_types.toml` at the repo root — edit those only when an override is needed for *all* builds, and re-`configure` afterward.

```bash
./ci/blackbox.sh --driver=simx --app=sgemm --clusters=1 --cores=2 --warps=4 --threads=4 --l2cache
```
OR

```bash
CONFIGS="-DVX_CFG_NUM_THREADS=4 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_TYPE_TFR -DITYPE=bf16 -DOTYPE=fp32" ./ci/blackbox.sh --driver=rtlsim --app=sgemm_tcu
```

### Roofline Analysis

`ci/roofline.py` runs a kernel via `blackbox.sh`, optionally sweeps microarchitecture knobs to maximize IPC (`--config=fast|random|best`, comma-lists as search spaces), and plots a FLOP/cycle roofline. Run it from a configured build directory. `--perf=7` (the default) is required for the memory-traffic counters that place the measured point; pass the kernel's total FLOPs via `--flops`. The default compute roof models the scalar FPU — for TCU kernels pass `--peak-flops` explicitly.

```bash
python3 ci/roofline.py --app=sgemm --driver=simx --args="-n128" --flops=4194304 \
  --cores=1 --warps=4 --threads=8 --issue-width=2 --plot --output=sgemm_roofline.png
```

---

## 5. Design & Architecture Rules

- **Principles** ([docs/guidelines/principles.md](docs/guidelines/principles.md)): area first, then performance; align with mainstream GPUs (NVIDIA first) and the CUDA, HIP, OpenCL and Vulkan stacks; isolation; SimX and RTL as one design; evidence over argument; root cause; simplicity; correctness in every configuration.

- **Vivado floating-point IP latency is an Fmax knob, and it is already at its maximum.**
  - `hw/scripts/xilinx_ip_gen.tcl` sets each `floating_point` IP's `C_Latency`. More cycles means more internal pipelining, up to a per-operation maximum; Vivado rejects any value above it.
  - The single-precision maxima on V80 and U55C are: FMA 16 (`Medium_Usage`; 19 with `Full_Usage`), divide 28, square root 28, multiply 8, add 11. `xil_fma`, `xil_fdiv`, `xil_fsqrt` and the TCU's `xil_fmul`/`xil_fadd` already use them, so FMA with `Full_Usage` (more DSPs) is the only headroom left.
  - A change must move together: `C_Latency`, the matching `VX_CFG_*_LATENCY` in `VX_config.toml` (checked by the `STATIC_ASSERT`s in `hw/rtl/fpu/VX_f*_unit.sv`), and the SimX timing that reads it.
  - This applies only to `FPU_TYPE_DSP`. The STD FPU's div/sqrt latency is fixed by its SRT stage count, and only its FMA latency is configurable.

- **Pipeline isolation** ([V-ISO-1…6](docs/guidelines/verilog/pipeline_isolation.md)): extensions attach at the extension points (an execution unit behind dispatch, decode, the uop sequencer, the existing scheduler hooks, memory), never inside the shared pipeline; anything else needs the V-ISO-6 justification and the maintainer's approval. The change-impact classifier raises such a change to R3.

- **Design docs** ([X-DOC-1…5](docs/guidelines/shared/design_docs.md)): extend the component's doc before creating one; update every doc the change affects in the same PR; the first figure is the numbered architecture that section 3 walks, and section 4 lists the optimizations with their gain and cost.

- **SimX Cardinal Rule** ([C-SIM-1](docs/guidelines/cpp/simx_modelling.md)): units communicate only through their ports and event links; never reach across the ownership hierarchy.

---

## 6. Coding Conventions

The rules are in [docs/guidelines/](docs/guidelines/README.md); the ones contributors trip over most:

- **Layering** (X-LAY-1, X-LAY-3): `sw/{kernel,runtime}` and `sim/`, `hw/` never reference each other; shared ABI goes in `sw/common/`. Enforced by [ci/check_sw_sim_boundary.sh](ci/check_sw_sim_boundary.sh).
- **Comments** ([X-CMT-1, X-CMT-2](docs/guidelines/shared/comments_naming.md)): default to no comment; never name a task, PR, issue, phase or fix, or the other layer's internals (one `// Mirrors:` / `// Modelled by:` pointer to the twin is allowed); no `// removed code` breadcrumbs.
- **`RTL_PKGS` is for `VX_*_pkg.sv` only** (X-LAY-4).
- **Library RTL defaults to `TRACING_OFF`.** Modules under `hw/rtl/libs/` are excluded from VCD by default to keep waveform size manageable. Toggle per-file with `TRACING_ON`/`TRACING_OFF`, or globally with `CONFIGS="-DTRACING_ALL"`.

---

## 7. Living Document Policy

This file is versioned alongside the code and evolves with it. Both humans and agents are expected to update it:

- **Add a rule** when you discover a footgun the next contributor will hit. Include the *why*. Coding rules go in their module under [docs/guidelines/](docs/guidelines/README.md#changing-a-rule), with an ID, a strength, a Why and a Check.
- **Update or remove a rule** that's gone stale. A stale rule is worse than no rule.
- **Don't duplicate** content from the topic docs in `docs/`. AGENTS.md links; the topic doc explains.
- **Branch-specific addenda are forbidden.** No branch-local `AGENTS.md` variants: if a rule is general, promote it here; project-tracking details stay out of the repo docs.
