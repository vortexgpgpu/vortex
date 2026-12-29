# AGENTS Guide for Vortex GPGPU Development

The entry point for **human contributors and AI coding agents**. It says where to read for each task and lists the build and run footguns. The coding and review rules are in the guide ([docs/guidelines/](docs/guidelines/README.md)), which stands on its own; this file holds no rule the guide lacks.

---

## 1. Documentation Map

### Rules and review
- [docs/guidelines/](docs/guidelines/README.md) — the coding rules: [principles](docs/guidelines/principles.md), [hard rules](docs/guidelines/hard_rules.md) and per-topic modules, cited by ID (`V-IF-2`, `C-SIM-1`, …)
- [docs/bug_fixes.md](docs/bug_fixes.md) — root cause, patches, perf/area/timing regressions
- [docs/review/code-review-policy.md](docs/review/code-review-policy.md) — change-impact classes (R0-R3), finding ratings, obligations; review skills in `.agents/skills/`
- [CONTRIBUTING.md](CONTRIBUTING.md) — fork/PR flow and `<type>/<name>` branch names

### Setup & build
- [docs/install_vortex.md](docs/install_vortex.md) — install and build setup
- [docs/building_toolchain.md](docs/building_toolchain.md) — building the toolchain components from source
- [docs/environment_setup.md](docs/environment_setup.md) — environment variables and toolchain layout
- [docs/fpga_setup.md](docs/fpga_setup.md) — FPGA targets
- [docs/kria_setup.md](docs/kria_setup.md) — AMD Kria KV260 (SoC) setup: kriasim, board images, demos

### Codebase orientation
- [docs/codebase.md](docs/codebase.md) — repo file-tree map
- [docs/designs/microarchitecture.md](docs/designs/microarchitecture.md) — pipeline and caches; [docs/designs/](docs/designs/) — every component's design doc

### Simulation, test & debug
- [docs/simulation.md](docs/simulation.md) — drivers (simx, rtlsim, xrt, opae) and `blackbox.sh`
- [docs/testing.md](docs/testing.md) — running apps, regression suites, architecture overrides, adding tests
- [docs/simobject.md](docs/simobject.md) — SimX units, ports and timing
- [docs/debugging.md](docs/debugging.md) — `--debug` traces, VCD, scope, SimX-as-oracle; [docs/kernel_debugging.md](docs/kernel_debugging.md) — GDB/OpenOCD
- [docs/designs/continuous_integration.md](docs/designs/continuous_integration.md) — CI tests and gates
- [docs/perfetto_analysis.md](docs/perfetto_analysis.md), [docs/synthesis_analysis.md](docs/synthesis_analysis.md) — trace and PPA analysis

---

## 2. Build & Toolchain

- **Out-of-tree, one build directory per variant** (`build32/`, `build64/`, `build_fpga64/`, ...):
  ```bash
  mkdir -p build && cd build
  ../configure --xlen=32 --tooldir=$HOME/tools   # or --xlen=64
  ./ci/toolchain_install.sh                      # first time only
  make -s
  ```
- **Re-run `../configure` from `build/`** after a `git pull`, a Makefile or `*.toml` edit, or adding a build directory. It regenerates `VX_config.h` and the `*.vh` headers; a stale one silently splits SimX from the RTL. Never patch around it with `-DVX_CFG_*` (X-CFG-1).
- **`ccache` can serve stale objects** (e.g. `fmt::v8` link errors): retry with `CCACHE_DISABLE=1` before debugging.
- **Toolchain changes ship through `vortex-toolchain-prebuilt`** (H-1): pushing a component's source repo alone changes nothing for Vortex or CI.

---

## 3. Bug Fixes

Follow [docs/bug_fixes.md](docs/bug_fixes.md): fix the root cause (B-1), add the failing case (B-2), and fix a perf, area or timing regression in the commit that caused it (B-3).

---

## 4. Testing

- **Run every test command from `build/`**; the generated `ci/` scripts assume it.
- **`CONFIGS` reach the app through its config stamp.** `blackbox.sh` builds the driver and the app with the run's `CONFIGS`, and the test makefiles rebuild a kernel when its flags (the register count included) change; an app built outside a makefile with a config stamp must be rebuilt by hand ([testing.md](docs/testing.md#architecture-overrides)).
- **`make tests` builds with default macros.** There is no `--rebuild` option.
- **`ci/regression.sh` lists the tested configurations**; start from it, not from ad hoc ones.
- **xrt covers the integration layer** (CP, AFU, host memory); rtlsim covers unit RTL.
- **Before opening a PR: `ci/precheck.sh` passes, including the gates it lists** ([X-EV-10](docs/guidelines/shared/evidence.md)); an R2/R3 change is self-reviewed with the `code-review` skill ([policy §2](docs/review/code-review-policy.md)).
- **Tests check correctness, gates check cost.** A red `sim_gate`, `logic_gate`, `fpga_gate` or `asic_gate` is a measured change: see [evidence.md](docs/guidelines/shared/evidence.md).

---

## 5. Living Document

- Add a footgun here, in one line, when the next contributor will hit it. A coding or review rule goes in its guide module with an ID, a strength, a Why and a Check ([changing a rule](docs/guidelines/README.md#changing-a-rule)), never only here.
- Remove what has gone stale. Link to topic docs; do not copy them.
- No branch-local `AGENTS.md` variants.
