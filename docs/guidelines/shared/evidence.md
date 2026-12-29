# Evidence

What a change must show, and how the measurements are kept honest. Recipes live in [testing.md](../../testing.md) and [continuous_integration.md](../../designs/continuous_integration.md).

### X-EV-1 · MUST · Golden data is regenerated only by its update command
- Golden data: rtlsim cycle baselines (`ci/baselines/sim_gate/`), synthesis and Beacon baselines (`ci/baselines/synthesis/`), reference images. It is never hand-edited, and a red gate is never "fixed" by bumping a number.
- Only the update command writes it (`pytest ci -m sim_gate --update-baselines`; `ci/{fpga,asic,logic}_gate.py --update-baseline`), with the CI toolchain pinned in `VERSION`, run by a human or by an agent under a dated, per-PR maintainer delegation. CI never passes those flags.
- The commit names the command and who ran it (`Re-recorded by: <name>` or `Re-recorded by: agent, delegated by the maintainer YYYY-MM-DD`).
- On a PR the re-record runs with `--against-rev $(git merge-base HEAD origin/master)`; the PR gives the per-entry delta, which the maintainer's approval of the PR covers, and every value that moved toward a looser bar is attributed to a commit and fixed or justified ([B-3](../../bug_fixes.md#6-performance-and-area-regressions)).

Why: a re-record absorbs whatever regression the recorded tree carries; review of the baseline diff is the only guard.
Check: the `golden-values` detector and the `golden-provenance` evidence check.

### X-EV-2 · MUST · No silenced test without a root-cause plan
A `known_issue:`, a wider `tolerance:` or threshold, smaller `args:`, or a removed or weakened case needs a stated, measured reason, the root-cause plan of [bug_fixes.md](../../bug_fixes.md) §3, and the maintainer's approval.

Why: each of these can turn a real failure green.
Check: the `test-coverage` detector and the `test-silencing` evidence check.

### X-EV-3 · MUST · SimX and RTL move in lockstep
- Any change that moves RTL cycles (pipeline structure, arbitration, queue depths, cache or memory behaviour) lands with the matching SimX timing-model change, and the reverse.
- A `check: sim_gate` case runs the same app and arguments on simx and rtlsim, on the one fullgpu64 image its suite shares (`ci/testcases/sim_{simt,tensor,graphics}.yaml`, plus `sim_variants.yaml` for a variant the image cannot hold). It requires an exact retired-instruction match, cycle agreement within the case tolerance (default 5 %), and rtlsim cycles within 2 % of the baseline.
- Never widen a tolerance to absorb a divergence; model the behaviour.
- A new hardware feature on the image extends a suite case that exercises it; a feature the image cannot build (a mutually exclusive variant) adds a `sim_variants` case.

Why: principle 4.
Check: the `simx-rtl-lockstep` evidence check; the `sim_gate` check.

### X-EV-4 · SHOULD · Beacon first for RTL that can move timing; synthesis only to confirm
- A change to a pipeline, arbiter, queue, interface or datapath runs `ci/logic_gate.py -b <dut> --against-rev HEAD` after each edit, on every DUT it reaches (`--tool beacon_asic` for the ASIC flow).
- Iterate on `<build>/beacon_diff.txt` until nothing fails. `beacon paths` shows a deep unit's paths op by op.
- Run synthesis once per change, on the DUTs whose depth moved, and feed the result back with `beacon validate`.
- A change that only the whole GPU assembles (cluster, socket, L2) also runs the `gpu` group (`ci/logic_gate.py -b gpu -j 1`).
- Beacon does not see wires, placement or congestion; a change that moves those still needs synthesis.

Why: Beacon finds a deeper path in minutes, where the nightly `fpga_gate` finds it hours later.
Check: the `logic_gate` CI cell, which runs whenever `sim_gate`'s rtlsim cells run.

### X-EV-5 · MUST · A red `logic_gate` is fixed or justified
- A unit that got deeper, or a design whose area grew past 5 %, is a regression: it is fixed or proven inherent per [B-3](../../bug_fixes.md#6-performance-and-area-regressions), and only then re-recorded per X-EV-1.
- A new entry does not escape this. A rewritten or renamed unit is compared with the parent revision's build of the DUT that held its predecessor (`--against-rev`). A new unit's first baseline and gate budget (`lut_budget`, `area_budget_um2`) come with the X-EV-8 table of every mechanism it adds; a budget taken from the change's own build alone is not evidence that the design fits it.
- `fpga_gate` and `logic_gate` measure the same `hw/unittest/*/VX_*_top.sv` wrappers through different flows, so a divergence between them is a finding, not noise.
- Keep `hw/syn/{xilinx,yosys}/dut/catalog.mk` in step when adding or renaming a DUT.

Why: logic_gate guards depth and area the way sim_gate guards cycles.
Check: the `logic_gate` CI cell.

### X-EV-6 · MUST · A test that did not run is not a pass
- Evidence is reported as `run`, `not run` or `failed`, and `not run` never counts toward an obligation.
- A PR says what ran, what did not, and why.

Why: silent gaps in evidence are how regressions land.
Check: review against the PR template.

### X-EV-8 · MUST · An added mechanism shows its own gain and cost
- A change that adds hardware structure for cycles, bandwidth or Fmax — a port, an engine, a replica, a buffer, a queue, a bank or a lane — measures that structure alone, built and not built: cycles on the `sim_gate` cases it targets (or Fmax and depth, for a timing structure), and Beacon area and depth (`beacon` and `beacon_asic`).
- Both sides run on a configuration that builds the structure. A gain measured where its generate branch is not built does not count.
- A change that adds several mechanisms gives one row per mechanism. A shared delta is not split by argument.
- The not-built side may be a temporary local edit; it need not stay in the tree.
- A structure that does not pay for its cost in the configurations that build it (principle 1) is removed. Turning it off by default does not justify it.
- Structure added for correctness (a bug fix, a forward-progress reservation) is exempt; B-2 and V-FP-1 cover it.

Why: the gates see only a change's net delta, and a new unit has no baseline at all, so a mechanism bundled with a real gain, or measured where it is not built, lands on argument (principles 1 and 5).
Check: review of the PR's evidence table; the `rtl-review` skill.

### X-EV-9 · MUST · Cover a change by extending existing tests first
- A feature, knob or fix is covered first by the tests already in the tree: existing kernels moved onto the new operation or API, a new check or round inside an existing kernel, a new argument, or a `configs` variant of an existing CI case.
- A new regression app, or a new CI case for an app, is added only when no existing test can reach the behaviour without losing what it already checks. The PR names the existing tests it considered and why none fits.
- A kernel written only to measure a mechanism (X-EV-8) stays out of the tree; the measurement and its numbers go in the PR and the design doc.

Why: every app and case is built and run by CI for the life of the repository, so a near-duplicate costs on every change after it; an existing kernel moved onto the new operation also tests it on code that already matters.
Check: review of the PR's test list; the `code-review` skill.

### X-EV-10 · MUST · The gates a change selects pass before its PR opens
- Before a PR is opened, and before review is asked for, every gate cell the diff selects passes on HEAD:
  - each `sim_gate` suite (`sim_simt`, `sim_tensor`, `sim_graphics`, `sim_variants`) whose `touches` the diff hits passes parity (instructions exact, the cycle gap within the case tolerance) and perf, or carries the re-record made by its update command and attributed per X-EV-1;
  - for RTL that can move depth or area (the `logic_gate` cases' `touches`), `logic_gate` on both platforms passes against the merge base (`BEACON_AGAINST_REV`): no unit deeper, or a deeper unit justified and accepted per X-EV-5.
- The selection is the pull-request plan's (an indeterminate diff selects every gate). Only a change for which it selects no gate is exempt.
- The PR states each gate as PASS with the command that ran it. A rebase that changes a gate's inputs needs the gate again.

Why: a gate first run by CI after the PR opens turns review into a wait on a red cell, and a PR whose evidence says only "run" hides whether it passed (X-EV-6).
Check: `ci/precheck.sh`, which lists the gate commands the diff selects and ends NOT RUN until the gate ledger (`ci/gate_ledger.py`, written by the gate cases) holds a pass for HEAD's inputs to every selected case; review against the PR template.

## What to run

### X-EV-7 · SHOULD · Run the evidence the change needs, and nothing whose outcome is already known
Before running anything, read the diff and decide what it can break. The table gives the minimum per kind of change; the PR names what ran (X-EV-6). A check whose result the diff cannot move is not run.

| Change | Minimum evidence | Not needed (known by construction) |
|---|---|---|
| RTL that can move depth or area | Beacon on every DUT the change reaches; with the knob off, identical (X-CFG-4) | synthesis, except once to confirm a depth move |
| RTL or SimX that moves cycles | the `sim_gate` suites the diff selects, passing (X-EV-10) | unaffected suites |
| SimX framework or speed only | host Ir or wall time on the reference kernels (C-EFF-3); parity and perf cycle-identical (C-EFF-4) | Beacon, rtlsim |
| `hw/rtl/libs/` | an equivalence argument for every existing user, or a new parameter defaulting to the old behaviour (V-LIB-3); Beacon on the DUTs that instantiate it | — |
| Bug fix | the case that failed before and passes after, shown failing on the parent (B-2) | sibling cases that cannot reach the change |
| Logic-identical rewrite (e.g. a simulator-miscompile workaround) | lint, and the failing case | Beacon, synthesis, `sim_gate`, sibling cases |
| New test, assertion or check | shown to fail on a known-bad tree, and to pass on the fixed one | — |
| Docs, comments only | none | everything |

Measurements that feed a baseline use the CI toolchain pinned in `VERSION` (`TOOLCHAIN_REV`), never a local build of a component.

Why: tests and gates are expensive, and a run whose outcome is known by construction adds cost without evidence.
Check: review of the PR's evidence table.
