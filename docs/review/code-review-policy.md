# Code Review Policy

Normative. The rules that classify a change live in
[change-impact.yaml](change-impact.yaml) and are applied by
[ci/change_impact.py](../../ci/change_impact.py). The coding and process rules
a review checks against are [AGENTS.md](../../AGENTS.md), the rule modules under
[docs/guidelines/](../guidelines/README.md) and [bug_fixes.md](../bug_fixes.md).
This policy adds no coding rules of its own, and neither do the review skills:
every check a skill lists points at a rule ID.

## 1. Two scales

**Change impact (R)** says how much care a change needs before it lands. It is
a property of the diff, computed before review.

| class | meaning | source |
|---|---|---|
| R0 | no effect on what is built, run or enforced | paths; comment- or whitespace-only diffs |
| R1 | local effect its own tests cover | paths |
| R2 | shared RTL, the SimX model, the software stack, the build, CI enforcement, golden data | paths (the ceiling for a path rule), evidence checks |
| R3 | a detected externally visible change, or a change to what CI enforces | detectors only |

**Every change with external visibility is R3**, whether it adds, changes or
removes. R3 never comes from a path; it comes from a detector that finds, in
the diff content:

- an RTL interface signal, modport or parameter (`hw/rtl/interfaces/`);
- a `VX_gpu_pkg` typedef, or an `INST_*` ISA encoding in `VX_gpu_pkg.sv` or
  `VX_define.vh`;
- an instruction the decoder starts or stops accepting (`VX_decode.sv`,
  `sim/simx/decode.cpp`);
- a logic change to a shared pipeline stage (`hw/rtl/core/` scheduler, CTA
  dispatch, fetch, ibuffer, issue, scoreboard, operand collection, dispatch,
  commit and slice wiring, and their SimX models; the list is
  [pipeline_isolation.md](../guidelines/verilog/pipeline_isolation.md#the-shared-pipeline));
- a `VX_types.toml` value (CSR, DCR, opcode, memory map);
- a `VX_CFG_*` knob added, removed or renamed, or its default or derivation
  moved (`VX_config.toml`, `configure`, `ci/gen_config.py`);
- an installed or shared ABI header (`sw/runtime/include`, `sw/kernel/include`,
  the `sw/common` headers `Makefile.in` ships, the `sw/common` ABI headers):
  a symbol added or removed, a macro value, a struct, union or enum layout, a
  prototype, or an intrinsic's definition (`vx_intrinsics.h`);
- an install rule or list, an exported toolchain path, or an ABI/ISA flag
  (`-march`, `-mabi`, target features) in a non-test Makefile;
- a toolchain pin in `VERSION`;
- a new workflow trust exposure;
- an existing test case changed or removed in `ci/testcases/` (its `args:`,
  `configs:`, drivers, XLENs, tier, tolerance, `known_issue:` or any other
  key), or a file's defaults changed; a new case is not a finding;
- golden data changed or removed: a value in `ci/baselines/`, a reference
  image or the Beacon calibration; new entries are not a finding;
- a gate tolerance, threshold or margin moved in the gate code
  (`ci/perf_baseline.py`, `ci/*_gate.py`, `ci/testcase.py`, ...);
- a clocking construct added or removed in `hw/rtl/`: a clock other than
  `clk`, a negative edge, an asynchronous reset, a latch or a `VX_clockgate`.

A diff that only touches comments or whitespace is never R3.
`change_impact.py replay` measures the R3 rate; there is no rate target.

**Finding rating (1-5)** says how bad a review finding is and what to do about
it. It is a property of the code, not of the process that produced it. One
scale serves both: there is no separate severity.

| rating | meaning | before merge |
|---|---|---|
| 5 | must fix: a correctness bug on a supported configuration; a broken contract (one side changed without the other); a MUST rule ([hard_rules.md](../guidelines/hard_rules.md)) broken; a missing obligation of the change's class; an opened trust boundary; a gate that would pass a regression | fix |
| 4 | should fix: a likely bug with a concrete failure scenario, or a design or SHOULD-rule issue for which a clearly better alternative exists | fix, or a waiver the maintainer grants (§6) |
| 3 | recommended: a real concern without a clearly better alternative, or a SHOULD rule departed from without a stated reason | the author decides, and says why |
| 2 | follow-up: a latent risk with a narrow trigger, a document that already disagreed with the code before the change (one the change makes wrong breaks X-DOC-2), or a concern for which no better alternative was found | tracked |
| 1 | a nit | none |

Every finding states:
- its rating;
- its **confidence** (high, medium, low);
- its **evidence type**: `static-proof` (the code shows it), `reasoned-risk` (a failure path argued from the code), or `missing-test` (nothing exercises it);
- the **rule ID** it breaks, or the principle it rests on when no rule covers the case ([docs/guidelines/](../guidelines/README.md)).

A finding without a concrete failure scenario or cost is not a finding.

A review lists its rating-5 findings by class: correctness bugs, broken
contracts and opened trust boundaries first, then evidence and gate findings,
then structure and hygiene MUST rules. The rating does not change with the
place in the list.

**A review proposes; it does not only criticise.** For each finding the reviewer
investigates a better alternative, starting from what the code already has: an
existing mechanism, an extension point
([pipeline_isolation.md](../guidelines/verilog/pipeline_isolation.md#extension-points)),
or a smaller form at the right layer. The reviewer states it concretely (where
the logic lives, what it reuses, what it costs) and says why it is better: logic
cost, cycles, depth, isolation or risk. "Fix this" is not an alternative.

A concern for which the reviewer finds no better alternative is rated at most
2, and the review says that no alternative was found. Correctness bugs, broken
contracts and MUST rules are exempt from that cap: their alternative is the
correct form.

A departure from a SHOULD rule that the commit message or the PR explains is
not a finding. The reviewer may rate it 3 or 4 only when the stated reason does
not hold, and says why.

**The order of attention.** A review reads the change in five tiers and spends
its effort in this order:
1. **Design:** the right unit and extension point; a better alternative; the
   budget in area, depth and cycles.
2. **Correctness:** contracts, handshakes, forward progress, edge
   configurations, XLEN 32 and 64.
3. **Evidence:** the change's row of the evidence matrix
   ([evidence.md](../guidelines/shared/evidence.md#what-to-run)) is met, and
   nothing counted is `not run`.
4. **Maintainability:** simplicity, naming, self-documenting code, comments.
5. **Style:** only what no tool checks, rated at most 2. Style that a
   formatter or the CI `style` job reports is not a review finding: the author
   runs the formatter on the lines the change adds (`git-clang-format`, not a
   whole-file reformat). A MUST rule enforced by a style tool, such as V-STY-5
   (no blanket `lint_off`), stays a review finding.

**A design note before the code.** A new unit, a new hook into a shared stage,
a change that would need V-ISO-6, a new ISA extension, or a cross-subsystem
change starts with a one-page note ([design_note_template.md](design_note_template.md)),
reviewed before the implementation. The PR's V-ISO-6 justification is then that
note with its numbers measured. Smaller changes may skip it.

## 2. What each class requires

Vortex has one maintainer. No rule below asks for a second human.

| class | review | evidence | approval |
|---|---|---|---|
| R0 | none | CI | none |
| R1 | author | the change's own tests | none |
| R2 | a review of every changed hunk against the rules, with the `rtl-review` or `simx-review` skill for the areas touched | named in the PR: what ran, what did not and why; Beacon (`logic_gate`) for RTL that can move timing; a `model_parity` case for a change that moves cycles | maintainer |
| R3 | R2, plus a review agent that did not write the change | R2, plus the obligation of the contract (§3) | maintainer, recorded in the PR |

An R3 change from an outside contributor needs the maintainer's approval;
the review agent's report is advisory input to it.

**A commit carried by more than one open PR is reviewed once.** The later PR
is stacked on the earlier one's branch, so the commit exists once; the review
happens in the PR that lands first, and the others cite it. A review fix is
made there and reaches the stacked PRs by rebase.

**A test that did not run is not a pass.** Evidence reports `run`, `not run`
or `failed`, and `not run` never counts toward an obligation.

## 3. Contract obligations

| detector | the change must also show |
|---|---|
| `rtl-interface`, `gpu-pkg-types` | every instantiation updated in the same change; rtlsim or xrt elaborates; Beacon clean on the units that use it; the SimX mirror of the struct, if any, matches |
| `isa-localparams`, `isa-decoder`, `isa-encoding` | the RTL decoder, SimX, runtime, kernel library and LLVM agree; an ISA test covers the instruction; a toolchain change follows the landing order (AGENTS.md §2) |
| `config-knobs` | the profiles, the CI catalog and the docs that name the knob are updated; a moved default names the parity and perf cases that show its effect, and the perf baselines are re-recorded per X-EV-1, never by CI |
| `sw-common-abi`, `installed-api` | the host writer and the device or model reader change together; the downstream consumers (PoCL, Mesa, chipStar, tests) build, or the prebuilts are refreshed first |
| `build-surface` | the installed tree and the toolchain it names are checked from a clean `make install` |
| `toolchain-pins` | the prebuilt tag exists with matching binaries before the change lands; an LLVM release move also moves `CLANG_FORMAT_MAJOR` in `ci/check_cpp_format.sh` and the `clang-format` pin of the CI `style` job |
| `workflow-trust` | the exposure is intended and stated; no self-hosted runner is reachable from a fork |
| `test-coverage` | each changed or removed case states why, with the measurement behind it; a coverage cut or a silenced failure carries the root-cause plan of [bug_fixes.md](../bug_fixes.md) §3 |
| `golden-values` | the update command that regenerated it and who ran it (X-EV-1); the per-entry delta, with every value that moved toward a looser bar (more cycles, lower Fmax, more area) attributed to a commit and fixed or justified |
| `pipeline-stage` | the V-ISO-6 justification of [pipeline_isolation.md](../guidelines/verilog/pipeline_isolation.md) in the PR: the goal and why no extension point reaches it; the isolated alternative built and measured; the gain over it; Beacon depth and area of every touched stage, default and knob on; knob-off identity (Beacon and `perf_gate` equal to the base); the maintainer's approval. A fix of the stage's own bug needs only the bug-fix obligations |
| `clocking` | the rule of [clocks_resets_power.md](../guidelines/verilog/clocks_resets_power.md) it relies on: a platform-boundary clock or reset (V-CRP-1, V-CRP-9), a library CDC primitive (V-CRP-9), or a gated clock that meets V-CRP-7 and V-CRP-8, with the case that gates and wakes the unit under traffic; anything else is reworked |
| `gate-thresholds` | the measured reason the bound must move; a widened bound is never the fix for a red gate |

## 4. Evidence checks

These report; they never raise a change above R2.

- **SimX/RTL lockstep.** RTL logic changed without SimX, or the reverse. The
  PR names the `model_parity` case that shows no cycle moved, or carries the
  matching model change.
- **Golden-data provenance.** A file under `ci/baselines/` or a reference image
  changed (also R3 through `golden-values` when an existing value moved). The
  commit message names the update command that regenerated it.
  Golden data is never hand-edited, and CI never re-records it; an agent
  re-records it only under the maintainer's delegation for that PR (X-EV-1).
- **Silenced tests.** A `known_issue:`, a wider `tolerance:`/threshold, smaller
  `args:` or a removed case (also R3 through `test-coverage`). Each needs the root-cause plan of
  [bug_fixes.md](../bug_fixes.md) §3, or is reverted.
- **Toolchain pin.** `TOOLCHAIN_REV` or another pin in `VERSION` moved (also R3
  through `toolchain-pins`). The prebuilt tag exists before the Vortex change
  lands.
- **configure-copied files.** A Makefile, `*.mk` or `*.in` changed; tests ran
  from a re-configured build tree.

## 5. Trust boundaries

- CI classifies with the **base revision's** copy of the classifier and this
  policy, so a change to either file takes effect for the changes after it.
- The CI summary is **untrusted** for a change that touches `.github/**` or
  `.gitattributes`: such a change can alter the job that runs the classifier,
  or how git presents the diff to it. The reviewer reruns the base copy of the
  classifier locally instead:
  ```bash
  B=$(git merge-base origin/master HEAD); D=$(mktemp -d)
  git show $B:ci/change_impact.py > $D/change_impact.py
  git show $B:docs/review/change-impact.yaml > $D/change-impact.yaml
  python3 -I $D/change_impact.py --repo . --policy $D/change-impact.yaml \
    explain --base $B --head HEAD
  ```
- The classifier only reads the repository. It never posts, comments or
  approves; its CI job writes the result to the job summary, never fails, and
  no other job depends on it.
- A pull request always has a merge base. A push without a usable base (new
  branch, force push) is classified R3.

## 6. Waivers

Only the maintainer grants a waiver, for a rating-4 finding; a rating-5 finding
is fixed. Neither the author nor an agent can record its own waiver. A waiver names the finding, why it is acceptable now, and the
follow-up that removes it, in the PR description. A waiver that expires after merge becomes a
tracked issue the same day; it is not renewed silently.

## 7. Changing the policy

Bump `policy_version` in `change-impact.yaml` on any rule change, run
`python3 ci/change_impact.py lint-policy` and
`python3 -m pytest ci/test_change_impact.py`, and report the R distribution of
`change_impact.py replay --range origin/master --max-count 300` in the commit
message. Test selection stays in `ci/testcases/*.yaml`; this policy never maps
paths to tests.

A new rule also gets a retro audit of the history since the last release, so
that the code already on master meets it too:

1. Pre-filter: `git log <release>..origin/master -- <the rule's paths>` lists the
   only commits that can violate it (a path-scoped detector's `paths`).
2. Run the detector on each of those commits alone.
3. Find what survives on master: `git blame <release>..origin/master` and
   `git grep` on the rule's paths, each hit followed to the commit that
   introduced it (`git log -S` across renames and moves). A violation removed
   later is listed as remediated.
4. Judge each surviving violation, and rate it 1-5 as a finding: 5 when the
   design decision has no justification or a weak one and breaks another rule
   too, down to 1 when it is already remediated.

The audit's table goes to the maintainer. Each fix lands as its own change.

## 8. Feedback

The rules are kept honest by the bugs they miss and the findings nobody uses.

- **Escaped bugs.** A bug found after it merged gets one line in
  [escaped_bugs.md](escaped_bugs.md): the commit that introduced it, how it was
  found, and the rule ID or check that should have caught it. "None" is a valid
  answer, and the one that matters most.
- **Pruning, once per release.** Read the log and the release's review findings.
  - Add a rule, a detector, an assertion or a test for every escape class that
    recurs with "none".
  - Demote or delete a rule that no finding cited and no logged escape needed.
  - Rewrite a rule whose findings the maintainer kept rejecting.
- **What is tracked:** findings per rule ID, escaped bugs per rule ID, findings
  the maintainer rejected, and review rounds per pull request. None of these
  has a target.
