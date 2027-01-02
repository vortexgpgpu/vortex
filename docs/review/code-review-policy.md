# Code Review Policy

Normative. The rules that classify a change live in
[change-impact.yaml](change-impact.yaml) and are applied by
[ci/change_impact.py](../../ci/change_impact.py). The coding and process rules
a review checks against are the rule modules under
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
removes. R3 never comes from a path; it comes from a detector of
[change-impact.yaml](change-impact.yaml) that finds a contract change in the diff
content (an interface, a packet type, the ISA, a shared stage, a CSR/DCR value,
a knob, an installed header, a toolchain pin, a test case, golden data, a gate
bound, a clocking construct). `change_impact.py explain` names each hit.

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
   budget in area, depth and cycles, area and Fmax as the ASIC flow
   estimates them (FPGA numbers are secondary).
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
| R2 | before the PR opens, the author runs the `code-review` skill (and `rtl-review` or `simx-review` for the areas touched) and fixes every finding rated 3 or more | named in the PR: what ran, what did not and why; the gates the diff selects PASS before the PR opens, each with the command that ran it ([X-EV-10](../guidelines/shared/evidence.md)) | maintainer |
| R3 | R2, plus a review agent that did not write the change | R2, plus the obligation of the contract (§3) | maintainer, recorded in the PR |

An R3 change from an outside contributor needs the maintainer's approval;
the review agent's report is advisory input to it.

**A commit carried by more than one open PR is reviewed once.** The later PR
is stacked on the earlier one's branch, so the commit exists once; the review
happens in the PR that lands first, and the others cite it. A review fix is
made there and reaches the stacked PRs by rebase.

**A test that did not run is not a pass** ([X-EV-6](../guidelines/shared/evidence.md)).

## 3. Contract obligations

| detector | the change must also show |
|---|---|
| `rtl-interface`, `gpu-pkg-types` | every instantiation updated in the same change; rtlsim or xrt elaborates; Beacon clean on the units that use it; the SimX mirror of the struct, if any, matches |
| `isa-localparams`, `isa-decoder`, `isa-encoding` | the RTL decoder, SimX, runtime, kernel library and LLVM agree; an ISA test covers the instruction; a toolchain change follows H-1 |
| `config-knobs` | the profiles, the CI catalog and the docs that name the knob are updated (X-CFG-1). A new or changed feature knob is on in `fullgpu64`, and in `fullgpu32` at XLEN 32, or is listed in `ci/config_lint.py` `EXCLUDED` with its category, reason and `measured_by` (checked by `config_lint` completeness in `testcase.py lint`). An `image` exclusion names the change that turns it on. A moved default names the parity and perf cases that show its effect (X-EV-1). |
| `sw-common-abi`, `installed-api` | C-API-4 |
| `build-surface` | the installed tree and the toolchain it names are checked from a clean `make install` |
| `toolchain-pins` | H-1; an LLVM release move also moves `CLANG_FORMAT_MAJOR` in `ci/check_cpp_format.sh` and the `clang-format` pin of the CI `style` job |
| `workflow-trust` | the exposure is intended and stated; no self-hosted runner is reachable from a fork |
| `test-coverage` | X-EV-2; a new case, and a new app under `tests/`, X-EV-9 |
| `golden-values` | X-EV-1 |
| `pipeline-stage` | the V-ISO-6 justification ([pipeline_isolation.md](../guidelines/verilog/pipeline_isolation.md)); a hosted instance (V-ISO-2) needs none, and a fix of the stage's own bug needs only the bug-fix obligations |
| `clocking` | the rule it relies on: V-CRP-1, V-CRP-7/8 (with the gate-and-wake case) or V-CRP-9; anything else is reworked |
| `gate-thresholds` | the measured reason the bound must move; a widened bound is never the fix for a red gate |

## 4. Evidence checks

These report; they never raise a change above R2.

- **SimX/RTL lockstep** (X-EV-3).
- **Golden-data provenance** (X-EV-1).
- **Silenced tests** (X-EV-2).
- **New tests** (X-EV-9): a new app or case names what only it reaches, and the existing tests it
  considered.
- **Toolchain pin** (H-1).
- **configure-copied files.** A Makefile, `*.mk` or `*.in` changed; tests ran
  from a re-configured build tree.

## 5. Trust boundaries

The CI change-impact summary is untrusted for a change that touches `.github/**`
or `.gitattributes`: rerun the base revision's classifier locally
([maintaining_the_policy.md](maintaining_the_policy.md#1-trust-boundaries)).

## 6. Waivers

Only the maintainer grants a waiver, for a rating-4 finding; a rating-5 finding
is fixed. Neither the author nor an agent can record its own waiver. A waiver names the finding, why it is acceptable now, and the
follow-up that removes it, in the PR description. A waiver that expires after merge becomes a
tracked issue the same day; it is not renewed silently.
