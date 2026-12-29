# Vortex guidelines

How Vortex code is written and reviewed. Start with two pages:

1. [principles.md](principles.md): what Vortex optimises for, and why. Where no rule applies, decide by these.
2. [hard_rules.md](hard_rules.md): the MUST rules. Breaking one blocks a merge.

Then read the modules for what you touch:

| Area | Module | Covers |
|---|---|---|
| shared | [shared/comments_naming.md](shared/comments_naming.md) | comments, naming |
| | [shared/configuration.md](shared/configuration.md) | `VX_CFG_*` knobs, `ifdef` use, knob-off identity, configuration coverage |
| | [shared/layering.md](shared/layering.md) | `sw/` and `hw/`/`sim/` isolation, `sw/common`, installed headers |
| | [shared/evidence.md](shared/evidence.md) | golden data, Beacon, perf and parity evidence, silenced tests |
| | [shared/design_docs.md](shared/design_docs.md) | when a design doc is created or updated, its skeleton, figures and writing; the changelog |
| | [../bug_fixes.md](../bug_fixes.md) | root cause, patches, perf/area/timing regressions |
| Verilog | [verilog/style.md](verilog/style.md) | layout, lint, `ifdef` and trace style |
| | [verilog/interfaces.md](verilog/interfaces.md) | interface ownership, component placement, handshakes, assertions |
| | [verilog/timing_area.md](verilog/timing_area.md) | logic depth, the IP library, memories |
| | [verilog/pipeline_isolation.md](verilog/pipeline_isolation.md) | the shared pipeline and its extension points |
| | [verilog/clocks_resets_power.md](verilog/clocks_resets_power.md) | reset, clocks and clock gating, clock domains, power-domain readiness |
| | [verilog/forward_progress.md](verilog/forward_progress.md) | locks, holds, credits and reservations |
| C++ | [cpp/style.md](cpp/style.md) | layout, trace macros |
| | [cpp/simx_modelling.md](cpp/simx_modelling.md) | SimX units, ports, lockstep, determinism |
| | [cpp/efficiency.md](cpp/efficiency.md) | hot paths in SimX and the runtime, measuring speed |
| | [cpp/correctness.md](cpp/correctness.md) | ownership, lifetimes, widths, invariants |
| | [cpp/runtime_api.md](cpp/runtime_api.md) | the `vx_*` API, errors, ABI changes |
| Review | [../review/code-review-policy.md](../review/code-review-policy.md) | change-impact classes, ratings, obligations |
| | [../review/design_note_template.md](../review/design_note_template.md) | the one-page note reviewed before an architectural change |
| | [../review/escaped_bugs.md](../review/escaped_bugs.md) | bugs that escaped review, and the rule that should have caught them |

## Rule strength

Every rule carries one of three strengths:

| strength | meaning |
|---|---|
| **MUST** | A hard rule. Breaking it is a rating-5 review finding. Every MUST rule is listed in [hard_rules.md](hard_rules.md). |
| **SHOULD** | The default. An author may depart from it with a one-line reason in the commit message or the PR. The reviewer may question the reason, but no waiver is needed. |
| **MAY** | Guidance and examples. |

Anything the rules do not cover is the author's call, guided by the principles.

## Rule format

```markdown
### V-IF-2 · MUST · The owner registers its interface
Rule text.
Why: the failure the rule prevents.
Check: the tool or gate that enforces it. A rule with no Check line is checked by review.
```

The ID is stable: `<area>-<topic>-<n>`, where the area is X (shared), V (Verilog), C (C++), B (bug fixes) or H (process rules homed in `hard_rules.md`). Reviews, skills, `AGENTS.md` and the change-impact policy cite rules by ID; they do not restate them. Every rule lives in exactly one module.

## Before asking for review

`ci/precheck.sh [base]` runs the mechanical checks CI runs: the layering and model boundaries, Verilog and C++ style and history references in comments on the lines the change adds, and the change-impact class. Each check ends as pass, findings, FAIL or NOT RUN, and the run fails on FAIL or NOT RUN: the C++ check needs clang-format 20, the release of the pinned toolchain (`TOOLDIR` or `PATH`). It lists the gate cells the diff selects, with the command of each, and ends NOT RUN until the gate ledger holds a pass for HEAD (X-EV-10); it never runs a gate. It lists the cases the diff adds to smoke (X-EV-9) and the reminders no tool can check. It takes seconds and needs no build.

## Changing a rule

- Edit the rule in its module only.
- A new MUST rule is added to `hard_rules.md` and gets the retro audit of [maintaining_the_policy.md](../review/maintaining_the_policy.md) §2.
- A rule that has gone stale is removed. A stale rule is worse than none.
