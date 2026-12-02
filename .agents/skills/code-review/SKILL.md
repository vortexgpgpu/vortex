---
name: code-review
description: Review a Vortex diff (a commit, a branch range or a pull request) against the repository's own rules, classify its change impact (R0-R3) and report findings with a 1-5 rating, each citing the rule it breaks and an investigated alternative. Use before landing any change, when asked to review a PR or a commit range, and as the independent reviewer an R3 change requires. Static review; it never edits, commits or pushes.
---

# Reviewing a Vortex change

The policy is [docs/review/code-review-policy.md](../../../docs/review/code-review-policy.md).
This skill is how to apply it.

## 1. Load the rules

Read these in full before reading the diff. They are not auto-loaded.

- `AGENTS.md`
- `docs/guidelines/principles.md` and `docs/guidelines/hard_rules.md`
- the `docs/guidelines/` modules for the areas the diff touches (`shared/` always)
- `docs/bug_fixes.md`
- `docs/review/code-review-policy.md`

For RTL hunks also follow the `rtl-review` skill; for `sim/simx/` hunks, the
`simx-review` skill.

## 2. Classify

```bash
python3 ci/change_impact.py classify --base <base> --head <head>
python3 ci/change_impact.py explain  --base <base> --head <head>   # per file, with rules
```

The class decides the depth: R0 needs no review, R1 a read of the change, R2
and R3 every changed hunk. Each contract finding and each evidence item the
classifier prints is something the review must confirm or refute. The
classifier is advisory: if the diff carries a contract change it missed, say so
and treat the change as R3.

## 3. Review the diff

Review the diff, not the files around it. Comment on unchanged code only where
the diff makes it wrong. Spend attention in the policy's order (§1): design,
then correctness, then evidence, then maintainability, and style last. If the
change had a design note, review the code against it.

For each hunk ask:

- Does it do what the commit message says, on every configuration the toml and
  `ci/regression.sh` allow, at XLEN 32 and 64?
- What else consumes what it changed (an interface, a struct, a CSR, a DCR, a
  header, a testcase, a baseline)? Did those consumers change with it?
- Can it move cycles? Then where is the SimX side, and which `model_parity`
  case shows it?
- Does it fix a root cause, or move a symptom (`docs/bug_fixes.md` §2)?

Layout is not reviewed by hand: the CI `style` job (`ci/check_rtl_style.py`,
`ci/check_cpp_format.sh`) reports it on the added lines. Report a style rule
only where no tool checks it.

For a range or a branch, also review the final state of every file that
several commits touched: the end state matters more than each step.

For each finding, investigate the better alternative before writing it down
(policy §1). Look first for what the code already has: a mechanism that does
the job, an extension point ([pipeline_isolation.md](../../../docs/guidelines/verilog/pipeline_isolation.md#extension-points)), or the same
fix at the layer that owns the bug. Size the alternative: what it reuses, what
it costs in logic, cycles and depth, and what risk it removes. If no better
alternative exists, say so and rate the finding at most 2, unless it is a
correctness bug or a hard rule (§4).

A large or cross-subsystem diff goes to a fresh reviewer that did not write
it, with the diff and the rule documents; an R3 change always does.

## 4. Hard rules: always rated 5

The MUST rules are listed in
[docs/guidelines/hard_rules.md](../../../docs/guidelines/hard_rules.md), each
linked to its module. A finding against one cites its ID and is rated 5. A
SHOULD rule the author departed from with a stated reason is not a finding;
question the reason only if it does not hold.

Do not report style preferences, naming taste or anything the documents do not
require. Every finding cites a rule ID, or the principle it rests on when no
rule covers the case.

## 5. Report

One entry per finding:

```
[4] V-HS-2 high static-proof  <sha> path/to/file.sv:123
What: <the defect, one sentence>
Scenario: <the configuration and input that make it fail, and what is observed>
Alternative: <the better design, concretely: where the logic lives, what it reuses>
Why better: <logic cost, cycles, depth, isolation or risk, against the change>
```

- The rating 1-5 (5 = must fix) leads, as defined in the policy (§1),
  followed by the rule ID it breaks (or `P<n>` for a principle), the
  confidence and the evidence type (`static-proof`, `reasoned-risk` or
  `missing-test`). Order the findings by rating, highest first.
- "No better alternative found" is a valid `Alternative:` line, and it caps
  the rating at 2 (correctness bugs, broken contracts and MUST rules excepted).
- A SHOULD rule the author departed from with a stated reason is not a
  finding unless the reason does not hold.
- If the review finds a bug that a rule or check should have caught and did
  not, say so in one line: it goes to `docs/review/escaped_bugs.md` if the
  change has already merged (policy §8).
- Verify every finding against the code at the head of the range before
  reporting it. If it no longer holds there, drop it or say it was fixed later.
- State what you did not review and what evidence you could not see. A test you
  did not see run is `not run`, never a pass.
- End with the class, the obligations still open, and a verdict: land, land
  after the listed fixes, or do not land.

## 6. Never

- Edit, commit, push, or run `checkout`/`reset`/`stash`/`clean` while reviewing:
  the trees are shared.
- Run heavy builds (rtlsim, synthesis) to settle a review question without being
  asked; say what would settle it instead.
- Claim a result you did not see.
