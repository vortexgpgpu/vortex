## Summary

<!-- What changes and why. The diff shows how. -->

## Impact and evidence

See [docs/review/code-review-policy.md](../docs/review/code-review-policy.md).

**Impact class:** R? <!-- from the CI change-impact job's summary or
`python3 ci/change_impact.py classify --base origin/master --head HEAD`; if you
disagree with it, give the class you claim and why -->

**Contracts touched:** none <!-- interface, VX_gpu_pkg struct, VX_types.toml
value, sw/common ABI struct, installed header, workflow; and how the other side
changed with it -->

| evidence | status | detail |
|---|---|---|
| functional tests (simx / rtlsim / xrt) | run / not run | |
| `sim_gate` (X-EV-10) | PASS / FAIL / not run / n/a | the suites `ci/precheck.sh` lists and the command that passed each; cycle gap; baseline regenerated with `--update-baselines`? |
| Beacon `logic_gate` (X-EV-10) | PASS / FAIL / not run / n/a | the command that passed, against the merge base; deeper units and why |
| synthesis (`fpga_gate` / `asic_gate`) | run / not run / n/a | |
| XLEN 64 build | run / not run | |

A `not run` is not a pass. Say why it was not run. The minimum per kind of change is the evidence matrix in [docs/guidelines/shared/evidence.md](../docs/guidelines/shared/evidence.md#what-to-run).

**Self-check:** `ci/precheck.sh` summary, 0 fail and 0 not run, the gates included (X-EV-10): <!-- paste its last line, e.g. "precheck: 7 pass, 0 with findings, 0 fail, 0 not run" -->

**Self-review:** N findings ≥3 fixed; open: none <!-- R2/R3: the code-review skill before opening (code-review-policy §2); R0/R1: n/a -->

**Departures from SHOULD rules:** none <!-- rule ID and the one-line reason, e.g. "V-STY-3: generated port list" -->

**Design note:** n/a <!-- link, for a new unit, a shared-stage hook, a V-ISO-6 change, a new ISA extension or a cross-subsystem change -->

- [ ] No test silenced (`known_issue:`, wider tolerance, smaller args, removed case) without a root-cause plan.
- [ ] Golden data changed only through its update command; the commit names the command and who ran it (X-EV-1).
- [ ] Cycle-moving RTL changes carry the matching SimX change, or the parity case that shows none moved.
- [ ] A toolchain pin moves only after the prebuilt tag exists.
- [ ] A `VX_CFG_*` knob added, renamed, removed or redescribed: `docs/configuration_reference.md` regenerated (`python3 ci/gen_config_doc.py`).
- [ ] A user-visible change: a `CHANGELOG.md` `[Unreleased]` entry of at most 3 lines (X-DOC-6).
