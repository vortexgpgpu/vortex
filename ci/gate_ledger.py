#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""The gate results of a checkout, and whether a change's gates passed (X-EV-10).

A gate case (a sim_gate suite's, sim_variants' or logic_gate's) that pytest
runs records its outcome here (conftest), with the commit it ran on and
whether that commit's inputs to the case were unmodified. The ledger is one
JSON file in the checkout's git directory, so every build tree of a source
tree writes the same one and nothing is tracked:

  $(git rev-parse --git-path vortex_gate_results.json)

`status` takes the gate cells the diff from the merge base selects, as the
pull-request plan does (ci.yml: tiers smoke and full, a sim_gate suite or
logic_gate case whose `touches` the diff hits, an indeterminate diff
selecting all), and checks every case of those cells:

  pass     its newest result passed (or re-recorded the baselines, X-EV-1) on
           a commit whose inputs to the case match HEAD; logic_gate's also
           compared with the merge base (BEACON_AGAINST_REV)
           (known_by_construction counts as passed only when its `proof`
           names a file or directory that exists and is not empty)
  FAIL     its newest result for those inputs failed
  NOT RUN  no result, or one taken on other inputs or uncommitted edits

  python3 ci/gate_ledger.py status [--base origin/master]

It prints the command of each cell that has not passed and exits 0 when every
selected case passed (or the diff selects none), 1 on a failure, 2 when a case
has not run. It never runs a gate.
"""

import argparse
import datetime
import fcntl
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testcase as tc  # noqa: E402

LEDGER = "vortex_gate_results.json"
LOGIC_GATE = "logic_gate"
GATE_CATEGORIES = tc.SIM_GATE_SUITES + (tc.SIM_GATE_VARIANTS, LOGIC_GATE)
# The tiers a pull request plans (ci.yml).
PR_TIERS = {"smoke", "full"}
AGAINST_ENV = "BEACON_AGAINST_REV"
SIM_BASELINES = "ci/baselines/sim_gate/"
# What a case's verdict also reads besides its `touches`: the baselines it is
# judged against, and for logic_gate the flow and the configuration of its
# builds.
EXTRA_INPUTS = {
    LOGIC_GATE: ["hw/", "VX_config.toml", "VX_types.toml", "profiles/", "ci/synth_gate.py",
                 "ci/logic_gate.py", "ci/testcases/logic_gate.yaml", "ci/baselines/synthesis/"],
}
PASSED = ("passed", "xfailed", "recorded")
# A result argued instead of run (X-EV-7): it counts only with its proof.
KNOWN = "known_by_construction"


def _git(root, *args):
    return subprocess.run(["git", "-C", root] + list(args), capture_output=True, text=True)


def ledger_path(root):
    out = _git(root, "rev-parse", "--path-format=absolute", "--git-path", LEDGER)
    return out.stdout.strip() if out.returncode == 0 else None


def inputs(case, recorded=False):
    """The paths a case's verdict depends on. A re-record's own baseline
    change is not a change of its inputs."""
    extra = EXTRA_INPUTS.get(case.category, [SIM_BASELINES])
    if recorded:
        extra = [p for p in extra if p != SIM_BASELINES]
    return sorted(set(case.touches) | set(extra))


def key(case, xlen):
    return "{}@{}".format(case.id, xlen)


def load(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def record(root, case, xlen, outcome, proof=None):
    """Record a gate case's outcome (passed, failed, xfailed, skipped,
    recorded or known_by_construction, whose `proof` is the path of the
    argument) for the checkout at `root`."""
    path = ledger_path(root)
    if not path or case.category not in GATE_CATEGORIES:
        return
    head = _git(root, "rev-parse", "HEAD").stdout.strip()
    clean = _git(root, "diff", "--quiet", "HEAD", "--", *inputs(case)).returncode == 0
    entry = {"outcome": outcome, "commit": head, "clean": clean,
             "time": datetime.datetime.now().isoformat(timespec="seconds")}
    if case.category == LOGIC_GATE:
        entry["against"] = os.environ.get(AGAINST_ENV, "")
    if proof:
        entry["proof"] = proof
    with open(path + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = load(path)
        ledger[key(case, xlen)] = entry
        with open(path + ".tmp", "w") as fh:
            json.dump(ledger, fh, indent=1, sort_keys=True)
        os.replace(path + ".tmp", path)


def selected(cases, changed):
    """[(case, xlen)] of every case of the gate cells the diff selects;
    `changed` None (an indeterminate diff) selects every gate cell."""
    gates = [c for c in cases if c.category in GATE_CATEGORIES and c.tier in PR_TIERS]
    cells = {(c.category, c.marker_driver or "host", x) for c in gates for x in c.xlens
             if changed is None or any(f.startswith(p) for p in c.touches for f in changed)}
    return [(c, x) for c in gates for x in c.xlens
            if (c.category, c.marker_driver or "host", x) in cells]


def proof_exists(path, root="."):
    """Whether a known_by_construction result's proof is there: a non-empty
    file, or a directory with something in it (relative to `root`)."""
    if not path:
        return False
    path = os.path.join(root, os.path.expanduser(path))
    if os.path.isdir(path):
        return bool(os.listdir(path))
    return os.path.isfile(path) and os.path.getsize(path) > 0


def evaluate(entry, case, merge_base, same_inputs, root="."):
    """(pass | FAIL | NOT RUN, reason) of a case's newest result.
    `same_inputs(commit, paths)` says whether HEAD has those paths as `commit`
    had them."""
    if entry is None:
        return "NOT RUN", "no result"
    recorded = entry.get("outcome") == "recorded"
    if not entry.get("clean"):
        return "NOT RUN", "ran with uncommitted changes to its inputs"
    if not same_inputs(entry.get("commit", ""), inputs(case, recorded)):
        return "NOT RUN", "its inputs changed since {}".format(entry.get("commit", "?")[:12])
    if entry.get("outcome") == "failed":
        return "FAIL", "failed on {}".format(entry["commit"][:12])
    known = entry.get("outcome") == KNOWN
    if known and not proof_exists(entry.get("proof"), root):
        return "NOT RUN", "known_by_construction on {} without its proof ({})".format(
            entry["commit"][:12], entry.get("proof") or "none named")
    if not known and entry.get("outcome") not in PASSED:
        return "NOT RUN", "{} on {}".format(entry.get("outcome"), entry["commit"][:12])
    if case.category == LOGIC_GATE and entry.get("against") != merge_base:
        return "NOT RUN", "not compared with the merge base {} ({}=)".format(
            (merge_base or "?")[:12], AGAINST_ENV)
    if known:
        return "pass", "known by construction: {}".format(entry["proof"])
    return "pass", "re-recorded" if recorded else "passed"


def command(category, driver, xlen, merge_base):
    expr = tc.cell_expr(category, driver, PR_TIERS)
    env = "{}={} ".format(AGAINST_ENV, merge_base) if category == LOGIC_GATE else ""
    return "[build{x}] {e}VX_XLEN={x} python3 -m pytest ci -m \"{m}\" --strict-markers".format(
        x=xlen, e=env, m=expr)


def status(root, base, out=sys.stdout):
    mb = _git(root, "merge-base", base, "HEAD")
    merge_base = mb.stdout.strip() if mb.returncode == 0 else None
    changed = tc._changed_files(merge_base) if merge_base else None
    picked = selected(tc.load_all(), changed)
    if not picked:
        print("no gate selected by the diff", file=out)
        return 0
    ledger = load(ledger_path(root) or "")
    cache = {}

    def same_inputs(commit, paths):
        k = (commit, tuple(paths))
        if k not in cache:
            cache[k] = bool(commit) and _git(root, "diff", "--quiet", commit, "HEAD",
                                             "--", *paths).returncode == 0
        return cache[k]

    cells = {}
    for case, xlen in picked:
        verdict, why = evaluate(ledger.get(key(case, xlen)), case, merge_base, same_inputs, root)
        cells.setdefault((case.category, case.marker_driver or "host", xlen), []).append(
            (key(case, xlen), verdict, why))
    worst = 0
    for (category, driver, xlen), rows in sorted(cells.items()):
        bad = [r for r in rows if r[1] != "pass"]
        print("{:8s} {} {} xlen {}: {}/{} cases pass".format(
            "FAIL" if any(r[1] == "FAIL" for r in bad) else "NOT RUN" if bad else "pass",
            category, driver, xlen, len(rows) - len(bad), len(rows)), file=out)
        if not bad:
            continue
        print("  run: " + command(category, driver, xlen, merge_base), file=out)
        if category == LOGIC_GATE:
            print("  (iterate on one DUT: ci/logic_gate.py -b <dut> --against-rev {}, X-EV-4)".format(
                merge_base), file=out)
        for name, verdict, why in bad[:5]:
            print("  {:8s} {}: {}".format(verdict, name, why), file=out)
        if len(bad) > 5:
            print("  ... and {} more".format(len(bad) - 5), file=out)
        worst = max(worst, 2 if all(r[1] == "NOT RUN" for r in bad) else 3)
    return {0: 0, 2: 2, 3: 1}[worst]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status", help="whether the gates the diff selects passed for HEAD")
    s.add_argument("--base", default="origin/master")
    args = p.parse_args(argv)
    root = _git(".", "rev-parse", "--show-toplevel").stdout.strip()
    return status(root, args.base)


if __name__ == "__main__":
    sys.exit(main())
