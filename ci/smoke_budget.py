#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""The smoke tier's runner-hours per driver, held to a budget (X-EV-9).

The smoke tier is the sim_gate cases, logic_gate, the unit tests, the
whole-suite runs under 10 minutes, and a greedy cost-weighted cover of the rest:
per driver and XLEN, a small set of cases that holds every category (a default-build
case where it has one), suite file, boolean -D knob and `touches` directory
a smoke case held. Every other case is nightly.

Each driver's smoke cells are weighed as the planner weighs them
(testcase.case_costs: recorded runs plus sim builds, ci/runtimes.json). A
driver over its budget fails: a new smoke case starts nightly, or moves
another there, or raises the budget with a reason. Every plan runs it beside
`testcase.py lint`.

  python3 ci/smoke_budget.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testcase as tc  # noqa: E402

# The tier's cost when set, rounded up (simx 2.05, rtlsim 9.92, host 6.45,
# xrtsim 1.00, opaesim 0.12, kriasim 0.08 h; 19.6 in all).
BUDGET_H = {"simx": 2.1, "rtlsim": 10.0, "host": 6.5, "xrtsim": 1.05, "opaesim": 0.15, "kriasim": 0.1}


def smoke_cost(cases):
    """{driver marker, or host: seconds} of the smoke tier's cells."""
    cells = {}
    for c in cases:
        if c.tier == "smoke":
            for x in c.xlens:
                cells.setdefault((tc.cell_name(c), c.marker_driver or "host", x), []).append(c.id)
    cost = {}
    for (_, drv, x), ids in cells.items():
        run, _, build, _ = tc.case_costs(ids, x)
        cost[drv] = cost.get(drv, 0) + sum(run.values()) + sum(build.values())
    return cost


def errors(cases, budget=None):
    budget = BUDGET_H if budget is None else budget
    out = []
    for drv, secs in sorted(smoke_cost(cases).items()):
        if drv not in budget:
            out.append("smoke tier: {} has no budget in BUDGET_H".format(drv))
        elif secs > budget[drv] * 3600:
            out.append("smoke tier: {} takes {:.1f} runner-h, over its {} h budget: start the "
                       "new case nightly, or move another there (X-EV-9)".format(
                           drv, secs / 3600, budget[drv]))
    return out


def main():
    cases = tc.load_all()
    errs = errors(cases)
    for e in errs:
        sys.stderr.write("LINT ERROR: " + e + "\n")
    if not errs:
        print("OK: smoke tier " + ", ".join("{} {:.1f}/{} h".format(d, s / 3600, BUDGET_H[d])
                                            for d, s in sorted(smoke_cost(cases).items())))
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
