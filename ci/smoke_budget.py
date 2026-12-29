#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""The smoke tier's runner-hours per driver, held to a budget (X-EV-9).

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

# About 10% above the tier's cost when set (simx 15.9, rtlsim 24.2, host 7.0,
# xrtsim 1.6 h).
BUDGET_H = {"simx": 18, "rtlsim": 27, "host": 8, "xrtsim": 2, "opaesim": 0.5, "kriasim": 0.5}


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
