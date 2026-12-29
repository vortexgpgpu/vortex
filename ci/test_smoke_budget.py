#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""ci/smoke_budget.py: the smoke tier fits its runner-hour budget, and growth
past it fails.

  python3 -m pytest -p no:xdist ci/test_smoke_budget.py
"""

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smoke_budget as sb  # noqa: E402
import testcase as tc  # noqa: E402


def copies(cases, n, **change):
    out = []
    for k in range(n):
        c = copy.copy(cases[k % len(cases)])
        c.id = "{}-copy{}".format(c.id, k)
        for key, value in change.items():
            setattr(c, key, value)
        out.append(c)
    return out


def test_smoke_tier_fits_its_budget():
    assert sb.errors(tc.load_all()) == []


def test_smoke_growth_fails_the_budget():
    cases = tc.load_all()
    simx = [c for c in cases if c.tier == "smoke" and c.marker_driver == "simx"]
    errors = sb.errors(cases + copies(simx, 400))
    assert any(e.startswith("smoke tier: simx takes") for e in errors), errors


def test_an_unbudgeted_driver_fails():
    budget = {d: h for d, h in sb.BUDGET_H.items() if d != "rtlsim"}
    assert "smoke tier: rtlsim has no budget in BUDGET_H" in sb.errors(tc.load_all(), budget)


def test_nightly_cases_cost_no_smoke_budget():
    cases = tc.load_all()
    assert sb.smoke_cost(cases + copies(cases, 400, tier="nightly")) == sb.smoke_cost(cases)
