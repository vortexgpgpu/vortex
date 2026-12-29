#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""ci/testcase.py: what a planned cell runs (its tiers) and how the small
cells of one driver and xlen share jobs.

  python3 -m pytest -p no:xdist ci/test_cell_plan.py
"""

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testcase as tc  # noqa: E402


def test_expr_selects_planned_tiers():
    expr = tc.cell_expr("cache", "simx", {"smoke"})
    assert expr.startswith("cache and simx and (smoke)")
    assert "not long" in expr


def test_expr_every_tier_without_a_list():
    expr = tc.cell_expr("cache", "simx")
    assert "smoke" not in expr and "full" not in expr
    assert "not long" in expr


def test_expr_names_an_opt_in_tier_it_plans():
    assert "not long" not in tc.cell_expr("vulkan", "xrtsim", {"long"})


def test_expr_of_a_packed_cell():
    assert tc.cell_expr("debug+scope", "opaesim", {"smoke"}).startswith(
        "(debug or scope) and opaesim and (smoke)")


def _cell(cat, drv="simx", xlen=32, needs=(), **kw):
    return dict(category=cat, driver=drv, xlen=xlen, tier="smoke", needs=list(needs), **kw)


def test_pack_small_cells_of_one_driver_and_xlen():
    cells = [_cell("a"), _cell("b", needs=["mpi"]), _cell("c", xlen=64), _cell("d", drv="rtlsim")]
    cost = {(c["category"], c["driver"], c["xlen"]): 600 for c in cells}
    out = tc._pack(cells, cost)
    names = sorted((c["category"], c["driver"], c["xlen"]) for c in out)
    assert names == [("a+b", "simx", 32), ("c", "simx", 64), ("d", "rtlsim", 32)]
    assert next(c for c in out if c["category"] == "a+b")["needs"] == ["mpi"]


def test_pack_stays_within_the_budget():
    cells = [_cell(n) for n in "abcd"]
    secs = tc.PACK_BELOW_S - 1
    cost = {(c["category"], "simx", 32): secs for c in cells}
    out = tc._pack(cells, cost)
    per_job = tc.SHARD_BUDGET_S // secs
    assert all(len(c["category"].split("+")) <= per_job for c in out)
    assert sorted(n for c in out for n in c["category"].split("+")) == list("abcd")


def test_pack_leaves_large_sharded_and_exempt_cells():
    cells = [_cell("big"), _cell("sh", shard=1, shards=2), _cell("vulkan"), _cell("x")]
    cost = {("big", "simx", 32): tc.PACK_BELOW_S, ("vulkan", "simx", 32): 60,
            ("x", "simx", 32): 60}
    out = tc._pack(cells, cost)
    assert sorted(c["category"] for c in out) == ["big", "sh", "vulkan", "x"]


def test_matrix_cells_run_only_their_tiers(capsys):
    import json
    args = type("A", (), dict(drivers="simx", tier="smoke", xlen="32", changed_from=None,
                              gate_changed_from=None))
    tc.cmd_matrix(args)
    cells = json.loads(capsys.readouterr().out)
    assert cells and all(c["tier"] == "smoke" for c in cells)
    planned = {n for c in cells for n in c["category"].split("+")}
    assert planned == {c.category for c in tc.load_all()
                       if c.driver == "simx" and c.tier == "smoke" and 32 in c.xlens}


def test_smoke_tier_fits_its_budget():
    assert tc.lint_smoke_budget(tc.load_all()) == []


def test_smoke_growth_fails_the_budget():
    cases = tc.load_all()
    smoke = [c for c in cases if c.tier == "smoke" and (c.marker_driver or "host") == "simx"]
    extra = []
    for k in range(400):
        c = copy.copy(smoke[k % len(smoke)])
        c.id = "{}-copy{}".format(c.id, k)
        extra.append(c)
    errors = tc.lint_smoke_budget(cases + extra)
    assert any(e.startswith("smoke tier: simx takes") for e in errors), errors


def test_smoke_budget_names_an_unbudgeted_driver():
    budget = {d: h for d, h in tc.SMOKE_BUDGET_H.items() if d != "rtlsim"}
    assert "smoke tier: rtlsim has no budget in SMOKE_BUDGET_H" in tc.lint_smoke_budget(
        tc.load_all(), budget)


def test_nightly_cases_cost_no_smoke_budget():
    cases = tc.load_all()
    extra = []
    for c in cases[:400]:
        n = copy.copy(c)
        n.id, n.tier = n.id + "-nightly", "nightly"
        extra.append(n)
    assert tc.smoke_cost(cases + extra) == tc.smoke_cost(cases)
