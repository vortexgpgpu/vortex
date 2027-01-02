#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""ci/testcase.py: what a planned cell runs (its tiers) and how the small
cells of one driver and xlen share jobs.

  python3 -m pytest -p no:xdist ci/test_cell_plan.py
"""

import collections
import json
import os
import sys

import pytest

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
    per_job = tc.SHARD_RUN_BUDGET_S // secs
    assert all(len(c["category"].split("+")) <= per_job for c in out)
    assert sorted(n for c in out for n in c["category"].split("+")) == list("abcd")


def test_pack_leaves_large_sharded_and_exempt_cells():
    cells = [_cell("big"), _cell("sh", shard=1, shards=2), _cell("vulkan"), _cell("x")]
    cost = {("big", "simx", 32): tc.PACK_BELOW_S, ("vulkan", "simx", 32): 60,
            ("x", "simx", 32): 60}
    out = tc._pack(cells, cost)
    assert sorted(c["category"] for c in out) == ["big", "sh", "vulkan", "x"]


def test_matrix_cells_run_only_their_tiers(capsys):
    args = type("A", (), dict(drivers="simx", tier="smoke", xlen="32", changed_from=None,
                              gate_changed_from=None))
    tc.cmd_matrix(args)
    cells = json.loads(capsys.readouterr().out)
    assert cells and all(c["tier"] == "smoke" for c in cells)
    planned = {n for c in cells for n in c["category"].split("+")}
    assert planned == {c.category for c in tc.load_all()
                       if c.driver == "simx" and c.tier == "smoke" and 32 in c.xlens}


# --------------------------------------------------------------------------- #
# Per-cell bases (--cell-bases): each cell planned from its own last pass.
# --------------------------------------------------------------------------- #

def _args(**kw):
    base = dict(drivers=None, tier="smoke", xlen=None, changed_from=None,
                gate_changed_from=None, cell_bases=None, cell_red=None, drivers_from_diff=False)
    base.update(kw)
    return type("A", (), base)


def _keys(plan):
    return {tc.cell_key(tc.cell_name(c), c.marker_driver or "host", x) for c, x in plan}


@pytest.fixture
def diffs(monkeypatch):
    """{base: [changed files]}: what _changed_files answers for each base."""
    table = {}
    monkeypatch.setattr(tc, "_changed_files", lambda ref: table.get(ref))
    return table


def _bases_file(tmp_path, bases):
    p = tmp_path / "bases.json"
    p.write_text(json.dumps(bases))
    return str(p)


DIFFS = {
    "rtl": ["hw/rtl/core/VX_decode.sv"],
    "simx": ["sim/simx/execute.cpp"],
    "afu": ["hw/rtl/afu/xrt/VX_afu_wrap.sv"],
    "docs": ["docs/simulation.md"],
    "suite": ["ci/testcases/sim_tensor.yaml"],
    "sw": ["sw/runtime/common/utils.cpp"],
    "app": ["tests/regression/demo/main.cpp"],
    "build": ["Makefile.in"],
    "config": ["VX_config.toml"],
    "syn": ["hw/syn/xilinx/dut/Makefile"],
    "planner": ["ci/wall_budget.py"],
}


def _pr(name):
    """A pull request's args: the drivers from the diff `name`."""
    return _args(changed_from=name, gate_changed_from=name, drivers_from_diff=True)


@pytest.mark.parametrize("name", sorted(DIFFS))
def test_one_base_for_every_cell_plans_as_one_diff(name, diffs, tmp_path):
    """Every cell from the same base plans what a pull request's single diff
    does: the drivers and cases the diff plans, the suites it touches."""
    diffs["b"] = DIFFS[name]
    cases = tc.load_all()
    bases = _bases_file(tmp_path, dict.fromkeys(tc.cell_keys(cases), "b"))
    single = tc._cell_plan(cases, _pr("b"))
    assert _keys(tc._cell_plan(cases, _args(cell_bases=bases))) == _keys(single)


def test_no_base_plans_the_cell_as_an_indeterminate_diff(diffs, tmp_path):
    cases = tc.load_all()
    planned = _keys(tc._cell_plan(cases, _args(cell_bases=_bases_file(tmp_path, {}))))
    assert planned == _keys(tc._cell_plan(cases, _args(drivers=None)))


def red_cell_check(planned):
    """Only the red cell: the others passed on the commit before HEAD, and
    nothing since reaches them."""
    assert planned == {"vulkan/rtlsim/32"}


def test_a_red_cell_reruns_alone(diffs, tmp_path):
    """vulkan/rtlsim/32 failed on the commit that changed the RTL ("old" is
    its last pass); every other cell passed on that commit ("head")."""
    diffs.update(head=[], old=DIFFS["rtl"])
    cases = tc.load_all()
    bases = dict.fromkeys(tc.cell_keys(cases), "head")
    bases["vulkan/rtlsim/32"] = "old"
    red = tmp_path / "red.json"
    red.write_text(json.dumps(["vulkan/rtlsim/32"]))
    red_cell_check(_keys(tc._cell_plan(cases, _args(cell_bases=_bases_file(tmp_path, bases),
                                                    cell_red=str(red)))))


def test_a_red_cell_unmarked_red_is_path_scaled_away(diffs, tmp_path):
    """Must-fail for the red list: without it, the red vulkan cell's cases
    declare touches the RTL change does not reach, so nothing re-runs it."""
    diffs.update(head=[], old=DIFFS["rtl"])
    cases = tc.load_all()
    bases = dict.fromkeys(tc.cell_keys(cases), "head")
    bases["vulkan/rtlsim/32"] = "old"
    with pytest.raises(AssertionError):
        red_cell_check(_keys(tc._cell_plan(cases, _args(cell_bases=_bases_file(tmp_path, bases)))))


def test_the_check_fails_on_the_whole_run_base(diffs, tmp_path):
    """Must-fail: the previous policy planned every cell from the newest
    commit the whole run passed, the red cell's "old", so its RTL change
    escalated every rtlsim cell."""
    diffs.update(head=[], old=DIFFS["rtl"])
    cases = tc.load_all()
    whole_run = dict.fromkeys(tc.cell_keys(cases), "old")
    with pytest.raises(AssertionError):
        red_cell_check(_keys(tc._cell_plan(cases, _args(cell_bases=_bases_file(tmp_path, whole_run)))))


# --------------------------------------------------------------------------- #
# rtl-lint per XLEN and shard.
# --------------------------------------------------------------------------- #

def _lint(scopes, bases=None):
    return tc.lint_plan(lambda k: scopes.get(k, "none"), lambda k: (bases or {}).get(k, ""))


def test_lint_none_when_nothing_reaches_it():
    assert _lint({}) == []


def test_lint_a_red_shard_runs_alone():
    jobs = _lint({"rtl-lint/64": "full", "rtl-lint/64/2of2": "full"})
    assert jobs == [{"xlen": 64, "shard": 2, "shards": 2, "from": ""}]


def test_lint_every_shard_when_their_own_diffs_need_it():
    jobs = _lint({"rtl-lint/32": "full", "rtl-lint/32/1of2": "full", "rtl-lint/32/2of2": "changed"})
    assert [j["shard"] for j in jobs] == [1, 2]


def test_lint_new_builds_from_the_xlen_base():
    jobs = _lint({"rtl-lint/32": "changed"}, {"rtl-lint/32": "abc"})
    assert jobs == [{"xlen": 32, "shard": 1, "shards": 1, "from": "abc"}]


def test_lint_from_one_diff_matches_lint_scope():
    """A pull request's plan: one scope for every key, every shard when full."""
    assert len(tc.lint_plan(lambda k: "full", lambda k: "b")) == len(tc.LINT_XLENS) * tc.LINT_SHARDS
    assert {j["from"] for j in tc.lint_plan(lambda k: "changed", lambda k: "b")} == {"b"}


def test_lint_of_new_builds_that_has_none_is_not_planned():
    scope = {"rtl-lint/32": "changed", "rtl-lint/64": "changed"}
    jobs = tc.lint_plan(lambda k: scope.get(k, "none"), lambda k: "b", lambda x, base: x == 64)
    assert jobs == [{"xlen": 64, "shard": 1, "shards": 1, "from": "b"}]


def _lint_world(monkeypatch, changed, drop=None):
    """lint_adds_builds against a base whose catalog is HEAD's without the
    case `drop`, after a diff of `changed`."""
    real = tc.load_all
    monkeypatch.setattr(tc, "_changed_files", lambda ref: changed)
    monkeypatch.setattr(tc, "_testcases_at", lambda ref, dest: "base")
    monkeypatch.setattr(tc, "load_all", lambda d=None: [c for c in real() if d != "base" or c.id != drop])


def _hosted_lint_case(xlen):
    """A hosted-lint case whose unresolved build no other case shares."""
    hosted = [c for c in tc.load_all() if tc.lint_runner(c) == "hosted"]
    sigs = {c.id: {t[1:] for t in tc._lint_builds([c], xlen, tc._ROOT)} for c in hosted}
    count = collections.Counter(s for ss in sigs.values() for s in ss)
    return next(c for c in hosted if sigs[c.id] and any(count[s] == 1 for s in sigs[c.id]))


def test_a_catalog_edit_that_adds_no_build_adds_no_lint(monkeypatch):
    _lint_world(monkeypatch, ["ci/testcases/profiles.yaml"])
    assert not tc.lint_adds_builds("b", 32)
    assert tc.lint_adds_builds("", 32)


def test_must_fail_a_new_build_or_a_changed_makefile_adds_lint(monkeypatch):
    """Must-fail: a case the base did not have, or a test Makefile that can
    change every CONFIGS under it, keeps the lint of new builds."""
    new = _hosted_lint_case(32)
    _lint_world(monkeypatch, ["ci/testcases/x.yaml"], drop=new.id)
    assert tc.lint_adds_builds("b", 32)
    _lint_world(monkeypatch, ["tests/regression/sgemm/Makefile"])
    assert tc.lint_adds_builds("b", 32)


def _git_world(monkeypatch, changed, revs):
    """A fake git: `git diff` lists `changed`, `git show <ref>:VERSION` gives
    TOOLCHAIN_REV=revs[ref] (no entry: git cannot read it)."""
    class Out:
        def __init__(self, rc, out=""):
            self.returncode, self.stdout, self.stderr = rc, out, ""

    def run(cmd, **kw):
        if cmd[:2] == ["git", "diff"]:
            return Out(0, "".join(f + "\n" for f in changed))
        if cmd[:2] == ["git", "merge-base"]:
            return Out(0, cmd[2] + "\n")
        if cmd[:2] == ["git", "show"]:
            ref = cmd[2].split(":")[0]
            return Out(0, "VORTEX_VERSION=3.0\nTOOLCHAIN_REV={}\n".format(revs[ref])) if ref in revs else Out(128)
        raise AssertionError(cmd)
    monkeypatch.setattr(tc.subprocess, "run", run)


def toolchain_check(monkeypatch):
    """A new TOOLCHAIN_REV since the base is an indeterminate diff; another
    change to VERSION (or none) is an ordinary one."""
    _git_world(monkeypatch, ["VERSION", "sim/simx/x.cpp"], {"base": "v3.0.14", "HEAD": "v3.0.15"})
    assert tc._changed_files("base") is None
    _git_world(monkeypatch, ["VERSION"], {"base": "v3.0.15", "HEAD": "v3.0.15"})
    assert tc._changed_files("base") == ["VERSION"]
    _git_world(monkeypatch, ["VERSION"], {"HEAD": "v3.0.15"})
    assert tc._changed_files("base") is None
    _git_world(monkeypatch, ["sim/simx/x.cpp"], {})
    assert tc._changed_files("base") == ["sim/simx/x.cpp"]


def test_only_a_new_toolchain_forces_full_coverage(monkeypatch):
    toolchain_check(monkeypatch)


def test_the_check_fails_when_the_toolchain_rev_is_ignored(monkeypatch):
    """Must-fail: a planner blind to TOOLCHAIN_REV reads a toolchain bump as
    an ordinary change to VERSION."""
    monkeypatch.setattr(tc, "_toolchain_rev", lambda ref: "v3.0.15")
    with pytest.raises(AssertionError):
        toolchain_check(monkeypatch)


def test_long_plan_narrows_to_dispatched_ids_and_routes_by_memory():
    cases = tc.load_all()
    jobs = tc.long_plan(cases, ids={"isa-4-s7", "h200s-sgemm2-dxa"})
    assert sorted(j["xlen"] for j in jobs["hosted"]) == [32, 64]
    assert [j["id"] for j in jobs["self-hosted"]] == ["h200s-sgemm2-dxa"]


# --------------------------------------------------------------------------- #
# Path-scaling: a diff runs the cases whose touches it reaches, and every case
# that declares none.
# --------------------------------------------------------------------------- #

class _Case:
    def __init__(self, touches=(), source="ci/testcases/x.yaml"):
        self.touches, self.source = list(touches), source


def path_check(selected):
    """`selected(case, changed)` keeps exactly what path-scaling keeps."""
    tcu = _Case(["hw/rtl/tcu", "sim/simx/tcu"])
    plain = _Case()
    assert selected(tcu, ["hw/rtl/tcu/VX_tcu_fedp.sv"])
    assert not selected(tcu, ["sim/simx/cache.cpp"])
    assert selected(plain, ["sim/simx/cache.cpp"])
    assert selected(tcu, None)
    assert selected(tcu, ["ci/conftest.py"])
    assert selected(tcu, ["ci/testcases/x.yaml"])


def test_path_scaling_keeps_what_the_diff_reaches():
    path_check(tc.path_selected)


def test_the_check_fails_without_path_scaling():
    """Must-fail: before, a PR and a push ran every case of a planned cell,
    whatever its touches."""
    with pytest.raises(AssertionError):
        path_check(lambda case, changed: True)


def _own_sources_check(selected):
    """A change to a case's own app (or make dir, or run script) alone keeps
    it, whatever its touches: nothing else builds that app."""
    cases = {c.id: c for c in tc.load_all()}
    copy, gate = cases["dxa:dxa_copy-1:simx"], cases["logic_gate:gate:None"]
    assert not any(t.startswith("tests/regression/dxa_copy") for t in copy.touches)
    assert selected(copy, ["tests/regression/dxa_copy/main.cpp"])
    assert not selected(copy, ["tests/regression/dxa_copy_mcast/main.cpp"])
    assert selected(gate, ["ci/logic_gate.py"])


def test_a_change_to_a_cases_own_sources_keeps_it():
    copy = next(c for c in tc.load_all() if c.id == "dxa:dxa_copy-1:simx")
    assert "tests/regression/dxa_copy/" in tc.own_paths(copy)
    _own_sources_check(tc.path_selected)


def test_must_fail_touches_alone_skip_a_cases_own_app():
    """Must-fail: on touches and the catalog file alone, a change to the app
    only skips every case that builds it."""
    def touches_only(case, changed):
        return tc._touched(case, changed) or case.source in changed
    with pytest.raises(AssertionError):
        _own_sources_check(touches_only)


def _scaled_cell(cases):
    """A smoke simx cell, its touched case and an untouched annotated one."""
    for key in sorted({(tc.cell_name(c), "simx", x) for c in cases
                       if c.marker_driver == "simx" and c.tier == "smoke" for x in c.xlens}):
        mine = [c for c in cases if (tc.cell_name(c), c.marker_driver, key[2]) == key[:2] + (key[2],)
                and c.tier == "smoke" and key[2] in c.xlens]
        annotated = [c for c in mine if c.touches]
        for hit in annotated:
            path = hit.touches[0]
            missed = [c for c in annotated if not tc.path_selected(c, [path])]
            if missed:
                return key, path, hit, missed[0], [c for c in mine if not c.touches]
    pytest.skip("no smoke simx cell with two disjoint touches")


def test_a_pull_request_runs_only_the_cases_its_diff_reaches(diffs, capsys):
    cases = tc.load_all()
    key, path, hit, missed, plain = _scaled_cell(cases)
    diffs["b"] = [path]
    tc.cmd_matrix(_args(drivers="simx", changed_from="b", gate_changed_from="b"))
    cells = [c for c in json.loads(capsys.readouterr().out)
             if key[0] in c["category"].split("+") and c["xlen"] == key[2]]
    ran = {i for c in cells for i in c["cases"].split()}
    assert hit.id in ran and missed.id not in ran and all(c.id in ran for c in plain)


def test_a_push_cell_runs_only_the_cases_its_own_diff_reaches(diffs, tmp_path, capsys):
    cases = tc.load_all()
    key, path, hit, missed, plain = _scaled_cell(cases)
    diffs.update(b=[path], none=[])
    bases = dict.fromkeys(tc.cell_keys(cases), "none")
    bases[tc.cell_key(*key)] = "b"
    tc.cmd_matrix(_args(cell_bases=_bases_file(tmp_path, bases)))
    cells = [c for c in json.loads(capsys.readouterr().out)
             if key[0] in c["category"].split("+") and c["xlen"] == key[2]]
    ran = {i for c in cells for i in c["cases"].split()}
    assert hit.id in ran and missed.id not in ran


def test_conftest_keeps_only_the_named_cases():
    import conftest

    class Item:
        def __init__(self, cid):
            self.callspec = type("C", (), {"id": cid})

    class Config:
        dropped = []

        def getoption(self, name):
            return "a b"

        class hook:
            @staticmethod
            def pytest_deselected(items):
                Config.dropped += items
    items = [Item("a"), Item("c"), Item("b")]
    conftest._select_cases(Config(), items)
    assert [i.callspec.id for i in items] == ["a", "b"] and [i.callspec.id for i in Config.dropped] == ["c"]


# --------------------------------------------------------------------------- #
# Simulator selection: a pull request and a push plan their drivers from the
# diff alone (_PATH_ROWS).
# --------------------------------------------------------------------------- #

_ENGINES = {"simx", "rtlsim"}
_RTL = {"rtlsim", "rtl", tc.SIM_GATE}
_CONFIG = _ENGINES | {"rtl", tc.SIM_GATE, "profile"}
ROWS = [
    ("sim/simx/alu_unit.cpp", {"simx", tc.SIM_GATE, "profile"}, False),
    ("hw/rtl/core/VX_decode.sv", _RTL, False),
    ("hw/dpi/dpi_float.cpp", _RTL, False),
    ("sim/rtlsim/processor.cpp", _RTL, False),
    ("third_party/cvfpu/src/fpnew_top.sv", _RTL, False),
    ("hw/rtl/afu/xrt/vortex_afu.v", _RTL | {"xrtsim", "opaesim", "kriasim"}, False),
    ("VX_config.toml", _CONFIG, False),
    ("VX_types.toml", _CONFIG, False),
    ("profiles/a100.json", _CONFIG, False),
    ("sw/runtime/common/utils.cpp", _ENGINES, False),
    ("tests/regression/vecadd/main.cpp", _ENGINES, False),
    ("tests/regression/vecadd/Makefile", _ENGINES, False),
    ("Makefile.in", _ENGINES | {tc.SIM_GATE}, True),
    (".github/workflows/ci.yml", _ENGINES | {tc.SIM_GATE}, True),
    (".github/actions/setup-vortex/action.yml", _ENGINES | {tc.SIM_GATE}, True),
    ("configure", _ENGINES | {tc.SIM_GATE}, True),
    ("sw/runtime/Makefile", _ENGINES | {tc.SIM_GATE}, True),
    ("tests/regression/common.mk", _ENGINES | {tc.SIM_GATE}, True),
    ("ci/toolchain_install.sh.in", _ENGINES | {tc.SIM_GATE}, True),
    ("ci/testcase.py", None, True),
    ("ci/blackbox.sh", None, True),
    ("hw/syn/xilinx/dut/Makefile", {"rtl"}, False),
    ("hw/unittest/cache/Makefile", {"rtl"}, False),
    ("ci/logic_gate.py", {"rtl"}, False),
    ("ci/baselines/synthesis/beacon/fpga.json", {"rtl"}, False),
    ("ci/baselines/synthesis/beacon_asic/asic.json", {"rtl"}, False),
    ("ci/testcases/logic_gate.yaml", set(), False),
    ("ci/wall_budget.py", set(), False),
    (".github/workflows/fpga_gate.yml", set(), False),
    ("docs/designs/continuous_integration.md", set(), False),
    ("README.md", set(), False),
    ("LICENSE", set(), False),
    ("docs/figures/pipeline.svg", set(), False),
    ("hw/new_tool/x.py", None, True),
]


@pytest.mark.parametrize("path,drivers,every", ROWS, ids=[r[0] for r in ROWS])
def test_each_row_plans_its_drivers(path, drivers, every):
    """What each row plans (None: every driver, a file no row names), and
    whether it runs every case (a build file, the harness, an unnamed file)."""
    assert tc.drivers_for_changes([path]) == drivers
    assert tc._reaches_every_case([path]) == every


def docs_check(plan):
    """A diff of docs alone plans no test cell."""
    assert plan == []


def test_a_docs_only_diff_plans_no_cell(diffs, tmp_path):
    diffs["d"] = ["docs/designs/continuous_integration.md", "README.md", "LICENSE"]
    cases = tc.load_all()
    docs_check(tc._cell_plan(cases, _pr("d")))
    docs_check(tc._cell_plan(cases, _args(cell_bases=_bases_file(
        tmp_path, dict.fromkeys(tc.cell_keys(cases), "d")))))


def test_must_fail_the_floor_plans_cells_for_docs(diffs):
    """Must-fail: a fixed simx,rtlsim selection plans a case without touches
    on a docs-only diff. Every smoke case of the catalog declares touches, so
    the control brings its own case without them."""
    diffs["d"] = ["docs/designs/continuous_integration.md"]
    bare = tc.Spec("regression", {"id": "ctl-no-touches", "app": "vecadd"}, "simx", {})
    with pytest.raises(AssertionError):
        docs_check(tc._cell_plan(tc.load_all() + [bare], _args(drivers="simx,rtlsim", changed_from="d",
                                                               gate_changed_from="d")))


def test_a_build_file_runs_every_smoke_case_of_both_engines(diffs):
    """Every smoke case of simx and rtlsim, and the logic gate, which follows
    rtlsim's cells (trigger rtl); no other driver."""
    diffs["m"] = ["Makefile.in"]
    cases = tc.load_all()
    plan = tc._cell_plan(cases, _pr("m"))
    want = {(c.id, x) for c in cases if c.tier == "smoke" and c.marker_driver in _ENGINES
            for x in c.xlens}
    assert want <= {(c.id, x) for c, x in plan}
    assert all(c.marker_driver in _ENGINES or c.trigger == "rtl" for c, _ in plan)


def test_software_runs_both_engines_on_the_cases_it_reaches(diffs):
    diffs["s"] = DIFFS["sw"]
    plan = tc._cell_plan(tc.load_all(), _pr("s"))
    assert {c.marker_driver for c, _ in plan} >= _ENGINES
    assert all(tc.path_selected(c, DIFFS["sw"]) for c, _ in plan)


def reach_check(plan):
    """A change to a test app plans every case that builds it, on its own
    driver: xrtsim's demo case beside the engines' cases."""
    assert "debug:demo-2:xrtsim" in {c.id for c, _ in plan}


def test_a_case_the_diff_reaches_runs_on_its_own_driver(diffs):
    diffs["a"] = DIFFS["app"]
    reach_check(tc._cell_plan(tc.load_all(), _pr("a")))


def test_must_fail_rows_alone_miss_a_reached_case(diffs, monkeypatch):
    """Must-fail: on the rows' drivers alone, a test app's change skips the
    cases of other drivers that build it."""
    diffs["a"] = DIFFS["app"]
    monkeypatch.setattr(tc, "_reached", lambda case, changed: False)
    with pytest.raises(AssertionError):
        reach_check(tc._cell_plan(tc.load_all(), _pr("a")))


def _planned_ids(diffs, name):
    diffs[name] = DIFFS[name]
    return {c.id for c, _ in tc._cell_plan(tc.load_all(), _pr(name))}


def test_the_logic_gate_runs_on_its_inputs(diffs):
    gate = "logic_gate:gate:None"
    for name in ("rtl", "config", "syn"):
        assert gate in _planned_ids(diffs, name), name
    for name in ("simx", "sw", "docs", "planner"):
        assert gate not in _planned_ids(diffs, name), name


def test_the_logic_gate_flow_alone_runs_no_simulator(diffs):
    diffs["syn"] = DIFFS["syn"]
    plan = tc._cell_plan(tc.load_all(), _pr("syn"))
    assert plan and not {c.marker_driver for c, _ in plan} & _ENGINES


def test_sim_gate_runs_on_the_models_and_the_rtl(diffs):
    for name in ("rtl", "simx", "config", "build"):
        suites = {c.category for c, _ in tc._cell_plan(tc.load_all(), _pr(name)) if tc._gate_suite(c)}
        assert suites == set(tc.SIM_GATE_SUITES) | {tc.SIM_GATE_VARIANTS}, name


class _Smoke:
    tier, via, source = "smoke", "script", "ci/testcases/x.yaml"

    def __init__(self, touches=(), run=""):
        self.id, self.touches, self.run = "x:y:simx", list(touches), run


def test_lint_flags_a_smoke_case_without_touches():
    assert tc.lint_path_rows([_Smoke(["hw/rtl/"])]) == []
    warnings = tc.lint_path_rows([_Smoke()])
    assert len(warnings) == 1 and "without touches" in warnings[0]


def test_lint_fails_on_a_smoke_case_without_touches(monkeypatch, capsys):
    """Must-fail: the catalog passes lint, and the same catalog plus one smoke
    case without touches fails it."""
    assert tc.cmd_lint(None) == 0
    catalog = tc.load_all()
    bare =tc.Spec("regression", {"id": "ctl-no-touches", "app": "vecadd"}, "simx", {})
    monkeypatch.setattr(tc, "load_all", lambda: catalog + [bare])
    assert tc.cmd_lint(None) == 1
    assert "LINT ERROR: {}: smoke case without touches".format(bare.id) in capsys.readouterr().err


def test_lint_flags_an_own_path_no_row_names():
    """Must-fail: ci/config_lint.py is in no row, so a case that runs it is
    flagged (a change to it plans every smoke case)."""
    assert not tc.path_rows("ci/config_lint.py")
    warnings = tc.lint_path_rows([_Smoke(["hw/rtl/"], run="python3 ci/config_lint.py")])
    assert len(warnings) == 1 and "ci/config_lint.py" in warnings[0]


def test_lint_warns_on_a_row_of_cases_no_case_names():
    """Must-fail: a row of no markers that no smoke case touches or runs
    plans nothing; one a case touches does not warn."""
    rows = [r for r in tc.lint_case_rows([_Smoke(["ci/schedules.py"])])]
    assert any("ci/wall_budget.py" in w for w in rows)
    assert not any("ci/schedules.py" in w for w in rows)


@pytest.mark.parametrize("changed,scope", [
    (["hw/rtl/core/VX_decode.sv"], "full"), (["ci/testcase.py"], "full"),
    (["hw/new_tool/x.py"], "full"), (["ci/toolchain_install.sh.in"], "full"),
    (["sw/runtime/common/utils.cpp"], "none"), (["docs/simulation.md"], "none"),
    (["ci/testcases/vm.yaml"], "changed")])
def test_lint_scope_follows_the_fail_safe(changed, scope):
    assert tc.lint_scope(changed) == scope


@pytest.mark.parametrize("changed,planned", [
    (["docs/synthesis_analysis.md", "CHANGELOG.md"], False), (["hw/rtl/core/VX_decode.sv"], False),
    (["ci/baselines/synthesis/beacon_asic/core.json"], True), (["ci/check_baseline_design.py"], True),
    (["docs/ci.md", "ci/synth_gate.py"], True), (None, True)])
def test_baseline_design_job_follows_the_diff(changed, planned):
    """A docs-only diff plans no baseline-design runner; a baseline, the
    check or an indeterminate diff plans it."""
    assert tc.baseline_design_planned(changed) is planned


@pytest.mark.parametrize("extra", [dict(changed_from=None), dict(drivers="simx"),
                                   dict(cell_bases="bases.json")])
def test_drivers_from_diff_refuses_what_it_would_ignore(extra):
    args = _args(drivers_from_diff=True, changed_from="b")
    for k, v in extra.items():
        setattr(args, k, v)
    with pytest.raises(SystemExit):
        tc.cmd_matrix(args)
