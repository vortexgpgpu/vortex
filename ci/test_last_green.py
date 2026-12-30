#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""ci/last_green.py: each cell's base is the newest counted run that passed
that cell, read from the run's job names, and a red cell leaves the others'
bases where their own passes put them.

  python3 -m pytest -p no:xdist ci/test_last_green.py
"""

import os
import subprocess
import sys

import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import last_green as lg  # noqa: E402
import testcase as tc  # noqa: E402


def _job(name, conclusion="success"):
    return {"name": name, "conclusion": conclusion}


def _run(sha, created, jobs, event="push", conclusion=None):
    ok = all(j["conclusion"] == "success" for j in jobs)
    return {"id": sha, "head_sha": sha, "event": event, "created_at": created, "jobs": jobs,
            "conclusion": conclusion or ("success" if ok else "failure")}


REAL_COUNTED = lg.counted
CI_YML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows", "ci.yml")


@pytest.fixture(autouse=True)
def every_run_counts(monkeypatch):
    monkeypatch.setattr(lg, "counted", lambda run: run["event"] in lg.COUNTED_EVENTS)


def _bases(runs, want=None):
    return lg.cell_bases(runs, lambda r: r["jobs"], want)


def test_job_names_to_keys():
    assert lg.job_keys("tests (cache, rtlsim, 64)") == ["cache/rtlsim/64"]
    assert lg.job_keys("tests (dxa, rtlsim, 64, 1/2)") == ["dxa/rtlsim/64"]
    assert lg.job_keys("tests (debug+stress, opaesim, 32)") == ["debug/opaesim/32", "stress/opaesim/32"]
    assert lg.job_keys("rtl-lint (32, 2/2)") == ["rtl-lint/32", "rtl-lint/32/2of2"]
    assert lg.job_keys("rtl-lint (64, new builds)") == ["rtl-lint/64"]
    assert lg.job_keys("build (32)") == [] and lg.job_keys("plan") == []


def test_a_cell_without_the_smoke_tier_counts_for_nothing():
    """A nightly leg's cell ran its full and nightly cases, not its smoke ones."""
    assert lg.job_keys("tests (vulkan, simx, 32, 1/7, full,nightly)") == []
    assert lg.job_keys("tests (core, rtlsim, 32, full)") == []


def test_keys_match_the_planner():
    """The keys read from job names are the keys the planner asks for."""
    assert lg.job_keys("tests (cache, simx, 32)") == [tc.cell_key("cache", "simx", 32)]
    assert lg.job_keys("rtl-lint (64, 1/2)") == [tc.lint_key(64), tc.lint_key(64, 1, 2)]


def test_a_key_passes_only_when_every_job_carrying_it_passed():
    jobs = [_job("tests (dxa, rtlsim, 64, 1/2)"), _job("tests (dxa, rtlsim, 64, 2/2)", "failure"),
            _job("tests (a+b, simx, 32)"), _job("tests (b, simx, 64)", "cancelled"),
            _job("rtl-lint (32, 1/2)"), _job("rtl-lint (32, 2/2)", "failure")]
    assert lg.passed_keys(jobs) == {"a/simx/32", "b/simx/32", "rtl-lint/32/1of2"}


def test_unfinished_and_skipped_jobs_verify_nothing():
    jobs = [_job("tests (a, simx, 32)", None), _job("tests (b, simx, 32)", "skipped")]
    assert lg.passed_keys(jobs) == set()


def red_cell_check(bases):
    """R2 failed only the vulkan rtlsim cell; R1 passed everything. The
    cache cell's base is R2, the vulkan cell's R1."""
    assert bases["cache/rtlsim/32"] == "r2"
    assert bases["vulkan/rtlsim/32"] == "r1"


RUNS = [
    _run("r1", "2026-12-01", [_job("tests (cache, rtlsim, 32)"), _job("tests (vulkan, rtlsim, 32)")]),
    _run("r2", "2026-12-02", [_job("tests (cache, rtlsim, 32)"),
                              _job("tests (vulkan, rtlsim, 32)", "failure")]),
]


def test_a_red_cell_keeps_its_own_base_only():
    red_cell_check(_bases(RUNS))


def _whole_run_bases(runs):
    """The previous policy: every cell from the newest run that passed whole."""
    green = [r for r in sorted(runs, key=lambda r: r["created_at"], reverse=True)
             if r["conclusion"] == "success" and r["event"] in lg.COUNTED_EVENTS]
    keys = {k for r in runs for j in r["jobs"] for k in lg.job_keys(j["name"])}
    return dict.fromkeys(keys, green[0]["head_sha"]) if green else {}


def test_the_check_fails_on_the_whole_run_policy():
    """Must-fail: the whole-run policy plans the cache cell from R1, so the
    one red cell drags every other cell's diff back with it."""
    with pytest.raises(AssertionError):
        red_cell_check(_whole_run_bases(RUNS))


def test_a_key_is_red_when_its_newest_run_failed_it():
    runs = [_run("r1", "1", [_job("tests (a, simx, 32)", "failure"), _job("tests (b, simx, 32)")]),
            _run("r2", "2", [_job("tests (a, simx, 32)"), _job("tests (b, simx, 32)", "cancelled")]),
            _run("r3", "3", [_job("tests (c, simx, 32)", "failure")])]
    red = set()
    lg.cell_bases(runs, lambda r: r["jobs"], red=red)
    assert red == {"b/simx/32", "c/simx/32"}


def test_a_newer_failure_keeps_the_older_pass():
    runs = [_run("r1", "1", [_job("tests (a, simx, 32)")]),
            _run("r2", "2", [_job("tests (a, simx, 32)", "failure")]),
            _run("r3", "3", [_job("tests (a, simx, 32)", "cancelled")])]
    assert _bases(runs) == {"a/simx/32": "r1"}


def test_pull_request_runs_and_nightly_cells_do_not_count():
    runs = [_run("r1", "1", [_job("tests (a, simx, 32)")]),
            _run("r2", "2", [_job("tests (a, simx, 32, full,nightly)")], event="workflow_dispatch"),
            _run("r3", "3", [_job("tests (a, simx, 32)")], event="pull_request")]
    assert _bases(runs) == {"a/simx/32": "r1"}


def test_a_dispatched_smoke_cell_counts():
    runs = [_run("r1", "1", [_job("tests (a, simx, 32)")]),
            _run("r2", "2", [_job("tests (a, simx, 32)")], event="workflow_dispatch")]
    assert _bases(runs) == {"a/simx/32": "r2"}


def test_the_scan_stops_once_every_wanted_key_has_a_base():
    read = []
    runs = [_run("r1", "1", [_job("tests (a, simx, 32)")]), _run("r2", "2", [_job("tests (a, simx, 32)")])]
    lg.cell_bases(runs, lambda r: read.append(r["id"]) or r["jobs"], want={"a/simx/32"})
    assert read == ["r2"]


def test_an_api_failure_leaves_the_rest_indeterminate():
    runs = [_run("r1", "1", [_job("tests (b, simx, 32)")]), _run("r2", "2", [_job("tests (a, simx, 32)")])]
    jobs = {"r2": runs[1]["jobs"], "r1": None}
    assert lg.cell_bases(runs, lambda r: jobs[r["id"]]) == {"a/simx/32": "r2"}


def test_a_failed_run_listing_prints_no_base(monkeypatch, capsys):
    monkeypatch.setattr(lg, "_api", lambda path: None)
    assert lg.main(["--repo", "o/r", "--branch", "master"]) == 0
    assert capsys.readouterr().out.strip() == "{}"


def test_the_scan_reads_at_most_max_reads_runs():
    read = []
    runs = [_run(str(i), str(i), [_job("tests (a, simx, 32)")]) for i in range(5)]
    lg.cell_bases(runs, lambda r: read.append(r["id"]) or r["jobs"], want={"never/simx/32"}, max_reads=2)
    assert read == ["4", "3"]


def test_a_failing_job_on_the_second_page_fails_its_key(monkeypatch):
    pages = {1: [_job("tests (a, simx, 32, {}/101)".format(i)) for i in range(1, 101)],
             2: [_job("tests (a, simx, 32, 101/101)", "failure")]}

    def api(path):
        page = int(path.rsplit("page=", 1)[1])
        return {"total_count": 101, "jobs": pages.get(page, [])}
    monkeypatch.setattr(lg, "_api", api)
    jobs = lg._jobs("o/r", 1)
    assert len(jobs) == 101 and lg.passed_keys(jobs) == set()


def _commit(repo, policy_text):
    path = os.path.join(repo, lg.POLICY_FILE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(policy_text)
    git = ["git", "-C", repo, "-c", "user.name=ci", "-c", "user.email=ci@localhost"]
    subprocess.run(git + ["add", lg.POLICY_FILE], check=True)
    subprocess.run(git + ["commit", "-q", "--allow-empty", "-m", "c"], check=True)
    return subprocess.run(git + ["rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()


def test_only_commits_with_this_job_naming_count(monkeypatch, tmp_path):
    """A run on a commit whose last_green.py parsed other job names (the old
    whole-run policy, whose legs' jobs carry no tiers) does not count; one on a
    commit whose copy names them as this one does, an ancestor of HEAD, does.
    Real git, in a repository of its own: a stub of git cannot tell a check
    git rejects from one that fails."""
    monkeypatch.setattr(lg, "counted", REAL_COUNTED)
    repo = str(tmp_path)
    subprocess.run(["git", "init", "-q", repo], check=True)
    old = _commit(repo, "JOB_NAMES = {}\n".format(lg.JOB_NAMES - 1))
    new = _commit(repo, "x = 1\n{}\n".format(lg.JOB_NAMES_LINE))
    _commit(repo, "x = 2\n{}\n".format(lg.JOB_NAMES_LINE))
    monkeypatch.chdir(repo)
    assert lg.counted({"head_sha": new, "event": "workflow_dispatch"})
    assert lg.counted({"head_sha": new, "event": "push"})
    assert not lg.counted({"head_sha": old, "event": "workflow_dispatch"})
    assert not lg.counted({"head_sha": new, "event": "pull_request"})
    with open(lg.__file__) as fh:
        assert lg.JOB_NAMES_LINE in fh.read().splitlines()


def _tests_job_name():
    with open(CI_YML) as fh:
        return yaml.safe_load(fh)["jobs"]["tests"]["name"]


TESTS_JOB_NAME = (
    "tests (${{ matrix.category }}, ${{ matrix.driver }}, ${{ matrix.xlen }}"
    "${{ matrix.shards && format(', {0}/{1}', matrix.shard, matrix.shards) || '' }}"
    "${{ (matrix.tier && !contains(format(',{0},', matrix.tier), ',smoke,')) && format(', {0}', matrix.tier) || '' }}"
    "${{ (github.event.inputs.sim_tool || vars.VX_SIM_TOOL || 'fsim') != 'fsim'"
    " && format(', {0}', github.event.inputs.sim_tool || vars.VX_SIM_TOOL) || '' }})")


def _render(cell, engine="fsim"):
    """TESTS_JOB_NAME for a matrix entry, as GitHub renders it."""
    name = "tests ({}, {}, {}".format(cell["category"], cell["driver"], cell["xlen"])
    if cell.get("shards"):
        name += ", {}/{}".format(cell["shard"], cell["shards"])
    if cell.get("tier") and "smoke" not in cell["tier"].split(","):
        name += ", " + cell["tier"]
    if engine != "fsim":
        name += ", " + engine
    return name + ")"


def test_ci_yml_names_tests_jobs_as_last_green_reads_them():
    """ci.yml's tests job name is the one _render mirrors, and each rendered
    name carries its cells' keys, or none without smoke or off fsim."""
    assert _tests_job_name() == TESTS_JOB_NAME
    cell = {"category": "cache+dxa", "driver": "rtlsim", "xlen": 64}
    keys = [tc.cell_key("cache", "rtlsim", 64), tc.cell_key("dxa", "rtlsim", 64)]
    assert lg.job_keys(_render(dict(cell, tier="smoke"))) == keys
    assert lg.job_keys(_render(dict(cell, tier="smoke,full", shard=2, shards=3))) == keys
    assert lg.job_keys(_render(dict(cell, tier=""))) == keys
    assert lg.job_keys(_render(dict(cell, tier="full,nightly", shard=1, shards=3))) == []
    assert lg.job_keys(_render(dict(cell, tier="smoke"), engine="verilator")) == []


def test_cell_keys_of_a_tier_are_the_keys_its_plan_reads():
    cases = tc.load_all()
    smoke = set(tc.cell_keys(cases, {"smoke"}))
    every = set(tc.cell_keys(cases))
    assert smoke < every
    for c in cases:
        for x in c.xlens:
            if c.tier == "smoke":
                assert tc.cell_key(tc.cell_name(c), c.marker_driver or "host", x) in smoke
