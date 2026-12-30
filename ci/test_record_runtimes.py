#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""ci/record_runtimes.py: what a run's junit reports record into the table the
planner splits cells with and bounds each case's run by.

  python3 -m pytest -p no:xdist ci/test_record_runtimes.py
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import record_runtimes as rr  # noqa: E402
import testcase as tc  # noqa: E402


@pytest.fixture
def table(tmp_path, monkeypatch):
    """Runs the recorder over junit reports into a table that starts as
    `start`; returns the recorded table."""
    path = tmp_path / "runtimes.json"
    monkeypatch.setattr(tc, "RUNTIMES_FILE", str(path))
    # every case of a test shares one sim: "<group>/<name>"
    monkeypatch.setattr(tc, "sim_group", lambda i, xlen: i.split("/")[0])
    monkeypatch.setattr(tc, "case_estimates", lambda xlen: {})

    def record(start, reports, removed=()):
        path.write_text(json.dumps(start))
        # the catalog: every case the test names, but those it removed
        named = {i for x, t in start.items() if x.isdigit() for i in t}
        named |= {i for x in start.get("build", {}).values() for i in x}
        named |= {c[0] for cases in reports for c in cases}
        monkeypatch.setattr(rr, "catalog_ids", lambda xlen: named - set(removed))
        junit = tmp_path / "junit"
        junit.mkdir(exist_ok=True)
        for k, cases in enumerate(reports):
            # a case is (id, seconds, passed[, build_s property])
            body = "".join(
                '<testcase name="test_case[{}]" time="{}">{}{}</testcase>'.format(
                    c[0], c[1],
                    '<properties><property name="build_s" value="{}"/></properties>'.format(c[3])
                    if len(c) > 3 else "",
                    "" if c[2] else '<failure message="exit 2"/>')
                for c in cases)
            (junit / "junit-dxa-rtlsim-64-{}of{}.xml".format(k + 1, len(reports))).write_text(
                "<testsuites><testsuite>{}</testsuite></testsuites>".format(body))
        monkeypatch.setattr(sys, "argv", ["record_runtimes.py", "--run", "1",
                                          "--junit-dir", str(junit)])
        assert rr.main() == 0
        return json.loads(path.read_text())
    return record


def test_a_fast_failure_keeps_the_recorded_time(table):
    t = table({"64": {"a/x": 1800}}, [[("a/x", 11, False)]])
    assert t["64"]["a/x"] == 1800


def test_a_fast_failure_records_no_new_case(table):
    t = table({}, [[("a/x", 11, False)]])
    assert "a/x" not in t["64"]


def test_a_failure_longer_than_the_record_raises_it(table):
    t = table({"64": {"a/x": 600}}, [[("a/x", 1800, False)]])
    assert t["64"]["a/x"] == 1800


def test_a_pass_replaces_the_recorded_time(table):
    t = table({"64": {"a/x": 1800}}, [[("a/x", 900, True)]])
    assert t["64"]["a/x"] == 900


def test_a_failure_stays_out_of_its_groups_build(table):
    # a/x paid the build (1000 s over the 100 s run of a/y), a/z failed fast
    t = table({}, [[("a/x", 1100, True), ("a/y", 100, True), ("a/z", 5, False)]])
    assert t["build"]["64"] == {"a/x": 1000}
    assert t["64"] == {"a/x": 100, "a/y": 100}


def test_a_failed_first_case_still_paid_the_build(table):
    # a/x failed after paying the build; a/y and a/z did not pay it
    t = table({}, [[("a/x", 900, False), ("a/y", 100, True), ("a/z", 120, True)]])
    assert t["64"]["a/y"] == 100 and t["64"]["a/z"] == 120
    assert t["build"]["64"] == {}
    assert t["64"]["a/x"] == 900


def test_a_measured_build_is_held_apart(table):
    t = table({}, [[("a/x", 1100, True, 1000), ("a/y", 100, True, 0)]])
    assert t["64"] == {"a/x": 100, "a/y": 100}
    assert t["build"]["64"] == {"a/x": 1000}


def test_a_warm_build_keeps_the_cold_cost(table):
    # a warm class cache built a/x in 30 s; its recorded cold build stays
    t = table({"64": {"a/x": 100}, "build": {"64": {"a/x": 1000}}}, [[("a/x", 130, True, 30)]])
    assert t["64"]["a/x"] == 100
    assert t["build"]["64"]["a/x"] == 1000


def test_a_time_that_held_its_build_seeds_the_cold_cost(table):
    # recorded with the build in its time, then measured warm
    t = table({"64": {"a/x": 1100}}, [[("a/x", 130, True, 30)]])
    assert t["64"]["a/x"] == 100
    assert t["build"]["64"]["a/x"] == 1000


def test_a_case_that_built_nothing_records_no_build(table):
    t = table({}, [[("a/x", 100, True, 0)]])
    assert t["64"] == {"a/x": 100}
    assert t["build"]["64"] == {}


def test_a_warm_run_keeps_its_cell_sharded(table, monkeypatch):
    # three one-case groups, each a 2000 s cold build and a 100 s run: a warm
    # run (30 s builds) must not plan them into one shard
    ids = ["a/x", "b/x", "c/x"]
    cold = table({}, [[(i, 2100, True, 2000)] for i in ids])
    path = tc.RUNTIMES_FILE
    with open(path) as fh:
        start = json.load(fh)
    assert start == cold
    warm = table(start, [[(i, 130, True, 30) for i in ids]])
    assert warm["build"]["64"] == dict.fromkeys(ids, 2000)
    monkeypatch.setattr(tc, "_RECORDED", {})
    monkeypatch.setattr(tc, "_case_index", lambda: dict.fromkeys(ids))
    monkeypatch.setattr(tc, "shard_budget", lambda ids: 90 * 60)
    n, _ = tc.shard_plan(ids, 64)
    assert n == 2


def test_an_unmeasured_case_runs_to_the_jobs_interrupt(tmp_path, monkeypatch):
    path = tmp_path / "runtimes.json"
    path.write_text(json.dumps({"32": {"vulkan:gfx-tess-max:simx": 1800}}))
    monkeypatch.setattr(tc, "RUNTIMES_FILE", str(path))
    monkeypatch.setattr(tc, "_RECORDED", {})
    monkeypatch.setenv("VX_CI_CASE_TIMEOUT_FACTOR", "4")
    monkeypatch.delenv("VX_CI_CASE_TIMEOUT", raising=False)
    case = next(c for c in tc.load_all() if c.id == "vulkan:gfx-tess-max:simx")
    assert tc.case_timeout(case, 32) == 4 * 1800
    path.write_text(json.dumps({}))
    case.est_s = {}
    assert tc.case_timeout(case, 32) is None


def test_a_case_the_catalog_dropped_loses_its_entries(table):
    t = table({"64": {"a/x": 1800, "b/y": 60}, "build": {"64": {"b/y": 300}}},
              [[("a/x", 1700, True)]], removed={"b/y"})
    assert t["64"] == {"a/x": 1700}
    assert t["build"]["64"] == {}
