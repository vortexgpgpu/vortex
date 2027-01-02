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

    def record(start, reports, removed=(), args=()):
        path.write_text(json.dumps(start))
        # the catalog: every case the test names, but those it removed
        named = {i for x, t in start.items() if x.isdigit() for i in t}
        named |= {i for k in ("build", "build_cold") for x in start.get(k, {}).values() for i in x}
        named |= {c[0] for cases in reports for c in cases}
        monkeypatch.setattr(rr, "catalog_ids", lambda xlen: named - set(removed))
        junit = tmp_path / "junit"
        junit.mkdir(exist_ok=True)
        for old in junit.glob("*.xml"):  # one run's reports per record
            old.unlink()
        for k, cases in enumerate(reports):
            # a case is (id, seconds, passed[, build_s[, store_warm]])
            body = "".join(
                '<testcase name="test_case[{}]" time="{}">{}{}</testcase>'.format(
                    c[0], c[1],
                    '<properties><property name="build_s" value="{}"/>{}</properties>'.format(
                        c[3], '<property name="store_warm" value="{}"/>'.format(c[4])
                        if len(c) > 4 else "")
                    if len(c) > 3 else "",
                    "" if c[2] else '<failure message="exit 2"/>')
                for c in cases)
            (junit / "junit-dxa-rtlsim-64-{}of{}.xml".format(k + 1, len(reports))).write_text(
                "<testsuites><testsuite>{}</testsuite></testsuites>".format(body))
        monkeypatch.setattr(sys, "argv", ["record_runtimes.py", "--run", "1",
                                          "--junit-dir", str(junit), *args])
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


def test_a_warm_build_replaces_the_recorded_cost(table):
    # a warm class store built a/x in 30 s: that is its build's cost
    t = table({"64": {"a/x": 100}, "build": {"64": {"a/x": 1000}}}, [[("a/x", 130, True, 30, 1)]])
    assert t["64"]["a/x"] == 100
    assert t["build"]["64"]["a/x"] == 30


def test_a_cold_build_never_raises_the_recorded_cost(table):
    # must-fail of the old ratchet: a cold store compiled every class (2000 s)
    t = table({"64": {"a/x": 100}, "build": {"64": {"a/x": 30}}}, [[("a/x", 2100, True, 2000, 0)]])
    assert t["64"]["a/x"] == 100
    assert t["build"]["64"]["a/x"] == 30


def test_a_cold_build_seeds_a_case_with_none(table):
    t = table({}, [[("a/x", 2100, True, 2000, 0)]])
    assert t["build"]["64"]["a/x"] == 2000


def test_a_report_without_store_warm_is_taken_as_cold(table):
    t = table({"64": {"a/x": 100}, "build": {"64": {"a/x": 30}}}, [[("a/x", 2100, True, 2000)]])
    assert t["build"]["64"]["a/x"] == 30


def test_a_time_that_held_its_build_seeds_the_build_when_cold(table):
    # recorded with the build in its time, then measured cold: the time seeds it
    t = table({"64": {"a/x": 1100}}, [[("a/x", 130, True, 30, 0)]])
    assert t["64"]["a/x"] == 100
    assert t["build"]["64"]["a/x"] == 1000


def test_a_time_that_held_its_build_takes_the_warm_build(table):
    t = table({"64": {"a/x": 1100}}, [[("a/x", 130, True, 30, 1)]])
    assert t["64"]["a/x"] == 100
    assert t["build"]["64"]["a/x"] == 30


def test_a_case_that_built_nothing_records_no_build(table):
    t = table({}, [[("a/x", 100, True, 0)]])
    assert t["64"] == {"a/x": 100}
    assert t["build"]["64"] == {}


def test_a_cold_build_is_held_as_the_cold_cost(table):
    t = table({"64": {"a/x": 100}, "build": {"64": {"a/x": 30}}}, [[("a/x", 2100, True, 2000, 0)]])
    assert t["build_cold"]["64"] == {"a/x": 2000}


def test_the_last_cold_build_is_the_cold_cost(table):
    # must-fail of a ratchet: a faster cold build lowers the cold cost
    t = table({"64": {"a/x": 100}, "build": {"64": {"a/x": 30}}, "build_cold": {"64": {"a/x": 2000}}},
              [[("a/x", 1600, True, 1500, 0)]])
    assert t["build_cold"]["64"]["a/x"] == 1500


def test_a_cold_run_records_its_builds_cold_whatever_store_warm_says(table):
    # the cells restored a store saved before an RTL change (store_warm 1), so
    # their builds recompiled: --cold keeps them out of the warm cost
    t = table({"64": {"a/x": 100}, "build": {"64": {"a/x": 30}}},
              [[("a/x", 2100, True, 2000, 1)]], args=["--cold"])
    assert t["build"]["64"]["a/x"] == 30
    assert t["build_cold"]["64"]["a/x"] == 2000


def test_a_warm_build_keeps_the_cold_cost(table):
    t = table({"64": {"a/x": 100}, "build": {"64": {"a/x": 30}}, "build_cold": {"64": {"a/x": 2000}}},
              [[("a/x", 120, True, 20, 1)]])
    assert t["build"]["64"]["a/x"] == 20
    assert t["build_cold"]["64"]["a/x"] == 2000


def test_a_cold_run_reshards_only_a_cold_plan(table, monkeypatch):
    # three one-case groups, each a 30 s warm build and a 100 s run: a cold run
    # (2000 s builds) must not split the cell the warm costs keep whole, and a
    # plan for cold stores splits it on the cold builds
    ids = ["a/x", "b/x", "c/x"]
    warm = table({}, [[(i, 130, True, 30, 1)] for i in ids])
    cold = table(warm, [[(i, 2100, True, 2000, 0) for i in ids]])
    assert cold["build"]["64"] == dict.fromkeys(ids, 30)
    monkeypatch.setattr(tc, "_RECORDED", {})
    monkeypatch.setattr(tc, "_case_index", lambda: dict.fromkeys(ids))
    monkeypatch.setattr(tc, "shard_budget", lambda ids: 90 * 60)
    monkeypatch.setattr(tc, "PLAN_BUILDS", "warm")
    assert tc.shard_plan(ids, 64)[0] == 1
    monkeypatch.setattr(tc, "PLAN_BUILDS", "cold")
    assert tc.shard_plan(ids, 64)[0] == 2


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
    t = table({"64": {"a/x": 1800, "b/y": 60}, "build": {"64": {"b/y": 300}},
               "build_cold": {"64": {"b/y": 900}}},
              [[("a/x", 1700, True)]], removed={"b/y"})
    assert t["64"] == {"a/x": 1700}
    assert t["build"]["64"] == {}
    assert t["build_cold"]["64"] == {}
