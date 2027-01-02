#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""ci/wall_budget.py: every CI plan fits its wall budget (three hours, seven
for a weekly leg) on the slots the ASIC nightly leaves it, the scheduled legs
together run what the single weekly run did, and the checks fail on plans that
do not fit.

  python3 -m pytest -p no:xdist ci/test_wall_budget.py
"""

import datetime
import json
import os
import statistics
import subprocess
import sys
import textwrap

import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schedules  # noqa: E402
import testcase as tc  # noqa: E402
import wall_budget as wb  # noqa: E402


def _args(drivers, tier):
    return type("A", (), dict(drivers=drivers or None, tier=tier or None, changed_from=None,
                              gate_changed_from=None))


def _planned(drivers, tier, xlen=""):
    return {(c.id, x) for c in tc._filter(tc.load_all(), _args(drivers, tier)) for x in c.xlens
            if not xlen or x == int(xlen)}


def test_every_plan_fits_the_budget():
    assert wb.main([]) == 0


def test_the_legs_run_everything_the_weekly_run_did():
    weekly = _planned("", "")
    legs = set().union(*(_planned(l["drivers"], l["tier"], l["xlen"]) for l in schedules.LEGS))
    assert weekly - legs == set()


def test_the_crons_match_the_legs():
    assert wb.schedule_mismatch() == []
    assert len({l["cron"] for l in schedules.LEGS}) == len(schedules.LEGS)


def test_a_leg_is_named_by_its_cron(capsys):
    leg = schedules.LEGS[0]
    assert schedules.main(["--cron", leg["cron"], "--field", "drivers"]) == 0
    assert capsys.readouterr().out.strip() == leg["drivers"]
    assert schedules.main(["--cron", "1 2 3 4 5", "--field", "tier"]) == 1


def _utc(day, hour, minute):
    return datetime.datetime(2026, 12, day, hour, minute, tzinfo=datetime.timezone.utc)


def test_a_leg_past_its_starting_deadline_is_not_due():
    """The 02:07 leg GitHub delivered at 09:20 on 12-30 is skipped; one
    delivered within the deadline runs, a weekly one from its own day."""
    assert not schedules.due("7 2 * * *", _utc(30, 9, 20))
    assert schedules.due("7 2 * * *", _utc(30, 2, 40))
    assert schedules.scheduled_at("7 7 * * 0", _utc(30, 9, 20)) == _utc(27, 7, 7)
    assert schedules.due("7 7 * * 0", _utc(27, 7, 50))


def test_the_deadline_ends_before_the_next_leg_starts():
    assert schedules.LEG_DEADLINE_S <= wb.shortest_leg_gap_s() == 120 * 60


def test_must_fail_legs_closer_than_the_deadline():
    legs = [{"cron": "7 20 * * *"}, {"cron": "37 20 * * *"}]
    assert wb.shortest_leg_gap_s(legs) == 30 * 60 < schedules.LEG_DEADLINE_S


def _read(*path):
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", *path)) as fh:
        return fh.read()


def test_ci_schedule_dispatches_only_a_due_leg():
    run = _read(".github", "workflows", "ci_schedule.yml")
    assert run.index('schedules.py --cron "$CRON" --due') < run.index('schedules.py --dispatch --cron "$CRON"')
    assert "gh workflow run" not in run


def _run(title, created, event="workflow_dispatch"):
    return {"display_title": title, "created_at": created, "event": event}


def test_a_slot_either_path_dispatched_is_not_dispatched_again():
    """The crontab dispatcher at 20:15 dispatches the 20:07 leg; GitHub's
    cron, or the next quarter hour, then finds it. A hand dispatch, a push
    and the previous night's leg do not count."""
    now = _utc(30, 20, 15)
    assert [l["name"] for l in schedules.due_legs(now, [])] == ["nightly-rtlsim-64"]
    done = [_run("CI leg nightly-rtlsim-64", "2026-12-30T20:15:04Z")]
    assert schedules.due_legs(now, done) == []
    assert schedules.due_legs(_utc(30, 20, 30), done, ["7 20 * * *"]) == []
    for other in (_run("CI", "2026-12-30T20:10:00Z"), _run("CI leg nightly-rtlsim-64", "2026-12-30T20:10:00Z", "push"),
                  _run("CI leg nightly-rtlsim-64", "2026-12-29T20:15:00Z")):
        assert len(schedules.due_legs(now, [other])) == 1


def _reorder_night(merged_after_old_22_07):
    """The legs due on the night of 12-31, after the reorder lands: the night
    before ran the old order (rtlsim-32 at 22:15, simx-64 at 00:15); a merge
    after 22:07 of 12-31 also leaves that night's old 22:07 leg run."""
    runs = [_run("CI leg nightly-rtlsim-32", "2026-12-30T22:15:00Z"),
            _run("CI leg nightly-simx-64", "2026-12-31T00:15:00Z")]
    if merged_after_old_22_07:
        runs.append(_run("CI leg nightly-rtlsim-32", "2026-12-31T22:15:00Z"))
    at = (_utc(31, 22, 15), datetime.datetime(2027, 1, 1, 0, 15, tzinfo=datetime.timezone.utc))
    return [[l["name"] for l in schedules.due_legs(now, runs)] for now in at]


def test_the_reorder_night_runs_each_leg_once():
    """Merged before 22:07, the new order runs that night; merged later, the
    leg moved to 00:07 already ran at 22:07 and is not run again."""
    assert _reorder_night(False) == [["nightly-simx-64"], ["nightly-rtlsim-32"]]
    assert _reorder_night(True)[1] == []


def test_must_fail_a_dispatcher_without_the_repeat_guard_runs_a_moved_leg_twice(monkeypatch):
    monkeypatch.setattr(schedules, "LEG_REPEAT_S", 0)
    assert _reorder_night(True)[1] == ["nightly-rtlsim-32"]


def test_must_fail_a_dispatcher_without_the_dedup_dispatches_twice(monkeypatch):
    done = [_run("CI leg nightly-rtlsim-64", "2026-12-30T20:15:04Z")]
    monkeypatch.setattr(schedules, "dispatched", lambda name, since, runs: False)
    assert schedules.due_legs(_utc(30, 20, 30), done) != []


def test_the_asic_gate_nightly_is_dispatched_only_armed_and_once():
    now = _utc(30, 4, 5)
    assert schedules.asic_gate_due(now, "active", [])
    assert not schedules.asic_gate_due(now, "disabled_manually", [])
    assert not schedules.asic_gate_due(now, "active", [_run("ASIC Gate", "2026-12-30T04:00:30Z", "schedule")])
    assert not schedules.asic_gate_due(_utc(30, 5, 30), "active", [])


def _nightly_check(done):
    """`done(since, runs)` stops exactly the late schedule run of a night the
    04:00 dispatch gated."""
    slot = _utc(30, 4, 0)
    assert done(slot, [_run("ASIC Gate nightly", "2026-12-30T04:00:40Z")])
    for other in (_run("ASIC Gate", "2026-12-30T05:00:00Z"),
                  _run("ASIC Gate nightly", "2026-12-30T04:00:40Z", "schedule"),
                  _run("ASIC Gate nightly", "2026-12-29T04:00:40Z")):
        assert not done(slot, [other])


def test_a_late_schedule_run_stops_on_a_night_the_dispatch_gated():
    _nightly_check(schedules.asic_nightly_dispatched)
    gate = _read(".github", "workflows", "asic_gate.yml")
    assert gate.index("schedules.py --asic-nightly-done") < gate.index("/asic_gate.yml/disable")
    assert 'if [ "$SKIP" = true ]; then echo "run=false"' in gate


def test_must_fail_any_dispatch_counted_as_the_nightly():
    """Must-fail: a hand run that morning would then stop the night's gate."""
    with pytest.raises(AssertionError):
        _nightly_check(lambda since, runs: any(r["event"] == "workflow_dispatch" for r in runs))


def test_the_workflows_name_and_disarm_a_dispatched_nightly():
    assert schedules.run_name("x") == "CI leg x"
    assert "format('CI leg {0}', github.event.inputs.leg)" in _read(".github", "workflows", "ci.yml")
    gate = _read(".github", "workflows", "asic_gate.yml")
    assert ("(github.event_name == 'schedule' && steps.dup.outputs.skip != 'true') || "
            "github.event.inputs.nightly == 'true'" in gate)
    assert "github.event.inputs.nightly == 'true' && 'ASIC Gate nightly'" in gate
    assert "schedules.py\" --dispatch" in _read("ci", "schedule_dispatch.sh")


def test_must_fail_everything_in_one_run():
    """Must-fail: the single weekly run (every driver, every tier) does not
    fit, which is why the schedule runs as legs."""
    cells = wb._matrix("", "")
    assert wb.wall(wb.lint_costs("full") + wb.job_costs(cells, "")) > wb.WALL_BUDGET_S - wb.CASE_RESERVE_S


def test_must_fail_a_job_over_the_cells_interrupt(monkeypatch, capsys):
    """Must-fail: a plan whose job outlasts the cell's pytest interrupt (as a
    warm plan's one sim_variants job did on cold stores: 131 min) fails the
    check, on warm or cold builds alike."""
    monkeypatch.setattr(wb, "plans", lambda: [("push", "", "", "", None, False, wb.CELL_SLOTS, wb.SLOTS)])
    monkeypatch.setattr(wb, "_matrix", lambda *a: [])
    for builds in tc.PLAN_BUILD_KINDS:
        monkeypatch.setattr(wb, "job_costs", lambda cells, tier, b=builds: [
            ("sim_variants/rtlsim/64", wb.JOB_LIMIT_S + 60 if tc.PLAN_BUILDS == b else 60)])
        assert wb.main([]) == 1
        assert "planned at 131 min" in capsys.readouterr().err


def test_a_shard_splits_on_the_builds_its_plan_weighed():
    """ci.yml runs the cold plan on cold stores, and each of its jobs hands
    the shard's pytest the builds it was weighed on, so --shard splits the
    cell as the plan did."""
    jobs = yaml.safe_load(open(os.path.join(wb.ROOT, ".github/workflows/ci.yml")))["jobs"]
    assert "needs.setup.outputs.builds == 'cold' && needs.plan.outputs.cells_cold" in \
        jobs["tests"]["strategy"]["matrix"]["include"]
    run = next(s for s in jobs["tests"]["steps"] if s.get("name") == "Run cell")
    assert run["env"]["VX_PLAN_BUILDS"] == "${{ matrix.builds }}"
    assert {c.get("builds") for c in wb._matrix("simx", "smoke", builds="cold")} == {"cold"}
    assert {c.get("builds") for c in wb._matrix("simx", "smoke")} == {None}
    read = subprocess.run([sys.executable, "-c", "import testcase; print(testcase.PLAN_BUILDS)"],
                          capture_output=True, text=True, check=True, cwd=os.path.dirname(tc.__file__),
                          env=dict(os.environ, VX_PLAN_BUILDS="cold"))
    assert read.stdout.strip() == "cold"


def test_must_fail_a_forced_plan_of_every_tier(tmp_path):
    ci = tmp_path / "ci.yml"
    ci.write_text(textwrap.dedent('''\
        jobs:
          plan:
            steps:
              - name: Plan matrix
                run: |
                  case "$EVENT" in
                    push)              DRIVERS="simx"; TIER="smoke" ;;
                  esac
                  if [ "$MISS" ]; then DRIVERS=""; TIER=""; fi
        '''))
    assert wb.forced_every_tier(str(ci)) == ['if [ "$MISS" ]; then DRIVERS=""; TIER=""; fi']
    assert wb.event_policy(str(ci)) == {"push": ("simx", "smoke")}


def test_the_wall_waits_for_the_longest_job():
    assert wb.wall([("a", 100 * 60)]) == wb.HEAD_S + 100 * 60 + wb.JOB_OVERHEAD_S
    many = [("j{}".format(i), 60 * 60) for i in range(wb.SLOTS + 1)]
    assert wb.wall(many) == wb.HEAD_S + 2 * (60 * 60 + wb.JOB_OVERHEAD_S)


def test_cells_past_the_cap_wait_but_lint_jobs_do_not():
    hour = 60 * 60 + wb.JOB_OVERHEAD_S
    cells = [("c{}".format(i), 60 * 60) for i in range(wb.CELL_SLOTS + 1)]
    assert wb.wall(cells) == wb.HEAD_S + hour
    assert wb.wall(cells, wb.CELL_SLOTS) == wb.HEAD_S + 2 * hour
    lint = [("rtl-lint/32/{}of4".format(i), 60 * 60) for i in range(wb.SLOTS - wb.CELL_SLOTS)]
    assert wb.wall(lint + cells[:-1], wb.CELL_SLOTS) == wb.HEAD_S + hour


def test_the_workflow_caps_the_cells_at_cell_slots():
    assert wb.workflow_cell_slots() == wb.CELL_SLOTS


def test_must_fail_a_workflow_cap_the_budget_does_not_model(tmp_path):
    ci = tmp_path / "ci.yml"
    ci.write_text(textwrap.dedent('''\
        jobs:
          tests:
            strategy:
              max-parallel: ${{ github.event_name == 'pull_request' && 8 || 256 }}
        '''))
    assert wb.workflow_cell_slots(str(ci)) == 256 != wb.CELL_SLOTS


def test_a_group_with_a_long_case_does_not_split_into_singletons(monkeypatch):
    """One sim group (a sim_gate image: 47 min cold build) with a 50 min case
    and five of 12: no split holds the long case and its build within the
    budget, so the budgets stretch to it (long case and build per piece)
    instead of planning six shards that each pay the build."""
    ids = ["s/long"] + ["s/c{}".format(i) for i in range(5)]
    run = dict({"s/long": 50 * 60}, **{i: 12 * 60 for i in ids[1:]})
    group = dict.fromkeys(ids, "img")
    monkeypatch.setattr(tc, "case_costs", lambda i, x: (run, group, {"img": 47 * 60}, {"img": 47 * 60}))
    monkeypatch.setattr(tc, "shard_budget", lambda i: tc.SHARD_BUDGET_S)
    n, _ = tc.shard_plan(ids, 64)
    assert n == 3


def test_an_unmeasured_case_weighs_a_recorded_build(tmp_path, monkeypatch):
    """A case no run has timed, whose sim no run has built, weighs its build at
    the upper quartile of its driver's recorded builds on that XLEN, not as
    free: an RTL engine's build can take an hour."""
    path = tmp_path / "runtimes.json"
    builds = {"core:b{}:rtlsim".format(k): s for k, s in enumerate([30, 60, 600, 3000, 40])}
    path.write_text(json.dumps({"64": dict.fromkeys(builds, 10), "build": {"64": builds}}))
    monkeypatch.setattr(tc, "RUNTIMES_FILE", str(path))
    monkeypatch.setattr(tc, "_RECORDED", {})
    monkeypatch.setattr(tc, "_case_index", lambda: dict.fromkeys(list(builds) + ["core:new:rtlsim"]))
    monkeypatch.setattr(tc, "sim_group", lambda i, xlen: i)
    monkeypatch.setattr(tc, "case_estimates", lambda xlen: {})
    run, group, build, _ = tc.case_costs(["core:new:rtlsim", "core:b0:rtlsim"], 64)
    assert run["core:new:rtlsim"] == tc.DEFAULT_CASE_S
    assert build["core:new:rtlsim"] == statistics.quantiles(builds.values(), n=4)[-1]
    assert build["core:b0:rtlsim"] == 30


def test_a_single_case_over_the_budget_plans_one_shard(monkeypatch):
    """A cell of one case whose build and run exceed the budget: the case does
    not split, so a second shard would run nothing."""
    run, group = {"v/one": 50 * 60}, {"v/one": "img"}
    monkeypatch.setattr(tc, "case_costs", lambda i, x: (run, group, {"img": 80 * 60}, {"img": 80 * 60}))
    monkeypatch.setattr(tc, "shard_budget", lambda i: tc.SHARD_BUDGET_S)
    n, where = tc.shard_plan(["v/one"], 64)
    assert (n, where) == (1, {"v/one": 0})


@pytest.mark.parametrize("budget", [tc.SHARD_RUN_BUDGET_S])
def test_no_shard_holds_more_than_an_hour_of_cases(budget, monkeypatch):
    """The cases of each shard the planner splits, a warm job's length."""
    monkeypatch.setattr(tc, "PLAN_BUILDS", "warm")
    for c in wb._matrix("", ""):
        if not c.get("shards"):
            continue
        ids = [x.id for x in tc.load_all() if tc.cell_name(x) == c["category"]
               and (x.marker_driver or "host") == c["driver"] and c["xlen"] in x.xlens
               and tc.in_cell_tiers(x, None)]
        run, _, _, _ = tc.case_costs(ids, c["xlen"])
        _, where = tc.shard_plan(ids, c["xlen"], c["shards"])
        mine = [i for i in ids if where[i] == c["shard"] - 1]
        assert sum(run[i] for i in mine) <= max(budget, max(run[i] for i in mine)), c


def test_a_weekly_leg_is_one_on_one_day_of_the_week(capsys):
    assert {l["name"]: schedules.weekly(l) for l in schedules.LEGS} == {
        "nightly-rtlsim-64": "false", "nightly-rtlsim-32": "false", "nightly-simx-64": "false",
        "nightly-simx-32": "false", "weekly-integration": "true", "weekly-smoke": "true"}
    assert schedules.main(["--cron", "7 7 * * 0", "--field", "weekly"]) == 0
    assert capsys.readouterr().out.strip() == "true"


def test_a_weekly_leg_has_seven_hours_a_nightly_one_three(monkeypatch):
    """A weekly run has the long budget, a nightly one 3 h (must-fail both)."""
    plan = ("schedule smoke", "simx", "smoke", "32", None)
    monkeypatch.setattr(wb, "wall", lambda jobs, cell_slots, slots: 300 * 60)
    monkeypatch.setattr(wb, "plans", lambda: [plan + (True, wb.CELL_SLOTS, wb.SLOTS)])
    assert wb.main([]) == 0
    monkeypatch.setattr(wb, "plans", lambda: [plan + (False, wb.CELL_SLOTS, wb.SLOTS)])
    assert wb.main([]) == 1
    monkeypatch.setattr(wb, "wall", lambda jobs, cell_slots, slots: 401 * 60)
    monkeypatch.setattr(wb, "plans", lambda: [plan + (True, wb.CELL_SLOTS, wb.SLOTS)])
    assert wb.main([]) == 1


def test_a_run_that_can_meet_the_asic_nightly_plans_on_the_slots_it_leaves():
    cron, asic = wb.asic_nightly()
    assert cron == "0 4 * * *"
    legs = {name.split()[1]: slots for name, *_, slots in wb.plans() if name.startswith("schedule ")}
    # a leg started within its starting deadline: nightly-rtlsim-32 runs
    # until 04:07 at the latest, nightly-simx-32 until 06:07, the weekly legs
    # on Sunday morning; the 20:07 and 22:07 legs end before 04:00
    assert legs == {"nightly-rtlsim-64": wb.SLOTS, "nightly-simx-64": wb.SLOTS,
                    "nightly-rtlsim-32": wb.SLOTS - asic, "nightly-simx-32": wb.SLOTS - asic,
                    "weekly-integration": wb.SLOTS - asic, "weekly-smoke": wb.SLOTS - asic}
    assert {slots for name, *_, slots in wb.plans() if not name.startswith("schedule ")} == \
        {wb.SLOTS - asic}
    # a leg keeps its cells: the shards take only what the cells leave
    assert asic <= wb.SLOTS - wb.CELL_SLOTS


def test_overlaps_wraps_the_week():
    # must-fail both ways: a Saturday 23:00 run of 7 h meets Sunday 04:00
    assert wb.overlaps("0 23 * * 6", wb.LONG_BUDGET_S, "0 4 * * *", wb.LONG_BUDGET_S)
    assert not wb.overlaps("0 23 * * 6", wb.WALL_BUDGET_S, "0 4 * * *", wb.LONG_BUDGET_S)
    assert not wb.overlaps("7 22 * * *", wb.WALL_BUDGET_S, "0 4 * * *", wb.LONG_BUDGET_S)
    # started late within the deadline, the 00:07 leg reaches 04:07
    assert wb.overlaps("7 0 * * *", wb.WALL_BUDGET_S, "0 4 * * *", wb.LONG_BUDGET_S)
    assert wb.overlaps("7 2 * * *", wb.WALL_BUDGET_S, "0 4 * * *", wb.LONG_BUDGET_S)


def test_the_long_tier_runs_in_a_window_no_leg_asic_or_sim_parts_run_meets():
    cron, slots = wb.long_weekly()
    assert cron == schedules.LONG_TIER["cron"] and slots == tc.LONG_HOSTED_SLOTS
    assert wb.long_errors() == []
    assert wb.long_wall() <= wb.LONG_BUDGET_S - wb.CASE_RESERVE_S
    for leg in schedules.LEGS:
        budget = wb.LONG_BUDGET_S if schedules.weekly(leg) == "true" else wb.WALL_BUDGET_S
        assert not wb.overlaps(leg["cron"], budget, cron, wb.LONG_BUDGET_S), leg["name"]


def test_must_fail_the_long_tier_at_saturday_afternoon_meets_rtlsim_64(monkeypatch):
    # its slot before the window: Saturday 14:07 runs until 22:07 at the
    # latest, past nightly-rtlsim-64's 20:07, which then plans on 6 slots
    monkeypatch.setattr(wb, "long_weekly", lambda path=None: ("7 14 * * 6", tc.LONG_HOSTED_SLOTS))
    legs = {name.split()[1]: slots for name, *_, slots in wb.plans() if name.startswith("schedule ")}
    assert legs["nightly-rtlsim-64"] == wb.SLOTS - tc.LONG_HOSTED_SLOTS
    # and a slot inside the ASIC nightly's window fails the long tier's own check
    monkeypatch.setattr(wb, "long_weekly", lambda path=None: ("0 10 * * 6", tc.LONG_HOSTED_SLOTS))
    assert any("asic_gate" in e for e in wb.long_errors())


def test_the_long_plan_runs_longest_first():
    jobs = tc.long_plan(tc.load_all())["hosted"]
    costs = [tc.long_cost(j) for j in jobs]
    assert costs == sorted(costs, reverse=True)


def test_the_long_tier_slot_is_dispatched_once_within_its_deadline():
    since = schedules.scheduled_at(schedules.LONG_TIER["cron"], _utc(26, 12, 30))
    assert since == _utc(26, 12, 0)
    assert schedules.long_tier_due(_utc(26, 12, 30), [])
    assert not schedules.long_tier_due(_utc(26, 12, 30), [_run("Long Tier", "2026-12-26T12:01:00Z")])
    # a schedule run never counts as the dispatch; a late slot is not due
    assert schedules.long_tier_due(_utc(26, 12, 30), [_run("Long Tier", "2026-12-26T12:01:00Z", "schedule")])
    assert not schedules.long_tier_due(_utc(26, 13, 30), [])
    wf = _read(".github", "workflows", "long_tier.yml")
    assert "schedules.py --long-tier-due" in wf and "inputs.scheduled != 'true'" in wf


def test_the_asic_shards_fill_their_matrix_within_a_hosted_job():
    """The plan packs as many shards as the synth matrix starts at once, each
    within its job's 6 h, and a build that died last run weighs a whole one."""
    import re
    import synth_gate
    wf = yaml.safe_load(open(wb.ASIC_WORKFLOW))
    synth = wf["jobs"]["synth"]
    plan = next(st["run"] for st in wf["jobs"]["plan"]["steps"] if st.get("id") == "q")
    assert re.search(r"--shards (\d+)", plan)[1] == str(synth["strategy"]["max-parallel"])
    gate = next(st["run"] for st in synth["steps"] if st.get("id") == "run")
    cap = int(re.search(r"LEFT - 5 : (\d+) \)\)", gate)[1])
    assert cap < synth["timeout-minutes"] <= 360
    assert synth_gate.DIED_WEIGHT == cap * 60


def test_ci_yml_lifts_the_run_budget_only_for_a_weekly_dispatch():
    import yaml
    with open(os.path.join(wb.ROOT, ".github", "workflows", "ci.yml")) as f:
        wf = yaml.safe_load(f)
    assert wf["env"]["VX_CI_WEEKLY"] == (
        "${{ github.event_name == 'workflow_dispatch' && github.event.inputs.weekly == 'true' }}")
    with open(os.path.join(wb.ROOT, "ci", "schedules.py")) as f:
        assert '"-f", "weekly=" + weekly(l)' in f.read()


def _legs(prev_min, next_min, crons=("7 20 * * *", "7 22 * * *", "7 0 * * *")):
    """Three nightly legs: 20 jobs of `prev_min` minutes, then 16 jobs of
    `next_min`, then one short leg."""
    jobs = lambda n, m: [("c%d" % i, m * 60) for i in range(n)]
    return {"a": (crons[0], jobs(20, prev_min), wb.SLOTS, wb.SLOTS),
            "b": (crons[1], jobs(16, next_min), wb.CELL_SLOTS, wb.SLOTS),
            "c": (crons[2], jobs(1, 10), wb.CELL_SLOTS, wb.SLOTS)}


def test_a_leg_plans_beside_the_previous_legs_tail():
    """Must-fail both ways: alone, b fits (20 + 123 min); beside a's tail,
    which holds every slot until 53 min into b, it does not."""
    legs = _legs(150, 120)
    alone = wb.wall(*legs["b"][1:])
    assert alone <= wb.WALL_BUDGET_S - wb.CASE_RESERVE_S
    worst, errors = wb.leg_walls(legs)
    assert worst["b"] == (alone + (wb.HEAD_S + 150 * 60 + wb.JOB_OVERHEAD_S - 120 * 60 - wb.HEAD_S), "a")
    assert worst["b"][0] > wb.WALL_BUDGET_S - wb.CASE_RESERVE_S and errors == []
    worst, _ = wb.leg_walls(_legs(90, 120))
    assert worst["b"] == (alone, None)


def test_must_fail_a_tail_past_the_leg_after_next():
    _, errors = wb.leg_walls(_legs(250, 30))
    assert errors == ["a: estimated wall 273 min reaches past c's start"]


def test_the_fpga_gate_window_meets_no_other_self_hosted_run():
    assert wb.fpga_errors() == []
    # Friday's slot is due within its deadline; none on Saturday, when the
    # long tier's self-hosted jobs hold the runner from 12:00
    assert schedules.scheduled_at(schedules.FPGA_GATE["cron"], _utc(25, 10, 30)) == _utc(25, 10, 0)
    assert schedules.slot_due(schedules.FPGA_GATE, _utc(25, 10, 30), [])
    assert not schedules.slot_due(schedules.FPGA_GATE, _utc(26, 10, 30), [])
    assert not schedules.slot_due(schedules.FPGA_GATE, _utc(25, 11, 30), [])
    assert not schedules.slot_due(schedules.FPGA_GATE, _utc(25, 10, 30),
                                  [_run("FPGA Gate", "2026-12-25T10:00:05Z")])


def test_must_fail_the_fpga_gate_at_03_00_pst_meets_the_long_tier(monkeypatch):
    # 03:00 PST is 11:00 UTC: Saturday's run holds the runner until 00:00,
    # past the long tier's 12:00 start
    monkeypatch.setitem(schedules.FPGA_GATE, "cron", "0 11 * * *")
    assert any("long_tier" in e for e in wb.fpga_errors())
    # and a run from 00:00 UTC reaches sim_parts' 05:00
    monkeypatch.setitem(schedules.FPGA_GATE, "cron", "0 0 * * 0-5")
    assert any("sim_parts" in e for e in wb.fpga_errors())


def test_sim_parts_and_the_fpga_gate_are_dispatched_within_their_slots():
    assert schedules.slot_due(schedules.SIM_PARTS, _utc(30, 5, 20), [])
    # GitHub's schedule for 05:00 arrived at 12:35 on 12-30: late, skipped
    assert not schedules.slot_due(schedules.SIM_PARTS, _utc(30, 12, 35), [])
    wf = _read(".github", "workflows", "sim_parts.yml")
    assert "schedules.py --slot-due sim-parts" in wf and "inputs.scheduled != 'true'" in wf
    assert "ci/fpga_gate_dispatch.sh" in _read("ci", "schedule_dispatch.sh")
    assert "schedules.py\" --slot-due fpga-gate" in _read("ci", "fpga_gate_dispatch.sh")
    assert schedules.days("0-5") == [0, 1, 2, 3, 4, 5] and schedules.days("*") == list(range(7))
