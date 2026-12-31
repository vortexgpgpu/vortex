#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""Every CI run fits WALL_BUDGET_S of wall time on the org's hosted slots.

For each plan an event can make, the run's wall time is estimated from the
planner's own jobs and the recorded runtimes (ci/runtimes.json): the plan,
setup and build jobs ahead of the cells (HEAD_S), then the cells and rtl-lint
jobs started in the order GitHub queues them onto SLOTS slots, at most
CELL_SLOTS cells at once outside a pull request, each job paying
JOB_OVERHEAD_S around its cases. A plan is checked at its largest: a push or
pull request whose diff is indeterminate plans every driver, so that plan is
the one checked. The scheduled legs (ci/schedules.py) are checked as planned.

Each plan is checked twice: on warm sim builds, and on the cold ones a run
pays when its cells find no class store saved on their fsim tools, or one
saved before an RTL change (a push that changes RTL), which ci.yml plans for
instead (testcase.PLAN_BUILDS); and no job of either may outlast JOB_LIMIT_S.

A cell's cases must end CASE_RESERVE_S before the budget: its deadline step
holds back 15 minutes of what the run has left, and its pytest stops 5 minutes
before that (ci.yml, ci/run_deadline.py). ci/test_workflow_budget.py checks
the jobs' own timeouts.

  python3 ci/wall_budget.py            # exit 1 on any plan over budget
  python3 ci/wall_budget.py --verbose  # each plan's jobs, runner-hours and wall
"""

import argparse
import json
import os
import re
import subprocess
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schedules  # noqa: E402
import testcase as tc  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WALL_BUDGET_S = 180 * 60
CASE_RESERVE_S = 20 * 60
SLOTS = 20
# the cells a run outside a pull request starts at once (ci.yml
# tests.strategy.max-parallel), so a pull request finds slots free
CELL_SLOTS = 16
# plan, setup (toolchain restored) and the slower of the two builds: 1, 2 and
# 17 minutes in the master runs of 2026-12-25 to 12-29
HEAD_S = 20 * 60
# a cell's checkout, toolchain, stores and build tree around its cases: 117 s
# median, 148 s at the 90th percentile over 639 cells of the same runs
JOB_OVERHEAD_S = 3 * 60
# an rtl-lint shard of a full lint, at the slowest seen (32-bit: 48-66 min,
# 64-bit: 27-49 min); the builds new since a base take a fraction of it
LINT_SHARD_S = {32: 66 * 60, 64: 50 * 60}
# a cell's pytest interrupt: ci.yml's Run cell stops it at 130 min at most
JOB_LIMIT_S = tc.CELL_INTERRUPT_S


def _matrix(drivers, tier, xlen=None, builds="warm"):
    argv = [sys.executable, os.path.join(ROOT, "ci", "testcase.py"), "matrix",
            "--drivers=" + (drivers or ""), "--tier=" + (tier or ""), "--builds=" + builds]
    if xlen:
        argv.append("--xlen=" + xlen)
    out = subprocess.run(argv, capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(out.stdout)


def _members(tier):
    tiers = tc._tiers(tier or "")
    members = {}
    for c in tc.load_all():
        if tc.in_cell_tiers(c, tiers):
            for x in c.xlens:
                members.setdefault((tc.cell_name(c), c.marker_driver or "host", x), []).append(c.id)
    return members


def job_costs(cells, tier):
    """[(job name, seconds)] of a plan's test jobs, in matrix order."""
    members = _members(tier)
    out = []
    for c in cells:
        name = "{}/{}/{}".format(c["category"], c["driver"], c["xlen"])
        if c.get("shards"):
            name += "/{}of{}".format(c["shard"], c["shards"])
        out.append((name, tc.job_cost(c, members)))
    return out


def lint_costs(lint):
    """[(job name, seconds)] of the rtl-lint jobs: 'full' or None."""
    if lint == "full":
        return [("rtl-lint/{}/{}of2".format(x, s), LINT_SHARD_S[x]) for x in (32, 64) for s in (1, 2)]
    return []


def wall(jobs, cell_slots=SLOTS):
    """Estimated wall seconds of a run whose jobs (after the head) start in
    the given order on SLOTS slots, at most `cell_slots` of them test cells
    (ci.yml tests.strategy.max-parallel)."""
    free = [0.0] * SLOTS
    cells = [0.0] * min(cell_slots, SLOTS)
    for name, secs in jobs:
        i = min(range(SLOTS), key=lambda s: free[s])
        start = free[i]
        if not name.startswith("rtl-lint/"):
            k = min(range(len(cells)), key=lambda s: cells[s])
            start = max(start, cells[k])
            cells[k] = start + secs + JOB_OVERHEAD_S
        free[i] = start + secs + JOB_OVERHEAD_S
    return HEAD_S + max(free)


def plans():
    """[(name, drivers, tier, xlen, lint, weekly, cell slots)]: the largest
    plan of each event, and each scheduled leg; a weekly leg has no run
    budget."""
    policy = event_policy()
    out = []
    for event in ("push", "pull_request"):
        drivers, tier = policy[event]
        # an indeterminate diff plans every driver at the event's tiers
        out.append((event + " (every driver)", "", tier, "", "full", False,
                    SLOTS if event == "pull_request" else CELL_SLOTS))
    for leg in schedules.LEGS:
        out.append(("schedule " + leg["name"], leg["drivers"], leg["tier"], leg["xlen"],
                    "full" if not leg["tier"] else None, schedules.weekly(leg) == "true", CELL_SLOTS))
    return out


_CASE = re.compile(r'^\s*([a-z_]+)\)\s+DRIVERS="([^"]*)";\s*TIER="([^"]*)"', re.M)


def event_policy(path=os.path.join(ROOT, ".github/workflows/ci.yml")):
    """{event: (drivers, tier)} from ci.yml's plan step."""
    wf = yaml.safe_load(open(path))
    step = next(s for s in wf["jobs"]["plan"]["steps"] if s.get("name") == "Plan matrix")
    return {m[1]: (m[2], m[3]) for m in _CASE.finditer(step["run"])}


def forced_every_tier(path=os.path.join(ROOT, ".github/workflows/ci.yml")):
    """Lines of ci.yml's plan step, past its event policy, that plan every
    tier (TIER=""): a push or pull request forced to every tier of every
    driver does not fit the budget, so an escalation may widen the drivers
    only."""
    wf = yaml.safe_load(open(path))
    step = next(s for s in wf["jobs"]["plan"]["steps"] if s.get("name") == "Plan matrix")
    return [l.strip() for l in step["run"].splitlines()
            if re.search(r'\bTIER=""', l) and not _CASE.match(l)]


def workflow_cell_slots(path=os.path.join(ROOT, ".github/workflows/ci.yml")):
    """The cells ci.yml's tests job starts at once outside a pull request:
    the last term of its max-parallel expression, or None."""
    wf = yaml.safe_load(open(path))
    m = re.search(r"\|\|\s*(\d+)\s*}}\s*$", str(wf["jobs"]["tests"]["strategy"]["max-parallel"]))
    return int(m[1]) if m else None


def shortest_leg_gap_s(legs=None):
    """The shortest time between the starts of two scheduled legs over a
    week: a leg dispatched within schedules.LEG_DEADLINE_S of its cron starts
    before the next leg's cron when the deadline is at most this."""
    week = 7 * 24 * 60
    starts = []
    for leg in legs or schedules.LEGS:
        minute, hour, _, _, dow = leg["cron"].split()
        days = range(7) if dow == "*" else [int(dow)]
        starts += [(d * 24 + int(hour)) * 60 + int(minute) for d in days]
    starts.sort()
    return min((b - a) % week or week for a, b in zip(starts, starts[1:] + starts[:1])) * 60


def schedule_mismatch(path=os.path.join(ROOT, ".github/workflows/ci_schedule.yml")):
    """The crons ci_schedule.yml and schedules.LEGS do not both name."""
    wf = yaml.safe_load(open(path))
    on = wf.get("on", wf.get(True, {}))
    crons = {c["cron"] for c in on.get("schedule", [])}
    return sorted(crons ^ {l["cron"] for l in schedules.LEGS})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    errors = ["ci.yml plans every tier: " + l for l in forced_every_tier()]
    if workflow_cell_slots() != CELL_SLOTS:
        errors.append("ci.yml tests max-parallel outside a pull request is {}, not CELL_SLOTS ({})".format(
            workflow_cell_slots(), CELL_SLOTS))
    if schedules.LEG_DEADLINE_S > shortest_leg_gap_s():
        errors.append("schedules.LEG_DEADLINE_S ({} min) exceeds the shortest gap between legs ({} min)".format(
            schedules.LEG_DEADLINE_S // 60, shortest_leg_gap_s() // 60))
    errors += ["cron in only one of ci_schedule.yml and ci/schedules.py: " + c for c in schedule_mismatch()]
    for (name, drivers, tier, xlen, lint, weekly, cell_slots), builds in (
            (p, b) for p in plans() for b in tc.PLAN_BUILD_KINDS):
        cells = _matrix(drivers, tier, xlen, builds)
        name += "" if builds == "warm" else ", " + builds
        # ci.yml lists rtl-lint before the tests; both wait on the build
        held, tc.PLAN_BUILDS = tc.PLAN_BUILDS, builds
        try:
            jobs = lint_costs(lint) + job_costs(cells, tier)
        finally:
            tc.PLAN_BUILDS = held
        errors += ["{}: job {} planned at {:.0f} min (at most {})".format(
            name, j, s / 60, JOB_LIMIT_S // 60) for j, s in jobs if s > JOB_LIMIT_S]
        w = wall(jobs, cell_slots)
        top = max(jobs, key=lambda j: j[1]) if jobs else ("-", 0)
        print("{:40s} {:3d} jobs {:5.1f} runner-h  longest {:3.0f} min ({})  wall {:3.0f} min{}".format(
            name, len(jobs), sum(s for _, s in jobs) / 3600, top[1] / 60, top[0], w / 60,
            " (weekly: no run budget)" if weekly else ""))
        if args.verbose:
            for j, s in jobs:
                print("    {:6.0f} min  {}".format(s / 60, j))
        if not weekly and w > WALL_BUDGET_S - CASE_RESERVE_S:
            errors.append("{}: estimated wall {:.0f} min (at most {})".format(
                name, w / 60, (WALL_BUDGET_S - CASE_RESERVE_S) // 60))
    for e in errors:
        sys.stderr.write("WALL BUDGET: " + e + "\n")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
