#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""Every CI run fits its wall budget on the org's hosted slots: WALL_BUDGET_S,
LONG_BUDGET_S for a weekly leg.

For each plan an event can make, the run's wall time is estimated from the
planner's own jobs and the recorded runtimes (ci/runtimes.json): the plan,
setup and build jobs ahead of the cells (HEAD_S), then the cells and rtl-lint
jobs started in the order GitHub queues them onto SLOTS slots, at most
CELL_SLOTS cells at once outside a pull request, each job paying
JOB_OVERHEAD_S around its cases. A plan is checked at its largest: a push or
pull request whose diff is indeterminate plans every driver, so that plan is
the one checked (a build file's, every smoke case of simx and rtlsim, is
within it). The scheduled legs (ci/schedules.py) are checked as planned.
A run that can overlap asic_gate.yml's nightly (from its 04:00 cron for up to
its 7 h budget) is checked on the slots its synth shards leave: a push or pull
request at any hour, and each leg whose budget reaches into that window; one
that can overlap long_tier.yml's weekly run, on the slots its hosted jobs
leave. A scheduled run's window is its cron, the starting deadline it may be
dispatched within (schedules.LEG_DEADLINE_S), and its budget. Each leg also
plans beside the slots the previous leg's tail still holds at its start, and
no leg's tail may reach the leg after next (leg_walls). The long tier's
own run is estimated too (long_wall), and its window must meet neither the
ASIC nightly nor sim_parts.yml's self-hosted night. The FPGA gate's window
(schedules.FPGA_GATE and its 12 h) meets neither sim_parts nor the long tier,
which share its self-hosted runner (fpga_errors).

Each plan is checked twice: on warm sim builds, and on the cold ones a run
pays when its cells find no class store saved on their fsim tools, or one
saved before an RTL change (a push that changes RTL), which ci.yml plans for
instead (testcase.PLAN_BUILDS); and no job of either may outlast JOB_LIMIT_S.

A run's wall counts from its first job's start, as its budget does. A cell's
cases must end CASE_RESERVE_S before the budget: its deadline step holds back
15 minutes of what the run has left, and its pytest stops 5 minutes before that
(ci.yml, ci/run_deadline.py). ci/test_workflow_budget.py checks the jobs' own
timeouts.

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
import run_deadline  # noqa: E402
import schedules  # noqa: E402
import testcase as tc  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WALL_BUDGET_S = run_deadline.BUDGET_MIN * 60
LONG_BUDGET_S = run_deadline.LONG_BUDGET_MIN * 60
FPGA_BUDGET_S = run_deadline.FPGA_BUDGET_MIN * 60
ASIC_WORKFLOW = os.path.join(ROOT, ".github", "workflows", "asic_gate.yml")
LONG_WORKFLOW = os.path.join(ROOT, ".github", "workflows", "long_tier.yml")
PARTS_WORKFLOW = os.path.join(ROOT, ".github", "workflows", "sim_parts.yml")
# a long-tier job around its case: checkout, toolchain and the software and
# tests build (ci.yml's build job takes 17 min) and the 3 min of a cell
LONG_SETUP_S = 20 * 60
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


def slot_ends(jobs, cell_slots=SLOTS, slots=SLOTS, busy=()):
    """When each of `slots` slots frees, in seconds from the end of the head,
    for a run whose jobs (after the head) start in the given order, at most
    `cell_slots` of them test cells (ci.yml tests.strategy.max-parallel).
    `busy` holds, in seconds from the run's start, when each slot another run
    still holds frees."""
    held = sorted((max(0.0, b - HEAD_S) for b in busy), reverse=True)[:slots]
    free = held + [0.0] * (slots - len(held))
    cells = [0.0] * min(cell_slots, slots)
    for name, secs in jobs:
        i = min(range(slots), key=lambda s: free[s])
        start = free[i]
        if not name.startswith("rtl-lint/"):
            k = min(range(len(cells)), key=lambda s: cells[s])
            start = max(start, cells[k])
            cells[k] = start + secs + JOB_OVERHEAD_S
        free[i] = start + secs + JOB_OVERHEAD_S
    return free


def wall(jobs, cell_slots=SLOTS, slots=SLOTS, busy=()):
    """Estimated wall seconds of a run (slot_ends)."""
    return HEAD_S + max(slot_ends(jobs, cell_slots, slots, busy))


def tail(jobs, cell_slots, slots, busy, gap_s):
    """When each slot a run started `gap_s` earlier still holds at the next
    run's start frees, in seconds from that start."""
    return [HEAD_S + e - gap_s for e in slot_ends(jobs, cell_slots, slots, busy) if HEAD_S + e > gap_s]


def leg_walls(legs):
    """{leg: (worst wall s, previous leg whose tail it plans beside)} and the
    errors of the scheduled legs, each planned on the slots the previous
    leg's tail still holds at its start: `legs` maps a leg's name to its
    (cron, jobs, cell slots, slots). Each leg starts at its slot (the
    dispatcher starts every leg the same way, so a late one delays the next
    as much). A leg whose tail reaches past the start of the leg after next
    is an error: two legs would share the slots with a third."""
    week = 7 * 24 * 60 * 60
    occ = sorted((t * 60, name) for name, (cron, *_) in legs.items() for t in _starts(cron))
    walls, busy, worst, errors = {}, {}, {}, []
    # twice round the week: the first pass seeds each leg's predecessor
    for lap in range(2):
        for k, (start, name) in enumerate(occ):
            prev_start, prev = occ[k - 1]
            gap = (start - prev_start) % week or week
            _, jobs, cell_slots, slots = legs[name]
            pjobs, pcell, pslots = legs[prev][1:]
            held = tail(pjobs, pcell, pslots, busy.get(k - 1 if k else len(occ) - 1, ()), gap) \
                if lap or k else []
            busy[k] = held
            walls[k] = wall(jobs, cell_slots, slots, held)
            if lap and walls[k] > worst.get(name, (0, None))[0]:
                worst[name] = (walls[k], prev if held else None)
    for k, (start, name) in enumerate(occ):
        after_start, after = occ[(k + 2) % len(occ)]
        if walls[k] > (after_start - start) % week and after != name:
            errors.append("{}: estimated wall {:.0f} min reaches past {}'s start".format(
                name, walls[k] / 60, after))
    return worst, sorted(set(errors))


def _cron(wf):
    on = wf.get("on", wf.get(True))
    return on["schedule"][0]["cron"]


def asic_nightly(path=ASIC_WORKFLOW):
    """(cron, hosted slots) of asic_gate.yml's nightly: its schedule and its
    synth matrix's max-parallel."""
    wf = yaml.safe_load(open(path))
    return _cron(wf), int(wf["jobs"]["synth"]["strategy"]["max-parallel"])


def long_weekly(path=LONG_WORKFLOW):
    """(cron, hosted slots) of long_tier.yml's weekly run: its schedule and
    the case matrix's max-parallel less its one self-hosted job."""
    wf = yaml.safe_load(open(path))
    return _cron(wf), int(wf["jobs"]["case"]["strategy"]["max-parallel"]) - 1


def long_wall(path=LONG_WORKFLOW):
    """Estimated wall seconds of the long tier's weekly run: its plan job,
    then its hosted jobs in plan order on their slots, beside its self-hosted
    jobs one after another; a job at its case's cost and LONG_SETUP_S, at most
    its timeout."""
    wf = yaml.safe_load(open(path))
    limit = wf["jobs"]["case"]["timeout-minutes"] * 60
    jobs = tc.long_plan(tc.load_all())
    cost = lambda j: min(tc.long_cost(j) + LONG_SETUP_S, limit)
    free = [0.0] * long_weekly(path)[1]
    for j in jobs["hosted"]:
        i = min(range(len(free)), key=lambda s: free[s])
        free[i] += cost(j)
    serial = sum(cost(j) for j in jobs["self-hosted"])
    return wf["jobs"]["plan"]["timeout-minutes"] * 60 + max(max(free), serial)


def _starts(cron):
    """Minutes into the week (Sunday 00:00) a cron starts at."""
    minute, hour, _, _, dow = cron.split()
    return [(d * 24 + int(hour)) * 60 + int(minute) for d in schedules.days(dow)]


def overlaps(cron, budget_s, other_cron, other_budget_s):
    """Whether a run from `cron`, started within the starting deadline and
    within its budget, can overlap one from `other_cron` within its own, over
    a week."""
    week = 7 * 24 * 60
    late = schedules.LEG_DEADLINE_S / 60
    return any(a < b + late + other_budget_s / 60 and b < a + late + budget_s / 60
               for a in _starts(cron) for b0 in _starts(other_cron) for b in (b0 - week, b0, b0 + week))


def plans():
    """[(name, drivers, tier, xlen, lint, weekly, cell slots, slots)]: the
    largest plan of each event, and each scheduled leg; a weekly leg has the
    long budget, and a run that can overlap the ASIC nightly the slots its
    shards leave."""
    policy = event_policy()
    asic_cron, asic_slots = asic_nightly()
    long_cron, long_slots = long_weekly()
    out = []
    for event in ("push", "pull_request"):
        drivers, tier = policy[event]
        # an indeterminate diff plans every driver at the event's tiers
        out.append((event + " (every driver)", "", tier, "", "full", False,
                    SLOTS if event == "pull_request" else CELL_SLOTS, SLOTS - asic_slots))
    for leg in schedules.LEGS:
        weekly = schedules.weekly(leg) == "true"
        budget = LONG_BUDGET_S if weekly else WALL_BUDGET_S
        held = (asic_slots if overlaps(leg["cron"], budget, asic_cron, LONG_BUDGET_S) else 0) + \
            (long_slots if overlaps(leg["cron"], budget, long_cron, LONG_BUDGET_S) else 0)
        out.append(("schedule " + leg["name"], leg["drivers"], leg["tier"], leg["xlen"],
                    "full" if not leg["tier"] else None, weekly, CELL_SLOTS, SLOTS - held))
    return out


def long_errors():
    """What is wrong with the long tier's weekly run: over its budget, or a
    window that meets the ASIC nightly or sim_parts' night."""
    errors = []
    w = long_wall()
    print("{:40s} wall {:3.0f} of {:3d} min on {} hosted slots".format(
        "long_tier weekly", w / 60, (LONG_BUDGET_S - CASE_RESERVE_S) // 60, long_weekly()[1]))
    if w > LONG_BUDGET_S - CASE_RESERVE_S:
        errors.append("long_tier weekly: estimated wall {:.0f} min (at most {})".format(
            w / 60, (LONG_BUDGET_S - CASE_RESERVE_S) // 60))
    long_cron = long_weekly()[0]
    for name, cron, budget in (("asic_gate nightly", asic_nightly()[0], LONG_BUDGET_S),
                               ("sim_parts", _cron(yaml.safe_load(open(PARTS_WORKFLOW))), WALL_BUDGET_S)):
        if overlaps(long_cron, LONG_BUDGET_S, cron, budget):
            errors.append("long_tier weekly ({}) can meet {} ({})".format(long_cron, name, cron))
    return errors


def fpga_errors():
    """What the FPGA gate's window meets on its self-hosted runner: sim_parts'
    night or the long tier's weekly run, whose self-hosted jobs would wait
    past their budgets behind its 12 h run; and a sim_parts slot apart from
    its workflow's fallback cron."""
    errors = []
    parts_cron = _cron(yaml.safe_load(open(PARTS_WORKFLOW)))
    if parts_cron != schedules.SIM_PARTS["cron"]:
        errors.append("sim_parts.yml's cron ({}) is not schedules.SIM_PARTS' ({})".format(
            parts_cron, schedules.SIM_PARTS["cron"]))
    fpga_cron = schedules.FPGA_GATE["cron"]
    for name, cron, budget in (("sim_parts", parts_cron, WALL_BUDGET_S),
                               ("long_tier weekly", long_weekly()[0], LONG_BUDGET_S)):
        if overlaps(fpga_cron, FPGA_BUDGET_S, cron, budget):
            errors.append("fpga_gate ({}) can meet {} ({}) on the self-hosted runner".format(fpga_cron, name, cron))
    return errors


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
    errors += long_errors()
    errors += fpga_errors()
    planned = []
    for (name, drivers, tier, xlen, lint, weekly, cell_slots, slots), builds in (
            (p, b) for p in plans() for b in tc.PLAN_BUILD_KINDS):
        cells = _matrix(drivers, tier, xlen, builds)
        # ci.yml lists rtl-lint before the tests; both wait on the build
        held, tc.PLAN_BUILDS = tc.PLAN_BUILDS, builds
        try:
            jobs = lint_costs(lint) + job_costs(cells, tier)
        finally:
            tc.PLAN_BUILDS = held
        planned.append((name, builds, jobs, weekly, cell_slots, slots))
    # each leg on the slots the previous leg's tail still holds
    crons = {"schedule " + l["name"]: l["cron"] for l in schedules.LEGS}
    after = {}
    for builds in tc.PLAN_BUILD_KINDS:
        legs = {n: (crons[n], j, c, s) for n, b, j, _, c, s in planned if b == builds and n in crons}
        worst, errs = leg_walls(legs)
        after.update({(n, builds): w for n, w in worst.items()})
        errors += ["{} ({} builds)".format(e, builds) for e in errs]
    for name, builds, jobs, weekly, cell_slots, slots in planned:
        w, prev = after.get((name, builds)) or (wall(jobs, cell_slots, slots), None)
        label = name + ("" if builds == "warm" else ", " + builds)
        errors += ["{}: job {} planned at {:.0f} min (at most {})".format(
            label, j, s / 60, JOB_LIMIT_S // 60) for j, s in jobs if s > JOB_LIMIT_S]
        limit = (LONG_BUDGET_S if weekly else WALL_BUDGET_S) - CASE_RESERVE_S
        top = max(jobs, key=lambda j: j[1]) if jobs else ("-", 0)
        print("{:40s} {:3d} jobs {:5.1f} runner-h  longest {:3.0f} min ({})  wall {:3.0f} of {:3d} min "
              "on {} slots{}".format(label, len(jobs), sum(s for _, s in jobs) / 3600, top[1] / 60,
                                     top[0], w / 60, limit // 60, slots,
                                     ", after {}'s tail".format(prev.split()[1]) if prev else ""))
        if args.verbose:
            for j, s in jobs:
                print("    {:6.0f} min  {}".format(s / 60, j))
        if w > limit:
            errors.append("{}: estimated wall {:.0f} min (at most {})".format(label, w / 60, limit // 60))
    for e in errors:
        sys.stderr.write("WALL BUDGET: " + e + "\n")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
