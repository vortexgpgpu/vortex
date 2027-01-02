#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""The scheduled CI legs: what each cron of .github/workflows/ci_schedule.yml
dispatches ci.yml with, and the dispatcher that runs them on time.

  python3 ci/schedules.py --cron "<cron>" --field drivers|tier|xlen|weekly
  python3 ci/schedules.py --cron "<cron>" --due   # exit 1 past the deadline
  python3 ci/schedules.py --dispatch [--cron "<cron>"] [--dry-run]
  python3 ci/schedules.py --asic-nightly-done   # exit 0 when it ran today
  python3 ci/schedules.py --slot-due sim-parts|long-tier|fpga-gate   # exit 0 when due

GitHub delivers this repository's crons hours late, so ci/schedule_dispatch.sh
runs --dispatch from a crontab on orcas1 every 15 minutes: each leg whose slot
is due and not yet dispatched is dispatched, the ASIC gate's nightly when
it is armed, sim_parts and the long tier, and the FPGA gate's dispatcher
(ci/fpga_gate_dispatch.sh) within its slot. ci_schedule.yml's crons stay as the fallback, each dispatching
its own leg the same way, so whichever path comes first dispatches a slot and
the other finds it done.
"""

import argparse
import datetime
import json
import os
import subprocess
import sys

# Each leg fits ci/wall_budget.py's budget on the hosted slots: 3 h for a
# nightly leg, 7 h for a weekly one (a cron on one day of the week;
# ci/run_deadline.py VX_CI_WEEKLY). The legs are staggered clear of sim_parts
# (05:00), and each rtlsim leg is followed by a lighter simx one, which plans
# beside the slots its tail still holds; one that can overlap asic_gate
# (04:00) is checked on the slots its shards leave. The nightly legs run the simx and rtlsim cases a push or
# pull request does not (tiers full and nightly), one driver and XLEN each; the
# weekly legs run every other driver and the host cells at every tier, with
# all of rtl-lint, and the smoke tier of simx and rtlsim, which takes in the
# logic gate (trigger rtl). Opt-in tiers have workflows of their own.
LEGS = [
    {"name": "nightly-rtlsim-64", "cron": "7 20 * * *", "drivers": "rtlsim", "tier": "full,nightly", "xlen": "64"},
    {"name": "nightly-simx-64", "cron": "7 22 * * *", "drivers": "simx", "tier": "full,nightly", "xlen": "64"},
    {"name": "nightly-rtlsim-32", "cron": "7 0 * * *", "drivers": "rtlsim", "tier": "full,nightly", "xlen": "32"},
    {"name": "nightly-simx-32", "cron": "7 2 * * *", "drivers": "simx", "tier": "full,nightly", "xlen": "32"},
    {"name": "weekly-integration", "cron": "7 7 * * 0",
     "drivers": "xrtsim,opaesim,kriasim,host,profile", "tier": "", "xlen": ""},
    {"name": "weekly-smoke", "cron": "7 10 * * 0", "drivers": "simx,rtlsim", "tier": "smoke", "xlen": ""},
]


# A leg GitHub delivers more than LEG_DEADLINE_S after its cron is not
# dispatched (a cron job's starting deadline): run late, it would share the
# hosted slots with the next leg and with the default branch's runs, which the
# stagger keeps it clear of, and the next night's leg runs the same cases. At
# most the shortest gap between two legs (ci/test_wall_budget.py).
LEG_DEADLINE_S = 60 * 60
# A leg dispatched within LEG_REPEAT_S before its slot is not dispatched
# again: on the night a reorder moves a leg later, it already ran that night.
LEG_REPEAT_S = 20 * 60 * 60


def days(dow):
    """The days of the week (0 = Sunday) a cron's day-of-week field names:
    `*`, a day, or a range `a-b`."""
    if dow == "*":
        return list(range(7))
    first, _, last = dow.partition("-")
    return list(range(int(first), int(last or first) + 1))


def scheduled_at(cron, now):
    """The newest time at or before `now` (UTC) that `cron` names: minute,
    hour and day of week (0 = Sunday), as ci_schedule.yml's crons use."""
    minute, hour, _, _, dow = cron.split()
    for back in range(8):
        day = (now - datetime.timedelta(days=back)).replace(hour=int(hour), minute=int(minute),
                                                            second=0, microsecond=0)
        if day <= now and day.isoweekday() % 7 in days(dow):
            return day
    raise ValueError("cron '{}' names no time in the past week".format(cron))


def due(cron, now):
    """Whether a leg delivered at `now` is within its starting deadline."""
    return (now - scheduled_at(cron, now)).total_seconds() <= LEG_DEADLINE_S


# The ASIC gate's nightly slot: dispatched only while the workflow is armed
# (enabled; ci.yml's plan arms it, the nightly disarms it as it starts).
ASIC_GATE = {"name": "asic-gate", "cron": "0 4 * * *", "workflow": "asic_gate.yml",
             "run_name": "ASIC Gate nightly"}
# The long tier's weekly slot, in the window ci/wall_budget.py keeps clear of
# the legs, the ASIC nightly and sim_parts; long_tier.yml's schedule is the
# fallback, run only within the deadline and when no dispatch ran.
LONG_TIER = {"name": "long-tier", "cron": "0 12 * * 6", "workflow": "long_tier.yml"}
# sim_parts' nightly slot, dispatched on time too: its jobs share the
# self-hosted runner with the FPGA gate, whose window must not meet it.
SIM_PARTS = {"name": "sim-parts", "cron": "0 5 * * *", "workflow": "sim_parts.yml"}
# The FPGA gate's slot, in which ci/fpga_gate_dispatch.sh may dispatch it: its
# 12 h run meets neither sim_parts' night nor the long tier's Saturday, whose
# self-hosted jobs share its runner (ci/wall_budget.py), so no run on Saturday.
FPGA_GATE = {"name": "fpga-gate", "cron": "0 10 * * 0-5", "workflow": "fpga_gate.yml"}
SLOTS_BY_NAME = {s["name"]: s for s in (SIM_PARTS, LONG_TIER, FPGA_GATE)}
REPO = os.environ.get("GITHUB_REPOSITORY", "vortexgpgpu/vortex")


def run_name(name):
    """The name ci.yml gives a leg's run (its run-name)."""
    return "CI leg " + name


def _created(run):
    return datetime.datetime.fromisoformat(run["created_at"].replace("Z", "+00:00"))


def dispatched(name, since, runs):
    """Whether ci.yml's `runs` hold the leg `name` dispatched at or after
    `since`, by either path."""
    return any(r["event"] == "workflow_dispatch" and r["display_title"] == run_name(name)
               and _created(r) >= since for r in runs)


def due_legs(now, runs, crons=None):
    """The legs (of `crons`, default every leg) whose slot is due at `now`
    and that ci.yml's `runs` do not already hold."""
    repeat = datetime.timedelta(seconds=LEG_REPEAT_S)
    return [l for l in LEGS if (crons is None or l["cron"] in crons) and due(l["cron"], now)
            and not dispatched(l["name"], scheduled_at(l["cron"], now) - repeat, runs)]


def asic_gate_due(now, state, runs):
    """Whether the ASIC gate's nightly is due: its slot within the deadline,
    the workflow armed (`state` "active") and none of its `runs` since."""
    since = scheduled_at(ASIC_GATE["cron"], now)
    return (due(ASIC_GATE["cron"], now) and state == "active"
            and not any(_created(r) >= since for r in runs))


def asic_nightly_dispatched(since, runs):
    """Whether the ASIC gate's `runs` hold its nightly dispatch (run-name
    ASIC_GATE["run_name"]) created at or after `since`. GitHub decides a
    schedule run at its slot, while the workflow is still armed, and creates it
    hours late: that run finds the night already gated and stops."""
    return any(r["event"] == "workflow_dispatch" and r["display_title"] == ASIC_GATE["run_name"]
               and _created(r) >= since for r in runs)


def slot_due(slot, now, runs):
    """Whether `slot` is due at `now`: within the deadline, and none of its
    workflow's dispatched `runs` since the slot."""
    since = scheduled_at(slot["cron"], now)
    return due(slot["cron"], now) and not any(
        r["event"] == "workflow_dispatch" and _created(r) >= since for r in runs)


def long_tier_due(now, runs):
    """Whether the long tier's weekly slot is due at `now`."""
    return slot_due(LONG_TIER, now, runs)


def _gh(*args):
    return subprocess.run(["gh"] + list(args), capture_output=True, text=True, check=True).stdout


def _runs_since(workflow, since):
    out = _gh("api", "repos/{}/actions/workflows/{}/runs?branch=master&per_page=100&created=%3E%3D{}".format(
        REPO, workflow, since.strftime("%Y-%m-%dT%H:%M:%SZ")), "--jq", ".workflow_runs")
    return json.loads(out)


def dispatch(now, crons=None, dry_run=False):
    """Dispatch what is due at `now`: the legs of `crons` (every leg when
    None), and with every leg the ASIC gate's nightly, the long tier and
    sim_parts. The FPGA gate's dispatcher checks its own slot."""
    candidates = [l for l in LEGS if (crons is None or l["cron"] in crons) and due(l["cron"], now)]
    if candidates:
        since = min(scheduled_at(l["cron"], now) for l in candidates) - \
            datetime.timedelta(seconds=LEG_REPEAT_S)
        for l in due_legs(now, _runs_since("ci.yml", since), crons):
            print("dispatch {} (slot {})".format(l["name"], scheduled_at(l["cron"], now).strftime("%FT%RZ")))
            if not dry_run:
                _gh("workflow", "run", "ci.yml", "-R", REPO, "--ref", "master",
                    "-f", "drivers=" + l["drivers"], "-f", "tier=" + l["tier"], "-f", "xlen=" + l["xlen"],
                    "-f", "weekly=" + weekly(l), "-f", "leg=" + l["name"])
    if crons is None and due(ASIC_GATE["cron"], now):
        state = _gh("api", "repos/{}/actions/workflows/{}".format(REPO, ASIC_GATE["workflow"]),
                    "--jq", ".state").strip()
        if asic_gate_due(now, state, _runs_since(ASIC_GATE["workflow"],
                                                 scheduled_at(ASIC_GATE["cron"], now))):
            print("dispatch the ASIC gate's nightly")
            if not dry_run:
                _gh("workflow", "run", ASIC_GATE["workflow"], "-R", REPO, "--ref", "master",
                    "-f", "nightly=true")
    for slot in (LONG_TIER, SIM_PARTS):
        if crons is None and due(slot["cron"], now) and \
                slot_due(slot, now, _runs_since(slot["workflow"], scheduled_at(slot["cron"], now))):
            print("dispatch " + slot["name"])
            if not dry_run:
                _gh("workflow", "run", slot["workflow"], "-R", REPO, "--ref", "master",
                    "-f", "scheduled=true")
    return 0


def leg(cron):
    got = next((l for l in LEGS if l["cron"] == cron), None)
    return dict(got, weekly=weekly(got)) if got else None


def weekly(leg):
    """"true" for a leg that runs on one day of the week, else "false"."""
    return "true" if leg["cron"].split()[4] != "*" else "false"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cron", help="one leg's cron; with --dispatch, that leg alone")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--field", choices=("drivers", "tier", "xlen", "weekly"))
    g.add_argument("--due", action="store_true", help="exit 1 when delivered past LEG_DEADLINE_S")
    g.add_argument("--asic-nightly-done", action="store_true",
                   help="exit 0 when the ASIC gate's nightly was dispatched since today's slot")
    g.add_argument("--long-tier-due", action="store_true",
                   help="exit 0 when the long tier's slot is due and no dispatch ran since it")
    g.add_argument("--slot-due", choices=sorted(SLOTS_BY_NAME),
                   help="exit 0 when the slot is due and no dispatch of its workflow ran since it")
    g.add_argument("--dispatch", action="store_true",
                   help="dispatch each due leg not yet dispatched, and the armed ASIC gate's nightly")
    p.add_argument("--dry-run", action="store_true", help="with --dispatch: print, dispatch nothing")
    args = p.parse_args(argv)
    now = datetime.datetime.now(datetime.timezone.utc)
    if args.dispatch:
        return dispatch(now, [args.cron] if args.cron else None, args.dry_run)
    if args.long_tier_due or args.slot_due:
        slot = SLOTS_BY_NAME[args.slot_due] if args.slot_due else LONG_TIER
        since = scheduled_at(slot["cron"], now)
        ok = due(slot["cron"], now) and slot_due(slot, now, _runs_since(slot["workflow"], since))
        print("{}'s slot of {} is {}".format(slot["name"], since.strftime("%FT%RZ"), "due" if ok else "not due"))
        return 0 if ok else 1
    if args.asic_nightly_done:
        since = scheduled_at(ASIC_GATE["cron"], now)
        done = asic_nightly_dispatched(since, _runs_since(ASIC_GATE["workflow"], since))
        print("the ASIC gate's nightly {} dispatched since {}".format(
            "was" if done else "was not", since.strftime("%FT%RZ")))
        return 0 if done else 1
    if not args.cron:
        p.error("--field and --due need --cron")
    got = leg(args.cron)
    if got is None:
        sys.stderr.write("no scheduled leg for cron '{}'\n".format(args.cron))
        return 1
    if args.due:
        late = (now - scheduled_at(args.cron, now)).total_seconds()
        print("{}: delivered {:.0f} min after its cron (deadline {} min)".format(
            got["name"], late / 60, LEG_DEADLINE_S // 60))
        return 0 if due(args.cron, now) else 1
    print(got[args.field])
    return 0


if __name__ == "__main__":
    sys.exit(main())
