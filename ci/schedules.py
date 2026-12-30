#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""The scheduled CI legs: what each cron of .github/workflows/ci_schedule.yml
dispatches ci.yml with.

  python3 ci/schedules.py --cron "<cron>" --field drivers|tier|xlen|weekly
  python3 ci/schedules.py --cron "<cron>" --due   # exit 1 past the deadline
"""

import argparse
import datetime
import sys

# Each nightly leg fits ci/wall_budget.py's budget on the hosted slots; a
# weekly leg (a cron on one day of the week) has no run budget, only its
# jobs' 3 h each (ci/run_deadline.py VX_CI_WEEKLY). The legs are staggered so none competes with another, nor with asic_gate (04:00) and
# sim_parts (05:00). The nightly legs run the simx and rtlsim cases a push or
# pull request does not (tiers full and nightly), one driver and XLEN each; the
# weekly legs run every other driver and the host cells at every tier, with
# all of rtl-lint, and the smoke tier of simx and rtlsim, which takes in the
# logic gate (trigger rtl). Opt-in tiers have workflows of their own.
LEGS = [
    {"name": "nightly-rtlsim-64", "cron": "7 20 * * *", "drivers": "rtlsim", "tier": "full,nightly", "xlen": "64"},
    {"name": "nightly-rtlsim-32", "cron": "7 22 * * *", "drivers": "rtlsim", "tier": "full,nightly", "xlen": "32"},
    {"name": "nightly-simx-64", "cron": "7 0 * * *", "drivers": "simx", "tier": "full,nightly", "xlen": "64"},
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


def scheduled_at(cron, now):
    """The newest time at or before `now` (UTC) that `cron` names: minute,
    hour and day of week (0 = Sunday), as ci_schedule.yml's crons use."""
    minute, hour, _, _, dow = cron.split()
    for back in range(8):
        day = (now - datetime.timedelta(days=back)).replace(hour=int(hour), minute=int(minute),
                                                            second=0, microsecond=0)
        if day <= now and (dow == "*" or day.isoweekday() % 7 == int(dow)):
            return day
    raise ValueError("cron '{}' names no time in the past week".format(cron))


def due(cron, now):
    """Whether a leg delivered at `now` is within its starting deadline."""
    return (now - scheduled_at(cron, now)).total_seconds() <= LEG_DEADLINE_S


def leg(cron):
    got = next((l for l in LEGS if l["cron"] == cron), None)
    return dict(got, weekly=weekly(got)) if got else None


def weekly(leg):
    """"true" for a leg that runs on one day of the week, else "false"."""
    return "true" if leg["cron"].split()[4] != "*" else "false"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cron", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--field", choices=("drivers", "tier", "xlen", "weekly"))
    g.add_argument("--due", action="store_true", help="exit 1 when delivered past LEG_DEADLINE_S")
    args = p.parse_args(argv)
    got = leg(args.cron)
    if got is None:
        sys.stderr.write("no scheduled leg for cron '{}'\n".format(args.cron))
        return 1
    if args.due:
        now = datetime.datetime.now(datetime.timezone.utc)
        late = (now - scheduled_at(args.cron, now)).total_seconds()
        print("{}: delivered {:.0f} min after its cron (deadline {} min)".format(
            got["name"], late / 60, LEG_DEADLINE_S // 60))
        return 0 if due(args.cron, now) else 1
    print(got[args.field])
    return 0


if __name__ == "__main__":
    sys.exit(main())
