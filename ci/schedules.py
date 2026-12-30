#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""The scheduled CI legs: what each cron of .github/workflows/ci_schedule.yml
dispatches ci.yml with.

  python3 ci/schedules.py --cron "<cron>" --field drivers|tier|xlen|weekly
"""

import argparse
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


def leg(cron):
    got = next((l for l in LEGS if l["cron"] == cron), None)
    return dict(got, weekly=weekly(got)) if got else None


def weekly(leg):
    """"true" for a leg that runs on one day of the week, else "false"."""
    return "true" if leg["cron"].split()[4] != "*" else "false"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cron", required=True)
    p.add_argument("--field", required=True, choices=("drivers", "tier", "xlen", "weekly"))
    args = p.parse_args(argv)
    got = leg(args.cron)
    if got is None:
        sys.stderr.write("no scheduled leg for cron '{}'\n".format(args.cron))
        return 1
    print(got[args.field])
    return 0


if __name__ == "__main__":
    sys.exit(main())
