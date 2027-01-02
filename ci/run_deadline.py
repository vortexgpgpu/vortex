#!/usr/bin/env python3
"""Print the minutes this workflow run has left of its wall budget.

A run's wall budget is 3 hours, 7 for the ASIC gate's nightly (asic_gate.yml,
which passes --budget 420) and for a weekly run, 12 for the FPGA gate
(fpga_gate.yml, --budget 720) (docs/designs/continuous_integration.md §4).
A job's timeout-minutes bounds the job, not the run: a job that waited for a
runner can start late and push the run past the budget. A job's first step
calls this instead, and stops the job when nothing is left:

  REM=$(python3 ci/run_deadline.py --reserve 15)   # minutes, or exit 1

`--reserve` keeps minutes for the jobs that run after this one (a stores or
report job). The budget counts from the moment the run's first job started on a
runner (the earliest `started_at` of this attempt's jobs that got one), so the
time a run waits in its concurrency group or for a runner does not count, and
a re-run gets a fresh budget. Without a job's start it counts from GitHub's
`run_started_at`; any API failure prints the whole budget less the reserve: the
job's own timeout-minutes still bounds it.

A workflow sets VX_CI_WEEKLY=true on the events that run weekly, which gives
the run the 7 h budget unless --budget names another.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys

BUDGET_MIN = 180
LONG_BUDGET_MIN = 420
FPGA_BUDGET_MIN = 720
WEEKLY_ENV = "VX_CI_WEEKLY"


def _stamp(text):
    return datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)


def _gh(*args):
    """The output of `gh api ARGS`, or None on any failure."""
    try:
        out = subprocess.run(["gh", "api", *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        sys.stderr.write("run_deadline: {}\n".format(exc))
        return None
    if out.returncode != 0:
        sys.stderr.write("run_deadline: {}\n".format(out.stderr.strip()))
        return None
    return out.stdout


def first_job_start(jobs):
    """The earliest start of the jobs that got a runner, or None. A skipped job
    and a queued one have no runner, and their `started_at` is not a start."""
    starts = [j["started_at"] for j in jobs if j.get("runner_name") and j.get("started_at")]
    return _stamp(min(starts)) if starts else None


def started_at(repo, run_id, attempt="1"):
    """When the run's budget began: its first job's start, else `run_started_at`."""
    out = _gh("--paginate", "--jq", ".jobs[]",
              "repos/{}/actions/runs/{}/attempts/{}/jobs?per_page=100".format(repo, run_id, attempt))
    if out is not None:
        start = first_job_start([json.loads(line) for line in out.splitlines() if line.strip()])
        if start is not None:
            return start
    out = _gh("repos/{}/actions/runs/{}".format(repo, run_id))
    stamp = out and json.loads(out).get("run_started_at")
    return _stamp(stamp) if stamp else None


def remaining(start, now, budget, reserve):
    """Whole minutes left, or the budget less the reserve without a start."""
    if start is None:
        return budget - reserve
    return int(budget - reserve - (now - start).total_seconds() // 60)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--budget", type=int,
                    help="the run's wall budget, minutes (default: %d, %d for a weekly run)"
                         % (BUDGET_MIN, LONG_BUDGET_MIN))
    ap.add_argument("--reserve", type=int, default=0, help="minutes kept for the jobs after this one")
    ap.add_argument("--need", type=int, default=1, help="fewest minutes this job can use")
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    ap.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", ""))
    ap.add_argument("--run-attempt", default=os.environ.get("GITHUB_RUN_ATTEMPT", "1"))
    ap.add_argument("--expired-exit", type=int, default=1, metavar="N",
                    help="exit N when the budget is spent, with a warning rather than an "
                         "error, for a caller that reports its work as not run")
    a = ap.parse_args(argv)
    budget = a.budget or (LONG_BUDGET_MIN if os.environ.get(WEEKLY_ENV, "") == "true" else BUDGET_MIN)
    start = started_at(a.repo, a.run_id, a.run_attempt) if a.repo and a.run_id else None
    left = remaining(start, datetime.datetime.now(datetime.timezone.utc), budget, a.reserve)
    if left < a.need:
        print("::{}::this run has used its {} min wall budget ({} min left, this job needs {})".format(
            "error" if a.expired_exit == 1 else "warning", budget, left, a.need), file=sys.stderr)
        return a.expired_exit
    print(left)
    return 0


if __name__ == "__main__":
    sys.exit(main())
