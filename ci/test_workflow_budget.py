"""No workflow runs more than 3 hours.

Every job of every workflow states its timeout-minutes, at most 180, and along
any chain of `needs` the timeouts add up to at most 180, so no run outlasts the
budget by its jobs' own limits. A job that waited for a runner is stopped by its
deadline step (ci/run_deadline.py), which every job over 30 minutes runs. A test
case's own timeout fits the job that runs it.
"""
import datetime
import glob
import os

import pytest
import yaml

import run_deadline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUDGET = run_deadline.BUDGET_MIN
WORKFLOWS = sorted(glob.glob(os.path.join(ROOT, ".github", "workflows", "*.yml")))

# The longest a case may run, by the job that runs its tier: ci.yml's tests
# job for the default tiers, long_tier.yml and sim_parts.yml for theirs.
CASE_MAX_S = {"long": 9600, "parts": 5400}
CASE_MAX_DEFAULT_S = 7800


def jobs(path):
    with open(path) as f:
        return yaml.safe_load(f)["jobs"]


def needs(job):
    n = job.get("needs", [])
    return [n] if isinstance(n, str) else list(n)


def chain_minutes(all_jobs):
    """The largest sum of timeouts along a chain of `needs`, per job."""
    memo = {}

    def total(name):
        if name not in memo:
            memo[name] = all_jobs[name]["timeout-minutes"] + max(
                [total(n) for n in needs(all_jobs[name])] or [0])
        return memo[name]
    return {name: total(name) for name in all_jobs}


@pytest.mark.parametrize("path", WORKFLOWS, ids=os.path.basename)
def test_every_job_states_a_timeout_within_the_budget(path):
    for name, job in jobs(path).items():
        t = job.get("timeout-minutes")
        assert isinstance(t, int), "%s: job %s needs a fixed timeout-minutes" % (path, name)
        assert t <= BUDGET, "%s: job %s times out at %d min, over %d" % (path, name, t, BUDGET)


@pytest.mark.parametrize("path", WORKFLOWS, ids=os.path.basename)
def test_no_chain_of_jobs_outlasts_the_budget(path):
    worst = max(chain_minutes(jobs(path)).items(), key=lambda kv: kv[1])
    assert worst[1] <= BUDGET, "%s: the chain ending in %s adds up to %d min" % (path, *worst)


@pytest.mark.parametrize("path", WORKFLOWS, ids=os.path.basename)
def test_a_long_job_checks_the_run_deadline(path):
    for name, job in jobs(path).items():
        if job["timeout-minutes"] <= 30:
            continue
        runs = [s.get("run", "") for s in job.get("steps", [])]
        assert any("ci/run_deadline.py" in r for r in runs), \
            "%s: job %s (%d min) has no deadline step" % (path, name, job["timeout-minutes"])


def triggers(path):
    with open(path) as f:
        d = yaml.safe_load(f)
    on = d.get("on", d.get(True))  # YAML 1.1 reads a bare `on` key as True
    if isinstance(on, str):
        return {on: None}
    if isinstance(on, list):
        return {t: None for t in on}
    return on or {}


def weekly_only(on):
    """A workflow scheduled only weekly (and dispatched): exempt from the run's
    3 h limit; its jobs still keep theirs."""
    crons = [c["cron"] for c in on.get("schedule") or []]
    return (set(on) <= {"schedule", "workflow_dispatch"} and bool(crons)
            and all(c.split()[4] != "*" for c in crons))


def job_ignores_the_deadline(job):
    """A job that waited for a runner, or a matrix cell that started after
    others, starts late, past what the chain of timeouts accounts for: a job
    with a deadline step bounds its work by what that step leaves."""
    steps = job.get("steps", [])
    if not any("ci/run_deadline.py" in s.get("run", "") for s in steps):
        return False
    return not any("steps.deadline.outputs.left" in s.get("run", "") for s in steps)


@pytest.mark.parametrize("path", WORKFLOWS, ids=os.path.basename)
def test_a_job_bounds_its_work_by_the_deadline(path):
    if weekly_only(triggers(path)):
        pytest.skip("weekly runs are exempt from the run's limit")
    for name, job in jobs(path).items():
        assert not job_ignores_the_deadline(job), \
            "%s: job %s has a deadline step but does not bound its work by the step's left" % (path, name)


def test_a_job_without_the_bound_fails_the_check():
    # must-fail: sim_parts' lint before the bound, four 65 min shards in a row
    old = {"strategy": {"max-parallel": 1}, "timeout-minutes": 65,
           "steps": [{"id": "deadline", "run": "left=$(python3 ci/run_deadline.py --need 20)"},
                     {"run": "python3 ci/testcase.py rtl-lint --shard \"$SHARD\""}]}
    assert job_ignores_the_deadline(old)


def test_only_a_weekly_schedule_is_exempt():
    assert weekly_only({"schedule": [{"cron": "0 4 * * 6"}], "workflow_dispatch": None})
    assert not weekly_only({"schedule": [{"cron": "0 5 * * *"}]})
    assert not weekly_only({"workflow_dispatch": None})
    assert not weekly_only({"schedule": [{"cron": "0 6 * * 1"}], "push": None})


def test_every_case_timeout_fits_its_job():
    over = []
    for f in glob.glob(os.path.join(ROOT, "ci", "testcases", "**", "*.yaml"), recursive=True):
        with open(f) as fh:
            d = yaml.safe_load(fh) or {}
        defaults = d.get("defaults") or {}
        for t in d.get("tests") or []:
            to = t.get("timeout", defaults.get("timeout"))
            tier = t.get("tier", defaults.get("tier", "smoke"))
            if to and int(to) > CASE_MAX_S.get(tier, CASE_MAX_DEFAULT_S):
                over.append("%s:%s %ss (%s)" % (os.path.relpath(f, ROOT), t.get("id"), to, tier))
    assert not over, "case timeouts over their job's share of 3 h: %s" % over


def test_the_old_limits_fail_the_check():
    # must-fail: the timeouts before this rule (the FPGA gate's 720 min, the
    # tests job's 180 behind a 30 min build) break it
    assert chain_minutes({"g": {"timeout-minutes": 720}})["g"] > BUDGET
    old = {"build": {"timeout-minutes": 30}, "tests": {"timeout-minutes": 180, "needs": "build"}}
    assert chain_minutes(old)["tests"] > BUDGET


def test_the_deadline_counts_from_the_run_start():
    start = datetime.datetime(2026, 12, 29, 12, 0, tzinfo=datetime.timezone.utc)
    at = lambda m: start + datetime.timedelta(minutes=m)
    assert run_deadline.remaining(start, at(0), 180, 15) == 165
    assert run_deadline.remaining(start, at(170), 180, 15) == -5
    assert run_deadline.remaining(None, at(500), 180, 15) == 165


def test_the_deadline_stops_a_late_job(monkeypatch, capsys):
    start = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=175)
    monkeypatch.setattr(run_deadline, "started_at", lambda repo, run: start)
    assert run_deadline.main(["--repo", "r", "--run-id", "1", "--need", "10"]) == 1
    assert run_deadline.main(["--repo", "r", "--run-id", "1", "--need", "1"]) == 0
    assert capsys.readouterr().out.strip() in ("4", "5")
