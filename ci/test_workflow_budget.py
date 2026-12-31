"""No workflow runs more than 3 hours, but a weekly one.

Every job of every workflow states its timeout-minutes, at most 180, and along
any chain of `needs` the timeouts add up to at most 180, so no run outlasts the
budget by its jobs' own limits. A workflow that runs only weekly (its one
automatic trigger a weekly cron) has no run budget, its jobs still 3 h each,
and says so to its deadline steps (VX_CI_WEEKLY). A job that waited for a runner is stopped by its
deadline step (ci/run_deadline.py), which every job over 30 minutes runs. A test
case's own timeout fits the job that runs it.
"""
import datetime
import glob
import json
import os

import pytest
import yaml

import change_impact
import run_deadline
import testcase as tc

# the sources: a build tree has a copy of ci/ only
ROOT = change_impact.ROOT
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


def triggers(path):
    with open(path) as f:
        d = yaml.safe_load(f)
    on = d.get("on", d.get(True))  # YAML 1.1 reads a bare `on` key as True
    if isinstance(on, str):
        return {on: None}
    if isinstance(on, list):
        return {t: None for t in on}
    return on or {}


def weekly_on(on):
    """Whether these triggers run a workflow only weekly: its one automatic
    trigger a weekly cron (a dispatch is manual). Such a run is exempt from
    the run's 3 h limit; its jobs still keep theirs."""
    crons = [c["cron"].split() for c in (on.get("schedule") or [])]
    return (set(on) <= {"schedule", "workflow_dispatch"} and bool(crons)
            and all(c[2] == "*" and c[4] != "*" for c in crons))


def weekly_only(path):
    return weekly_on(triggers(path))


@pytest.mark.parametrize("path", WORKFLOWS, ids=os.path.basename)
def test_no_chain_of_jobs_outlasts_the_budget(path):
    if weekly_only(path):
        pytest.skip("a weekly run has no run budget; its jobs keep theirs")
    worst = max(chain_minutes(jobs(path)).items(), key=lambda kv: kv[1])
    assert worst[1] <= BUDGET, "%s: the chain ending in %s adds up to %d min" % (path, *worst)


@pytest.mark.parametrize("path", WORKFLOWS, ids=os.path.basename)
def test_only_a_weekly_workflow_lifts_the_run_budget(path):
    """VX_CI_WEEKLY=true at the workflow level is for weekly workflows alone;
    a workflow with other events sets it per event, never as a constant."""
    with open(path) as f:
        env = yaml.safe_load(f).get("env") or {}
    value = str(env.get(run_deadline.WEEKLY_ENV, ""))
    if value == "true":
        assert weekly_only(path), "%s lifts the run budget but runs more than weekly" % path
    else:
        assert value in ("", "false") or "${{" in value


@pytest.mark.parametrize("path", WORKFLOWS, ids=os.path.basename)
def test_a_long_job_checks_the_run_deadline(path):
    for name, job in jobs(path).items():
        if job["timeout-minutes"] <= 30:
            continue
        runs = [s.get("run", "") for s in job.get("steps", [])]
        assert any("ci/run_deadline.py" in r for r in runs), \
            "%s: job %s (%d min) has no deadline step" % (path, name, job["timeout-minutes"])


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
    if weekly_only(path):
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
    assert weekly_on({"schedule": [{"cron": "0 4 * * 6"}], "workflow_dispatch": None})
    assert not weekly_on({"schedule": [{"cron": "0 5 * * *"}]})
    assert not weekly_on({"workflow_dispatch": None})
    assert not weekly_on({"schedule": [{"cron": "0 6 * * 1"}], "push": None})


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


def test_a_weekly_run_has_no_run_budget(monkeypatch, capsys):
    start = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=500)
    monkeypatch.setattr(run_deadline, "started_at", lambda repo, run: start)
    monkeypatch.setenv(run_deadline.WEEKLY_ENV, "true")
    assert run_deadline.main(["--repo", "r", "--run-id", "1", "--reserve", "5", "--need", "30"]) == 0
    assert capsys.readouterr().out.strip() == str(BUDGET - 5)
    # must-fail: the same late job of a run that is not weekly stops
    monkeypatch.setenv(run_deadline.WEEKLY_ENV, "false")
    assert run_deadline.main(["--repo", "r", "--run-id", "1", "--need", "30"]) == 1


def test_an_expired_budget_can_exit_apart_as_a_warning(monkeypatch, capsys):
    start = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=500)
    monkeypatch.setattr(run_deadline, "started_at", lambda repo, run: start)
    monkeypatch.delenv(run_deadline.WEEKLY_ENV, raising=False)
    assert run_deadline.main(["--repo", "r", "--run-id", "1", "--expired-exit", "3"]) == 3
    assert capsys.readouterr().err.startswith("::warning::")
    assert run_deadline.main(["--repo", "r", "--run-id", "1"]) == 1
    assert capsys.readouterr().err.startswith("::error::")


def test_weekly_only_tells_a_weekly_cron_from_a_daily_one(tmp_path):
    def wf(on):
        f = tmp_path / "w.yml"
        f.write_text(yaml.safe_dump({"on": on, "jobs": {}}))
        return weekly_only(str(f))
    assert wf({"schedule": [{"cron": "7 14 * * 6"}], "workflow_dispatch": None})
    assert not wf({"schedule": [{"cron": "7 14 * * *"}]})
    assert not wf({"schedule": [{"cron": "7 14 * * 6"}], "push": None})
    assert not wf({"workflow_dispatch": None})


def test_the_deadline_stops_a_late_job(monkeypatch, capsys):
    start = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=175)
    monkeypatch.setattr(run_deadline, "started_at", lambda repo, run: start)
    assert run_deadline.main(["--repo", "r", "--run-id", "1", "--need", "10"]) == 1
    assert run_deadline.main(["--repo", "r", "--run-id", "1", "--need", "1"]) == 0
    assert capsys.readouterr().out.strip() in ("4", "5")


def workflow(name):
    with open(os.path.join(ROOT, ".github", "workflows", name)) as f:
        return yaml.safe_load(f)


def test_long_tier_yml_runs_every_case_weekly():
    """The long tier runs weekly, every case in one run (never past a job's
    3 h), its hosted jobs on their share of the slots, its self-hosted ones on
    the FPGA gate's runner."""
    path = os.path.join(ROOT, ".github", "workflows", "long_tier.yml")
    assert weekly_only(path)
    wf = workflow("long_tier.yml")
    assert wf["env"][run_deadline.WEEKLY_ENV] == "true"
    plan = wf["jobs"]["plan"]["steps"][-1]["run"]
    assert "testcase.py long-plan" in plan
    case = wf["jobs"]["case"]
    assert case["strategy"]["max-parallel"] == tc.LONG_HOSTED_SLOTS + 1
    assert "'ubuntu-22.04'" in case["runs-on"] and '"self-hosted", "linux", "vivado"' in case["runs-on"]
    jobs = tc.long_plan(tc.load_all())
    every = sorted((c.id, x) for c in tc.load_all() if c.tier == tc.LONG_TIER for x in c.xlens)
    assert sorted((j["node"], j["xlen"]) for r in jobs.values() for j in r) == every


def test_sim_parts_yml_runs_one_job_at_a_time_daily():
    wf = workflow("sim_parts.yml")
    on = wf.get("on", wf.get(True))
    assert [c["cron"].split()[2:] for c in on["schedule"]] == [["*", "*", "*"]]
    assert "testcase.py parts-plan" in wf["jobs"]["plan"]["steps"][-1]["run"]
    for name in ("case", "lint"):
        job = wf["jobs"][name]
        assert job["strategy"]["max-parallel"] == 1
        run = job["steps"][[st.get("name", "") for st in job["steps"]].index(
            "Run" if name == "case" else "Lint the sim_gate images")]["run"]
        assert "steps.deadline.outputs.left" in run and "timeout -s INT" in run


def parts_night_fits(night):
    """sim_parts.yml's jobs run one at a time on the self-hosted runner: the
    plan, its case jobs and its lint jobs add up to at most 3 h."""
    steps = tc.PARTS_STEP_MIN
    wf = jobs(os.path.join(ROOT, ".github", "workflows", "sim_parts.yml"))
    assert [wf[k]["timeout-minutes"] for k in ("plan", "case", "lint")] == \
        [steps["plan"], steps["case"], steps["lint"]]
    total = steps["plan"] + steps["case"] * len(night["cases"]) + steps["lint"] * len(night["lint_cells"])
    assert total <= BUDGET, "a sim_parts night runs %d min in series" % total


def test_each_sim_parts_night_fits_and_every_job_runs_weekly():
    cases = tc.load_all()
    days = [datetime.date(2026, 12, 28) + datetime.timedelta(days=d) for d in range(7)]
    for run_cases in (True, False):
        nights = [tc.parts_plan(cases, run_cases, day) for day in days]
        for night in nights:
            parts_night_fits(night)
        key = lambda j: json.dumps(j, sort_keys=True)
        every = [{"id": c.id.split(":")[1], "node": c.id, "xlen": x}
                 for c in cases if c.tier == tc.PARTS_TIER for x in c.xlens] if run_cases else []
        assert {key(j) for n in nights for j in n["cases"]} == {key(j) for j in every}
        lint = {key(j) for n in nights for j in n["lint_cells"]}
        if run_cases:
            xlens = {x for c in cases if tc.lint_runner(c) == "self-hosted" for x in c.xlens}
            assert lint == {key({"xlen": x, "shard": 1, "shards": 1}) for x in xlens}
        else:
            assert len(lint) == sum(1 for c in cases if c.lint_self_hosted for _ in c.xlens)


def test_every_sim_parts_job_in_one_night_fails_the_check():
    # must-fail: the night before the rotation ran every case, then every lint
    cases = tc.load_all()
    every = [{"id": c.id} for c in cases if c.tier == tc.PARTS_TIER]
    with pytest.raises(AssertionError):
        parts_night_fits({"cases": every, "lint_cells": [{}, {}]})
    lint_only = tc.parts_plan(cases, False, datetime.date(2026, 12, 29))
    with pytest.raises(AssertionError):
        parts_night_fits({"cases": [], "lint_cells": lint_only["lint_cells"] * 2})


def catalog_checked_first(plan):
    """Whether the plan job runs the smoke budget once, before it restores
    the times a master run recorded: a cold run's builds must not fail every
    plan after it."""
    steps = plan["steps"]
    budget = [i for i, s in enumerate(steps) if "smoke_budget.py" in s.get("run", "")]
    restore = [i for i, s in enumerate(steps) if s.get("id") == "runtimes"]
    return len(budget) == 1 and len(restore) == 1 and budget[0] < restore[0]


def test_the_plan_checks_the_smoke_budget_on_the_committed_runtimes():
    assert catalog_checked_first(workflow("ci.yml")["jobs"]["plan"])


def test_a_budget_check_after_the_restore_fails_the_check():
    plan = workflow("ci.yml")["jobs"]["plan"]
    steps = plan["steps"]
    check = next(s for s in steps if "smoke_budget.py" in s.get("run", ""))
    steps.remove(check)
    steps.append(check)
    assert not catalog_checked_first(plan)
