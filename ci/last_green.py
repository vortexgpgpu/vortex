#!/usr/bin/env python3
"""Print, for each CI cell, the newest commit HEAD descends from where it passed.

A push plans each cell from the paths changed since its own last pass, not
since the previous push, nor since the newest commit where the whole run
passed: one red cell then re-runs itself, and leaves the others planned from
their own passes. A cell is keyed as ci/testcase.py keys it (cell_key,
lint_key) and read from the job names of ci.yml's runs:

  tests (<category>[+<category>...], <driver>, <xlen>[, <i>/<n>])
                       -> <category>/<driver>/<xlen> for each category
  tests (..., <tiers>) -> none: a cell planned without the smoke tier
  tests (..., <engine>) -> none: a cell run on another engine than fsim
  rtl-lint (<xlen>, <i>/<n>)
                       -> rtl-lint/<xlen>/<i>of<n>
  rtl-lint (<xlen>, ...) -> rtl-lint/<xlen>, from all of that XLEN's lint jobs

A key passed in a run when every job of the run that carries it succeeded. A
job that failed, was cancelled or never ran verified nothing, so the changes
it carried stay in the key's diff until a run passes it. A cell counts only
when it ran every case of the smoke tier at least: a cell planned without it
(a nightly leg's) names its tiers in its job name and counts for nothing, as
does one a dispatch ran on another engine. A pull-request run does not count:
it tested a merge commit, not its head. Only commits whose copy of this file
reads JOB_NAMES as below count too: an older run named its jobs otherwise (a
leg's cells without their tiers), and was planned from the previous push.

The scan reads the jobs of at most --max-reads counted runs, so a key that no
recent run passed (one whose cells only a weekly leg plans) costs a bounded
number of API calls; it stays indeterminate.

A key is red when the newest counted run that carried it did not pass it:
`--red FILE` writes those keys, and a red cell runs whole, whatever its
diff reaches (testcase.py matrix --cell-red), so a failure is run again
until it passes.

Prints a JSON object {key: commit}. A key with no pass among the runs read is
left out, and any API failure stops the scan: the caller treats a missing key
as an indeterminate diff and plans that cell as one.
"""

import argparse
import json
import re
import subprocess
import sys
import urllib.parse

POLICY_FILE = "ci/last_green.py"
# The job naming this file parses; a run counts only when its commit's copy
# says the same.
JOB_NAMES = 2
JOB_NAMES_LINE = "JOB_NAMES = {}".format(JOB_NAMES)
COUNTED_EVENTS = ("push", "schedule", "workflow_dispatch")
PAGE = 100

_TESTS = re.compile(r"^tests \((?P<cats>[^,]+), (?P<drv>[^,]+), (?P<xlen>\d+)(?:, \d+/\d+)?"
                    r"(?P<extra>, .+)?\)$")
_LINT = re.compile(r"^rtl-lint \((?P<xlen>\d+), (?P<what>[^)]+)\)$")
_SHARD = re.compile(r"^(\d+)/(\d+)$")


def _api(path):
    out = subprocess.run(["gh", "api", path], capture_output=True, text=True)
    if out.returncode != 0:
        sys.stderr.write("last_green: {}: {}\n".format(path, out.stderr.strip()))
        return None
    try:
        return json.loads(out.stdout)
    except ValueError:
        sys.stderr.write("last_green: {}: not JSON\n".format(path))
        return None


def _runs(repo, workflow, branch, limit):
    path = "repos/{}/actions/workflows/{}/runs?branch={}&per_page={}".format(
        repo, workflow, urllib.parse.quote(branch, safe=""), limit)
    got = _api(path)
    return None if got is None else got.get("workflow_runs", [])


def _jobs(repo, run_id):
    jobs, page = [], 1
    while True:
        got = _api("repos/{}/actions/runs/{}/jobs?filter=latest&per_page={}&page={}".format(
            repo, run_id, PAGE, page))
        if got is None:
            return None
        jobs += got.get("jobs", [])
        if len(jobs) >= got.get("total_count", 0) or not got.get("jobs"):
            return jobs
        page += 1


def job_keys(name):
    """The keys a job of this name carries."""
    m = _TESTS.match(name)
    if m and m["extra"]:
        return []
    if m:
        return ["{}/{}/{}".format(cat, m["drv"], m["xlen"]) for cat in m["cats"].split("+")]
    m = _LINT.match(name)
    if m:
        keys = ["rtl-lint/{}".format(m["xlen"])]
        s = _SHARD.match(m["what"])
        if s:
            keys.append("rtl-lint/{}/{}of{}".format(m["xlen"], s[1], s[2]))
        return keys
    return []


def passed_keys(jobs):
    """The keys every job carrying them succeeded in."""
    ok = {}
    for job in jobs:
        for key in job_keys(job.get("name", "")):
            ok[key] = ok.get(key, True) and job.get("conclusion") == "success"
    return {k for k, v in ok.items() if v}


def _git_ok(*args):
    return subprocess.run(["git"] + list(args), capture_output=True).returncode == 0


def names_jobs_as_this(sha):
    """Whether the commit's copy of this file reads JOB_NAMES as this one."""
    out = subprocess.run(["git", "show", "{}:{}".format(sha, POLICY_FILE)],
                         capture_output=True, text=True)
    return out.returncode == 0 and JOB_NAMES_LINE in out.stdout.splitlines()


def counted(run):
    """Whether a run's passes count for HEAD."""
    sha = run["head_sha"]
    return (run["event"] in COUNTED_EVENTS
            and _git_ok("merge-base", "--is-ancestor", sha, "HEAD")
            and names_jobs_as_this(sha))


def cell_bases(runs, jobs_of, want=None, max_reads=None, red=None):
    """{key: head commit of the newest counted run that passed it}, newest run
    first, until every key in `want` has one or `max_reads` runs' jobs were
    read. `jobs_of(run)` is the run's jobs, or None when they cannot be read,
    which ends the scan. `red`, a set, gets the keys whose newest counted run
    that carried them did not pass them."""
    bases, reads, seen = {}, 0, set()
    for run in sorted(runs, key=lambda r: r["created_at"], reverse=True):
        if want is not None and want <= bases.keys():
            break
        if max_reads is not None and reads >= max_reads:
            break
        if not counted(run):
            continue
        reads += 1
        jobs = jobs_of(run)
        if jobs is None:
            break
        passed = passed_keys(jobs)
        for key in passed:
            bases.setdefault(key, run["head_sha"])
        carried = {k for j in jobs for k in job_keys(j.get("name", ""))}
        if red is not None:
            red.update(carried - passed - seen)
        seen |= carried
    return bases


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", required=True)
    p.add_argument("--workflow", default="ci.yml")
    p.add_argument("--branch", action="append", required=True,
                   help="branch whose runs count; repeat for the default branch")
    p.add_argument("--limit", type=int, default=100, help="runs read per branch (at most 100)")
    p.add_argument("--want", help="JSON list of keys (testcase.py cell-keys): stop once each has a base")
    p.add_argument("--max-reads", type=int, default=40, help="counted runs whose jobs are read, at most")
    p.add_argument("--red", help="write the red keys here, a JSON list")
    args = p.parse_args(argv)

    want = None
    if args.want:
        with open(args.want) as fh:
            want = set(json.load(fh))
    runs = {}
    for branch in dict.fromkeys(args.branch):
        got = _runs(args.repo, args.workflow, branch, min(args.limit, PAGE))
        if got is None:
            print("{}")
            return 0
        runs.update((r["id"], r) for r in got)
    red = set()
    bases = cell_bases(runs.values(), lambda r: _jobs(args.repo, r["id"]), want, args.max_reads, red)
    if args.red:
        with open(args.red, "w") as fh:
            json.dump(sorted(red), fh)
    print(json.dumps(bases, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
