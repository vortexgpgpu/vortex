#!/usr/bin/env python3

# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").

"""Record per-case CI runtimes into ci/runtimes.json from a GitHub Actions run.

Reads the junit report every test cell of the run uploaded -- the wall time the
CI runners measured, never a local estimate -- and updates the per-xlen table
the planner splits long cells with (testcase.shard_plan). Cases the run did not
report keep their recorded time, so a run with a cancelled cell does not erase
that cell's history. A failed case only raises its recorded time: one that
failed in seconds says nothing about how long it runs when it passes. A case
the catalog no longer runs at an XLEN loses its entries there.

A shard compiles each sim once, in the first case it runs of the cases that
share it (testcase.sim_group), so that case's time holds the build. The build
is recorded apart, under "build", and the case keeps its own time: the planner
weighs a build once per shard a group runs in, wherever the group's cases land.
A build is recorded at what a warm cell (one that restored a class store of
its fsim tools, `store_warm`) measured: a cold cell compiles every class anew,
so its build only seeds a case with none recorded, and is recorded apart, under
"build_cold", the last a cold cell measured: the plan of a run whose cells
will find no store weighs that (testcase.PLAN_BUILDS).

  ci/record_runtimes.py --run 37241939097 [--repo vortexgpgpu/vortex] [--cold]

Needs an authenticated `gh` CLI. Inside CI, a master run records its own times
from the junit files it downloaded, with no API call:

  ci/record_runtimes.py --junit-dir junit --run $GITHUB_RUN_ID --sha $GITHUB_SHA
"""

import argparse
import io
import json
import os
import re
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testcase as tc  # noqa: E402

# junit-<cell>-<driver>-<xlen>[-<k>of<n>], as ci.yml's tests job names them.
ARTIFACT_RE = re.compile(r"^junit-.+-(32|64)(?:-\d+of\d+)?$")
CASE_RE = re.compile(r"^test_case\[(.+)\]$")


def gh_api(path, raw=False):
    out = subprocess.run(["gh", "api", path], capture_output=True, check=True)
    return out.stdout if raw else json.loads(out.stdout)


def artifacts(repo, run):
    page, found = 1, []
    while True:
        batch = gh_api("repos/{}/actions/runs/{}/artifacts?per_page=100&page={}"
                       .format(repo, run, page))["artifacts"]
        found += batch
        if len(batch) < 100:
            return found
        page += 1


def xml_times(xml):
    """{case id: (seconds, passed, build seconds or None, warm)} from one junit
    report. The build is the case's `build_s` property (conftest), absent from
    a report written without VX_BUILD_TIMES; warm is its `store_warm` property,
    None when the report has none."""
    times = {}
    for case in ET.fromstring(xml).iter("testcase"):
        m = CASE_RE.match(case.get("name", ""))
        if m and case.find("skipped") is None:
            passed = case.find("failure") is None and case.find("error") is None
            props = {p.get("name"): p.get("value") for p in case.iter("property")}
            build = round(float(props["build_s"])) if "build_s" in props else None
            warm = {"1": True, "0": False}.get(props.get("store_warm"))
            times[m.group(1)] = (round(float(case.get("time", 0))), passed, build, warm)
    return times


def case_times(blob):
    """{case id: (seconds, passed, build)} from one junit artifact zip."""
    times = {}
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for name in zf.namelist():
            if name.endswith(".xml"):
                times.update(xml_times(zf.read(name)))
    return times


def run_times(repo, run):
    """[(xlen, {case id: (seconds, passed, build)})] from a run's junit artifacts, by API."""
    found = []
    for art in artifacts(repo, run):
        m = ARTIFACT_RE.match(art["name"])
        if not m or art.get("expired"):
            continue
        blob = gh_api("repos/{}/actions/artifacts/{}/zip".format(repo, art["id"]),
                      raw=True)
        found.append((m.group(1), case_times(blob)))
    return found


def dir_times(directory):
    """[(xlen, {case id: (seconds, passed, build)})] from junit-<cell>.xml files on disk."""
    found = []
    for name in sorted(os.listdir(directory)):
        m = ARTIFACT_RE.match(name[:-len(".xml")]) if name.endswith(".xml") else None
        if m:
            with open(os.path.join(directory, name), "rb") as fh:
                found.append((m.group(1), xml_times(fh.read())))
    return found


def split_builds(xlen, reports):
    """({case id: seconds}, {case id: build seconds}, {case id: seconds},
    {case id: (build seconds, warm)}) of one xlen's reports: the passed cases'
    times and inferred builds, the failed cases' times, then the builds the
    passed cases measured.

    `reports` holds one {case id: (seconds, passed, build, warm)} per shard, in the
    order it ran its cases. A case that measured its build (`build` not None)
    has it taken out of its time. For the others, the first case of each sim
    group in a shard paid the group's build: over the run, the build is the
    median time of those cases less the median of the group's other cases. A
    group with no other case keeps its builds in its times. A failed case may
    have stopped at any point, so its time enters neither median; it still
    paid the build if it ran first.
    """
    first, rest, paid = {}, {}, set()
    for times in reports:
        seen = set()
        for i, (t, passed, measured, _) in times.items():
            if measured is not None:
                continue
            g = tc.sim_group(i, xlen)
            if g in seen:
                if passed:
                    rest.setdefault(g, []).append(t)
            else:
                seen.add(g)
                paid.add(i)
                if passed:
                    first.setdefault(g, []).append(t)
    build = {g: max(0, statistics.median(first[g]) - statistics.median(rest[g]))
             for g in first if g in rest}
    runs, builds, failed, measured = {}, {}, {}, {}
    for times in reports:
        for i, (t, passed, b, warm) in times.items():
            g = tc.sim_group(i, xlen)
            if not passed:
                failed[i] = t
            elif b is not None:
                runs[i], measured[i] = max(0, t - b), (b, warm)
            elif i in paid and g in build:
                runs[i], builds[i] = round(max(0, t - build[g])), round(build[g])
            else:
                runs[i] = t
    return runs, builds, failed, measured


def catalog_ids(xlen):
    """The ids of the catalog's cases that run at `xlen`."""
    return {c.id for c in tc.load_all() if c.applies_to_xlen(int(xlen))}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True, help="GitHub Actions run id of a CI run")
    p.add_argument("--repo", default="vortexgpgpu/vortex")
    p.add_argument("--junit-dir", help="read the run's junit-<cell>.xml files "
                   "from this directory instead of downloading them")
    p.add_argument("--sha", help="the run's commit (with --junit-dir)")
    p.add_argument("--cold", action="store_true",
                   help="the run's setup planned cold builds: record every build as cold, "
                   "whatever its reports' store_warm say (a run before ci.yml qualified "
                   "store_warm with that verdict)")
    args = p.parse_args()

    if args.junit_dir:
        sha, found = args.sha or "", dir_times(args.junit_dir)
    else:
        sha = gh_api("repos/{}/actions/runs/{}".format(args.repo, args.run))["head_sha"]
        found = run_times(args.repo, args.run)
    if args.cold:
        found = [(x, {i: (t, passed, b, False) for i, (t, passed, b, _) in times.items()})
                 for x, times in found]
    try:
        with open(tc.RUNTIMES_FILE) as fh:
            table = json.load(fh)
    except OSError:
        table = {}

    updated = 0
    for xlen in sorted({x for x, _ in found}):
        runs, builds, failed, measured = split_builds(int(xlen), [t for x, t in found if x == xlen])
        times = table.setdefault(xlen, {})
        recorded = table.setdefault("build", {}).setdefault(xlen, {})
        cold = table.setdefault("build_cold", {}).setdefault(xlen, {})
        # A warm cell's measured build is the build's cost. A cold cell's (or
        # one of a report without store_warm) is its cold cost, and only seeds
        # a case with no warm one: a cold class store makes a build compile
        # every class. A case recorded with no build held it in its time,
        # which seeds it too.
        for i, (b, warm) in measured.items():
            if warm:
                if b:
                    recorded[i] = b
                continue
            if b:
                cold[i] = b
            if i not in recorded:
                seed = times[i] - runs[i] if i in times else 0
                if max(b, seed):
                    recorded[i] = max(b, seed)
        times.update(runs)
        for i in runs:
            if i in measured:
                continue
            if i in builds:
                recorded[i] = builds[i]
            else:
                recorded.pop(i, None)
        updated += len(runs)
        # A failed case's time bounds its runtime from below only: a case that
        # failed fast would otherwise plan its cell as if it passed that fast.
        estimates = tc.case_estimates(xlen)
        for i, t in failed.items():
            held = recorded.get(i, 0)
            known = times[i] + held if i in times else estimates.get(i, tc.DEFAULT_CASE_S)
            if t > known:
                times[i] = t - held
                updated += 1

    # A case the catalog no longer runs at an XLEN (removed, renamed or
    # narrowed) plans nothing there: its time and build go.
    dropped = 0
    for xlen in [k for k in table if k.isdigit()]:
        keep = catalog_ids(xlen)
        for t in (table[xlen], table.get("build", {}).get(xlen, {}),
                  table.get("build_cold", {}).get(xlen, {})):
            for i in [i for i in t if i not in keep]:
                del t[i]
                dropped += 1

    table["source"] = {"run": int(args.run), "sha": sha}
    with open(tc.RUNTIMES_FILE, "w") as fh:
        json.dump(table, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print("recorded {} case times from run {} ({}); dropped {} entries of cases the catalog "
          "no longer runs".format(updated, args.run, sha[:9], dropped))
    return 0


if __name__ == "__main__":
    sys.exit(main())
