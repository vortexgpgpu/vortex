#!/usr/bin/env python3
"""Fetch the joined report of a workflow's most recent completed run that has one.

  ci/last_report.py <workflow file> <artifact name> <out file>

The asic gate's plan job reads the previous nightly's asic_gate_report.json for
each build's measured build_time_s, which packs the next night's shards
(synth_gate.py --matrix --shards --times). The current run is skipped, and so
is a run whose report expired or was never written (a run that died before its
report job). Exit 0 with the file written, 1 when no run has one: the caller
then packs on the per-DUT estimates.
"""

import io
import json
import os
import subprocess
import sys
import zipfile

RUNS_SEARCHED = 10


def gh_api(path, raw=False):
    out = subprocess.run(["gh", "api", path], capture_output=True, check=True)
    return out.stdout if raw else json.loads(out.stdout)


def payload(blob, name):
    """The artifact's bytes: an unarchived upload (upload-artifact archive:
    false) comes back as the file itself, an archived one as a zip of it."""
    if blob[:2] != b"PK":
        return blob
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        return zf.read(name if name in zf.namelist() else zf.namelist()[0])


def main(argv):
    workflow, name, out = argv
    repo = os.environ["GITHUB_REPOSITORY"]
    this = os.environ.get("GITHUB_RUN_ID", "")
    runs = gh_api("repos/%s/actions/workflows/%s/runs?status=completed&per_page=%d"
                  % (repo, workflow, RUNS_SEARCHED))["workflow_runs"]
    for run in runs:
        if str(run["id"]) == this:
            continue
        arts = gh_api("repos/%s/actions/runs/%s/artifacts?name=%s"
                      % (repo, run["id"], name))["artifacts"]
        arts = [a for a in arts if not a.get("expired")]
        if not arts:
            continue
        blob = payload(gh_api("repos/%s/actions/artifacts/%s/zip"
                              % (repo, arts[0]["id"]), raw=True), name)
        json.loads(blob)
        with open(out, "wb") as fh:
            fh.write(blob)
        print("%s from run %s (%s)" % (name, run["id"], run["created_at"]))
        return 0
    print("no completed %s run in the last %d has %s" % (workflow, RUNS_SEARCHED, name))
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
