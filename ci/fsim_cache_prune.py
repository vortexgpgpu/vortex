#!/usr/bin/env python3

# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").

"""Bound the fsim class cache entries a repository holds in GitHub's cache.

The repository's caches share one 10 GB budget, and GitHub evicts the least
recently used entries past it. Each test cell saves its fsim class store
(about 200 MB) as a new, immutable entry per run, so left alone these entries
crowd out the toolchain, third_party and runtimes entries every run needs.
After a default-branch run's cells, this deletes:

- every entry not on the default branch: only the default branch saves one,
  and an older pull request's entries serve no later run;
- every entry of another toolchain or march: no restore key reads it;
- every entry a newer one of the same cell supersedes: a restore takes the
  newest entry of a prefix, and each prefix that holds an entry also holds the
  cell's newer one;
- the least recently used of the rest until they fit the budget: a cell
  whose entry went restores from one of its category or toolchain.

  ci/fsim_cache_prune.py --prefix fsim-classes-Linux-<toolchain>-x86-64-v3- \\
      --ref refs/heads/master --budget 4G [--repo vortexgpgpu/vortex] [--dry-run]

Needs an authenticated `gh` CLI with `actions: write`. Never fails: an entry it
cannot list or delete only stays until the next run.
"""

import argparse
import json
import os
import re
import subprocess
import sys

FAMILY = "fsim-classes-"
RUN_SUFFIX = re.compile(r"-\d+-\d+$")  # -<run id>-<run attempt>


def parse_size(text):
    units = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
    m = re.fullmatch(r"(\d+)([KMG]?)", text.strip().upper())
    if not m:
        raise argparse.ArgumentTypeError("not a size: %r" % text)
    return int(m.group(1)) * units[m.group(2)]


def select(entries, ref, prefix, budget):
    """The entries to delete, each with its reason, from GitHub's cache list
    (id, key, ref, size_in_bytes, created_at, last_accessed_at)."""
    doomed = []
    kept = {}
    for e in entries:
        if not e["key"].startswith(FAMILY):
            continue
        if e["ref"] != ref:
            doomed.append((e, "not on " + ref))
        elif not e["key"].startswith(prefix):
            doomed.append((e, "another toolchain or march"))
        else:
            cell = RUN_SUFFIX.sub("", e["key"])
            prev = kept.get(cell)
            if prev is not None and (prev["created_at"], prev["id"]) > (e["created_at"], e["id"]):
                doomed.append((e, "superseded"))
                continue
            if prev is not None:
                doomed.append((prev, "superseded"))
            kept[cell] = e
    total = sum(e["size_in_bytes"] for e in kept.values())
    for e in sorted(kept.values(), key=lambda e: (e["last_accessed_at"], e["id"])):
        if total <= budget:
            break
        doomed.append((e, "over budget"))
        total -= e["size_in_bytes"]
    return doomed


def gh(*args):
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prefix", required=True, help="restore prefix of this run's cells")
    ap.add_argument("--ref", required=True, help="the default branch's ref")
    ap.add_argument("--budget", type=parse_size, required=True, help="bytes the kept entries may hold")
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "vortexgpgpu/vortex"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    try:
        out = gh("api", "--paginate", "repos/%s/actions/caches?key=%s&per_page=100" % (a.repo, FAMILY),
                 "--jq", ".actions_caches[]")
    except subprocess.CalledProcessError as exc:
        print("::warning::could not list the fsim class cache: %s" % exc.stderr.strip())
        return 0
    entries = [json.loads(line) for line in out.splitlines() if line.strip()]
    doomed = select(entries, a.ref, a.prefix, a.budget)
    held = sum(e["size_in_bytes"] for e in entries if e["key"].startswith(FAMILY))
    freed = 0
    for e, why in doomed:
        print("%s %s (%d MB, %s): %s" % ("would delete" if a.dry_run else "delete", e["key"],
                                         e["size_in_bytes"] >> 20, e["ref"], why))
        if a.dry_run:
            freed += e["size_in_bytes"]
            continue
        try:
            gh("api", "-X", "DELETE", "repos/%s/actions/caches/%d" % (a.repo, e["id"]))
            freed += e["size_in_bytes"]
        except subprocess.CalledProcessError as exc:
            print("::warning::could not delete %s: %s" % (e["key"], exc.stderr.strip()))
    print("fsim class cache: %d entries, %d MB; %d deleted, %d MB freed"
          % (len([e for e in entries if e["key"].startswith(FAMILY)]), held >> 20, len(doomed), freed >> 20))
    return 0


if __name__ == "__main__":
    sys.exit(main())
