#!/usr/bin/env python3

# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").

"""Whether a re-recorded synthesis baseline was measured on the design it lands with.

  ci/check_baseline_design.py [BASE] [--root DIR] [--strict]

Every entry of ci/baselines/synthesis/<tool>/<group>.json whose result the
change adds or moves against the merge base with BASE (default origin/master)
should carry the design digest (ci/synth_gate.py design_digest) of this tree:
the RTL, the configuration and the submodules it was measured on. An entry
measured on an older tree, then rebased or merged over design commits, records
numbers no gate run on this tree gives; the gate's config_hash does not see the
RTL. Such an entry, or one the change writes without a digest, is reported with
the design commits it did not measure: as a GitHub warning, and in the step
summary ($GITHUB_STEP_SUMMARY) for the reviewer. It does not fail, so a long
re-record (a toolchain bump's) is not redone for each commit that lands
meanwhile; --strict makes it exit 1.

For an entry that had a digest, the design commits between its last record and
this one are listed: what the re-record absorbs without a gate having compared
them, as when the entry read STALE while they landed.
"""

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth_gate  # noqa: E402

BASELINES = "ci/baselines/synthesis"
LISTED = 10


def git(root, *argv, check=True):
    r = subprocess.run(["git", "-C", root] + list(argv), capture_output=True, text=True)
    if check and r.returncode:
        sys.exit("check_baseline_design: git %s: %s" % (" ".join(argv), r.stderr.strip()))
    return r.stdout


def entries_at(root, rev, path):
    """{entry id: entry} of `path` at REV, {} where it does not exist."""
    r = subprocess.run(["git", "-C", root, "show", "%s:%s" % (rev, path)],
                       capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 else {}


def design_log(root, rev_range):
    """The non-merge commits in REV_RANGE that touch the design, one line each."""
    return git(root, "log", "--oneline", "--no-merges", rev_range,
               "--", *synth_gate.design_paths(root), check=False).splitlines()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base", nargs="?", default="origin/master")
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 when an entry was not measured on this tree")
    args = ap.parse_args()
    root = args.root

    mb = git(root, "merge-base", args.base, "HEAD").strip()
    changed = [p for p in git(root, "diff", "--name-only", mb, "--", BASELINES).split()
               if p.endswith(".json")]
    changed += [p for p in git(root, "ls-files", "--others", "--exclude-standard", "--",
                               BASELINES).split() if p.endswith(".json")]
    here, checked = None, 0
    off = []        # (entry, recorded digest or None, its rev, [commits it did not measure])
    for path in sorted(set(changed)):
        full = os.path.join(root, path)
        if not os.path.exists(full):
            continue
        with open(full) as fh:
            now = json.load(fh)
        before = entries_at(root, mb, path)
        for eid, entry in sorted(now.items()):
            old = before.get(eid) or {}
            if not isinstance(entry, dict) or entry.get("result") == old.get("result"):
                continue
            checked += 1
            if here is None:
                here = synth_gate.design_digest(root)
            design = entry.get("design") or {}
            name = "%s %s" % (path, eid)
            if design.get("digest") != here:
                rev = design.get("rev")
                off.append((name, design.get("digest"), rev,
                            design_log(root, "%s..HEAD" % rev) if rev else []))
                continue
            prev = (old.get("design") or {}).get("rev")
            since = design_log(root, "%s..%s" % (prev, design["rev"])) if prev else []
            if since:
                print("  %s absorbs %d design commits since its last record:" % (name, len(since)))
                for line in since[:LISTED]:
                    print("      " + line)

    for name, digest, rev, since in off:
        if digest is None:
            msg = "%s: re-recorded without a design digest (write it with ci/synth_gate.py)" % name
        else:
            msg = ("%s: measured on design %s (at %s), not this tree's %s; %d design commits it "
                   "did not measure" % (name, digest, (rev or "?")[:9], here, len(since)))
        print("::warning title=baseline not measured on this tree::%s" % msg)
        for line in since[:LISTED]:
            print("      " + line)
        if len(since) > LISTED:
            print("      ... %d more" % (len(since) - LISTED))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary and off:
        with open(summary, "a") as fh:
            fh.write("### Synthesis baselines not measured on this tree\n\n"
                     "| entry | measured at | design commits it did not measure |\n|---|---|---|\n")
            for name, digest, rev, since in off:
                fh.write("| `%s` | %s | %s |\n" % (
                    name, "`%s`" % rev[:9] if rev else "no digest",
                    "<br>".join("`%s`" % l for l in since[:LISTED]) or "-"))
            fh.write("\n")
    print("check_baseline_design: %d re-recorded entr%s checked, %d not measured on this tree"
          % (checked, "y" if checked == 1 else "ies", len(off)))
    return 1 if off and args.strict else 0


if __name__ == "__main__":
    sys.exit(main())
