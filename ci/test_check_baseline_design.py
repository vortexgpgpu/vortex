#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""ci/check_baseline_design.py on a scratch repository.

  python3 -m pytest ci/test_check_baseline_design.py

The known-bad case is a re-record measured on one tree that lands on a newer
one: the entry is recorded at master A, master gains an RTL commit, and the
branch is rebased over it. The check warns, names the commit in the warning and
the step summary, and exits 0, or 1 with --strict; the same entry re-recorded
on the rebased tree is clean, before and after it is committed.
"""

import json
import os
import subprocess
import sys

CI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CI)
import synth_gate  # noqa: E402

CHECK = os.path.join(CI, "check_baseline_design.py")
BASELINE = "ci/baselines/synthesis/beacon/core.json"


def git(repo, *argv):
    return subprocess.run(["git", "-C", str(repo)] + list(argv), check=True,
                          capture_output=True, text=True).stdout.strip()


def write(repo, path, text):
    full = os.path.join(str(repo), path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w") as fh:
        fh.write(text)


def commit(repo, msg):
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", msg)


class Tool:
    """The fields of a synth_gate tool that save_baselines reads."""
    name = "beacon"
    baselines = ""
    clock_in_hash = False
    reads_interfaces = False

    def hash_key(self, env):
        return [str(env["xlen"])]


def record(repo, ff, design=True):
    """The core entry, written by synth_gate.save_baselines as measured here;
    without `design`, as the writer wrote it before it recorded one."""
    build = {"id": "core", "group": "core", "dut": "core", "clock_mhz": 1000,
             "configs": "", "resolved_configs": "", "xlen": 64}
    synth_gate.save_baselines(str(repo), Tool(), [{"build": build, "metrics": {"ff": ff}}],
                              {"tool": "test"}, {"core": build})
    if not design:
        path = os.path.join(str(repo), BASELINE)
        with open(path) as fh:
            entries = json.load(fh)
        del entries["core"]["design"]
        write(repo, BASELINE, json.dumps(entries, indent=2, sort_keys=True) + "\n")


def check(repo, base="master", strict=False, summary=None):
    env = dict(os.environ)
    env.pop("GITHUB_STEP_SUMMARY", None)
    if summary:
        env["GITHUB_STEP_SUMMARY"] = str(summary)
    return subprocess.run([sys.executable, CHECK, base, "--root", str(repo)]
                          + (["--strict"] if strict else []),
                          capture_output=True, text=True, env=env)


def repo_at_master(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "master")
    git(repo, "config", "user.email", "t@t")
    git(repo, "config", "user.name", "t")
    write(repo, "hw/rtl/core.sv", "module core; endmodule\n")
    write(repo, "VX_config.toml", "[x]\n")
    write(repo, "docs/notes.md", "notes\n")
    commit(repo, "init")
    record(repo, 100)
    commit(repo, "master A")
    return repo


def test_rerecord_rebased_over_an_rtl_commit_fails(tmp_path):
    repo = repo_at_master(tmp_path)
    git(repo, "switch", "-q", "-c", "rerecord")
    record(repo, 110)
    commit(repo, "re-record at A")
    git(repo, "switch", "-q", "master")
    write(repo, "hw/rtl/core.sv", "module core; logic r; endmodule\n")
    commit(repo, "rtl: core grows a register")
    git(repo, "switch", "-q", "rerecord")
    git(repo, "rebase", "-q", "master")
    summary = tmp_path / "summary.md"
    r = check(repo, summary=summary)
    assert r.returncode == 0, r.stdout
    assert "::warning title=baseline not measured on this tree::" in r.stdout
    assert "core: measured on design" in r.stdout
    assert "1 design commits it did not measure" in r.stdout
    assert "rtl: core grows a register" in r.stdout
    table = summary.read_text()
    assert "| `ci/baselines/synthesis/beacon/core.json core` |" in table
    assert "rtl: core grows a register" in table
    assert check(repo, strict=True).returncode == 1

    # Re-recorded on the rebased tree: clean uncommitted and committed.
    record(repo, 120)
    assert check(repo, strict=True).returncode == 0
    commit(repo, "re-record on the rebased tree")
    r = check(repo, strict=True, summary=summary)
    assert r.returncode == 0, r.stdout
    assert "::warning" not in r.stdout
    assert summary.read_text() == table


def test_a_commit_outside_the_design_keeps_the_record(tmp_path):
    repo = repo_at_master(tmp_path)
    git(repo, "switch", "-q", "-c", "rerecord")
    record(repo, 110)
    commit(repo, "re-record at A")
    git(repo, "switch", "-q", "master")
    write(repo, "docs/notes.md", "more notes\n")
    commit(repo, "docs only")
    git(repo, "switch", "-q", "rerecord")
    git(repo, "rebase", "-q", "master")
    r = check(repo, strict=True)
    assert r.returncode == 0, r.stdout


def test_an_entry_rerecorded_without_a_digest_warns(tmp_path):
    repo = repo_at_master(tmp_path)
    git(repo, "switch", "-q", "-c", "rerecord")
    record(repo, 110, design=False)
    r = check(repo)
    assert r.returncode == 0
    assert "::warning" in r.stdout and "without a design digest" in r.stdout
    assert check(repo, strict=True).returncode == 1


def test_a_legacy_entry_left_alone_is_not_reported(tmp_path):
    repo = repo_at_master(tmp_path)
    record(repo, 100, design=False)
    commit(repo, "a legacy entry, without a digest")
    git(repo, "switch", "-q", "-c", "edit")
    write(repo, "hw/rtl/core.sv", "module core; logic r; endmodule\n")
    commit(repo, "rtl change, baseline untouched")
    r = check(repo, strict=True)
    assert r.returncode == 0, r.stdout


def test_an_unchanged_result_is_not_checked(tmp_path):
    repo = repo_at_master(tmp_path)
    git(repo, "switch", "-q", "-c", "edit")
    write(repo, "hw/rtl/core.sv", "module core; logic r; endmodule\n")
    commit(repo, "rtl change, baseline untouched")
    r = check(repo, strict=True)
    assert r.returncode == 0, r.stdout
    assert "0 re-recorded entries checked" in r.stdout


def test_a_rerecord_lists_what_it_absorbs(tmp_path):
    repo = repo_at_master(tmp_path)
    write(repo, "hw/rtl/core.sv", "module core; logic r; endmodule\n")
    commit(repo, "rtl: core grows a register")
    git(repo, "switch", "-q", "-c", "rerecord")
    record(repo, 110)
    commit(repo, "re-record")
    r = check(repo, base="master~1", strict=True)
    assert r.returncode == 0, r.stdout
    assert "absorbs 1 design commits" in r.stdout
    assert "rtl: core grows a register" in r.stdout
