#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""ci/mem_sampler.sh: it starts in the background, writes its samples, stops
with its process group, and keeps its file only for a failed step; ci.yml's
Run cell step keeps its own exit status around it.

  python3 -m pytest -p no:xdist ci/test_mem_sampler.py
"""

import os
import subprocess
import time

import pytest
import yaml

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mem_sampler.sh")
ROOT = os.path.dirname(os.path.dirname(SCRIPT))
ENV = dict(os.environ, VX_MEM_SAMPLE_S="0.2")


def sampler(*args):
    return subprocess.run(["bash", SCRIPT, *map(str, args)], env=ENV, timeout=10,
                          capture_output=True, text=True)


def alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def wait_for(cond, limit=5.0):
    end = time.time() + limit
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def started(tmp_path):
    log = tmp_path / "mem.log"
    r = sampler("start", log)
    assert (r.returncode, r.stdout, r.stderr) == (0, "", "")
    pgid = int((tmp_path / "mem.log.pid").read_text())
    assert wait_for(lambda: log.exists() and log.read_text().count("== ") >= 2)
    return log, pgid


def test_samples_free_and_the_top_rss_processes(tmp_path):
    log, pgid = started(tmp_path)
    sampler("stop", log, 1)
    sample = log.read_text().split("== ")[1].splitlines()
    assert sample[1].split()[:3] == ["total", "used", "free"]
    assert sample[2].startswith("Mem:")
    head = sample.index("    PID   RSS_MB COMMAND")
    rows = sample[head + 1:]
    assert 1 <= len(rows) <= 10
    for row in rows:
        pid, rss, cmd = row.split(None, 2)
        assert int(pid) > 0 and int(rss) >= 0 and 0 < len(cmd) <= 120


def test_stop_kills_the_sampler_and_keeps_a_failed_step_file(tmp_path):
    log, pgid = started(tmp_path)
    r = sampler("stop", log, 137)
    assert (r.returncode, r.stdout, r.stderr) == (0, "", "")
    assert not alive(pgid)
    assert not (tmp_path / "mem.log.pid").exists()
    size = log.stat().st_size
    time.sleep(0.5)
    assert log.stat().st_size == size


def test_stop_after_a_passed_step_deletes_the_file(tmp_path):
    log, pgid = started(tmp_path)
    assert sampler("stop", log, 0).returncode == 0
    assert not alive(pgid)
    assert not log.exists()


def run_cell_sampler_lines():
    """ci.yml's Run cell lines up to the sampler's trap."""
    with open(os.path.join(ROOT, ".github", "workflows", "ci.yml")) as f:
        steps = yaml.safe_load(f)["jobs"]["tests"]["steps"]
    run = next(s["run"] for s in steps if s.get("name") == "Run cell")
    lines = run.splitlines()
    end = next(i for i, line in enumerate(lines) if line.startswith("trap ") and "mem_sampler" in line)
    return "\n".join(lines[:end + 1])


def run_cell(workspace, rc):
    """The Run cell step's sampler lines, then a cell that exits with rc."""
    body = run_cell_sampler_lines() + f"\nsleep 0.5\nexit {rc}\n"
    env = dict(ENV, GITHUB_WORKSPACE=str(workspace), CELL="regression-simx-32")
    return subprocess.run(["bash", "-e", "-c", body], cwd=workspace, env=env, timeout=10,
                          capture_output=True, text=True)


@pytest.mark.parametrize("rc", [0, 3])
def test_the_run_cell_step_keeps_its_exit_status(tmp_path, rc):
    os.symlink(os.path.dirname(SCRIPT), tmp_path / "ci")
    r = run_cell(tmp_path, rc)
    assert (r.returncode, r.stdout, r.stderr) == (rc, "", "")
    log = tmp_path / "mem-regression-simx-32.log"
    assert log.exists() == (rc != 0)
    assert not (tmp_path / "mem-regression-simx-32.log.pid").exists()


@pytest.mark.parametrize("rc", [0, 3])
def test_a_failing_sampler_leaves_the_step_status(tmp_path, rc):
    (tmp_path / "ci").mkdir()
    (tmp_path / "ci" / "mem_sampler.sh").write_text("exit 1\n")
    assert run_cell(tmp_path, rc).returncode == rc


def test_it_never_fails_its_caller(tmp_path):
    missing = tmp_path / "no_such_dir" / "mem.log"
    for args in (("start", missing), ("stop", missing, 1), ("stop", tmp_path / "x.log"),
                 ("start",), ("bogus",)):
        r = sampler(*args)
        assert (r.returncode, r.stdout, r.stderr) == (0, "", ""), args
