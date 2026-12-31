#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""hw/scripts/run_gated.sh: a command run beside a background check fails when either fails.

  python3 -m pytest ci/test_run_gated.py

The XRT link runs v++ through it beside the module interface check: a failed
check stops v++ at once, and a v++ that ends first still fails on the check.
"""

import os
import subprocess
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GATED = os.path.join(REPO, "hw", "scripts", "run_gated.sh")


def run(tmp_path, cmd, check_rc, check_after_s):
    """run_gated.sh on `cmd`, the check writing `check_rc` after `check_after_s`; (rc, wall)."""
    status = tmp_path / "check.rc"
    check = subprocess.Popen(["sh", "-c", f"sleep {check_after_s}; echo {check_rc} > {status}.tmp; "
                              f"mv {status}.tmp {status}"])
    start = time.monotonic()
    rc = subprocess.run([GATED, str(status), "sh", "-c", cmd]).returncode
    wall = time.monotonic() - start
    check.wait()
    return rc, wall


def test_failed_check_stops_the_command(tmp_path):
    marker = tmp_path / "finished"
    rc, wall = run(tmp_path, f"sleep 30; touch {marker}", 1, 1)
    assert rc != 0
    assert wall < 10
    time.sleep(1)
    assert not marker.exists()


def test_command_that_ends_first_waits_and_fails_on_the_check(tmp_path):
    rc, wall = run(tmp_path, "true", 1, 3)
    assert rc != 0
    assert wall >= 3


def test_both_pass(tmp_path):
    assert run(tmp_path, "true", 0, 1)[0] == 0


def test_failed_command_fails(tmp_path):
    assert run(tmp_path, "exit 3", 0, 1)[0] == 3
