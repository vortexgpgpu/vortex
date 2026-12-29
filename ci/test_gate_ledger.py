#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""ci/gate_ledger.py: which gate cells a diff selects, and when a recorded
result counts as a pass for HEAD (X-EV-10).

  python3 -m pytest -p no:xdist ci/test_gate_ledger.py
"""

import io
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_ledger as gl  # noqa: E402


def case(cid, category="sim_graphics", tier="smoke", touches=("hw/rtl/tex/",), xlens=(64,),
         driver="rtlsim"):
    return SimpleNamespace(id="{}:{}:{}".format(category, cid, driver or "host"), category=category,
                           tier=tier, touches=list(touches), xlens=list(xlens), marker_driver=driver)


LOGIC = case("gate", category="logic_gate", touches=("hw/rtl/",), xlens=(32,), driver=None)
SIM = case("tex")
SAME = lambda commit, paths: True  # noqa: E731
GOOD = {"outcome": "passed", "commit": "a" * 40, "clean": True}


# --- evaluate: every way a result fails to be a pass for HEAD ---------------

def test_no_result_is_not_run():
    assert gl.evaluate(None, SIM, "b" * 40, SAME)[0] == "NOT RUN"


def test_uncommitted_inputs_are_not_run():
    assert gl.evaluate(dict(GOOD, clean=False), SIM, "b" * 40, SAME)[0] == "NOT RUN"


def test_changed_inputs_are_not_run():
    assert gl.evaluate(GOOD, SIM, "b" * 40, lambda c, p: False)[0] == "NOT RUN"


def test_failure_on_current_inputs_fails():
    assert gl.evaluate(dict(GOOD, outcome="failed"), SIM, "b" * 40, SAME)[0] == "FAIL"


def test_failure_on_old_inputs_is_not_run():
    assert gl.evaluate(dict(GOOD, outcome="failed"), SIM, "b" * 40,
                       lambda c, p: False)[0] == "NOT RUN"


def test_skipped_is_not_run():
    assert gl.evaluate(dict(GOOD, outcome="skipped"), SIM, "b" * 40, SAME)[0] == "NOT RUN"


def test_logic_gate_needs_the_merge_base():
    mb = "b" * 40
    assert gl.evaluate(GOOD, LOGIC, mb, SAME)[0] == "NOT RUN"
    assert gl.evaluate(dict(GOOD, against="c" * 40), LOGIC, mb, SAME)[0] == "NOT RUN"
    assert gl.evaluate(dict(GOOD, against=mb), LOGIC, mb, SAME)[0] == "pass"


def test_pass_and_known_issue_pass():
    assert gl.evaluate(GOOD, SIM, "b" * 40, SAME)[0] == "pass"
    assert gl.evaluate(dict(GOOD, outcome="xfailed"), SIM, "b" * 40, SAME)[0] == "pass"


def known(proof=None):
    entry = dict(GOOD, outcome=gl.KNOWN)
    if proof is not None:
        entry["proof"] = str(proof)
    return entry


def test_known_by_construction_passes_with_its_proof(tmp_path):
    proof = tmp_path / "proof.txt"
    proof.write_text("the commands are byte-identical\n")
    assert gl.evaluate(known(proof), SIM, "b" * 40, SAME)[0] == "pass"
    folder = tmp_path / "proof"
    folder.mkdir()
    (folder / "SHA256SUMS").write_text("x\n")
    assert gl.evaluate(known(folder), SIM, "b" * 40, SAME)[0] == "pass"


def test_known_by_construction_without_a_proof_is_not_run(tmp_path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("")
    for entry in (known(), known(""), known(tmp_path / "missing.txt"), known(empty_dir),
                  known(empty_file)):
        assert gl.evaluate(entry, SIM, "b" * 40, SAME)[0] == "NOT RUN", entry


def test_known_by_construction_on_other_inputs_is_not_run(tmp_path):
    proof = tmp_path / "proof.txt"
    proof.write_text("x\n")
    assert gl.evaluate(known(proof), SIM, "b" * 40, lambda c, p: False)[0] == "NOT RUN"
    assert gl.evaluate(dict(known(proof), clean=False), SIM, "b" * 40, SAME)[0] == "NOT RUN"


def test_rerecord_ignores_only_its_own_baselines():
    seen = []

    def same(commit, paths):
        seen.append(paths)
        return gl.SIM_BASELINES not in paths

    assert gl.evaluate(dict(GOOD, outcome="recorded"), SIM, "b" * 40, same)[0] == "pass"
    assert gl.evaluate(GOOD, SIM, "b" * 40, same)[0] == "NOT RUN"
    assert gl.SIM_BASELINES in seen[-1]


# --- selected: the cells the pull-request plan runs --------------------------

def test_selection_takes_the_whole_cell():
    other = case("om", touches=("hw/rtl/om/",))
    picked = gl.selected([SIM, other], ["hw/rtl/tex/VX_tex.sv"])
    assert {c.id for c, _ in picked} == {SIM.id, other.id}


def test_selection_skips_untouched_and_non_gate_cases():
    regression = case("vecadd", category="regression", touches=())
    nightly = case("big", tier="long")
    assert gl.selected([SIM, LOGIC, regression, nightly], ["docs/x.md"]) == []
    picked = gl.selected([SIM, LOGIC, regression, nightly], None)
    assert {c.id for c, _ in picked} == {SIM.id, LOGIC.id}


# --- record and status on a real checkout ------------------------------------

def git(root, *args):
    subprocess.run(["git", "-C", str(root)] + list(args), check=True, capture_output=True)


def commit(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    git(root, "add", rel)
    git(root, "commit", "-q", "-m", rel)
    return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "src"
    root.mkdir()
    git(root, "init", "-q", "-b", "master")
    git(root, "config", "user.email", "ci@example.com")
    git(root, "config", "user.name", "ci")
    base = commit(root, "hw/rtl/VX_a.sv", "module a; endmodule\n")
    git(root, "branch", "base")
    commit(root, "hw/rtl/VX_a.sv", "module a; wire w; endmodule\n")
    monkeypatch.chdir(root)
    monkeypatch.setattr(gl.tc, "load_all", lambda: [LOGIC])
    return root, base


def run_status(root):
    out = io.StringIO()
    return gl.status(str(root), "base", out), out.getvalue()


def test_status_round_trip(repo, monkeypatch):
    root, base = repo
    rc, text = run_status(root)
    assert rc == 2 and "BEACON_AGAINST_REV=" + base in text

    monkeypatch.setenv(gl.AGAINST_ENV, base)
    gl.record(str(root), LOGIC, 32, "passed")
    assert run_status(root)[0] == 0

    commit(root, "hw/rtl/VX_a.sv", "module a; wire v; endmodule\n")
    rc, text = run_status(root)
    assert rc == 2 and "inputs changed" in text

    gl.record(str(root), LOGIC, 32, "failed")
    assert run_status(root)[0] == 1


def test_status_ignores_a_dirty_run(repo, monkeypatch):
    root, base = repo
    monkeypatch.setenv(gl.AGAINST_ENV, base)
    (root / "hw/rtl/VX_a.sv").write_text("module a; wire x; endmodule\n")
    gl.record(str(root), LOGIC, 32, "passed")
    rc, text = run_status(root)
    assert rc == 2 and "uncommitted" in text


def test_status_without_a_gate_passes(repo, monkeypatch):
    root, _ = repo
    monkeypatch.setattr(gl.tc, "load_all", lambda: [SIM])
    rc, text = run_status(root)
    assert rc == 0 and "no gate selected" in text


def test_status_takes_a_known_result_only_with_its_proof(repo, monkeypatch):
    root, base = repo
    monkeypatch.setenv(gl.AGAINST_ENV, base)
    gl.record(str(root), LOGIC, 32, gl.KNOWN)
    rc, text = run_status(root)
    assert rc == 2 and "without its proof" in text

    gl.record(str(root), LOGIC, 32, gl.KNOWN, proof="proof/commands.txt")
    assert run_status(root)[0] == 2
    (root / "proof").mkdir()
    (root / "proof/commands.txt").write_text("identical\n")
    assert run_status(root)[0] == 0
