"""Unit tests for ci/fpga_image_gate.py: what it builds, when it refuses to
build, and its verdicts. Nothing here builds an image or touches the card."""

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fpga_image_gate as fig  # noqa: E402

IMAGE = {"profile": "u55c", "platform": "xilinx_u55c_gen3x16_xdma_3_202210_1",
         "clock_mhz": 300, "tolerance": 0.05,
         "workloads": [{"id": "vecadd", "app": "vecadd", "args": "-n16"}]}


def test_the_checked_in_image_block_is_usable():
    image = fig.load_image()
    assert image["profile"] == "u55c" and image["clock_mhz"] == 300
    assert image["run_timeout_s"] > 0
    assert {"vecadd", "sgemm_tcu_wg"} <= {w["id"] for w in image["workloads"]}


def test_spec_errors_name_each_problem():
    assert fig.spec_errors(IMAGE) == []
    assert fig.spec_errors(None) == ["no `image:` block"]
    bad = dict(IMAGE, profile="nosuch", extra=1,
               workloads=[{"id": "a", "app": "x"}, {"id": "a", "app": "y", "argz": ""}])
    errors = fig.spec_errors(bad)
    assert "unknown key 'extra'" in errors
    assert any("no profile 'nosuch'" in e for e in errors)
    assert "workload a: listed twice" in errors
    assert "workload a: unknown key 'argz'" in errors
    assert "missing 'clock_mhz'" in fig.spec_errors({k: v for k, v in IMAGE.items()
                                                    if k != "clock_mhz"})


def test_u55c_resolves_at_its_own_xlen():
    # the image is built at the width the profile models, as configure does
    assert fig.profile_xlen("u55c") == 64
    configs = fig.resolved_configs("u55c", 64)
    assert "-DVX_CFG_EXT_TCU_ENABLE" in configs.split()


def test_the_identity_moves_with_every_input_but_spacing():
    base = fig.config_hash(IMAGE, "-DA -DB", 64, "v1")
    assert base == fig.config_hash(IMAGE, " -DA   -DB ", 64, "v1")
    assert base != fig.config_hash(IMAGE, "-DA", 64, "v1")
    assert base != fig.config_hash(dict(IMAGE, clock_mhz=250), "-DA -DB", 64, "v1")
    assert base != fig.config_hash(IMAGE, "-DA -DB", 32, "v1")
    assert base != fig.config_hash(IMAGE, "-DA -DB", 64, "v2")
    w = IMAGE["workloads"][0]
    assert fig.workload_hash(base, w) != fig.workload_hash(base, dict(w, args="-n32"))


def test_build_dir_is_the_xrt_flows_name(tmp_path):
    assert fig.build_dir(str(tmp_path), IMAGE) == os.path.join(
        str(tmp_path), "hw", "syn", "xilinx", "xrt",
        "fpga_image_u55c_xilinx_u55c_gen3x16_xdma_3_202210_1_hw")


def _tree(tmp_path, stamp=None, xclbin=False, dcp=False):
    bdir = tmp_path / "b"
    bdir.mkdir(parents=True)
    if stamp is not None:
        (bdir / fig.STAMP).write_text(stamp + "\n")
    if xclbin:
        (bdir / "bin").mkdir()
        (bdir / fig.XCLBIN).write_text("")
    if dcp:
        runs = bdir / fig.IMPL_RUNS
        runs.mkdir(parents=True)
        (runs / "x_placed.dcp").write_text("")
    return str(bdir)


def test_build_state(tmp_path):
    assert fig.build_state(str(tmp_path / "none"), "h") == "absent"
    assert fig.build_state(_tree(tmp_path / "1", None, xclbin=True), "h") == "stale"
    assert fig.build_state(_tree(tmp_path / "2", "other", xclbin=True), "h") == "stale"
    assert fig.build_state(_tree(tmp_path / "3", "h", xclbin=True), "h") == "built"
    assert fig.build_state(_tree(tmp_path / "4", "h", dcp=True), "h") == "interrupted"
    assert fig.build_state(_tree(tmp_path / "5", "h"), "h") == "absent"
    # must-fail: synthesis interrupted before implementation began read as
    # absent, and a plain make would have deleted its runs
    synth = _tree(tmp_path / "6", "h")
    _mark(synth, "my_rm_synth_1", "vivado", end=False)
    assert fig.build_state(synth, "h") == "interrupted"


def _mark(bdir, run, step, end=True):
    d = os.path.join(bdir, fig.PRJ_RUNS, run)
    os.makedirs(d, exist_ok=True)
    for edge in ("begin", "end") if end else ("begin",):
        open(os.path.join(d, ".%s.%s.rst" % (step, edge)), "w").close()


def test_a_build_resumes_after_its_last_finished_step(tmp_path):
    bdir = _tree(tmp_path, "h")
    assert fig.resume_step(bdir) is None
    _mark(bdir, "ulp_auto_cc_0_synth_1", "vivado", end=False)
    assert fig.resume_step(bdir) == "vpl.synth"
    _mark(bdir, "impl_1", "vivado", end=False)
    assert fig.resume_step(bdir) == "vpl.impl"
    for step, resume in reversed(fig.IMPL_RESUME):
        _mark(bdir, "impl_1", step)
        assert fig.resume_step(bdir) == resume
    # a step that began and never ended runs again
    _mark(bdir, "impl_1", "post_route_phys_opt_design", end=False)
    assert fig.resume_step(bdir) == "vpl.impl.route_design"
    assert {r for _, r in fig.IMPL_RESUME} <= set(fig.RESUME_STEPS)


class _Make:
    """A make the deadline's SIGINT interrupts: its first wait raises."""
    seen = []

    def __init__(self, argv, env=None, **kw):
        self.env, self.waits = env, 0
        _Make.seen.append(self)

    def wait(self, timeout=None):
        self.waits += 1
        if self.waits == 1:
            raise KeyboardInterrupt
        return 130


def test_the_next_run_resumes_an_interrupted_build(tmp_path, monkeypatch):
    tree = str(tmp_path)
    bdir = fig.build_dir(tree, IMAGE)
    os.makedirs(bdir)
    fig.write_stamp(bdir, "h", "abc", "r1")
    _mark(bdir, "impl_1", "opt_design")
    _mark(bdir, "impl_1", "place_design")
    runs = os.path.join(bdir, fig.PRJ_RUNS)
    for old in ("100", "200", "300.partial"):
        os.makedirs("%s.%s" % (runs, old))
    monkeypatch.setattr(fig.subprocess, "Popen", _Make)
    monkeypatch.setattr(fig.signal, "signal", lambda *a: None)
    # must-fail: an RTL change since the build began restarts nothing and
    # does not move the commit it reports
    monkeypatch.setattr(fig, "source_identity", lambda: ("new", "r2"))
    args = type("A", (), {"resume_from": None, "run_only": False})()
    error, _, resumed = fig.build(tree, IMAGE, "h", args)
    assert resumed == "vpl.impl.phys_opt_design"
    assert fig.read_stamp(bdir) == {"config": "h", "sha": "abc", "rtl": "r1"}
    make = _Make.seen[-1]
    assert make.env["VPP_FLAGS"] == "--from_step vpl.impl.phys_opt_design"
    # the interrupt waits for the tools, never kills make
    assert make.waits == 2
    assert error == "the image build was interrupted; the next run resumes it from " \
        "vpl.impl.phys_opt_design"
    # its runs copied aside before the resume, the newest copy only
    copies = [n for n in os.listdir(os.path.dirname(runs)) if n.startswith("prj.runs.")]
    assert len(copies) == 1 and copies[0][len("prj.runs."):].isdigit()
    assert os.path.exists(os.path.join(os.path.dirname(runs), copies[0], "impl_1",
                                       ".place_design.end.rst"))


def test_a_new_build_stamps_the_commit_it_starts_from(tmp_path, monkeypatch):
    tree = str(tmp_path)
    monkeypatch.setattr(fig, "source_identity", lambda: ("abc", "r1"))
    monkeypatch.setattr(fig.subprocess, "Popen", lambda *a, **kw: type(
        "P", (), {"wait": lambda self, timeout=None: 2})())
    args = type("A", (), {"resume_from": None, "run_only": False})()
    error, _, resumed = fig.build(tree, IMAGE, "h", args)
    assert "build failed" in error and resumed is None
    assert fig.read_stamp(fig.build_dir(tree, IMAGE)) == {"config": "h", "sha": "abc", "rtl": "r1"}


def test_the_source_identity_names_the_commit_and_its_rtl():
    sha, rtl = fig.source_identity()
    assert len(sha) == 40 and len(rtl.split("-")[0]) == 16


def test_a_copy_aside_keeps_one_restore_point(tmp_path):
    runs = tmp_path / "prj.runs"
    (runs / "impl_1").mkdir(parents=True)
    first = fig.copy_runs_aside(str(runs))
    os.rename(first, str(runs) + ".1")
    second = fig.copy_runs_aside(str(runs))
    assert sorted(os.listdir(tmp_path)) == sorted(["prj.runs", os.path.basename(second)])


def test_the_gate_never_restarts_or_deletes_a_build():
    assert fig.build_error("built", None, False, "d") == ""
    assert fig.build_error("absent", None, False, "d") == ""
    assert "--run-only" in fig.build_error("absent", None, True, "d")
    assert "never deletes" in fig.build_error("stale", None, False, "d")
    assert "--resume-from" in fig.build_error("interrupted", None, False, "d")
    assert fig.build_error("interrupted", "vpl.impl.route_design", False, "d") == ""
    assert "needs an interrupted build" in fig.build_error("absent", "vpl.impl", False, "d")


def test_a_resume_passes_from_step_and_holds_the_clock():
    env = fig.build_env(IMAGE, "vpl.impl.place_design")
    assert env["VPP_FLAGS"] == "--from_step vpl.impl.place_design"
    assert env["FREQ_SCALING"] == "0" and env["KERNEL_FREQ"] == "300"
    assert env["PREFIX"] == "fpga_image_u55c" and env["TARGET"] == "hw"
    assert "VPP_FLAGS" not in fig.build_env(IMAGE, None)


def test_parse_run():
    ok = "PERF: core0: instrs=1, cycles=2\nPERF: instrs=10, cycles=20, IPC=0.5\nPASSED!\n"
    assert fig.parse_run(0, ok) == {"passed": True, "error": "", "instrs": 10, "cycles": 20}
    assert not fig.parse_run(1, ok)["passed"]
    r = fig.parse_run(0, "PASSED!\n")
    assert not r["passed"] and "no PERF summary" in r["error"]


def _entry(cycles=100, **kw):
    e = {"config_hash": "h", "built_sha": "abc", "rtl_hash": "r1", "error": "", "clock_check": [],
         "workloads": [{"id": "vecadd", "hash": "w", "passed": True, "cycles": cycles,
                        "instrs": 1}]}
    e.update(kw)
    return e


BASE = {"config_hash": "h", "workloads": {"vecadd": {"hash": "w", "cycles": 100}}}


def test_verdicts():
    assert fig.judge(_entry(error="boom"), BASE, 0.05)[0] == "BUILD-FAIL"
    assert fig.judge(_entry(clock_check=["WNS -0.1"]), BASE, 0.05)[0] == "TIMING"
    failed = _entry()
    failed["workloads"][0].update(passed=False, error="exit 1")
    assert fig.judge(failed, BASE, 0.05)[0] == "RUN-FAIL"
    assert fig.judge(_entry(), None, 0.05)[0] == "NO-BASELINE"
    assert fig.judge(_entry(), dict(BASE, config_hash="x"), 0.05)[0] == "STALE"
    assert fig.judge(_entry(104), BASE, 0.05) == ("PASS", [])
    assert fig.judge(_entry(110), BASE, 0.05)[0] == "FAIL"
    assert fig.judge(_entry(90), BASE, 0.05)[0] == "IMPROVED"
    moved = {"config_hash": "h", "workloads": {"vecadd": {"hash": "other", "cycles": 100}}}
    assert fig.judge(_entry(), moved, 0.05)[0] == "FAIL"


def test_exit_codes_follow_the_verdict():
    assert "IMPROVED" not in fig.FAILING and "NO-BASELINE" not in fig.FAILING
    assert {"TIMING", "RUN-FAIL", "FAIL", "STALE"} == set(fig.FAILING)


def test_save_records_only_a_measured_image(tmp_path, monkeypatch):
    entry = _entry(verdict="PASS", configs="-DA", timing=[0.1, 0.02])
    fig.save_baseline(str(tmp_path), IMAGE, entry)
    data = json.loads((tmp_path / fig.BASELINES / "u55c.json").read_text())
    assert data["config_hash"] == "h" and data["workloads"]["vecadd"]["cycles"] == 100
    # recorded against the commit the build started from
    assert data["sha"] == "abc" and data["rtl_hash"] == "r1"
    assert fig.judge(_entry(), data, 0.05) == ("PASS", [])
    with pytest.raises(SystemExit):
        fig.save_baseline(str(tmp_path), IMAGE, _entry(verdict="TIMING"))


def test_card_busy_skips_this_gate(monkeypatch):
    lines = {"blackbox.sh --driver=xrt": "11 bash ci/blackbox.sh --driver=xrt --app=x\n",
             "fpga_image_gate": "22 python3 ci/fpga_image_gate.py\n"}

    def fake(argv, **kw):
        return subprocess.CompletedProcess(argv, 0, lines[argv[-1]], "")

    monkeypatch.setattr(fig.subprocess, "run", fake)
    assert fig.card_busy(own={22}) == ["11 bash ci/blackbox.sh --driver=xrt --app=x"]
    assert len(fig.card_busy(own={1})) == 2


def test_profile_mode_is_a_placeholder_that_errors():
    with pytest.raises(SystemExit) as exc:
        fig.main(["--profile-mode", "h100"])
    assert "profile mode is off" in str(exc.value)


def test_render():
    report = {"platform": "p", "image": {"profile": "u55c", "verdict": "PASS",
                                         "timing": [0.1, 0.02], "time_s": 120,
                                         "reasons": [], "workloads": [
                                             {"id": "vecadd", "cycles": 5, "instrs": 3}]}}
    text = fig.render(report)
    assert "| PASS | 0.100 / 0.020 | 2m |" in text and "| vecadd | 5 | 3 |" in text
    assert "image built from an unrecorded commit" in text
    report["image"].update(built_sha="abc", head_sha="def", resumed_at="vpl.impl.route_design")
    assert "image built from abc, resumed at vpl.impl.route_design (master at def)" in fig.render(report)


def test_a_refusal_is_not_a_verdict():
    # exit 1 is a gate verdict, which the workflow records; a refusal is 2
    assert fig.run(["--profile-mode", "h100"]) == fig.EXIT_BUILD
