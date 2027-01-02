"""Unit tests for ci/fpga_image_gate.py: what it builds, when it refuses to
build, and its verdicts. Nothing here builds an image or touches the card."""

import glob
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fpga_image_gate as fig  # noqa: E402

FLAT = {"id": "flat", "profile": "u55c_gate", "flow": "xrt",
        "platform": "xilinx_u55c_gen3x16_xdma_3_202210_1", "clock_mhz": 300, "tolerance": 0.05}
FOLD = {"id": "fold", "profile": "fullgpu64", "configs": "-DVX_CFG_NUM_CORES=4 -DVX_CFG_TCU_FP8_DISABLE",
        "flow": "foldsim", "platform": "u55c", "clock_mhz": 250, "tolerance": 0.05}
DOC = {"images": [FOLD, FLAT], "workloads": [{"id": "vecadd", "app": "vecadd", "args": "-n16"}]}


def test_the_checked_in_spec_is_usable():
    images, workloads = fig.load_spec()
    assert {i["id"]: i["flow"] for i in images} == {"fold": "foldsim", "flat": "xrt"}
    assert all(i["run_timeout_s"] > 0 for i in images)
    # the kernel set covers the core, the tensor core and graphics
    assert {"vecadd", "sgemm_tcu_wg", "gfx_tex", "gfx_draw3d"} <= {w["id"] for w in workloads}


def test_spec_errors_name_each_problem():
    assert fig.spec_errors(DOC) == []
    assert fig.spec_errors(None) == ["no `images:` block"]
    bad = {"images": [dict(FLAT, profile="nosuch", extra=1), dict(FLAT, flow="quartus")],
           "workloads": [{"id": "a", "app": "x"}, {"id": "a", "app": "y", "argz": ""}]}
    errors = fig.spec_errors(bad)
    assert "image flat: unknown key 'extra'" in errors
    assert any("no profile 'nosuch'" in e for e in errors)
    assert "image flat: listed twice" in errors
    assert any("flow 'quartus'" in e for e in errors)
    assert "workload a: listed twice" in errors
    assert "workload a: unknown key 'argz'" in errors
    nofreq = {"images": [{k: v for k, v in FLAT.items() if k != "clock_mhz"}],
              "workloads": DOC["workloads"]}
    assert "image flat: missing 'clock_mhz'" in fig.spec_errors(nofreq)
    assert "no workloads" in fig.spec_errors({"images": [FLAT]})
    plan = lambda **kw: fig.spec_errors(dict(DOC, images=[dict(FLAT, **kw)]))
    assert plan(slr_floorplan=True) == []
    assert plan(slr_floorplan="yes") == ["image flat: slr_floorplan is true or false"]
    assert plan(slr_floorplan=True, flow="foldsim") == ["image flat: slr_floorplan needs the xrt flow"]


def test_a_workload_runs_on_the_images_it_names():
    workloads = [{"id": "a", "app": "a"}, {"id": "rt", "app": "rt", "images": ["fold"]}]
    assert [w["id"] for w in fig.image_workloads(workloads, FOLD)] == ["a", "rt"]
    assert [w["id"] for w in fig.image_workloads(workloads, FLAT)] == ["a"]
    bad = dict(DOC, workloads=[{"id": "rt", "app": "rt", "images": ["nosuch"]}])
    assert "workload rt: no image 'nosuch'" in fig.spec_errors(bad)
    # the checked-in spec keeps ray tracing on the image that has the RTU
    images, workloads = fig.load_spec()
    fold = [i for i in images if i["id"] == "fold"][0]
    assert "rt_raycast" in [w["id"] for w in fig.image_workloads(workloads, fold)]


def test_a_workloads_configs_build_on_top_of_its_images():
    sparse = {"id": "sp", "app": "sgemm_tcu", "configs": " -DSPARSE=1 "}
    assert fig.workload_configs(FOLD, sparse) == FOLD["configs"] + " -DSPARSE=1"
    assert fig.workload_configs({"configs": ""}, {"id": "a", "app": "a"}) == ""
    # a kernel variant is its own workload: its cycles are not the plain kernel's
    plain = dict(sparse, configs="")
    assert fig.workload_hash("h", sparse) != fig.workload_hash("h", plain)
    assert fig.workload_hash("h", plain) == fig.workload_hash("h", {"id": "sp", "app": "sgemm_tcu"})
    assert "workload sp: unknown key" not in " ".join(fig.spec_errors(dict(DOC, workloads=[sparse])))


def test_each_image_resolves_at_its_own_xlen():
    # each image is built at the width its profile models, as configure does
    images, _ = fig.load_spec()
    xlens = {i["id"]: fig.profile_xlen(i["profile"]) for i in images}
    assert xlens == {"fold": 64, "flat": 32}
    for image in images:
        flags = fig.resolved_configs(image["profile"], xlens[image["id"]], image["configs"]).split()
        # both images keep graphics and the tensor core in coverage
        for knob in ("EXT_TCU", "EXT_TEX", "EXT_RASTER", "EXT_OM"):
            assert "-DVX_CFG_%s_ENABLE" % knob in flags, (image["id"], knob)


def test_an_images_configs_win_over_its_profile():
    flags = fig.resolved_configs("fullgpu64", 64, FOLD["configs"]).split()
    assert "-DVX_CFG_NUM_CORES=4" in flags and "-DVX_CFG_NUM_CORES=16" not in flags
    assert "-DVX_CFG_TCU_FP8_DISABLE" in flags


def test_the_identity_moves_with_every_input_but_spacing():
    base = fig.config_hash(FLAT, "-DA -DB", 32, "v1")
    assert base == fig.config_hash(FLAT, " -DA   -DB ", 32, "v1")
    assert base != fig.config_hash(FLAT, "-DA", 32, "v1")
    assert base != fig.config_hash(dict(FLAT, clock_mhz=250), "-DA -DB", 32, "v1")
    assert base != fig.config_hash(dict(FLAT, flow="foldsim"), "-DA -DB", 32, "v1")
    assert base != fig.config_hash(FLAT, "-DA -DB", 64, "v1")
    assert base != fig.config_hash(FLAT, "-DA -DB", 32, "v2")
    # the floorplan builds another netlist; an image without one keeps its identity
    assert base != fig.config_hash(dict(FLAT, slr_floorplan=True), "-DA -DB", 32, "v1")
    assert base == fig.config_hash(dict(FLAT, slr_floorplan=False), "-DA -DB", 32, "v1")
    w = DOC["workloads"][0]
    assert fig.workload_hash(base, w) != fig.workload_hash(base, dict(w, args="-n32"))


def test_build_dir_is_each_flows_name(tmp_path):
    assert fig.build_dir(str(tmp_path), FLAT) == os.path.join(
        str(tmp_path), "hw", "syn", "xilinx", "xrt",
        "fpga_image_flat_xilinx_u55c_gen3x16_xdma_3_202210_1_hw")
    assert fig.build_dir(str(tmp_path), FOLD) == os.path.join(
        str(tmp_path), "hw", "syn", "foldsim", "fpga_image_fold_foldsim_u55c_hw")


def _tree(tmp_path, image, stamp=None, rtl="r1", xclbin=False, dcp=False, done=False):
    bdir = tmp_path / "b"
    bdir.mkdir(parents=True)
    flow = fig.FLOWS[image["flow"]]
    if stamp is not None:
        fig.write_stamp(str(bdir), stamp, "abc", rtl, "t1", "")
    if xclbin:
        (bdir / flow["image"]).parent.mkdir(parents=True, exist_ok=True)
        (bdir / flow["image"]).write_text("")
    if dcp:
        runs = bdir / flow["runs"]
        runs.mkdir(parents=True)
        (runs / "x_placed.dcp").write_text("")
    if done:
        (bdir / fig.DONE).write_text("1\n")
    return str(bdir)


def _mark(bdir, image, run, step, end=True):
    """Vivado's marker that a run's step began (and ended)."""
    path = os.path.join(bdir, os.path.dirname(fig.FLOWS[image["flow"]]["runs"]), run)
    os.makedirs(path, exist_ok=True)
    for kind in ("begin", "end") if end else ("begin",):
        open(os.path.join(path, ".%s.%s.rst" % (step, kind)), "w").close()


def _gate(bdir, sha="abc"):
    with open(os.path.join(bdir, fig.GATED), "w") as fh:
        fh.write(sha + "\n")
    return bdir


@pytest.mark.parametrize("image", [FLAT, FOLD], ids=["flat", "fold"])
def test_build_state(tmp_path, image):
    state = lambda n, **kw: fig.build_state(_tree(tmp_path / n, image, **kw), image, "h", "r1", "t1")
    assert fig.build_state(str(tmp_path / "none"), image, "h", "r1") == "absent"
    assert state("1", stamp="h", xclbin=True, done=True) == "built"
    # must-fail: a gated image of other RTL or tools is not reused
    old = _gate(_tree(tmp_path / "1r", image, stamp="h", rtl="r0", xclbin=True, done=True))
    assert fig.build_state(old, image, "h", "r1", "t1") == "outdated"
    assert fig.build_state(old, image, "h", "r0", "t2") == "outdated"
    # one whose workloads never ran runs them at its own commit first
    ungated = _tree(tmp_path / "1u", image, stamp="h", rtl="r0", xclbin=True, done=True)
    assert fig.build_state(ungated, image, "h", "r1", "t1") == "built"
    # an unfinished build resumes whatever RTL or tools landed since it began
    assert state("2", stamp="h", dcp=True) == "interrupted"
    assert state("2r", stamp="h", rtl="r0", dcp=True) == "interrupted"
    assert state("3", stamp="other", dcp=True) == "foreign"
    assert state("4", dcp=True) == "foreign"
    # must-fail: a failed build that kept its checkpoints resumes, even marked DONE
    assert state("6", stamp="h", dcp=True, done=True) == "interrupted"
    # nothing to resume: another configuration's image, a failed build without
    # checkpoints, an early stop
    assert state("5", stamp="other", xclbin=True, done=True) == "stale"
    assert state("6n", stamp="h", done=True) == "stale"
    assert state("7", stamp="h") == "stale"


def test_the_build_identity_leaves_out_the_toolchain():
    # a new toolchain changes the baseline's identity, not the build tree's:
    # an unfinished build still resumes after a VERSION bump
    assert fig.build_hash(FLAT, "-DA", 32) != fig.build_hash(FLAT, "-DB", 32)
    assert fig.config_hash(FLAT, "-DA", 32, "v1") != fig.config_hash(FLAT, "-DA", 32, "v2")


@pytest.mark.parametrize("image", [FLAT, FOLD], ids=["flat", "fold"])
def test_a_build_resumes_after_its_last_finished_step(tmp_path, image):
    bdir = _tree(tmp_path, image, "h")
    assert fig.resume_step(bdir, image) is None
    _mark(bdir, image, "ulp_auto_cc_0_synth_1", "vivado", end=False)
    assert fig.resume_step(bdir, image) == "vpl.synth"
    _mark(bdir, image, "impl_1", "vivado", end=False)
    assert fig.resume_step(bdir, image) == "vpl.impl"
    for step, resume in reversed(fig.IMPL_RESUME):
        _mark(bdir, image, "impl_1", step)
        assert fig.resume_step(bdir, image) == resume
    # a step that began and never ended runs again
    _mark(bdir, image, "impl_1", "post_route_phys_opt_design", end=False)
    assert fig.resume_step(bdir, image) == "vpl.impl.route_design"
    assert {r for _, r in fig.IMPL_RESUME} <= set(fig.RESUME_STEPS)
    assert fig.build_state(bdir, image, "h", "r1") == "interrupted"


def test_the_gate_never_restarts_or_deletes_checkpoints():
    assert fig.build_error("built", None, False, "d") == ""
    assert fig.build_error("absent", None, False, "d") == ""
    assert fig.build_error("stale", None, False, "d") == ""
    assert fig.build_error("outdated", None, False, "d") == ""
    assert "--run-only" in fig.build_error("absent", None, True, "d")
    # --run-only runs the image there is, of any RTL
    assert fig.build_error("outdated", None, True, "d") == ""
    assert "never deletes" in fig.build_error("foreign", None, False, "d")
    assert "--resume" in fig.build_error("interrupted", None, False, "d")
    assert fig.build_error("interrupted", "vpl.impl.route_design", False, "d") == ""
    assert "needs an interrupted build" in fig.build_error("absent", "vpl.impl", False, "d")


class _Proc:
    """A make that returns `rc` (None: still running; negative: killed by a signal)."""

    def __init__(self, argv=None, env=None, rc=0, **kw):
        self.argv, self.env, self.rc, self.returncode = argv, env, rc, None
        self.log_handle = open(os.devnull, "w")

    def poll(self):
        if self.rc is not None:
            self.returncode = self.rc
        return self.returncode

    def wait(self, timeout=None):
        if self.rc is None:
            raise subprocess.TimeoutExpired("make", timeout)
        self.returncode = self.rc
        return self.rc


@pytest.fixture
def sources(monkeypatch):
    """start_build without configure or clones: [(tree, src)] it configured from."""
    seen = []
    monkeypatch.setattr(fig, "configure_tree", lambda tree, profile, xlen, src=fig.ROOT:
                        seen.append((tree, src)))
    monkeypatch.setattr(fig, "pin_source", lambda tree, sha: tree + ".src@" + sha)
    monkeypatch.setattr(fig.subprocess, "Popen", lambda argv, **kw: _Proc(argv, **kw))
    return seen


def _built(tree, image, rtl, sha="old"):
    """A finished image of configuration h at `rtl`, as a night finds it."""
    bdir = fig.build_dir(tree, image)
    os.makedirs(os.path.join(bdir, os.path.dirname(fig.FLOWS[image["flow"]]["image"])))
    open(os.path.join(bdir, fig.FLOWS[image["flow"]]["image"]), "w").close()
    fig.write_stamp(bdir, "h", sha, rtl, "t1", tree + ".src@" + sha)
    with open(os.path.join(bdir, fig.DONE), "w") as fh:
        fh.write("0\n")
    return bdir


@pytest.mark.parametrize("image", [FLAT, FOLD], ids=["flat", "fold"])
def test_a_completed_image_is_built_again_on_new_rtl(tmp_path, sources, image):
    tree = str(tmp_path)
    bdir = _gate(_built(tree, image, "r1"), "old")
    # the same RTL: the image is reused, nothing starts
    error, _, proc, _ = fig.start_build(tree, image, 32, "h", ("new", "r1", "t1"), None, False)
    assert error == "" and proc is None
    # must-fail: new RTL at HEAD moves the finished tree aside (the one kept) and
    # starts a fresh build of HEAD's pinned source, stamped with HEAD
    error, _, proc, resumed = fig.start_build(tree, image, 32, "h", ("new", "r2", "t1"), None, False)
    assert error == "" and proc is not None and resumed is None
    assert "VPP_FLAGS" not in proc.env
    assert fig.read_stamp(bdir) == {"config": "h", "sha": "new", "rtl": "r2", "tool": "t1",
                                    "src": tree + ".src@new"}
    assert sources[-1] == (tree, tree + ".src@new")
    assert not os.path.exists(os.path.join(bdir, fig.DONE))
    prev = bdir + fig.PREVIOUS
    assert fig.read_stamp(prev)["sha"] == "old"
    # a later change keeps one previous tree, the newest
    with open(os.path.join(bdir, fig.DONE), "w") as fh:
        fh.write("0\n")
    xclbin = os.path.join(bdir, fig.FLOWS[image["flow"]]["image"])
    os.makedirs(os.path.dirname(xclbin))
    open(xclbin, "w").close()
    _gate(bdir, "new")
    fig.start_build(tree, image, 32, "h", ("newer", "r3", "t1"), None, False)
    assert fig.read_stamp(prev)["sha"] == "new"
    assert not os.path.exists(prev + fig.PREVIOUS)


def test_an_image_with_no_verdict_runs_before_new_rtl_replaces_it(tmp_path, sources):
    tree = str(tmp_path)
    bdir = _built(tree, FLAT, "r1")
    os.makedirs(tree + ".src@old")
    error, _, proc, _ = fig.start_build(tree, FLAT, 32, "h", ("new", "r2", "t1"), None, False)
    # reused at its own commit, configured from the source it was built from
    assert error == "" and proc is None and not os.path.exists(bdir + fig.PREVIOUS)
    assert sources[-1] == (tree, tree + ".src@old")


def test_the_next_run_resumes_an_interrupted_build(tmp_path, sources):
    tree = str(tmp_path)
    bdir = fig.build_dir(tree, FOLD)
    os.makedirs(bdir)
    fig.write_stamp(bdir, "h", "abc", "r1", "t1", tree + ".src@abc")
    os.makedirs(tree + ".src@abc")
    _mark(bdir, FOLD, "impl_1", "opt_design")
    _mark(bdir, FOLD, "impl_1", "place_design")
    runs = os.path.dirname(os.path.join(bdir, fig.FLOWS["foldsim"]["runs"]))
    for old in ("100", "200", "300.partial"):
        os.makedirs("%s.%s" % (runs, old))
    # must-fail: an RTL change since the build began restarts nothing, moves
    # neither the commit it reports nor the source it reads
    error, _, proc, resumed = fig.start_build(tree, FOLD, 64, "h", ("new", "r2", "t2"), None, False)
    assert error == "" and resumed == "vpl.impl.phys_opt_design"
    assert proc.env["VPP_FLAGS"] == "--from_step vpl.impl.phys_opt_design"
    assert fig.read_stamp(bdir)["sha"] == "abc" and fig.read_stamp(bdir)["rtl"] == "r1"
    assert sources[-1] == (tree, tree + ".src@abc")
    assert not os.path.exists(bdir + fig.PREVIOUS)
    # its runs copied aside before the resume, the newest copy only
    copies = [n for n in os.listdir(os.path.dirname(runs)) if n.startswith("prj.runs.")]
    assert len(copies) == 1 and copies[0][len("prj.runs."):].isdigit()
    # an unfinished build of another configuration is refused, and left in place
    error, _, proc, _ = fig.start_build(tree, FOLD, 64, "other", ("new", "r2", "t2"), None, False)
    assert "never deletes" in error and proc is None and os.path.isdir(runs)


def test_a_build_of_local_rtl_edits_reads_this_checkout(tmp_path, sources):
    fig.start_build(str(tmp_path), FLAT, 32, "h", ("abc", "r1-dirty", "t1"), None, False)
    assert sources[-1] == (str(tmp_path), fig.ROOT)


def test_an_interrupt_waits_for_the_tools_and_leaves_them_resumable(tmp_path, monkeypatch):
    monkeypatch.setattr(fig.signal, "signal", lambda *a: None)
    monkeypatch.setattr(fig, "STOP_WAIT_S", 0)
    bdir = fig.build_dir(str(tmp_path / "t1"), FLAT)
    os.makedirs(bdir)
    _mark(bdir, FLAT, "impl_1", "place_design")
    done = _built(str(tmp_path / "t2"), FOLD, "r1")
    os.remove(os.path.join(done, fig.DONE))
    failed = fig.build_dir(str(tmp_path / "t3"), FOLD)
    os.makedirs(failed)
    _mark(failed, FOLD, "impl_1", "place_design")
    kept = fig.build_dir(str(tmp_path / "t4"), FOLD)
    os.makedirs(kept)
    _mark(kept, FOLD, "impl_1", "place_design")
    open(os.path.join(kept, fig.FLOWS["foldsim"]["runs"], "x_placed.dcp"), "w").close()
    errors = fig.stop_builds([(FLAT, bdir, "l1", _Proc(rc=-2)),
                              (FOLD, done, "l2", _Proc(rc=0)),
                              (dict(FOLD, id="f3"), failed, "l3", _Proc(rc=1)),
                              (dict(FOLD, id="f4"), kept, "l4", _Proc(rc=1))])
    # killed by the signal: no DONE, resumable
    assert errors["flat"] == "the image build was interrupted; the next run resumes it from " \
        "vpl.impl.phys_opt_design"
    assert not os.path.exists(os.path.join(bdir, fig.DONE))
    # one that had returned on its own is finished: an image owing its
    # workloads, or a failure that stands rather than resuming every night
    assert errors["fold"] == "" and os.path.exists(os.path.join(done, fig.DONE))
    assert "build failed (exit 1)" in errors["f3"] and os.path.exists(os.path.join(failed, fig.DONE))
    # one that failed with checkpoints stays resumable from its last finished step
    assert errors["f4"].endswith("the next run resumes it from vpl.impl.phys_opt_design")
    assert not os.path.exists(os.path.join(kept, fig.DONE))


def _failing(tmp_path, image):
    """An interrupted build of configuration h whose placed checkpoint is kept."""
    tree = str(tmp_path)
    bdir = fig.build_dir(tree, image)
    os.makedirs(bdir)
    fig.write_stamp(bdir, "h", "abc", "r1", "t1", tree + ".src@abc")
    os.makedirs(tree + ".src@abc")
    _mark(bdir, image, "impl_1", "opt_design")
    _mark(bdir, image, "impl_1", "place_design")
    open(os.path.join(bdir, fig.FLOWS[image["flow"]]["runs"], "x_placed.dcp"), "w").close()
    return tree, bdir


@pytest.mark.parametrize("image", [FLAT, FOLD], ids=["flat", "fold"])
def test_a_build_failing_with_checkpoints_resumes_up_to_the_cap(tmp_path, sources, monkeypatch,
                                                              image):
    nights = iter(range(1000, 2000, 100))
    monkeypatch.setattr(fig.time, "time", lambda: next(nights))  # one resume a night
    tree, bdir = _failing(tmp_path, image)
    runs = os.path.dirname(os.path.join(bdir, fig.FLOWS[image["flow"]]["runs"]))
    # must-fail: each failure that keeps its checkpoints is resumed by the next
    # run from the step after the last one finished, never built from scratch
    for _ in range(fig.MAX_FAILED_RESUMES):
        error, log, proc, resumed = fig.start_build(tree, image, 32, "h", ("new", "r2", "t1"),
                                                    None, False)
        assert error == "" and resumed == "vpl.impl.phys_opt_design"
        proc.rc = 1
        assert "the next run resumes it" in fig.finish_build(image, bdir, log, proc)
        assert fig.build_state(bdir, image, "h", "r2", "t1") == "interrupted"
    # past the cap the runs move to a dated directory beside the tree, kept,
    # and the failure stands: the tree is not resumed again
    error, log, proc, resumed = fig.start_build(tree, image, 32, "h", ("new", "r2", "t1"),
                                                None, False)
    proc.rc = 1
    error = fig.finish_build(image, bdir, log, proc)
    kept = glob.glob(bdir + ".failed.*")
    assert len(kept) == 1 and kept[0] in error and not os.path.exists(runs)
    assert os.path.exists(os.path.join(kept[0], "impl_1", "x_placed.dcp"))
    assert fig.build_state(bdir, image, "h", "r2", "t1") == "stale"


@pytest.mark.parametrize("image", [FLAT, FOLD], ids=["flat", "fold"])
def test_a_resume_failing_before_its_first_checkpoint_stays_resumable(tmp_path, sources, monkeypatch,
                                                                      image):
    monkeypatch.setattr(fig.time, "time", lambda: 1000)
    tree = str(tmp_path)
    bdir = fig.build_dir(tree, image)
    os.makedirs(bdir)
    fig.write_stamp(bdir, "h", "abc", "r1", "t1", tree + ".src@abc")
    os.makedirs(tree + ".src@abc")
    # a resume from opt_design re-ran init_design, which writes no checkpoint,
    # and failed in opt_design's pre-hook: the synthesis it reads is intact
    _mark(bdir, image, "impl_1", "init_design")
    error, log, proc, resumed = fig.start_build(tree, image, 32, "h", ("new", "r2", "t1"),
                                                "vpl.impl.opt_design", False)
    assert error == "" and resumed == "vpl.impl.opt_design"
    proc.rc = 1
    assert "the next run resumes it from vpl.impl.opt_design" in fig.finish_build(image, bdir, log, proc)
    assert fig.build_state(bdir, image, "h", "r2", "t1") == "interrupted"
    assert fig.resume_step(bdir, image) == "vpl.impl.opt_design"


@pytest.mark.parametrize("image", [FLAT, FOLD], ids=["flat", "fold"])
def test_a_build_the_floorplan_stopped_is_not_resumed(tmp_path, sources, monkeypatch, image):
    monkeypatch.setattr(fig.time, "time", lambda: 1000)
    tree = str(tmp_path)
    bdir = fig.build_dir(tree, image)
    os.makedirs(bdir)
    fig.write_stamp(bdir, "h", "abc", "r1", "t1", tree + ".src@abc")
    os.makedirs(tree + ".src@abc")
    # the same early stop as a resumable one, but the floorplan's verdict
    _mark(bdir, image, "impl_1", "init_design")
    impl = os.path.join(bdir, fig.FLOWS[image["flow"]]["runs"])
    with open(os.path.join(impl, fig.FLOORPLAN_VERDICT), "w") as fh:
        fh.write("INFEASIBLE — atom socket exceeds ceiling headroom on every SLR.\n")
    error, log, proc, resumed = fig.start_build(tree, image, 32, "h", ("new", "r2", "t1"),
                                                "vpl.impl.opt_design", False)
    assert error == "" and resumed == "vpl.impl.opt_design"
    proc.rc = 1
    error = fig.finish_build(image, bdir, log, proc)
    assert "the SLR floorplan stopped it" in error and "INFEASIBLE" in error
    assert "resumes" not in error
    assert os.path.exists(os.path.join(bdir, fig.DONE))
    assert fig.read_failures(bdir) == 0
    assert fig.build_state(bdir, image, "h", "r2", "t1") != "interrupted"


@pytest.mark.parametrize("image", [FLAT, FOLD], ids=["flat", "fold"])
def test_only_a_finished_image_is_deleted(tmp_path, sources, image):
    tree = str(tmp_path)
    bdir = fig.build_dir(tree, image)
    prev = bdir + fig.PREVIOUS
    # the previous tree holds a failed build: a new build moves it to a dated
    # directory rather than deleting it
    os.makedirs(os.path.join(prev, "_x"))
    open(os.path.join(prev, "_x", "x_synth.dcp"), "w").close()
    _gate(_built(tree, image, "r1"), "old")
    fig.start_build(tree, image, 32, "h", ("new", "r2", "t1"), None, False)
    kept = glob.glob(prev + ".2*")
    assert len(kept) == 1 and os.path.exists(os.path.join(kept[0], "_x", "x_synth.dcp"))
    assert fig.read_stamp(prev)["sha"] == "old"
    # a previous tree whose image finished is deleted
    open(os.path.join(bdir, fig.DONE), "w").close()
    os.makedirs(os.path.dirname(os.path.join(bdir, fig.FLOWS[image["flow"]]["image"])))
    open(os.path.join(bdir, fig.FLOWS[image["flow"]]["image"]), "w").close()
    _gate(bdir, "new")
    fig.start_build(tree, image, 32, "h", ("newer", "r3", "t1"), None, False)
    assert fig.read_stamp(prev)["sha"] == "new" and glob.glob(prev + ".2*") == kept


def test_builds_finish_in_the_order_they_return(tmp_path, monkeypatch):
    monkeypatch.setattr(fig.time, "sleep", lambda s: None)
    a = fig.build_dir(str(tmp_path / "a"), FOLD)
    b = fig.build_dir(str(tmp_path / "b"), FLAT)
    os.makedirs(a)
    os.makedirs(b)
    fold, flat = _Proc(rc=None), _Proc(rc=1)
    ticks = []

    def sleep(s):
        ticks.append(s)
        fold.rc = 0  # fold returns after flat has failed

    monkeypatch.setattr(fig.time, "sleep", sleep)
    errors, stopped = fig.wait_builds([(FOLD, a, "la", fold), (FLAT, b, "lb", flat)])
    assert not stopped and ticks and "build failed (exit 1)" in errors["flat"]
    assert os.path.exists(os.path.join(b, fig.DONE)) and os.path.exists(os.path.join(a, fig.DONE))


def test_pending_names_what_a_quiet_night_still_runs(tmp_path):
    root = str(tmp_path)
    assert fig.pending(root, [FLAT, FOLD]) == []
    bdir = fig.build_dir(os.path.join(root, "flat"), FLAT)
    os.makedirs(bdir)
    _mark(bdir, FLAT, "impl_1", "route_design")
    built = _built(os.path.join(root, "fold"), FOLD, "r1")
    assert fig.pending(root, [FLAT, FOLD]) == [
        ("flat", "an interrupted build, resumes from vpl.impl.route_design"),
        ("fold", "a built image with no verdict")]
    # the verdict of the image's own commit clears it; a failed build is not pending
    _gate(built, "old")
    with open(os.path.join(bdir, fig.DONE), "w") as fh:
        fh.write("2\n")
    assert fig.pending(root, [FLAT, FOLD]) == []


def test_the_rtl_identity_leaves_out_what_reaches_neither_image():
    sha, rtl, _ = fig.source_identity([FLAT])
    assert len(sha) == 40 and len(rtl.split("-")[0]) == 16
    assert fig.rtl_input("hw/rtl/VX_gpu_pkg.sv") and fig.rtl_input("VX_config.toml")
    assert fig.rtl_input("hw/syn/xilinx/xrt/Makefile") and fig.rtl_input("hw/syn/foldsim/Makefile")
    assert not fig.rtl_input("hw/syn/yosys/synth.tcl") and not fig.rtl_input("hw/unittest/x/Makefile")
    assert not fig.rtl_input("hwx/a") and not fig.rtl_input("sim/simx/core.cpp")
    # the dispatcher reads the same RTL change
    with open(os.path.join(fig.ROOT, "ci", "fpga_gate_dispatch.sh")) as fh:
        script = fh.read()
    m = re.search(r"^NOT_INPUTS='\^hw/\(syn/\(yosys\|synopsys\)\|unittest\)/'$", script, re.M)
    assert m and set(fig.RTL_EXCLUDED) == {"hw/syn/yosys/", "hw/syn/synopsys/", "hw/unittest/"}


def test_an_uncommitted_configuration_edit_builds_the_checkout(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "hw").mkdir(parents=True)
    (repo / "ci").mkdir()
    (repo / "profiles").mkdir()
    (repo / "hw" / "a.sv").write_text("module a; endmodule\n")
    shutil.copy(os.path.join(fig.ROOT, "ci", "gen_config.py"), repo / "ci")
    for name, base in (("base", None), ("gate", "base"), ("other", None)):
        doc = {"name": name, "sources": "x"}
        if base:
            doc["extends"] = base
        (repo / "profiles" / (name + ".json")).write_text(json.dumps(doc))
    git = lambda *a: subprocess.run(["git", "-C", str(repo)] + list(a), check=True,
                                    capture_output=True)
    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    monkeypatch.setattr(fig, "ROOT", str(repo))
    monkeypatch.setattr(fig, "toolchain_rev", lambda: "t1")
    image = dict(FLAT, profile="gate")
    _, clean, _ = fig.source_identity([image])
    assert not clean.endswith("-dirty")
    # another image's profile is no input of this one
    (repo / "profiles" / "other.json").write_text("{}")
    assert fig.source_identity([image])[1] == clean
    # must-fail: an unstaged RTL edit listed first in the status is dirty too
    (repo / "hw" / "a.sv").write_text("module a; wire w; endmodule\n")
    assert fig.source_identity([image])[1] == clean + "-dirty"
    git("checkout", "-q", "--", "hw/a.sv")
    # must-fail: an edit to the profile it extends reaches the build only from
    # the checkout, so the tree counts as dirty (the RTL hash itself holds)
    (repo / "profiles" / "base.json").write_text(json.dumps({"name": "base", "sources": "y"}))
    assert fig.source_identity([image])[1] == clean + "-dirty"


def test_a_copy_aside_keeps_one_restore_point(tmp_path):
    runs = tmp_path / "prj.runs"
    (runs / "impl_1").mkdir(parents=True)
    first = fig.copy_runs_aside(str(runs))
    os.rename(first, str(runs) + ".1")
    second = fig.copy_runs_aside(str(runs))
    assert sorted(os.listdir(tmp_path)) == sorted(["prj.runs", os.path.basename(second)])


def test_the_gated_commit_is_the_oldest_build(monkeypatch):
    assert fig.gated_sha([{"built_sha": "a"}, {"built_sha": "a"}]) == "a"
    assert fig.gated_sha([{"built_sha": "", "head_sha": "h"}]) == "h"
    # must-fail: a reused image of HEAD's RTL stands for HEAD, so an edit that
    # moves no RTL does not dispatch the gate again every night
    assert fig.gated_sha([{"built_sha": "a", "head_sha": "h", "covers_head": True}]) == "h"
    seen = []
    monkeypatch.setattr(fig, "_git", lambda *a: seen.append(a) or "base")
    assert fig.gated_sha([{"built_sha": "b", "head_sha": "h"},
                          {"built_sha": "a", "head_sha": "h", "covers_head": True}]) == "base"
    assert seen == [("merge-base", "--octopus", "b", "h")]


def test_a_resume_passes_from_step_and_holds_the_clock(monkeypatch):
    env = fig.build_env(FLAT, 32, "vpl.impl.place_design")
    assert env["VPP_FLAGS"] == "--from_step vpl.impl.place_design"
    assert env["FREQ_SCALING"] == "0" and env["KERNEL_FREQ"] == "300"
    assert env["PREFIX"] == "fpga_image_flat" and env["TARGET"] == "hw" and env["XLEN"] == "32"
    assert "VPP_FLAGS" not in fig.build_env(FLAT, 32, None)
    # the floorplan reaches Vivado's pre-opt hook; nothing leaks in from the caller
    assert fig.build_env(dict(FLAT, slr_floorplan=True), 32, None)["USE_SLR_PBLOCKS"] == "1"
    monkeypatch.setenv("USE_SLR_PBLOCKS", "1")
    assert "USE_SLR_PBLOCKS" not in fig.build_env(FLAT, 32, None)
    monkeypatch.delenv("USE_SLR_PBLOCKS")
    fold = fig.build_env(FOLD, 64, "vpl.impl.route_design")
    assert fold["FOLDSIM_FREQ"] == "250" and fold["PLATFORM"] == "u55c"
    assert fold["VPP_FLAGS"] == "--from_step vpl.impl.route_design"
    # an image's configs reach its build as CONFIGS; one without has none
    assert fold["CONFIGS"] == FOLD["configs"]
    monkeypatch.setenv("CONFIGS", "-DLEAK")
    assert "CONFIGS" not in fig.build_env(FLAT, 32, None)


def test_parse_resume():
    assert fig.parse_resume(["fold=vpl.impl.route_design"], {"fold", "flat"}) == \
        {"fold": "vpl.impl.route_design"}
    with pytest.raises(SystemExit):
        fig.parse_resume(["nosuch=vpl.impl"], {"fold"})
    with pytest.raises(SystemExit):
        fig.parse_resume(["fold=vpl.bogus"], {"fold"})


def test_each_image_runs_through_its_driver(monkeypatch):
    seen = {}

    def fake(argv, **kw):
        seen[kw["env"]["FPGA_BIN_DIR"]] = argv
        seen[os.path.dirname(kw["env"]["FPGA_BIN_DIR"]) + "/env"] = kw["env"]
        return subprocess.CompletedProcess(argv, 0, "PERF: instrs=1, cycles=2, IPC=0.5\nPASSED\n", "")

    monkeypatch.setattr(fig.subprocess, "run", fake)
    w = {"id": "v", "app": "vecadd", "args": "-n16"}
    assert fig.run_workload("t", "/b1", FLAT, w, 10)["passed"]
    assert fig.run_workload("t", "/b2", FOLD, w, 10)["passed"]
    assert "--driver=xrt" in seen["/b1/bin"]
    # the workloads build at the image's configuration
    assert seen["/b2/env"].get("CONFIGS") == FOLD["configs"] and "CONFIGS" not in seen["/b1/env"]
    assert {"--driver=foldsim", "--target=hw"} <= set(seen["/b2/bin"])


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


def test_exit_codes_follow_the_verdicts():
    assert "IMPROVED" not in fig.FAILING and "NO-BASELINE" not in fig.FAILING
    assert {"TIMING", "RUN-FAIL", "FAIL", "STALE"} == set(fig.FAILING)
    v = lambda *vs: fig.exit_code([{"verdict": x} for x in vs])
    assert v("PASS", "NO-BASELINE") == fig.EXIT_PASS
    assert v("PASS", "TIMING") == fig.EXIT_FAIL
    # a build failure is retried by the next dispatch, whatever the other image says
    assert v("FAIL", "BUILD-FAIL") == fig.EXIT_BUILD


def test_save_records_only_a_measured_image(tmp_path):
    entry = _entry(verdict="PASS", configs="-DA", timing=[0.1, 0.02])
    fig.save_baseline(str(tmp_path), FLAT, entry)
    data = json.loads((tmp_path / fig.BASELINES / "flat.json").read_text())
    assert data["config_hash"] == "h" and data["workloads"]["vecadd"]["cycles"] == 100
    assert data["flow"] == "xrt" and data["sha"] == "abc" and data["rtl_hash"] == "r1"
    assert fig.judge(_entry(), data, 0.05) == ("PASS", [])
    with pytest.raises(SystemExit):
        fig.save_baseline(str(tmp_path), FLAT, _entry(verdict="TIMING"))


def test_card_busy_skips_this_gate(monkeypatch):
    lines = {"blackbox.sh --driver=xrt": "11 bash ci/blackbox.sh --driver=xrt --app=x\n",
             "blackbox.sh --driver=foldsim": "",
             "fpga_image_gate": "22 python3 ci/fpga_image_gate.py\n"}

    def fake(argv, **kw):
        return subprocess.CompletedProcess(argv, 0, lines[argv[-1]], "")

    monkeypatch.setattr(fig.subprocess, "run", fake)
    assert fig.card_busy(own={22}) == ["11 bash ci/blackbox.sh --driver=xrt --app=x"]
    assert len(fig.card_busy(own={1})) == 2


def test_render():
    report = {"images": [{"image": "flat", "flow": "xrt", "profile": "u55c_gate",
                          "verdict": "PASS", "timing": [0.1, 0.02], "time_s": 120,
                          "reasons": [], "workloads": [{"id": "vecadd", "cycles": 5, "instrs": 3}]}]}
    text = fig.render(report)
    assert "| flat | xrt | PASS | 0.100 / 0.020 | 2m |" in text and "| vecadd | 5 | 3 |" in text
    report["images"][0].update(built_sha="abc", head_sha="def", resumed_at="vpl.impl")
    assert "image built from abc, resumed at vpl.impl (master at def)" in fig.render(report)


def test_a_refusal_is_not_a_verdict():
    # exit 1 is a gate verdict, which the workflow records; a refusal is 2
    assert fig.run(["--image", "nosuch"]) == fig.EXIT_BUILD


@pytest.fixture
def night(tmp_path, monkeypatch):
    """main() with the builds, the card and the toolchain stubbed: each image
    finished at commit h1 of HEAD's RTL, unless a test says otherwise."""
    monkeypatch.setenv("XILINX_VITIS", "/x")
    monkeypatch.setattr(fig, "toolchain_rev", lambda: "t1")
    monkeypatch.setattr(fig, "card_busy", lambda: [])
    monkeypatch.setattr(fig, "source_identity", lambda images: ("h1", "r1", "t1"))
    monkeypatch.setattr(fig, "kernel_timing", lambda bdir, image: [0.1, 0.01])
    monkeypatch.setattr(fig, "clock_check", lambda bdir, image: [])
    monkeypatch.setattr(fig, "load_baseline", lambda root, image_id: None)
    monkeypatch.setattr(fig, "run_workload", lambda *a: {"passed": True, "error": "", "cycles": 5,
                                                          "instrs": 1})

    def start(tree, image, xlen, image_hash, source, resume_from, run_only):
        bdir = fig.build_dir(tree, image)
        os.makedirs(bdir, exist_ok=True)
        fig.write_stamp(bdir, image_hash, "h1", "r1", "t1", "")
        return "", bdir + ".log", None, None

    monkeypatch.setattr(fig, "start_build", start)
    return str(tmp_path)


def test_a_night_gates_each_image_it_ran(night, tmp_path):
    report = str(tmp_path / "r.json")
    assert fig.main(["--build-root", night, "--report", report]) == fig.EXIT_PASS
    entries = json.load(open(report))["images"]
    assert {e["verdict"] for e in entries} == {"NO-BASELINE"}
    assert all(e["covers_head"] for e in entries) and fig.gated_sha(entries) == "h1"
    assert fig.pending(night, fig.load_spec()[0]) == []
    for image in fig.load_spec()[0]:
        assert fig.gated(fig.build_dir(os.path.join(night, image["id"]), image))


def test_a_deadline_during_the_builds_gates_nothing(night, tmp_path, monkeypatch):
    # fold is cut off while building; flat had finished but its workloads
    # never ran, so it owes a verdict and is not marked gated
    monkeypatch.setattr(fig, "wait_builds", lambda running: (
        {"fold": "the image build was interrupted; the next run resumes it from vpl.impl"}, True))
    report = str(tmp_path / "r.json")
    assert fig.main(["--build-root", night, "--report", report]) == fig.EXIT_BUILD
    entries = {e["image"]: e for e in json.load(open(report))["images"]}
    assert entries["flat"]["verdict"] == "BUILD-FAIL" and "workloads" in entries["flat"]["error"]
    flat = [i for i in fig.load_spec()[0] if i["id"] == "flat"][0]
    assert not fig.gated(fig.build_dir(os.path.join(night, "flat"), flat))
