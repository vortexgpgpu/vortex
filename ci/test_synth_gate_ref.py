#!/usr/bin/env python3
"""--against-rev's reference tree (ci/synth_gate.py stage_reference): REV's
design, generators included, under this checkout's flow.

The RTL configure generates into the build tree is design: a change to its
generator (hw/scripts/geom_setup_gen.py), to the options configure runs it
with, to ci/gen_config.py or to a hardware profile must reach the reference
as REV had it, or the change is measured on both sides and the diff is empty.
The flow scripts (hw/scripts/ram_fold.py and the rest) stay this checkout's.

  python3 -m pytest ci/test_synth_gate_ref.py
"""

import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ci"))
import synth_gate  # noqa: E402

CONFIGURE = r'''#!/bin/bash
SOURCE_DIR="$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
mkdir -p hw/geom
python3 "$SOURCE_DIR/ci/gen_config.py" "$SOURCE_DIR/VX_config.toml" "$SOURCE_DIR/profiles/p.json" > hw/VX_config.vh
python3 "$SOURCE_DIR/hw/scripts/geom_setup_gen.py" @OPTS@ > hw/geom/VX_geom_prep.sv
'''
GEN = '''import sys
print("module VX_geom_prep; localparam STAGES = %d; // %s\\nendmodule"
      % (@STAGES@, " ".join(sys.argv[1:])))
'''
GEN_CONFIG = '''import sys
print("`define NUM_WARPS %s" % open(sys.argv[2]).read().strip())
'''
FLOW = "# ram_fold @V@\n"


def write(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if rel == "configure":
        path.chmod(0o755)


def git(root, *argv):
    return subprocess.run(["git", "-C", str(root)] + list(argv), check=True,
                          capture_output=True, text=True).stdout


def commit(root, msg):
    git(root, "add", "-A")
    git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", msg)
    return git(root, "rev-parse", "HEAD").strip()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    write(root, "configure", CONFIGURE.replace("@OPTS@", "--oreg"))
    write(root, "hw/scripts/geom_setup_gen.py", GEN.replace("@STAGES@", "4"))
    write(root, "hw/scripts/ram_fold.py", FLOW.replace("@V@", "1"))
    write(root, "ci/gen_config.py", GEN_CONFIG)
    write(root, "profiles/p.json", "16")
    write(root, "VX_config.toml", "[config]\n")
    write(root, "hw/rtl/VX_top.sv", "module VX_top; endmodule\n")
    rev = commit(root, "reference")
    return root, rev


def configured(src, build):
    """What `src`'s configure writes into a fresh build tree `build`."""
    build.mkdir()
    subprocess.run([str(src / "configure")], cwd=build, check=True)
    return {rel: (build / rel).read_text()
            for rel in ("hw/VX_config.vh", "hw/geom/VX_geom_prep.sv")}


@pytest.mark.parametrize("change", ["generator", "options", "profile", "gen_config"])
def test_generator_change_reaches_the_diff(repo, tmp_path, change):
    """A generator-only change: the reference configures REV's generated RTL,
    so it differs from the checkout's; on the old flow both were equal."""
    root, rev = repo
    if change == "generator":
        write(root, "hw/scripts/geom_setup_gen.py", GEN.replace("@STAGES@", "5"))
    elif change == "options":
        write(root, "configure", CONFIGURE.replace("@OPTS@", "--oreg --en-regs"))
    elif change == "profile":
        write(root, "profiles/p.json", "48")
    else:
        write(root, "ci/gen_config.py", GEN_CONFIG.replace("NUM_WARPS", "NW"))
    commit(root, change)
    src = tmp_path / "src"
    synth_gate.stage_reference(str(root), rev, str(src))
    ref = configured(src, tmp_path / "build_ref")
    head = configured(root, tmp_path / "build_head")
    assert ref != head, "the reference generated the checkout's RTL: " \
        "a %s-only change is invisible to --against-rev" % change
    reverted = tmp_path / "rev"
    git(root, "worktree", "add", "-q", "--detach", str(reverted), rev)
    assert ref == configured(reverted, tmp_path / "build_rev")


def test_flow_scripts_stay_the_checkouts(repo, tmp_path):
    """The flow is this checkout's on both sides, and the reference is reused
    across generator edits (they do not change what it measured) but not
    across flow edits."""
    root, rev = repo
    before = synth_gate.flow_fingerprint(str(root))
    write(root, "hw/scripts/geom_setup_gen.py", GEN.replace("@STAGES@", "5"))
    assert synth_gate.flow_fingerprint(str(root)) == before
    write(root, "hw/scripts/ram_fold.py", FLOW.replace("@V@", "2"))
    assert synth_gate.flow_fingerprint(str(root)) != before
    src = tmp_path / "src"
    synth_gate.stage_reference(str(root), rev, str(src))
    assert (src / "hw/scripts/ram_fold.py").read_text() == FLOW.replace("@V@", "2")
    assert (src / "hw/scripts/geom_setup_gen.py").read_text() == GEN.replace("@STAGES@", "4")


def test_a_gitfile_without_its_repository_counts_as_not_checked_out(repo, tmp_path):
    """A submodule whose .git points at a missing repository (third_party/
    restored over a checkout without submodules) counts at the commit HEAD
    pins, as one not checked out does: the digest and the reference stage."""
    root, rev = repo
    (root / "third_party/sub").mkdir(parents=True)
    git(root, "update-index", "--add", "--cacheinfo", "160000,%s,third_party/sub" % rev)
    rev = commit(root, "pin a submodule")
    absent = synth_gate.design_digest(str(root))
    write(root, "third_party/sub/.git", "gitdir: ../../.git/modules/third_party/sub\n")
    assert synth_gate.design_digest(str(root)) == absent
    src = tmp_path / "src"
    synth_gate.stage_reference(str(root), rev, str(src))
    assert not any((src / "third_party/sub").iterdir())


def under_ref_paths(rel):
    return any(rel == p or rel.startswith(p + "/") for p in synth_gate.REF_PATHS)


def test_every_generator_configure_runs_is_a_ref_path():
    """Each script this repo's configure runs, and each it names as a
    generator dependency, is taken from REV."""
    text = (ROOT / "configure").read_text()
    scripts = set(re.findall(r"\$SOURCE_DIR/([\w./-]+\.py)", text))
    # A dependency loop names its scripts from the source root, as configure
    # tests them ("$SOURCE_DIR/$dep").
    for loop in re.findall(r"for \w+ in ([^;]+); do", text):
        for name in loop.split():
            if name.endswith(".py"):
                scripts.add(name)
    assert "ci/gen_config.py" in scripts
    assert "hw/scripts/geom_setup_gen.py" in scripts
    for rel in sorted(scripts):
        assert (ROOT / rel).is_file(), rel
        assert under_ref_paths(rel), \
            "%s feeds the design but the reference takes this checkout's copy" % rel
    assert under_ref_paths("profiles/rtx5080.json")
    assert not under_ref_paths("hw/scripts/ram_fold.py")


def test_computed_top_resolves_in_each_tree(tmp_path):
    """A Yosys catalog top chosen by $(if $(wildcard ...)) (a renamed module)
    names the work directory the flow builds in, in this checkout and in an
    --against-rev reference that predates the rename."""
    for name, has_new in (("new", True), ("old", False)):
        home = tmp_path / name / "src"
        (home / "hw" / "rtl" / "geom").mkdir(parents=True)
        if has_new:
            (home / "hw" / "rtl" / "geom" / "VX_geom_pipe.sv").write_text("")
        dut = tmp_path / name / "build" / "hw" / "syn" / "yosys" / "dut"
        dut.mkdir(parents=True)
        (tmp_path / name / "build" / "config.mk").write_text(
            "VORTEX_HOME ?= %s\n" % home)
        (dut / "Makefile").write_text(
            "ROOT_DIR := $(realpath ../../../..)\ninclude $(ROOT_DIR)/config.mk\n"
            "include catalog.mk\n")
        (dut / "catalog.mk").write_text(
            "DUTS := geom raster\nraster_TOP := VX_raster_core_top\n"
            "geom_TOP = $(if $(wildcard $(VORTEX_HOME)/hw/rtl/geom/"
            "VX_geom_pipe.sv),VX_geom_pipe,VX_raster_geom)\n")
        tops = synth_gate.Yosys.tops(None, str(dut))
        assert tops == {"geom": "VX_geom_pipe" if has_new else "VX_raster_geom",
                        "raster": "VX_raster_core_top"}


# `logic_gate.py --configs -DVX_CFG_TCU_FEDP2K=0` built the RTL with FEDP2K on:
# the raw -D reached the HDL, and `ifdef VX_CFG_TCU_FEDP2K` read it as on. The
# flow's CONFIGS now carry an off boolean in the form `ifdef` reads right.
def test_an_off_boolean_in_configs_reaches_the_flow_as_off():
    assert synth_gate.merge(str(ROOT), None, "-DVX_CFG_TCU_FEDP2K=0 -DVX_CFG_NUM_THREADS=8") == "-DVX_CFG_NUM_THREADS=8"
    assert synth_gate.merge(str(ROOT), None, "-DVX_CFG_EXT_TCU_ENABLE=0") == "-DVX_CFG_EXT_TCU_DISABLE"


# A build whose profile turns FEDP2K on: the build's own layers are merged
# before the profile, so a dropped -DVX_CFG_TCU_FEDP2K=0 came back as the
# profile's =1 (logic_gate.py -b core --configs=-DVX_CFG_TCU_FEDP2K=0 built
# FEDP2K). The flag is refused instead.
def test_an_off_boolean_the_build_profile_turns_on_is_refused():
    prof = synth_gate.load_profile(str(ROOT), "fullgpu64", 64)
    with pytest.raises(ValueError, match="VX_CFG_TCU_FEDP2K"):
        synth_gate.merge(str(ROOT), None, "-DVX_CFG_TCU_FEDP2K=0", under=prof)
    with pytest.raises(ValueError, match="VX_CFG_TCU_FEDP2K"):
        synth_gate.merge(str(ROOT), prof, "-DVX_CFG_TCU_FEDP2K=0")
    assert synth_gate.merge(str(ROOT), None, "-DVX_CFG_EXT_TCU_ENABLE=0", under=prof) == "-DVX_CFG_EXT_TCU_DISABLE"


# --configs is laid over every catalog build: one whose profile turns FEDP2K
# on cannot take -DVX_CFG_TCU_FEDP2K=0 and stops the run only when selected,
# so the gate still builds tcu_fedp (no profile) with FEDP2K off.
def test_configs_an_unselected_build_cannot_take_do_not_stop_the_run():
    def show(build):
        return subprocess.run([sys.executable, str(ROOT / "ci" / "logic_gate.py"), "--show-config", build,
                               "--configs=-DVX_CFG_TCU_FEDP2K=0"], capture_output=True, text=True, cwd=ROOT)
    fedp = show("tcu_fedp")
    assert fedp.returncode == 0, fedp.stderr
    assert "VX_CFG_TCU_FEDP2K" not in fedp.stdout.split("resolved:")[1]
    core = show("core")
    assert core.returncode != 0 and "build core" in core.stderr and "VX_CFG_TCU_FEDP2K" in core.stderr
