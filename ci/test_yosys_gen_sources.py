#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""hw/syn/yosys keeps the modport qualifiers of its preprocessed copies
(gen_sources.sh -K) for the unique-module elaboration only: YOSYS_HIER=1 and
`make estimate`, which chooses it. The beacon recipe reads the same copies,
and with -K CIRCT leaves llhd.sig ops in the whole-GPU tops (gpu_full*,
gpu_rtx5080: "CIRCT left LLHD ops").

  python3 -m pytest ../ci/test_yosys_gen_sources.py   # from build/

Run from a configured build directory (its hw/syn/yosys/Makefile includes the
tree's config.mk); `make -n` prints the recipe without running it."""

import os
import subprocess
import tempfile

import pytest

YOSYS_DIR = os.path.join("hw", "syn", "yosys")


def _make(*args):
    assert os.path.isfile(os.path.join(YOSYS_DIR, "Makefile")), "run from a configured build directory"
    return subprocess.run(["make", "-s", "-C", YOSYS_DIR, "TOP_LEVEL_ENTITY=Vortex"] + list(args),
                          capture_output=True, text=True, check=True).stdout


def _gen_sources_cmd(*make_vars, target="beacon"):
    """The gen_sources.sh command of `target`'s recipe on a fresh directory."""
    with tempfile.TemporaryDirectory() as tmp:
        out = _make("-n", target, "BUILD_DIR=" + os.path.join(tmp, "b"), *make_vars)
    lines = [ln for ln in out.splitlines() if "gen_sources.sh" in ln]
    assert len(lines) == 1, out
    return lines[0].split()


@pytest.mark.parametrize("make_vars", [(), ("YOSYS_HIER=0",)])
def test_flat_and_beacon_copies_drop_modports(make_vars):
    cmd = _gen_sources_cmd(*make_vars)
    assert "-K" not in cmd
    assert "-P" in cmd


def test_hier_copies_keep_modports():
    assert "-K" in _gen_sources_cmd("YOSYS_HIER=1")


@pytest.mark.parametrize("make_vars", [(), ("YOSYS_HIER=0",), ("YOSYS_HIER=1",)])
def test_estimate_copies_keep_modports(make_vars):
    """The estimate elaborates as YOSYS_HIER does, whatever YOSYS_HIER says:
    ci/synth_gate.py runs it to choose that flow."""
    assert "-K" in _gen_sources_cmd(*make_vars, target="estimate")


def test_flag_change_regenerates_the_copies():
    """The copies are keyed on their flags (gen_sources.stamp): a directory
    reused with another YOSYS_HIER regenerates them, the same flags do not."""
    with tempfile.TemporaryDirectory() as tmp:
        bdir = os.path.join(tmp, "b")
        stamp = os.path.join(bdir, "gen_sources.stamp")
        sources = os.path.join(bdir, "sources.txt")
        _make(stamp, "BUILD_DIR=" + bdir, "YOSYS_HIER=0")
        with open(sources, "w"):
            pass
        os.utime(stamp, (1, 1))
        _make(stamp, "BUILD_DIR=" + bdir, "YOSYS_HIER=0")
        assert os.path.getmtime(stamp) < os.path.getmtime(sources), "same flags rewrote the stamp"
        _make(stamp, "BUILD_DIR=" + bdir, "YOSYS_HIER=1")
        assert os.path.getmtime(stamp) > os.path.getmtime(sources), "a YOSYS_HIER change kept the stamp"
        with open(stamp) as fh:
            assert "-K" in fh.read().split()
