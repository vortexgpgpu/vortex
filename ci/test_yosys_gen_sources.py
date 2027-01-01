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
tree's config.mk). `make -n` prints a recipe without running it; the stamp
case runs the sources.txt recipe with a stub gen_sources.sh."""

import os
import subprocess
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth_gate  # noqa: E402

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


def test_estimate_runs_alone():
    """Its -K would reach the other goals' copies."""
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run(["make", "-s", "-n", "-C", YOSYS_DIR, "TOP_LEVEL_ENTITY=Vortex", "estimate", "beacon",
                            "BUILD_DIR=" + os.path.join(tmp, "b")], capture_output=True, text=True)
    assert r.returncode != 0 and "estimate runs alone" in r.stderr, r.stdout + r.stderr


_STUB = """#!/bin/sh
# gen_sources.sh stand-in: one copy in -C, the arguments in -O, one call counted.
for a in "$@"; do
  case "$a" in -C*) c="${a#-C}" ;; -O*) o="${a#-O}" ;; esac
done
mkdir -p "$c" && : > "$c/copy.sv" && echo "$*" > "$o" && echo call >> "$(dirname "$0")/calls"
"""


def test_flag_change_regenerates_the_copies():
    """The copies are keyed on their flags (gen_sources.stamp): a directory
    reused with another YOSYS_HIER clears and regenerates them, the same flags
    do not. The real sources.txt recipe runs, with a stub gen_sources.sh."""
    with tempfile.TemporaryDirectory() as tmp:
        sdir, bdir = os.path.join(tmp, "s"), os.path.join(tmp, "b")
        os.mkdir(sdir)
        with open(os.path.join(sdir, "gen_sources.sh"), "w") as fh:
            fh.write(_STUB)
        os.chmod(os.path.join(sdir, "gen_sources.sh"), 0o755)
        sources, marker = os.path.join(bdir, "sources.txt"), os.path.join(bdir, "src", "marker")

        def run(hier):
            _make(sources, "BUILD_DIR=" + bdir, "SCRIPT_DIR=" + sdir, "YOSYS_HIER=" + hier)
            with open(os.path.join(sdir, "calls")) as fh:
                calls = len(fh.read().split())
            with open(sources) as fh:
                return calls, "-K" in fh.read().split()

        assert run("0") == (1, False)
        assert run("0") == (1, False), "the same flags regenerated the copies"
        open(marker, "w").close()
        os.utime(sources, (1, 1))  # older than the rewritten stamp on any mtime resolution
        assert run("1") == (2, True), "a YOSYS_HIER change kept the copies"
        assert not os.path.exists(marker), "the copies were regenerated over the old ones"
        assert run("1") == (2, True), "the same flags regenerated the copies"


def test_beacon_asic_pins_yosys_hier_off():
    """BeaconAsic passes YOSYS_HIER=0, so an exported YOSYS_HIER=1 cannot give
    the beacon recipe -K."""
    argv = synth_gate.TOOLS["beacon_asic"]._make("d", {"dut": "x", "id": "x", "make_configs": ""}, "beacon")
    assert argv[-1] == "YOSYS_HIER=0", argv
