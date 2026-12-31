#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""hw/syn/yosys keeps the modport qualifiers of its preprocessed copies
(gen_sources.sh -K) under YOSYS_HIER=1 only. The beacon recipe reads the same
copies, and with -K CIRCT leaves llhd.sig ops in the whole-GPU tops
(gpu_full*, gpu_rtx5080: "CIRCT left LLHD ops").

  python3 -m pytest ../ci/test_yosys_gen_sources.py   # from build/

Run from a configured build directory (its hw/syn/yosys/Makefile includes the
tree's config.mk); `make -n` prints the recipe without running it."""

import os
import subprocess
import tempfile

import pytest

YOSYS_DIR = os.path.join("hw", "syn", "yosys")


def _gen_sources_cmd(*make_vars):
    if not os.path.isfile(os.path.join(YOSYS_DIR, "Makefile")):
        pytest.skip("run from a configured build directory")
    with tempfile.TemporaryDirectory() as tmp:
        out = subprocess.run(
            ["make", "-n", "-s", "-C", YOSYS_DIR, "gen-sources",
             "BUILD_DIR=" + os.path.join(tmp, "b"), "TOP_LEVEL_ENTITY=Vortex"] + list(make_vars),
            capture_output=True, text=True, check=True).stdout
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
