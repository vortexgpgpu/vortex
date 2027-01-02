#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""hw/scripts/gen_platform.py's make fragment: the CONFIGS a flow builds with.

  python3 -m pytest ci/test_gen_platform.py

The card's memory shape is the default, and a configuration that sets its own
keeps it: the fragment never adds a second value of a macro CONFIGS already
sets, whether CONFIGS comes from the Makefile (a profile) or the command line.
"""

import os
import shutil
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(REPO, "hw", "scripts", "gen_platform.py")
BANKS = "VX_CFG_PLATFORM_MEMORY_NUM_BANKS"
ADDR = "VX_CFG_PLATFORM_MEMORY_ADDR_WIDTH"

pytestmark = pytest.mark.skipif(shutil.which("make") is None, reason="needs make")


def configs(tmp_path, makefile_configs="", cmdline_configs=None):
    """The u55c's fragment included after `makefile_configs`; CONFIGS as make sees it."""
    frag = tmp_path / "platform.mk"
    subprocess.run([sys.executable, GEN, "--flow=xrt", "--card=u55c", "--emit=mk",
                    "-o", str(frag)], check=True)
    mk = tmp_path / "Makefile"
    mk.write_text(f"CONFIGS := {makefile_configs}\ninclude {frag}\n"
                  "all:\n\t@echo $(CONFIGS)\n")
    cmd = ["make", "-s", "-f", str(mk)]
    if cmdline_configs is not None:
        cmd.append(f"CONFIGS={cmdline_configs}")
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return out.split()


def values(flags, key):
    return [f.split("=", 1)[1] for f in flags if f.startswith(f"-D{key}=")]


def test_card_shape_is_the_default(tmp_path):
    flags = configs(tmp_path)
    assert values(flags, BANKS) == ["32"]
    assert values(flags, ADDR) == ["34"]


def test_profile_bank_count_is_kept(tmp_path):
    flags = configs(tmp_path, makefile_configs=f"-D{BANKS}=2")
    assert values(flags, BANKS) == ["2"]
    assert values(flags, ADDR) == ["34"]


def test_command_line_shape_is_kept(tmp_path):
    flags = configs(tmp_path, cmdline_configs=f"-D{BANKS}=4 -D{ADDR}=33")
    assert values(flags, BANKS) == ["4"]
    assert values(flags, ADDR) == ["33"]
