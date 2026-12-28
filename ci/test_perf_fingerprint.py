#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""The perf baselines' configuration fingerprint and the perf config check.

  python3 -m pytest ci/test_perf_fingerprint.py

Each case writes a VX_config.toml / VX_types.toml pair to a scratch root and
compares ci/sim_baseline.py's fingerprint before and after one edit: a change
with no effect on the build keeps it, a change in effect moves it. The last
cases run test_runner's perf checks on a stubbed baseline: a moved fingerprint
fails only when the run moved too.
"""

import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_report as gr  # noqa: E402
import sim_baseline as pb  # noqa: E402
import test_runner as tr  # noqa: E402
import testcase as tc  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIG = """\
[core]
# Warps per core.
VX_CFG_NUM_WARPS = 4
VX_CFG_NUM_THREADS = 4
VX_CFG_EXT_F_ENABLE = true
# A divider per this many FPU lanes.
VX_CFG_FDIV_PE_RATIO = 4

[ext]
VX_CFG_EXT_TEX_ENABLE = false
VX_CFG_TEX_QUEUE_SIZE = 4
VX_CFG_EXT_TEX_FMT_ENABLE = false
VX_CFG_TCU_MX_ENABLE = false
VX_CFG_TCU_MX_DEPTH = 2
VX_CFG_TCU_MX_FAST_ENABLE = false
VX_CFG_TCU_MX_FAST_LANES = 2
"""

TYPES = """\
[memmap]
VX_MEM_STACK_LOG2_SIZE = 14
VX_CSR_MPM_CYCLE = 0xB00
VX_DCR_BASE_STARTUP_ADDR0 = 0x001
"""


def fingerprint(tmp_path, configs="", config=CONFIG, types=TYPES, name="root"):
    root = tmp_path / name
    root.mkdir(exist_ok=True)
    (root / "VX_config.toml").write_text(config)
    (root / "VX_types.toml").write_text(types)
    return pb.config_fingerprint(configs, xlen=32, profile="", root=str(root))


def same(tmp_path, before, after):
    return fingerprint(tmp_path, **before, name="a") == fingerprint(tmp_path, **after, name="b")


def edited(old, new, text=CONFIG):
    assert old in text
    return text.replace(old, new)


# A change with no effect on the build keeps the fingerprint.

def test_new_feature_off(tmp_path):
    cfg = CONFIG + "VX_CFG_LNS_ENABLE = false\nVX_CFG_LNS_ANTILOG_BITS = 5\n"
    assert same(tmp_path, {}, {"config": cfg})


def test_removed_feature_that_was_off(tmp_path):
    cfg = edited("VX_CFG_EXT_TEX_ENABLE = false\nVX_CFG_TEX_QUEUE_SIZE = 4\n", "")
    cfg = edited("VX_CFG_EXT_TEX_FMT_ENABLE = false\n", "", cfg)
    assert same(tmp_path, {}, {"config": cfg})


def test_knob_of_a_feature_that_is_off(tmp_path):
    # VX_CFG_EXT_Y_ENABLE owns VX_CFG_Y_* as well as VX_CFG_EXT_Y_*.
    assert same(tmp_path, {}, {"config": edited("TEX_QUEUE_SIZE = 4", "TEX_QUEUE_SIZE = 8")})


def test_knob_of_a_nested_feature_whose_parent_is_off(tmp_path):
    on = {"configs": "-DVX_CFG_TCU_MX_FAST_ENABLE"}
    assert same(tmp_path, {}, on)
    assert same(tmp_path, on, {"configs": "-DVX_CFG_TCU_MX_FAST_ENABLE -DVX_CFG_TCU_MX_FAST_LANES=4"})


def test_part_of_knob_while_its_feature_is_off(tmp_path):
    part = CONFIG + '\n[[part_of]]\nVX_CFG_FDIV_PE_RATIO = "VX_CFG_EXT_F_ENABLE"\n'
    off = edited("EXT_F_ENABLE = true", "EXT_F_ENABLE = false", part)
    assert same(tmp_path, {"config": off},
                {"config": edited("FDIV_PE_RATIO = 4", "FDIV_PE_RATIO = 2", off)})


def test_comments_layout_and_order(tmp_path):
    cfg = edited("# Warps per core.\n", "# Warps in each core, reworded.\n\n")
    cfg = edited("VX_CFG_NUM_WARPS = 4\nVX_CFG_NUM_THREADS = 4\n",
                 "VX_CFG_NUM_THREADS = 4\nVX_CFG_NUM_WARPS = 4\n", cfg)
    assert same(tmp_path, {}, {"config": cfg})


def test_default_expression_with_the_same_value(tmp_path):
    cfg = edited("VX_CFG_NUM_THREADS = 4", 'VX_CFG_NUM_THREADS = "expr: $VX_CFG_NUM_WARPS"')
    assert same(tmp_path, {}, {"config": cfg})


def test_flag_order_and_a_flag_at_its_default(tmp_path):
    assert same(tmp_path, {"configs": "-DVX_CFG_NUM_WARPS=8 -DVX_CFG_NUM_THREADS=8"},
                {"configs": "-DVX_CFG_NUM_THREADS=8 -DVX_CFG_NUM_WARPS=8 -DVX_CFG_FDIV_PE_RATIO=4"})


def test_csr_and_dcr_numbers(tmp_path):
    types = TYPES.replace("0xB00", "0xB80").replace("0x001", "0x002")
    assert same(tmp_path, {}, {"types": types})


# A change in effect moves it.

def test_disable_flag_is_the_feature_off(tmp_path):
    assert same(tmp_path, {"configs": "-DVX_CFG_EXT_F_DISABLE"},
                {"config": edited("EXT_F_ENABLE = true", "EXT_F_ENABLE = false")})


def test_feature_switched_on(tmp_path):
    assert not same(tmp_path, {}, {"configs": "-DVX_CFG_EXT_TEX_ENABLE"})


def test_feature_switched_off(tmp_path):
    assert not same(tmp_path, {}, {"config": edited("EXT_F_ENABLE = true", "EXT_F_ENABLE = false")})


def test_knob_of_a_feature_that_is_on(tmp_path):
    assert not same(tmp_path, {"configs": "-DVX_CFG_EXT_TEX_ENABLE"},
                    {"configs": "-DVX_CFG_EXT_TEX_ENABLE -DVX_CFG_TEX_QUEUE_SIZE=8"})


def test_part_of_knob_while_its_feature_is_on(tmp_path):
    part = CONFIG + '\n[[part_of]]\nVX_CFG_FDIV_PE_RATIO = "VX_CFG_EXT_F_ENABLE"\n'
    assert not same(tmp_path, {"config": part},
                    {"config": edited("FDIV_PE_RATIO = 4", "FDIV_PE_RATIO = 2", part)})


def test_plain_knob(tmp_path):
    assert not same(tmp_path, {}, {"config": edited("NUM_WARPS = 4", "NUM_WARPS = 8")})


def test_new_plain_knob(tmp_path):
    # It may only name a constant the build already had; the cycle check decides.
    assert not same(tmp_path, {}, {"config": CONFIG + "VX_CFG_DISPATCH_CREDITS = 4\n"})


def test_memory_map(tmp_path):
    assert not same(tmp_path, {}, {"types": TYPES.replace("SIZE = 14", "SIZE = 15")})


def test_app_macro(tmp_path):
    assert not same(tmp_path, {"configs": "-DITYPE=fp16"}, {"configs": "-DITYPE=bf16"})


def test_real_config_feature_off_is_absent(tmp_path):
    """Master's own toml: clock gating is off by default, so deleting it is no change."""
    with open(os.path.join(REPO, "VX_config.toml")) as fh:
        config = fh.read()
    with open(os.path.join(REPO, "VX_types.toml")) as fh:
        types = fh.read()
    # The knob must stand alone, as a feature removed from the toml would: no
    # derived value reads it (deleting a TCU format, which the TFR latency
    # tiers read, leaves them undefined) and it owns no knobs (deleting
    # VX_CFG_VM_ENABLE alone would put the VM_* knobs it hides in effect).
    feature = "VX_CFG_CLOCK_GATING"
    assert not re.search(r"\$" + feature + r"_ENABLED?\b", config + types)
    assert re.findall(r"^" + feature + r"_\w+ *=", config, re.M) == [feature + "_ENABLE ="]
    lines = config.splitlines(keepends=True)
    i = next(n for n, ln in enumerate(lines) if ln.startswith(feature + "_ENABLE "))
    assert lines[i - 1].startswith("#")
    without = "".join(lines[:i - 1] + lines[i + 1:])
    assert same(tmp_path, {"config": config, "types": types},
                {"config": without, "types": types})
    # VX_CFG_EXT_TCU_ENABLE owns every VX_CFG_TCU_* knob: without the tensor
    # core, its number formats have no effect. (Its structural modes, MX among
    # them, are refused without it: a [[require]] rule.)
    formats = "-DVX_CFG_TCU_FP4_ENABLE -DVX_CFG_TCU_NVFP4_ENABLE"
    assert same(tmp_path, {"config": config, "types": types},
                {"config": config, "types": types, "configs": formats})
    nvfp4 = "-DVX_CFG_TCU_MX_ENABLE " + formats
    assert not same(tmp_path, {"config": config, "types": types, "configs": "-DVX_CFG_EXT_TCU_ENABLE"},
                    {"config": config, "types": types, "configs": "-DVX_CFG_EXT_TCU_ENABLE " + nvfp4})


# The perf config check: a moved fingerprint fails only when the run moved.

class Case:
    id, category, app, args, configs, driver, shape = "c", "core", "app", "", "", "rtlsim", {}


@pytest.mark.parametrize("hash_, instrs, cycles, config_ok", [
    ("same", 100, 1000, True),       # fingerprint unchanged
    ("other", 100, 1010, True),      # changed, the run within tolerance
    ("other", 100, 1100, False),     # changed, cycles moved
    ("other", 101, 1000, False),     # changed, the workload moved
])
def test_perf_config_check(monkeypatch, hash_, instrs, cycles, config_ok):
    monkeypatch.setattr(pb, "record", lambda *a: None)
    monkeypatch.setattr(pb, "config_hash", lambda case, xlen: "same")
    monkeypatch.setattr(pb, "load", lambda category: {
        "c": {"32": {"config_hash": hash_, "cycles": 1000, "instrs": 100}}})
    v = gr.Verdicts("c")
    tr._perf_checks(Case(), 32, instrs, cycles, False, v)
    verdict = {name: ok for name, ok, _ in v.rows}["perf config"]
    assert verdict == ("PASS" if config_ok else "FAIL")


# Which sim_gate cases are checked against their baseline.

@pytest.mark.parametrize("parity_cycles", ["gate", "report"])
def test_reported_cycle_parity_keeps_the_baseline_check(parity_cycles):
    """`parity_cycles: report` relaxes the SimX/RTL cycle gap only: the rtlsim
    leg is still checked against its baseline."""
    case = tc.Spec("sim_tensor", {"id": "k", "check": "sim_gate", "app": "demo",
                                  "parity_cycles": parity_cycles}, "rtlsim", {})
    assert case.legs[-1] == "rtlsim"
    assert case.gates_perf


def test_an_engine_parity_case_has_no_baseline_check():
    case = tc.Spec("engine", {"id": "x", "check": "sim_gate", "app": "demo",
                              "legs": ["xrt:verilator", "xrt:fsim"],
                              "parity_cycles": "report"}, "xrt", {})
    assert not case.gates_perf
