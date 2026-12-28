#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""ci/testcase.py's `sweep:` expansion: a case per point of its knobs'
cartesian product, each with the point's -D flags, shape and id suffix.

  python3 -m pytest -p no:xdist ci/test_testcase_sweep.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testcase as tc  # noqa: E402


def _write(tmp_path, body):
    p = tmp_path / "sweepcat.yaml"
    p.write_text(body)
    return str(p)


def test_an_entry_without_sweep_is_left_alone():
    entry = {"id": "a", "app": "demo"}
    assert tc._expand_sweep(entry) == [entry]


def test_the_cartesian_product_in_map_order():
    entry = {"id": "s", "app": "rp_sortnet", "configs": "-DVX_CFG_EXT_C_ENABLE",
             "sweep": {"VX_CFG_NUM_RV_REGS": [32, 256], "VX_CFG_NUM_WARPS": [1, 16]}}
    out = tc._expand_sweep(entry)
    assert [e["id"] for e in out] == ["s-r32-w1", "s-r32-w16", "s-r256-w1", "s-r256-w16"]
    assert out[3]["configs"] == "-DVX_CFG_EXT_C_ENABLE -DVX_CFG_NUM_RV_REGS=256 -DVX_CFG_NUM_WARPS=16"
    # NUM_WARPS is a shape dimension; NUM_RV_REGS is not
    assert out[3]["shape"] == {"warps": 16}
    assert all("sweep" not in e for e in out)
    # the entry itself is not modified
    assert "sweep" in entry and "shape" not in entry


def test_without_configs_the_points_append_to_the_defaults():
    entry = {"id": "s", "sweep": {"VX_CFG_NUM_RV_REGS": [64]}}
    (e,) = tc._expand_sweep(entry)
    assert "configs" not in e and e["configs+"] == "-DVX_CFG_NUM_RV_REGS=64"


@pytest.mark.parametrize("sweep", [
    [],                                              # not a map
    {},                                              # empty
    {"NUM_WARPS": [1]},                              # no VX_CFG_ prefix
    {"VX_CFG_NUM_WARPS": []},                        # no values
    {"VX_CFG_NUM_WARPS": [1], "VX_CFG_L2_NUM_WAYS": [2]},  # same id letter
    {"VX_CFG_EXT_C_ENABLE": [True]},                 # a YAML bool, not a value
    {"VX_CFG_NUM_WARPS": [[1, 2]]},                  # a list, not a value
])
def test_a_bad_sweep_is_refused(sweep):
    with pytest.raises(ValueError):
        tc._expand_sweep({"id": "bad", "sweep": sweep})


def test_load_category_expands_sweep_then_drivers(tmp_path):
    path = _write(tmp_path, """
category: sweepcat
defaults:
  xlen: [32, 64]
  configs: "-DVX_CFG_EXT_A_ENABLE"
tests:
- id: pt
  via: blackbox
  drivers: [simx, rtlsim]
  app: rp_sortnet
  sweep:
    VX_CFG_NUM_RV_REGS: [32, 64]
    VX_CFG_NUM_WARPS: [2, 4, 8]
""")
    cases = tc.load_category(path)
    assert len(cases) == 2 * 3 * 2
    by_id = {(c.id, c.driver): c for c in cases}
    c = by_id[("sweepcat:pt-r64-w8:rtlsim", "rtlsim")]
    assert c.configs == "-DVX_CFG_EXT_A_ENABLE -DVX_CFG_NUM_RV_REGS=64 -DVX_CFG_NUM_WARPS=8"
    assert c.shape == {"warps": 8}
    assert c.xlens == [32, 64]
