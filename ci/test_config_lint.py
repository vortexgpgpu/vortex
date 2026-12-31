#!/usr/bin/env python3
"""ci/config_lint.py: the tree passes, and each check fails a tree that
breaks its rule.

Each case copies what the lint reads (VX_config.toml, profiles/,
logic_gate.yaml, the two DUT catalogs) into a scratch root, breaks one rule
and expects that rule's error.

  python3 -m pytest -p no:xdist ci/test_config_lint.py
"""

import json
import os
import pathlib
import shutil
import sys

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ci"))
import config_lint  # noqa: E402

COPY = ("VX_config.toml", "profiles", "ci/testcases/logic_gate.yaml",
        "hw/syn/xilinx/dut/catalog.mk", "hw/syn/yosys/dut/catalog.mk")


@pytest.fixture(scope="module")
def tree_errors():
    return config_lint.errors(str(ROOT))


@pytest.fixture
def tree(tmp_path):
    for rel in COPY:
        src, dst = ROOT / rel, tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    # source_root() looks for configure next to the toml.
    (tmp_path / "configure").write_text("")
    return tmp_path


def edit_profile(root, name, change):
    path = root / "profiles" / (name + ".json")
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data, indent=2))


def edit_spec(root, change):
    path = root / "ci/testcases/logic_gate.yaml"
    doc = yaml.safe_load(path.read_text())
    change(doc)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))


def build(doc, bid):
    return next(b for b in doc["builds"] if b["id"] == bid)


def test_tree_passes(tree_errors):
    assert tree_errors == []


def test_feature_off_without_exclusion(tree):
    edit_profile(tree, "fullgpu64", lambda d: d["core"].pop("VX_CFG_EXT_RTU_ENABLE"))
    errors = config_lint.errors(str(tree))
    assert any("fullgpu64.json: feature VX_CFG_EXT_RTU_ENABLE is off" in e for e in errors)


def test_image_exclusion_names_its_build(tree, monkeypatch):
    entry = dict(config_lint.EXCLUDED["VX_CFG_LMEM_WR_ROW_ENABLE"])
    entry.pop("measured_by")
    monkeypatch.setitem(config_lint.EXCLUDED, "VX_CFG_LMEM_WR_ROW_ENABLE", entry)
    errors = config_lint.errors(str(tree))
    assert any("VX_CFG_LMEM_WR_ROW_ENABLE: a image exclusion names what measures it" in e
               for e in errors)


def test_integer_switch_off_without_exclusion(tree, monkeypatch):
    monkeypatch.delitem(config_lint.EXCLUDED, "VX_CFG_BAR_DRAIN_SCOPE")
    errors = config_lint.errors(str(tree))
    assert any("fullgpu64.json: feature VX_CFG_BAR_DRAIN_SCOPE is off" in e for e in errors)


def test_excluded_integer_switch_turned_on(tree):
    edit_profile(tree, "fullgpu64", lambda d: d["core"].update(VX_CFG_BAR_DRAIN_SCOPE=1))
    errors = config_lint.errors(str(tree))
    assert any("VX_CFG_BAR_DRAIN_SCOPE is on" in e and "remove the exclusion" in e
               for e in errors)


def test_excluded_feature_turned_on(tree):
    edit_profile(tree, "fullgpu64", lambda d: d["chip"].update(VX_CFG_L3_ENABLE=True))
    errors = config_lint.errors(str(tree))
    assert any("VX_CFG_L3_ENABLE is on" in e and "remove the exclusion" in e for e in errors)


def test_stale_pin(tree):
    # u55c_gate inherits fullgpu32's issue width 4: pinning it again changes nothing.
    edit_profile(tree, "u55c_gate", lambda d: d["core"].update(VX_CFG_ISSUE_WIDTH=4))
    errors = config_lint.errors(str(tree))
    assert any("u55c_gate.json: pins VX_CFG_ISSUE_WIDTH" in e for e in errors)


def test_inherited_pin_is_not_stale(tree, monkeypatch):
    # fullgpu32's LMEM_NUM_BANKS equals the toml's derivation, but without it
    # the profile would inherit fullgpu64's 16.
    monkeypatch.setattr(config_lint, "PINNED_PROFILES", ("fullgpu32",))
    errors = config_lint.errors(str(tree))
    assert not any("fullgpu32.json: pins VX_CFG_LMEM_NUM_BANKS" in e for e in errors)


def test_shape_sets_feature(tree):
    edit_spec(tree, lambda d: d["platforms"]["yosys"].update(shape="-DVX_CFG_EXT_TEX_DISABLE"))
    errors = config_lint.errors(str(tree))
    assert any("platform yosys: shape sets VX_CFG_EXT_TEX_ENABLE" in e for e in errors)


def test_variant_sets_more_than_its_choice(tree):
    edit_spec(tree, lambda d: build(d, "tcu_arch")["variants"].update(
        wmma="-DVX_CFG_TCU_TYPE_WMMA -DVX_CFG_TCU_FP8_ENABLE"))
    errors = config_lint.errors(str(tree))
    assert any("variant wmma: sets VX_CFG_TCU_FP8_ENABLE besides" in e for e in errors)


def test_variant_without_choice(tree):
    edit_spec(tree, lambda d: build(d, "tcu_arch")["variants"].update(
        wmma="-DVX_CFG_TCU_FP8_ENABLE"))
    errors = config_lint.errors(str(tree))
    assert any("variant wmma: a variant takes one side" in e for e in errors)


def test_split_unit_unmeasured(tree):
    # Without tfu on yosys, core_simt's TFU is measured nowhere there.
    assert not any("turns VX_CFG_EXT_TFU_ENABLE off" in e for e in config_lint.errors(str(tree)))
    def drop_yosys(d):
        build(d, "tfu")["platforms"].remove("yosys")
        build(d, "tfu").pop("yosys")
    edit_spec(tree, drop_yosys)
    errors = config_lint.errors(str(tree))
    assert any("core_simt on yosys: turns VX_CFG_EXT_TFU_ENABLE off" in e for e in errors)


def test_split_lanes_unmeasured(tree):
    def drop_yosys(d):
        b = build(d, "fpu_block")
        b["platforms"].remove("yosys")
        b.pop("yosys", None)
    edit_spec(tree, drop_yosys)
    errors = config_lint.errors(str(tree))
    assert any("core_simt on yosys: narrows VX_CFG_NUM_FPU_LANES" in e for e in errors)


def test_unknown_knob(tree):
    edit_spec(tree, lambda d: build(d, "core_simt").update(
        configs=build(d, "core_simt")["configs"] + " -DVX_CFG_NO_SUCH_KNOB=1"))
    errors = config_lint.errors(str(tree))
    assert any("core_simt configs sets VX_CFG_NO_SUCH_KNOB" in e for e in errors)


def test_rejected_configuration(tree):
    # UMMA needs as many TCU blocks as issue slots.
    edit_spec(tree, lambda d: build(d, "tcu_umma").update(
        configs=build(d, "tcu_umma")["configs"].replace("ISSUE_WIDTH=2", "ISSUE_WIDTH=1")
        + " -DVX_CFG_NUM_TCU_BLOCKS=2"))
    errors = config_lint.errors(str(tree))
    assert any("build tcu_umma on yosys:" in e for e in errors)


def test_target_knob(tree):
    edit_spec(tree, lambda d: build(d, "tex").update(configs="-DVX_CFG_TEX_XCUTS=1"))
    errors = config_lint.errors(str(tree))
    assert any("build tex configs sets VX_CFG_TEX_XCUTS" in e for e in errors)


def test_tex_knobs_differ(tree):
    edit_spec(tree, lambda d: build(d, "rtu").update(configs="-DVX_CFG_TEX_DEC_STAGES=3"))
    errors = config_lint.errors(str(tree))
    assert any("build rtu on fpga: TEX knobs" in e for e in errors)


def test_platform_manifest(tree):
    edit_spec(tree, lambda d: d["platforms"]["yosys"].pop("pdk"))
    errors = config_lint.errors(str(tree))
    assert any("platform yosys: missing pdk" in e for e in errors)
