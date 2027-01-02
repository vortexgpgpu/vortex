#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""ci/testcase.py rtl_lint_plan: the sim_gate images lint on the self-hosted
runner and every other build on the hosted one, each build exactly once.

  python3 -m pytest -p no:xdist ci/test_rtl_lint_plan.py

The catalog cases resolve their CONFIGS from no build tree (each case's own),
which keys every build the same way on both sides of the split.
"""

import os
import sys
import textwrap

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testcase as tc  # noqa: E402

# the sim_gate suites, the images too large for a hosted runner
SUITES = set(tc.SIM_GATE_SUITES) | {tc.SIM_GATE_VARIANTS, tc.SIM_GATE_PARTS}


@pytest.fixture(autouse=True)
def fsim(monkeypatch):
    # rtl-lint plans the builds a run puts on fsim, as CI's runs do
    monkeypatch.setenv("VX_SIM_TOOL", "fsim")


@pytest.fixture(scope="module")
def catalog():
    return tc.load_all()


def test_every_sim_gate_suite_lints_self_hosted():
    assert set(tc.SELF_HOSTED_LINT) == SUITES


def test_lint_runner_follows_the_suite(catalog):
    for c in catalog:
        want = "self-hosted" if c.category in SUITES or c.lint_self_hosted else "hosted"
        assert tc.lint_runner(c) == want, c.id


@pytest.mark.parametrize("xlen", [32, 64])
def test_catalog_split(catalog, tmp_path, xlen):
    root = str(tmp_path)
    every = tc.rtl_lint_set(catalog, xlen, root)
    hosted = tc.rtl_lint_plan(catalog, xlen, "hosted", root)
    own = tc.rtl_lint_plan(catalog, xlen, "self-hosted", root)
    by_id = {c.id: c for c in catalog}
    assert set(hosted) | set(own) == set(every)
    assert not set(hosted) & set(own)
    assert not [cid for cid in hosted.values() if by_id[cid].category in SUITES]
    assert all(tc.lint_runner(by_id[cid]) == "self-hosted" for cid in own.values())
    images = tc.rtl_lint_set([c for c in catalog if tc.lint_runner(c) == "self-hosted"], xlen, root)
    assert set(own) == set(images) - set(hosted)
    if xlen == 64:
        assert own, "the sim_gate images build at XLEN 64"


def test_a_build_a_hosted_case_shares_lints_hosted(tmp_path):
    shared = "-DVX_CFG_NUM_CORES=1"
    (tmp_path / "core.yaml").write_text(textwrap.dedent("""\
        category: core
        tests:
        - {id: a, app: vecadd, driver: rtlsim, xlen: [64], configs: %s}
        """ % shared))
    (tmp_path / "sim_simt.yaml").write_text(textwrap.dedent("""\
        category: sim_simt
        defaults: {check: sim_gate, via: blackbox, xlen: [64]}
        tests:
        - {id: same, app: vecadd, configs: %s}
        - {id: own, app: vecadd, configs: -DVX_CFG_NUM_CORES=2}
        """ % shared))
    cases = tc.load_all(str(tmp_path))
    root = str(tmp_path / "build")
    hosted = tc.rtl_lint_plan(cases, 64, "hosted", root)
    own = tc.rtl_lint_plan(cases, 64, "self-hosted", root)
    assert sorted(hosted.values()) == ["core:a:rtlsim"]
    assert sorted(own.values()) == ["sim_simt:own:rtlsim"]


def test_make_flags_in_a_case_env_do_not_split_a_build(tmp_path):
    # MAKEFLAGS (-k) changes how make runs, not what Verilator builds
    (tmp_path / "core.yaml").write_text(textwrap.dedent("""\
        category: core
        tests:
        - {id: plain, app: vecadd, driver: rtlsim, xlen: [64], configs: -DVX_CFG_NUM_CORES=2}
        - {id: keep-going, app: vecadd, driver: rtlsim, xlen: [64], configs: -DVX_CFG_NUM_CORES=2,
           env: {MAKEFLAGS: -k, MFLAGS: -k, MAKELEVEL: "1"}}
        - {id: other-env, app: vecadd, driver: rtlsim, xlen: [64], configs: -DVX_CFG_NUM_CORES=2,
           env: {PROFILE: fullgpu64}}
        """))
    cases = tc.load_all(str(tmp_path))
    builds = tc.rtl_lint_set(cases, 64, str(tmp_path / "build"))
    assert sorted(builds.values()) == ["core:other-env:rtlsim", "core:plain:rtlsim"]
    assert not [k for k in builds for name, _ in k[1] if name in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL")]


def test_a_build_too_large_for_hosted_lints_self_hosted(tmp_path):
    big = "-DVX_CFG_NUM_CORES=2"
    (tmp_path / "dxa.yaml").write_text(textwrap.dedent("""\
        category: dxa
        tests:
        - {id: big, app: vecadd, driver: rtlsim, xlen: [64], configs: %s,
           lint_self_hosted: its lint peaks over a hosted runner's memory}
        - {id: same, app: vecadd, driver: rtlsim, xlen: [64], configs: %s}
        - {id: small, app: vecadd, driver: rtlsim, xlen: [64], configs: -DVX_CFG_NUM_CORES=1}
        """ % (big, big)))
    cases = tc.load_all(str(tmp_path))
    root = str(tmp_path / "build")
    hosted = tc.rtl_lint_plan(cases, 64, "hosted", root)
    own = tc.rtl_lint_plan(cases, 64, "self-hosted", root)
    assert sorted(hosted.values()) == ["dxa:small:rtlsim"]
    assert len(own) == 1 and list(own.values())[0] in ("dxa:big:rtlsim", "dxa:same:rtlsim")


def test_lint_self_hosted_only_lints_the_sized_cases(tmp_path, monkeypatch, capsys):
    (tmp_path / "sim_parts.yaml").write_text(textwrap.dedent("""\
        category: sim_parts
        defaults: {check: sim_gate, via: blackbox, xlen: [64], tier: parts}
        tests:
        - {id: part, app: vecadd, configs: -DVX_CFG_NUM_CORES=4}
        """))
    (tmp_path / "sim_simt.yaml").write_text(textwrap.dedent("""\
        category: sim_simt
        defaults: {check: sim_gate, via: blackbox, xlen: [64]}
        tests:
        - {id: image, app: vecadd, configs: -DVX_CFG_NUM_CORES=1}
        """))
    (tmp_path / "dxa.yaml").write_text(textwrap.dedent("""\
        category: dxa
        tests:
        - {id: big, app: vecadd, driver: rtlsim, xlen: [64], configs: -DVX_CFG_NUM_CORES=2,
           lint_self_hosted: its lint peaks over a hosted runner's memory}
        - {id: small, app: vecadd, driver: rtlsim, xlen: [64], configs: -DVX_CFG_NUM_CORES=3}
        """))
    cases = tc.load_all(str(tmp_path))
    monkeypatch.setattr(tc, "load_all", lambda *a, **k: cases)
    (tmp_path / "build").mkdir()
    monkeypatch.chdir(tmp_path / "build")

    def listed(*flags):
        capsys.readouterr()
        assert tc.main(["rtl-lint", "--xlen", "64", "--list"] + list(flags)) == 0
        return sorted(line.split("\t")[0] for line in capsys.readouterr().out.splitlines())

    assert listed("--runner", "self-hosted") == [
        "dxa:big:rtlsim", "sim_parts:part:rtlsim", "sim_simt:image:rtlsim"]
    assert listed("--runner", "self-hosted", "--lint-self-hosted-only") == ["dxa:big:rtlsim"]
    with pytest.raises(SystemExit):
        listed("--lint-self-hosted-only")
