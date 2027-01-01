#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""hw/scripts/gen_sources.sh lists every package after the packages it
imports, whatever order the directory lists them in, then the interfaces, then
the modules. Vivado's manual compile order and the simulators compile the list
as given, so an importer listed first fails ("'P' is not declared").

  python3 -m pytest ci/test_gen_sources.py

The packages form a chain whose names sort against the imports, so the
directory order (find(1), a hash order) puts an importer first unless the
script orders them. Needs only bash and python3: the list is written without
preprocessing."""

import os
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(REPO, "hw", "scripts", "gen_sources.sh")

# a_pkg imports b_pkg, ..., g_pkg imports h_pkg: name order is the reverse of
# import order. Each form of reference counts once: `import P::*;`,
# `import P::name;` and `P::name` in a declaration. m_pkg and n_pkg import
# nothing and come by name. h_pkg names a_pkg only in a comment and a string,
# which must not count (that would close a cycle).
CHAIN = "abcdefgh"
PACKAGES = {
    "a_pkg": "package a_pkg;\n    import b_pkg::*;\nendpackage\n",
    "b_pkg": "package b_pkg;\n    import c_pkg::w_t;\nendpackage\n",
    "c_pkg": "package c_pkg;\n    typedef d_pkg::w_t w_t;\nendpackage\n",
    "d_pkg": "package d_pkg;\n    import e_pkg::*;\n    typedef logic [7:0] w_t;\nendpackage\n",
    "e_pkg": "package e_pkg;\n    localparam W = f_pkg::W;\nendpackage\n",
    "f_pkg": "package f_pkg;\n    import g_pkg::*;\n    localparam W = 8;\nendpackage\n",
    "g_pkg": "package g_pkg;\n    import h_pkg::*;\nendpackage\n",
    "h_pkg": ("package h_pkg;\n    // a_pkg::W is not read here\n    /* nor b_pkg::W */\n"
              "    localparam string S = \"c_pkg::W\";\nendpackage\n"),
    "m_pkg": "package m_pkg;\nendpackage\n",
    "n_pkg": "package n_pkg;\nendpackage\n",
}
ORDER = ["h_pkg", "g_pkg", "f_pkg", "e_pkg", "d_pkg", "c_pkg", "b_pkg", "a_pkg", "m_pkg", "n_pkg"]


def design(root, packages):
    src = root / "rtl"
    src.mkdir()
    for name, text in packages.items():
        (src / (name + ".sv")).write_text(text)
    (src / "x_if.sv").write_text("interface x_if;\n    logic v;\nendinterface\n")
    (src / "top.sv").write_text("module top import a_pkg::*; ();\nendmodule\n")
    return src


def gen(root, src, *flags):
    out = root / "sources.txt"
    r = subprocess.run(["bash", GEN, "-I" + str(src), *flags, "-O" + str(out)],
                       capture_output=True, text=True)
    files = [os.path.basename(l) for l in out.read_text().split() if not l.startswith("+")] \
        if out.exists() else None
    return r, files


@pytest.mark.parametrize("copy", [False, True], ids=["in-place", "copy-folder"])
def test_packages_come_after_their_imports(tmp_path, copy):
    src = design(tmp_path, PACKAGES)
    flags = ["-C" + str(tmp_path / "copy")] if copy else []
    r, files = gen(tmp_path, src, *flags)
    assert r.returncode == 0, r.stderr
    assert files == [p + ".sv" for p in ORDER] + ["x_if.sv", "top.sv"]


def test_a_cycle_fails_and_writes_no_list(tmp_path):
    cyclic = dict(PACKAGES, h_pkg="package h_pkg;\n    import a_pkg::*;\nendpackage\n")
    src = design(tmp_path, cyclic)
    r, files = gen(tmp_path, src)
    assert r.returncode != 0
    assert "cycle: " in r.stderr
    for p in CHAIN:
        assert p + "_pkg" in r.stderr
    assert files is None
