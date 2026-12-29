"""PACKAGE_ASSERT (hw/rtl/VX_platform.vh) stops the build when its condition
is false, under Verilator and under CIRCT's importer (circt-verilog, fsim's
front end), and lets a true one through. The packed form it replaces,
`typedef bit [((cond) ? 0 : -1) : 0]`, is a legal two-bit type: a false
condition built clean under CIRCT, and Verilator stopped only on its ASCRANGE
warning, which -Wno-fatal or a lint_off lets through.

Needs Verilator (VERILATOR or PATH) and circt-verilog (CIRCT_VERILOG or PATH):
a missing tool fails its half, so the case cannot pass without checking.
"""

import os
import pathlib
import shutil
import subprocess
import tempfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RTL = ROOT / "hw" / "rtl"


def tool(env, name):
    path = os.environ.get(env) or shutil.which(name)
    return path if path and os.path.exists(path) else None


VERILATOR = tool("VERILATOR", "verilator")
CIRCT = tool("CIRCT_VERILOG", "circt-verilog")

SOURCE = """`include "VX_platform.vh"
package p;
  localparam int X = 3;
  `PACKAGE_ASSERT({cond})
endpackage
module top import p::*; (output logic [3:0] o);
  assign o = 4'(X);
endmodule
"""


def _write(tmp, cond):
    f = pathlib.Path(tmp) / "t.sv"
    f.write_text(SOURCE.format(cond=cond))
    return f


def _verilator(cond):
    with tempfile.TemporaryDirectory() as tmp:
        f = _write(tmp, cond)
        return subprocess.run([VERILATOR, "--lint-only", "-DSIMULATION", f"-I{RTL}", "--top-module", "top", str(f)],
                              capture_output=True, text=True).returncode


def _circt(cond):
    with tempfile.TemporaryDirectory() as tmp:
        f = _write(tmp, cond)
        return subprocess.run([CIRCT, "-DSIMULATION", f"-I{RTL}", "--top=top", str(f), "-o", os.devnull],
                              capture_output=True, text=True).returncode


@pytest.mark.parametrize("cond, fails", [("X == 3", False), ("X == 4", True)])
def test_verilator(cond, fails):
    assert VERILATOR, "verilator not found (VERILATOR or PATH)"
    assert (_verilator(cond) != 0) == fails


@pytest.mark.parametrize("cond, fails", [("X == 3", False), ("X == 4", True)])
def test_circt(cond, fails):
    assert CIRCT, "circt-verilog not found (CIRCT_VERILOG or PATH)"
    assert (_circt(cond) != 0) == fails
