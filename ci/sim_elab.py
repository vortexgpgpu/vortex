#!/usr/bin/env python3
"""rtlsim's design elaborated by a second SystemVerilog frontend (slang).

Verilator accepts constructs the standard forbids, for example a package that
calls a DPI function imported only in the compilation unit (IEEE 1800-2017
26.3), or an integer parameter assigned to a string localparam without a
cast (6.16). Every other simulation flow that reads the RTL through slang
(circt-verilog, Foldsim's CPU target) then fails to elaborate the design. This
check takes rtlsim's own Verilator command (sources, include directories,
defines, top) from its Makefile and elaborates it with circt-verilog
--ir-moore, under each configuration given, with and without the debug trace.

    sim_elab.py [--circt-verilog PATH] [--configs "CONFIGS"]...

Run from a configured build tree. With no --configs, the default
configuration and one with the TCU and DXA extensions. Exit 1 on any error.
"""

import argparse
import glob
import os
import shlex
import subprocess
import sys


def verilator_command(build, configs, debug):
    env = dict(os.environ, CONFIGS=configs)
    env.pop("DEBUG", None)
    if debug:
        env["DEBUG"] = "1"
    out = subprocess.run(["make", "-n", "-B"], cwd=os.path.join(build, "sim", "rtlsim"),
                         env=env, capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "verilator" in line and "--build" in line:
            return shlex.split(line)
    sys.exit("sim_elab: no Verilator command in sim/rtlsim's make -n output")


def circt_args(cmd):
    """Defines, include directories and sources of a Verilator command. The
    sources are the listed files, the top's file and every .sv in the include
    directories (Verilator's -y search), uninstantiated modules ignored."""
    defines, incdirs, files, top = [], [], [], None
    for i, arg in enumerate(cmd):
        if arg.startswith("-D"):
            defines.append(arg)
        elif arg.startswith("-I"):
            incdirs.append(arg[2:])
        elif arg.endswith((".sv", ".v")):
            files.append(arg)
        elif arg == "--top-module":
            top = cmd[i + 1]
    if top is None:
        sys.exit("sim_elab: no --top-module in the Verilator command")
    for d in incdirs:
        files += [f for f in sorted(glob.glob(os.path.join(d, "*.sv"))) if f not in files]
    return top, defines + ["-I" + d for d in incdirs] + files


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--circt-verilog", default="circt-verilog")
    ap.add_argument("--configs", action="append")
    ap.add_argument("--build", default=".")
    args = ap.parse_args()
    configs = args.configs or ["", "-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE"]
    failed = 0
    for cfg in configs:
        for debug in (False, True):
            top, cargs = circt_args(verilator_command(args.build, cfg, debug))
            r = subprocess.run([args.circt_verilog, "--ir-moore", "--single-unit",
                                "--allow-use-before-declare", "--allow-hierarchical-const",
                                "--ignore-uninstantiated-modules", f"--top={top}",
                                "-o", os.devnull] + cargs, capture_output=True, text=True)
            errors = [l for l in r.stderr.splitlines() if ": error:" in l]
            ok = r.returncode == 0 and not errors
            failed += not ok
            print(f"{'pass' if ok else 'FAIL'}  CONFIGS='{cfg}'{' DEBUG=1' if debug else ''}"
                  f"  {len(errors)} error(s)")
            for line in errors[:10]:
                print("   ", line)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
