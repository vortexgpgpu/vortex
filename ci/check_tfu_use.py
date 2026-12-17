#!/usr/bin/env python3

# Copyright © 2019-2023
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Checks which operations of a driver-compiled kernel run on the TFU.

  check_tfu_use.py keep <dir> <cmd>... <elf> <vxbin>
      Copies <elf> into <dir>, then runs <cmd>... <elf> <vxbin>: a wrapper for
      POCL_VORTEX_BINTOOL, since pocl deletes the ELF it links.
  check_tfu_use.py check --objdump=<path> --configs=<resolved -D flags> <dir> <kernel>:<op>[,<op>]...
      Disassembles the ELFs under <dir> and checks each <kernel>: a function,
      with what it calls, or, as <name>/, all the code under <dir>/<name>.

Each op names the instruction a kernel must contain:
  ex2 lg2 sinpi        vx_ex2.s, vx_lg2.s, vx_sinpi.s, vx_cospi.s, vx_tanh.s if
  cospi tanh           the device has a TFU, else software that may use anything
  rcp                  vx_rcp.s where VX_CFG_TFU_RCP_FAST, else fdiv.s
  rsqrt                vx_rsqrt.s where VX_CFG_TFU_RSQRT_FAST, else fsqrt.s
  fdiv fsqrt           fdiv.s, fsqrt.s on every device
  none                 nothing; no TFU instruction
A TFU instruction no op asks for is an error, and so is an fdiv.s or fsqrt.s
next to the TFU instruction that replaces it. Only the union of a kernel's
instructions is checked, so a kernel should hold one operation: next to another
that needs the same instruction, one that left the TFU would not show.
"""

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys

GATES = {
    "ex2": "EXT_TFU_ENABLED",
    "lg2": "EXT_TFU_ENABLED",
    "sinpi": "EXT_TFU_ENABLED",
    "cospi": "EXT_TFU_ENABLED",
    "tanh": "EXT_TFU_ENABLED",
    "rcp": "TFU_RCP_FAST",
    "rsqrt": "TFU_RSQRT_FAST",
}
FPU_FORM = {"rcp": "fdiv.s", "rsqrt": "fsqrt.s"}
FPU_OPS = {"fdiv": "fdiv.s", "fsqrt": "fsqrt.s"}

TFU_INSTR = re.compile(r"\bvx_(?:rcp|rsqrt|ex2|lg2|sinpi|cospi|tanh)\.s\b")
WATCHED = re.compile(TFU_INSTR.pattern + r"|\bfdiv\.s\b|\bfsqrt\.s\b")
FUNCTION = re.compile(r"^[0-9a-f]+ <(.+)>:$")
REFERENCE = re.compile(r"<([^<>+]+)(?:\+0x[0-9a-f]+)?>\s*$")
UNKNOWN = re.compile(r":\s+([0-9a-f]{8})\s+<unknown>")


def keep(argv):
    out_dir, cmd = argv[0], argv[1:]
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(cmd[-2], out_dir)
    return subprocess.call(["env"] + cmd)


def disassemble(objdump, elf):
    """Function name -> (its watched instructions, the functions it names, its undecoded TFU lines)."""
    text = subprocess.run([objdump, "-d", "--mattr=+xvortex,+xvortextfu", elf],
                          check=True, capture_output=True, text=True).stdout
    functions, name = {}, None
    for line in text.splitlines():
        m = FUNCTION.match(line)
        if m:
            if not m.group(1).startswith(".L"):
                name = m.group(1)
                functions.setdefault(name, (set(), set(), []))
            continue
        if name is None:
            continue
        instrs, refs, undecoded = functions[name]
        instrs.update(WATCHED.findall(line))
        m = UNKNOWN.search(line)
        if m:
            # Other custom instructions have no mnemonic; a TFU one must.
            if int(m.group(1), 16) & 0xFE00707F == 0x5B:
                undecoded.append(line.strip())
            continue
        m = REFERENCE.search(line)
        if m:
            refs.add(m.group(1))
    return functions


def collect(functions, roots):
    """The watched instructions and undecoded lines of roots and all they call."""
    found, undecoded, seen, todo = set(), [], set(), list(roots)
    while todo:
        name = todo.pop()
        if name in seen or name not in functions:
            continue
        seen.add(name)
        instrs, refs, bad = functions[name]
        found |= instrs
        undecoded += bad
        todo += refs
    return found, undecoded


def judge(ops, found, device):
    """The errors of a kernel that asks for ops and contains the instructions found."""
    required, allowed = set(), set()
    software = any(GATES.get(op) == "EXT_TFU_ENABLED" and not device[GATES[op]] for op in ops)
    for op in ops:
        if op == "none" or software:
            continue
        if op in FPU_OPS:
            required.add(FPU_OPS[op])
        elif device[GATES[op]]:
            required.add("vx_{}.s".format(op))
        elif op in FPU_FORM:
            required.add(FPU_FORM[op])
            if op == "rsqrt":  # 1 / fsqrt.s(x), an approximate divide
                allowed.add("fdiv.s")
                if device["TFU_RCP_FAST"]:
                    allowed.add("vx_rcp.s")
    errors = ["has no " + i for i in sorted(required - found)]
    errors += ["must not use " + i for i in sorted(found - required - allowed)
               if TFU_INSTR.match(i)]
    for op, fpu in FPU_FORM.items():
        if op in ops and device[GATES[op]] and fpu in found - required - allowed:
            errors.append("left {} on the FPU ({})".format(op, fpu))
    return errors


def check(argv):
    parser = argparse.ArgumentParser(prog="check_tfu_use.py check")
    parser.add_argument("--objdump", required=True)
    parser.add_argument("--configs", required=True)
    parser.add_argument("dir")
    parser.add_argument("kernels", nargs="+")
    args = parser.parse_args(argv)

    defines = dict(re.findall(r"-DVX_CFG_(\w+)=(\S+)", args.configs))
    try:
        device = {gate: int(defines[gate]) != 0 for gate in GATES.values()}
    except KeyError as e:
        sys.exit("check_tfu_use.py: --configs does not resolve VX_CFG_{}".format(e.args[0]))

    elves = {}
    for elf in glob.glob(os.path.join(args.dir, "**", "*.elf"), recursive=True):
        elves[elf] = disassemble(args.objdump, elf)

    failed = 0
    for spec in args.kernels:
        kernel, _, ops = spec.partition(":")
        ops = ops.split(",")
        for op in ops:
            if op not in GATES and op not in FPU_OPS and op != "none":
                sys.exit("check_tfu_use.py: unknown op '{}' in '{}'".format(op, spec))
        if kernel.endswith("/"):
            under = os.path.join(args.dir, kernel)
            bodies = [collect(f, f) for elf, f in elves.items() if elf.startswith(under)]
        else:
            bodies = [collect(f, [kernel]) for f in elves.values() if kernel in f]
        errors = [] if bodies else ["was not compiled in this run"]
        for found, undecoded in bodies:
            errors += judge(ops, found, device)
            if undecoded:
                errors.append("has a TFU instruction objdump cannot decode: " + undecoded[0])
        for error in errors:
            print("FAILED: {} {}".format(kernel, error))
        failed += bool(errors)

    gates = " ".join("{}={:d}".format(g, v) for g, v in device.items())
    print("TFU use: {} of {} kernels as expected ({})".format(
        len(args.kernels) - failed, len(args.kernels), gates))
    return 1 if failed else 0


if __name__ == "__main__":
    modes = {"keep": keep, "check": check}
    if len(sys.argv) < 3 or sys.argv[1] not in modes:
        sys.exit(__doc__)
    sys.exit(modes[sys.argv[1]](sys.argv[2:]))
