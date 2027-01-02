#!/usr/bin/env python3
"""A buffer on every input pin of every kept unit's instances, for ABC.

ABC maps a module's logic as a network whose outputs are nets, not pins: a net
that drives the inputs of 32 kept FMA lanes is one output to it, with one
output's load, so ABC sizes and buffers its driver for a single pin (fpu_block:
a lone HB1 drove 106 lane inputs, 1.1 ns). With a $_BUF_ in front of each pin,
every pin is an output of its own; structural hashing folds the buffers back
into the one net, and ABC buffers that net for the fanout it really has. The
techmap rule passes each instance through a renamed type, which rename.ys
renames back, so that the rule does not match its own output.

usage: boundary_bufs.py ports.v map.v rename.ys
  ports.v   `portlist -m` of the kept modules
  map.v     techmap rules, one per kept module
  rename.ys chtype commands that restore the kept types
"""
import re
import sys

CLOCKS = ("clk", "clock", "clk_i", "clock_i", "clk_in", "clock_in")
# read_verilog stops a loop whose variable passes its unroll limit (4000 by
# default): a wider port is buffered in chunks.
UNROLL_MAX = 4000
MODULE = re.compile(r"^module (\S+) \((.*?)^\);", re.S | re.M)
PORT = re.compile(r"^(input|output|inout)(?: (\[(-?\d+):(-?\d+)\]))? (\S+?),?$", re.M)


def esc(name):
    return "\\%s " % name


def rule(mod, ports):
    # The rule is named after the type it maps (techmap_celltype would read
    # brackets in a name as a pattern).
    lines = ["module %s(%s);" % (esc(mod), ", ".join(esc(p[4]) for p in ports)),
             "  genvar i;"]
    conns = []
    for j, (d, rng, msb, lsb, name) in enumerate(ports):
        lines.append("  %s %s%s;" % (d, rng + " " if rng else "", esc(name)))
        if d != "input" or name in CLOCKS:
            conns.append(".%s(%s)" % (esc(name), esc(name)))
            continue
        lines.append("  wire %s_b%d;" % (rng + " " if rng else "", j))
        if rng:
            lo, hi = sorted((int(msb), int(lsb)))
            for k, base in enumerate(range(lo, hi + 1, UNROLL_MAX)):
                n = min(UNROLL_MAX, hi + 1 - base)
                lines.append("  for (i = 0; i < %d; i = i + 1) begin : g%d%s"
                             % (n, j, "_%d" % k if k else ""))
                lines.append("    \\$_BUF_ b (.A(%s[%d + i]), .Y(_b%d[%d + i]));"
                             % (esc(name), base, j, base))
                lines.append("  end")
        else:
            lines.append("  \\$_BUF_ b%d (.A(%s), .Y(_b%d));" % (j, esc(name), j))
        conns.append(".%s(_b%d)" % (esc(name), j))
    lines.append("  %s _TECHMAP_REPLACE_ (%s);" % (esc(mod + "__bnd"), ", ".join(conns)))
    lines.append("endmodule")
    return "\n".join(lines) + "\n"


def main():
    ports_v, map_v, rename_ys = sys.argv[1:4]
    with open(ports_v) as fh:
        text = fh.read()
    rules, renames = [], []
    for m in MODULE.finditer(text):
        mod = m.group(1)
        rules.append(rule(mod, PORT.findall(m.group(2))))
        renames.append("chtype -map %s %s\n" % (esc(mod + "__bnd").strip(), esc(mod).strip()))
    with open(map_v, "w") as fh:
        fh.write("\n".join(rules))
    with open(rename_ys, "w") as fh:
        fh.writelines(renames)
    print("boundary_bufs: %d kept modules" % len(rules))


if __name__ == "__main__":
    main()
