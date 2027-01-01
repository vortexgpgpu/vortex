#!/usr/bin/env python3
"""Decide whether a design fits flat, and if not, which modules keep their
boundary through mapping.

A kept module is mapped once, however many instances share it. A boundary
costs quality -- ABC optimizes no path across it, and sibling instances no
longer share logic or fold their own constants -- so modules are kept only
when the design does not fit flat, and only as many as it takes to fit:

1. Fit check (--size): the design's wire and memory bits, each instance's
   own, counted flat after elaboration. Over FLAT_MAX_BITS the build runs the
   unique-module flow (YOSYS_HIER=1); under it, the flat flow as written.
2. Fit plan: the candidates are the modules that
   - have at least two instances inside the unit that would otherwise hold
     them (their nearest kept ancestor);
   - are estimated at MIN_COST gates or more, so a boundary only ever falls
     around a block the size of an FMA lane or larger, never around the
     adders and counters inside one, whose constants and unused outputs
     differ per instance and only a flat netlist removes;
   - are independent copies: at most a quarter of their input bits is a net
     another instance also reads, or a constant that differs between them.
     Flat, structural hashing merges the logic two instances compute from
     one net (the eight multipliers of a TCU PE read the same operands:
     kept, the PEs cost 87 % more area), and a constant specializes each
     copy.
   The candidate that saves the most bits, (instances - 1) x its bits, is
   kept first, until the bits held (each kept module once) come under the
   target (--max-bits, HIER_MAX_BITS).

    unit (kept)
     ├─ lane x4  >= MIN_COST  -> kept: mapped once, not 4 times
     │   └─ csa_tree x1      -> 1 per lane: flattened into the lane
     └─ adder x64 < MIN_COST -> flattened into the unit

Gate sizes are keep_hierarchy's estimates (the log of `keep_hierarchy
-min_cost 1`: every module's own gates, its submodules excluded); the wire
bits and instance counts come from the design. keep_hierarchy -min_cost then
bounds what is left.

usage: keep_plan.py design.il costs.log top min_cost out.ys [--max-bits N] [--report FILE]
       keep_plan.py --size design.il top
"""
import collections
import re
import sys

from rtlil_names import require_readable

SHARED_MAX = 0.25
# The fit check's limit, in bits counted flat. Calibrated on the gate's 21
# Yosys builds (2026-12): the 18 that fit a 16 GB runner flat hold at most
# 6.5M (tcu_arch_wgmma, 9.3 GB peak); core_simt holds 12.6M (24.7 GB),
# fpu_block 13.3M (over 16 GB), tcu_fedp 23.2M (57.8 GB). Set below the middle
# of that gap: a build sent flat that does not fit is killed with no report,
# one sent to the unique-module flow that would have fit loses some quality.
FLAT_MAX_BITS = 8_000_000
# The fit plan's target: 12 GB at the unique-module flow's ~2.0 KB per held
# bit (core_simt: 5.6M bits held, 10.8 GB peak in OpenSTA, 2026-12).
HIER_MAX_BITS = 6_000_000
KEEPING = re.compile(r"Keeping (\S+) \(estimated size above threshold: (\d+)")
CELL = re.compile(r"^\s*cell (\S+) ")

def wire_decls(body):
    """{wire: (width, direction or None)} of an RTLIL module body."""
    w = {}
    for m in re.finditer(r"^\s*wire (?:width (\d+) )?(?:(?:upto|signed|offset -?\d+) )*"
                         r"(?:(input|output|inout) \d+ )?(\S+)$", body, re.M):
        w[m.group(3)] = (int(m.group(1) or 1), m.group(2))
    return w


SIG_TOKEN = re.compile(r"\{|\}|(\d+)'([01xzm-]+)|(\\\S+|\$\S+)(?: \[(\d+)(?::(\d+))?\])?")


def sig_bits(sig, w):
    """An RTLIL SigSpec, LSB first: ('c', value) or (wire, index) per bit."""
    stack = [[]]
    for t in SIG_TOKEN.finditer(sig):
        if t.group(0) == "{":
            stack.append([])
        elif t.group(0) == "}":
            chunks = stack.pop()
            stack[-1].append([b for c in reversed(chunks) for b in c])
        elif t.group(1):
            stack[-1].append([("c", ch) for ch in reversed(t.group(2))])
        else:
            name = t.group(3)
            if t.group(4) is None:
                rng = range(w.get(name, (1, None))[0])
            elif t.group(5) is None:
                rng = [int(t.group(4))]
            else:
                rng = range(int(t.group(5)), int(t.group(4)) + 1)
            stack[-1].append([(name, i) for i in rng])
    return [b for c in reversed(stack[0]) for b in c]


def overlap(path):
    """{module: the largest fraction, over its parents, of its input bits that
    one of its instances there reads from a net another instance also reads,
    or from a constant the others do not share}."""
    with open(path) as fh:
        text = fh.read()
    mods = {m.group(1).lstrip("\\"): m.group(2)
            for m in re.finditer(r"^module (\S+)\n(.*?)^end\n", text, re.S | re.M)}
    ports = {n: wire_decls(b) for n, b in mods.items()}
    worst = collections.Counter()
    for body in mods.values():
        w = wire_decls(body)
        alias = {}
        for lhs, rhs in re.findall(r"^  connect (.+?) (\{.*\}|\S+(?: \[[\d:]+\])?)$", body, re.M):
            alias.update(zip(sig_bits(lhs, w), sig_bits(rhs, w)))

        def resolve(b):
            for _ in range(32):
                if b not in alias:
                    break
                b = alias[b]
            return b
        insts = collections.defaultdict(list)
        for typ, cbody in re.findall(r"^  cell (\S+) \S+\n(.*?)^  end\n", body, re.S | re.M):
            typ = typ.lstrip("\\")
            if typ in mods:
                insts[typ].append(dict(re.findall(r"^    connect (\S+) (.*)$", cbody, re.M)))
        for typ, conns in insts.items():
            if len(conns) < 2:
                continue
            total = hit = 0
            for port, (width, d) in ports[typ].items():
                if d != "input":
                    continue
                cols = [[resolve(b) for b in sig_bits(c[port], w)] if port in c
                        else [("c", "x")] * width for c in conns]
                for k in range(width):
                    vals = [c[k] if k < len(c) else ("c", "x") for c in cols]
                    consts = [v for v in vals if v[0] == "c"]
                    nets = [v for v in vals if v[0] != "c"]
                    total += 1
                    if (consts and (len(consts) < len(vals) or len(set(consts)) > 1)) \
                            or len(nets) != len(set(nets)):
                        hit += 1
            if total:
                worst[typ] = max(worst[typ], hit / total)
    return worst


def hierarchy(il, top):
    """(modules children first, {module: Counter(child module: instances)},
    {module: its own wire and memory bits}) of an RTLIL design, below `top`.
    A memory not yet mapped (elaboration runs no `memory` pass) counts its
    width x size: the flat flow maps it to flip-flops."""
    require_readable(il)
    kids, bits, cur = collections.defaultdict(collections.Counter), collections.Counter(), None
    with open(il) as fh:
        for ln in fh:
            if ln.startswith("module "):
                cur = ln.split()[1].lstrip("\\")
                bits[cur] += 0
            elif cur:
                m = CELL.match(ln)
                if m:
                    kids[cur][m.group(1).lstrip("\\")] += 1
                elif ln.startswith("  wire "):
                    w = re.match(r"  wire (?:width (\d+) )?", ln)
                    bits[cur] += int(w.group(1) or 1)
                elif ln.startswith("  memory "):
                    w, n = re.search(r" width (\d+)", ln), re.search(r" size (\d+)", ln)
                    bits[cur] += int(w.group(1) if w else 1) * int(n.group(1) if n else 1)
    if top not in bits:
        sys.exit("keep_plan.py: no module %s in %s" % (top, il))
    order, seen = [], {top}
    stack = [(top, iter(sorted(kids[top])))]
    while stack:
        node, it = stack[-1]
        nxt = next(it, None)
        if nxt is None:
            order.append(node)
            stack.pop()
        elif nxt not in seen and nxt in bits:
            seen.add(nxt)
            stack.append((nxt, iter(sorted(kids[nxt]))))
    return order, {m: collections.Counter({k: n for k, n in kids[m].items() if k in bits})
                   for m in order}, {m: bits[m] for m in order}


def instances(order, kids, kept):
    """{module: its instances inside its nearest kept ancestor (or the top)}."""
    inside = collections.Counter({order[-1]: 1})
    for m in reversed(order):                  # parents first
        per = 1 if m in kept else inside[m]
        for k, n in kids[m].items():
            inside[k] += n * per
    return inside


def held_bits(order, kids, bits, kept):
    """The wire bits synthesized: each kept module once, the rest per copy;
    and {module: the bits of one of its copies}."""
    one = {}
    for m in order:                            # children first
        one[m] = bits[m] + sum(n * one[k] for k, n in kids[m].items() if k not in kept)
    return one[order[-1]] + sum(one[m] for m in kept), one


def fits_flat(flat_bits):
    return flat_bits <= FLAT_MAX_BITS


def plan(order, kids, bits, eligible, max_bits):
    """The modules to keep, the largest saving first, until the bits held come
    under max_bits; `eligible` are the candidates."""
    kept = []
    while True:
        inside = instances(order, kids, kept)
        total, one = held_bits(order, kids, bits, kept)
        saves = {m: (inside[m] - 1) * one[m] for m in order
                 if m in eligible and m not in kept}
        best = max(saves, key=lambda m: (saves[m], m), default=None)
        if total <= max_bits or best is None or saves[best] <= 0:
            return kept, inside, total
        kept.append(best)


def main():
    if sys.argv[1] == "--size":
        il, top = sys.argv[2:4]
        order, kids, bits = hierarchy(il, top.lstrip("\\"))
        total, _ = held_bits(order, kids, bits, [])
        print("flat_bits %d\nflat_max_bits %d\nflow %s"
              % (total, FLAT_MAX_BITS, "flat" if fits_flat(total) else "hier"))
        return
    il, costs, top, min_cost, out = sys.argv[1:6]
    min_cost = int(min_cost)
    report = sys.argv[sys.argv.index("--report") + 1] if "--report" in sys.argv else None
    max_bits = (int(sys.argv[sys.argv.index("--max-bits") + 1]) if "--max-bits" in sys.argv
                else HIER_MAX_BITS)
    own = {}
    with open(costs) as fh:
        for ln in fh:
            m = KEEPING.search(ln)
            if m:
                own[m.group(1).lstrip("\\")] = int(m.group(2))
    top = top.lstrip("\\")
    order, kids, bits = hierarchy(il, top)
    gates = {}
    for m in order:                            # children first
        gates[m] = own.get(m, 0) + sum(n * gates[k] for k, n in kids[m].items())
    shared = overlap(il)
    flat_bits, _ = held_bits(order, kids, bits, [])
    big = {m for m in order if m != top and gates[m] >= min_cost}
    eligible = {m for m in big if shared[m] <= SHARED_MAX}
    kept, inside, total = plan(order, kids, bits, eligible, max_bits)
    with open(out, "w") as fh:
        for m in kept:
            fh.write("setattr -mod -set keep_hierarchy 1 %s\n" % m)
    msg = ("%d modules kept for their instances (min_cost %d): %d bits held "
           "of %d flat, target %d\n" % (len(kept), min_cost, total, flat_bits, max_bits))
    msg += "".join("  %6d x %9d  shared %3.0f%%  %s\n" % (inside[m], gates[m], 100 * shared[m], m)
                   for m in kept)
    passed = [m for m in order if m in big and inside[m] >= 2 and m not in kept]
    msg += "".join("  not kept: %6d x %9d  shared %3.0f%%  %s\n"
                   % (inside[m], gates[m], 100 * shared[m], m) for m in passed)
    sys.stdout.write(msg)
    if report:
        with open(report, "w") as fh:
            fh.write(msg)


if __name__ == "__main__":
    main()
