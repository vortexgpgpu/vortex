#!/usr/bin/env python3
"""Choose the modules that keep their boundary through mapping.

A kept module is mapped once, however many instances share it. A module is
kept where that saves work and costs little:
- it has at least two instances inside the unit that would otherwise hold it
  (its nearest kept ancestor);
- it is estimated at MIN_COST gates or more, so a boundary only ever falls
  around a block the size of an FMA lane or larger, never around the adders
  and counters inside one, whose constants and unused outputs differ per
  instance and only a flat netlist removes;
- its instances are independent copies: at most a quarter of their input bits
  is a net another instance also reads, or a constant that differs between
  them. Flat, structural hashing merges the logic two instances compute from
  one net (the eight multipliers of a TCU PE read the same operands: kept,
  the PEs cost 87 % more area), and a constant specializes each copy.

    unit (kept)
     ├─ lane x4  >= MIN_COST  -> kept: mapped once, not 4 times
     │   └─ csa_tree x1      -> 1 per lane: flattened into the lane
     └─ adder x64 < MIN_COST -> flattened into the unit

Sizes are keep_hierarchy's estimates (the log of `keep_hierarchy -min_cost 1`:
every module's own gates, its submodules excluded); the instance counts come
from the design. keep_hierarchy -min_cost then bounds what is left.

usage: keep_plan.py design.il costs.log top min_cost out.ys [--report FILE]
"""
import collections
import re
import sys

SHARED_MAX = 0.25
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


def main():
    il, costs, top, min_cost, out = sys.argv[1:6]
    min_cost = int(min_cost)
    report = sys.argv[sys.argv.index("--report") + 1] if "--report" in sys.argv else None
    own = {}
    with open(costs) as fh:
        for ln in fh:
            m = KEEPING.search(ln)
            if m:
                own[m.group(1).lstrip("\\")] = int(m.group(2))
    kids, cur = collections.defaultdict(collections.Counter), None
    with open(il) as fh:
        for ln in fh:
            if ln.startswith("module "):
                cur = ln.split()[1].lstrip("\\")
            else:
                m = CELL.match(ln)
                if m and cur:
                    kids[cur][m.group(1).lstrip("\\")] += 1
    top = top.lstrip("\\")
    order, seen = [], set()

    def visit(n):
        stack = [(n, iter(sorted(kids[n])))]
        seen.add(n)
        while stack:
            node, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                order.append(node)
                stack.pop()
            elif nxt not in seen and nxt in kids:
                seen.add(nxt)
                stack.append((nxt, iter(sorted(kids[nxt]))))
    visit(top)
    flat = {}
    for m in order:                        # children first
        flat[m] = own.get(m, 0) + sum(n * flat[k] for k, n in kids[m].items() if k in flat)
    shared = overlap(il)
    # Instances inside the enclosing kept unit, parents first.
    kept, inside = [], collections.Counter({top: 1})
    for m in reversed(order):
        if m != top and inside[m] >= 2 and flat[m] >= min_cost and shared[m] <= SHARED_MAX:
            kept.append(m)
            per = 1
        else:
            per = inside[m]
        for k, n in kids[m].items():
            if k in flat:
                inside[k] += n * per
    with open(out, "w") as fh:
        for m in kept:
            fh.write("setattr -mod -set keep_hierarchy 1 %s\n" % m)
    msg = "%d modules kept for their instances (min_cost %d)\n" % (len(kept), min_cost)
    msg += "".join("  %6d x %9d  shared %3.0f%%  %s\n" % (inside[m], flat[m], 100 * shared[m], m)
                   for m in kept)
    passed = [m for m in order if m != top and inside[m] >= 2 and flat[m] >= min_cost
              and m not in kept]
    msg += "".join("  not kept: %6d x %9d  shared %3.0f%%  %s\n"
                   % (inside[m], flat[m], 100 * shared[m], m) for m in passed)
    sys.stdout.write(msg)
    if report:
        with open(report, "w") as fh:
            fh.write(msg)


if __name__ == "__main__":
    main()
