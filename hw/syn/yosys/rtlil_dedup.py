#!/usr/bin/env python3
"""Merge structurally identical modules of an RTLIL design.

yosys-slang's instance caching elaborates each (module, parameters,
interfaces) once, but two parameterizations often elaborate to the same body
(a parameter only a display or an unused index reads), and each such module
is mapped on its own and keeps instances of it from sharing a kept unit. This
keeps one module per distinct body: bottom-up, each module's text is
canonicalized (its own name, the names of the modules it instantiates replaced
by their representatives, `src`/`hdlname` attributes dropped) and hashed; a
module whose hash was seen already becomes an alias, and every cell of it is
retyped to the representative.

The modules left take plain names: yosys-slang names a module after its first
instance's path (VX_alu_int$VX_core_top.core...g_slices[0]...alu_int), which a
selection or an OpenSTA top cannot name as written; each becomes its
definition's name, with a suffix where two parameterizations remain.

usage: rtlil_dedup.py in.il out.il [--report report.txt]
"""
import collections
import hashlib
import re
import sys

from rtlil_names import require_readable

DROP_ATTR = re.compile(r'^\s*attribute \\(src|hdlname|module_not_derived|cells_not_processed)\b')


def split_modules(lines):
    """[(name, [lines incl. leading attributes, module..end])], header lines."""
    mods, header, pending, cur, name = [], [], [], None, None
    for ln in lines:
        if cur is None:
            if ln.startswith("module "):
                name = ln.split()[1]
                cur = pending + [ln]
                pending = []
            elif ln.startswith("attribute "):
                pending.append(ln)
            else:
                header.extend(pending)
                pending = []
                header.append(ln)
        else:
            cur.append(ln)
            if ln.rstrip("\n") == "end":
                mods.append((name, cur))
                cur = None
    return mods, header


CELL = re.compile(r'^(\s*cell )(\S+)( \S+\s*)$')
# Yosys's generated names carry a design-wide counter ($procmux$53805_CMP), so
# two copies of one body differ in them; they are renamed in order of
# appearance for the hash.
AUTO = re.compile(r'\$[^\s$]*\$\d[^\s]*')


def plain_names(mods):
    """{module: its name without the instance path}, unique; a name with no
    path (the top, a black box, a library cell) stays as it is."""
    names = {n: n for n in mods if "$" not in n}
    used = set(names.values())
    for n in mods:
        if n in names:
            continue
        base = re.sub(r"[^\w]", "_", n.lstrip("\\").split("$", 1)[0])
        name, k = "\\" + base, 1
        while name in used:
            k += 1
            name = "\\%s_%d" % (base, k)
        names[n] = name
        used.add(name)
    return names


def main():
    src, dst = sys.argv[1], sys.argv[2]
    report = sys.argv[sys.argv.index("--report") + 1] if "--report" in sys.argv else None
    require_readable(src)
    with open(src) as fh:
        mods, header = split_modules(fh.readlines())
    names = {n for n, _ in mods}
    body = dict(mods)
    # instantiation graph, children first
    children = {n: set() for n in names}
    for n, ls in mods:
        for ln in ls:
            m = CELL.match(ln)
            if m and m.group(2) in names:
                children[n].add(m.group(2))
    order, seen = [], set()

    def visit(n):
        stack = [(n, iter(sorted(children[n])))]
        seen.add(n)
        while stack:
            node, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                order.append(node)
                stack.pop()
            elif nxt not in seen:
                seen.add(nxt)
                stack.append((nxt, iter(sorted(children[nxt]))))
    for n in sorted(names):
        if n not in seen:
            visit(n)

    rep, by_hash = {}, {}
    for n in order:
        canon, auto = [], {}
        for ln in body[n]:
            if DROP_ATTR.match(ln):
                continue
            if ln.startswith("module "):
                canon.append("module X\n")
                continue
            m = CELL.match(ln)
            if m and m.group(2) in rep:
                ln = m.group(1) + rep[m.group(2)] + m.group(3)
            ln = AUTO.sub(lambda m: auto.setdefault(m.group(0), "$A%d" % len(auto)), ln)
            canon.append(ln)
        h = hashlib.sha256("".join(canon).encode()).hexdigest()
        rep[n] = by_hash.setdefault(h, n)
    keep = [n for n, _ in mods if rep[n] == n]
    plain = plain_names(keep)
    with open(dst, "w") as out:
        out.writelines(header)
        for n, ls in mods:
            if rep[n] != n:
                continue
            for ln in ls:
                if ln.startswith("module "):
                    ln = "module %s\n" % plain[n]
                m = CELL.match(ln)
                if m and m.group(2) in rep:
                    ln = m.group(1) + plain[rep[m.group(2)]] + m.group(3)
                out.write(ln)
    base = collections.Counter(n.split("$")[0].lstrip("\\") for n in keep)
    msg = "modules %d -> %d unique\n" % (len(mods), len(keep))
    msg += "".join("  %6d %s\n" % (c, b) for b, c in base.most_common(30))
    sys.stdout.write(msg)
    if report:
        open(report, "w").write(msg)


if __name__ == "__main__":
    main()
