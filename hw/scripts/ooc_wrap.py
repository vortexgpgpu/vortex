#!/usr/bin/env python3
# Copyright © 2019-2026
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

"""Split a design for out-of-context synthesis of its replicated modules.

  ooc_wrap.py --top <top> --rtl <dir> [--min-instances N] <sources.txt> <out dir> <module> [...]

A replicated module (VX_core, VX_compute_slice, ...) is synthesized once, on
its own, and its netlist is read into every instance (xilinx_ooc_link.tcl).
Its interface ports cannot be the ports of that synthesis: an interface port
of a top module elaborates at the interface's default parameters, not the
parent's. So each module M gets a wrapper with plain ports, M__ooc, generated
from the elaborated design (pyslang):

  <out>/<M>/<M>__ooc.sv   M__ooc: one plain port per signal of M's ports, the
                          interfaces built at the parameters the parent gives
                          them, and M inside. The top of M's own synthesis.
  <out>/bb/<file>         M's declaration with its body replaced by an
                          instance of M__ooc, also named M__ooc, which
                          <out>/bb/<M>__ooc_bb.sv declares a black box: the
                          parent's synthesis keeps every instance a cell to
                          read M__ooc's netlist into, found by its name.
  <out>/sources_bb.txt    the list for the parent: every module so replaced.
  <out>/sources_<M>.txt   the list for M's synthesis: M whole, every other
                          named module replaced (a later one inside it is
                          linked into its netlist after it).
  <out>/units.txt         the modules so split, outermost first: a module
                          with fewer than --min-instances instances (default
                          1) is left whole.

Every instance of M must be the same module: the same parameters and the same
widths on every port signal, else the netlist of one would be wrong for
another. The sources are gen_sources.sh's preprocessed copies, which have lost
their modport qualifiers; each interface port's modport is read back from M's
declaration under --rtl.
"""

import argparse
import hashlib
import os
import re
import shlex
import sys

from pyslang import ast, driver

SK = ast.SymbolKind


def read_list(path):
    with open(path) as fh:
        lines = [l.rstrip("\n") for l in fh if l.strip()]
    args, files = [], []
    for l in lines:
        if l.startswith("+define+"):
            args.append("-D" + l[len("+define+"):])
        elif l.startswith("+incdir+"):
            args.append("-I" + l[len("+incdir+"):])
        elif not l.startswith("#"):
            files.append(l)
    return lines, args, files


def elaborate(top, args, files):
    dr = driver.Driver()
    dr.addStandardArgs()
    cmd = ["slang", "--allow-use-before-declare", "--allow-hierarchical-const",
           "--ignore-unknown-modules", "--error-limit=0", "--top", top] + args + files
    if not dr.parseCommandLine(shlex.join(cmd), driver.CommandLineOptions()):
        sys.exit("ooc_wrap.py: bad slang arguments")
    if not (dr.processOptions() and dr.parseAllSources()):
        sys.exit("ooc_wrap.py: cannot parse the sources")
    comp = dr.createCompilation()
    return dr, comp


def instances_of(root, names):
    """Every instance of each named module, in elaboration order. The walk
    stops at a named module: a later one inside it is its inner module."""
    found = {n: [] for n in names}

    def walk(scope):
        for m in scope:
            k = m.kind
            if k == SK.Instance:
                n = m.definition.name
                if n in found:
                    found[n].append(m)
                    inner = set(names) - {n}
                    if inner:
                        walk_inner(m.body, inner)
                    continue
                walk(m.body)
            elif k == SK.GenerateBlock:
                if not m.isUninstantiated:
                    walk(m)
            elif k in (SK.GenerateBlockArray, SK.InstanceArray):
                walk(m)

    def walk_inner(scope, inner):
        for m in scope:
            k = m.kind
            if k == SK.Instance:
                if m.definition.name in inner and not found[m.definition.name]:
                    found[m.definition.name].append(m)
                walk_inner(m.body, inner)
            elif k == SK.GenerateBlock:
                if not m.isUninstantiated:
                    walk_inner(m, inner)
            elif k in (SK.GenerateBlockArray, SK.InstanceArray):
                walk_inner(m, inner)

    for top in root.topInstances:
        walk(top.body)
    return found


def modports(rtl, module):
    """{port: modport} from module's declaration in the unprocessed RTL."""
    decl = re.compile(r"^\s*(?:\(\*[^*]*\*\)\s*)*module\s+%s\b" % re.escape(module), re.M)
    for d, _, names in os.walk(rtl):
        for f in names:
            if not f.endswith((".sv", ".v")):
                continue
            with open(os.path.join(d, f)) as fh:
                text = fh.read()
            m = decl.search(text)
            if not m:
                continue
            end = text.find(");", m.end())
            header = text[m.start():end]
            return dict((p, mp) for _, mp, p in re.findall(
                r"\b(\w+_if)\.(\w+)\s+(\w+)", header))
    sys.exit("ooc_wrap.py: no declaration of %s under %s" % (module, rtl))


def literal(v):
    s = str(v)
    if s.startswith('"') or re.fullmatch(r"-?\d+|\d*'s?[bodh][0-9a-fA-FxXzZ_]+", s):
        return s
    sys.exit("ooc_wrap.py: cannot write parameter value %s" % s)


class Port:
    """One plain port of M__ooc: a signal of one of M's ports."""

    def __init__(self, name, out, width, ref):
        self.name, self.out, self.width, self.ref = name, out, width, ref

    def decl(self):
        rng = "" if self.width == 1 else " [%d:0]" % (self.width - 1)
        return "%s wire%s %s" % ("output" if self.out else "input", rng, self.name)


def describe(inst, mps):
    """M__ooc's ports, the interfaces it builds and the parameters it gives M,
    for one instance."""
    ports, ifaces = [], []
    for p in inst.body.portList:
        if p.kind == SK.Port:
            t = p.type
            if t.isUnpackedArray:
                sys.exit("ooc_wrap.py: %s.%s is an unpacked array" % (inst.definition.name, p.name))
            if p.direction not in (ast.ArgumentDirection.In, ast.ArgumentDirection.Out):
                sys.exit("ooc_wrap.py: %s.%s is neither input nor output" % (inst.definition.name, p.name))
            ports.append(Port(p.name, p.direction == ast.ArgumentDirection.Out, t.bitWidth, p.name))
            continue
        if p.kind != SK.InterfacePort:
            sys.exit("ooc_wrap.py: %s.%s: unsupported port kind %s" % (inst.definition.name, p.name, p.kind))
        mp = mps.get(p.name)
        if mp is None:
            sys.exit("ooc_wrap.py: %s.%s names no modport" % (inst.definition.name, p.name))
        conn, _ = inst.getPortConnection(p).ifaceConn
        if conn.kind == SK.InstanceArray:
            if len(p.declaredRange) != 1:
                sys.exit("ooc_wrap.py: %s.%s: multi-dimensional interface port" % (inst.definition.name, p.name))
            elems = list(conn.elements)
            rng = p.declaredRange[0]
            idx = list(range(rng.left, rng.right + 1) if rng.left <= rng.right
                       else range(rng.left, rng.right - 1, -1))
            if len(idx) != len(elems):
                sys.exit("ooc_wrap.py: %s.%s: %d interfaces on a %d-wide port"
                         % (inst.definition.name, p.name, len(elems), len(idx)))
        else:
            elems, idx = [conn], [None]
        defn = elems[0].definition.name
        params = None
        for i, e in zip(idx, elems):
            ps = [(q.name, literal(q.value)) for q in e.body.parameters if q.isPortParam]
            if params is None:
                params = ps
            elif ps != params:
                sys.exit("ooc_wrap.py: %s.%s: its interfaces differ in parameters"
                         % (inst.definition.name, p.name))
            mod = [m for m in e.body if m.kind == SK.Modport and m.name == mp]
            if not mod:
                sys.exit("ooc_wrap.py: %s has no modport %s" % (defn, mp))
            for s in mod[0]:
                if s.type.isUnpackedArray:
                    sys.exit("ooc_wrap.py: %s.%s is an unpacked array" % (defn, s.name))
                sel = p.name if i is None else "%s[%d]" % (p.name, i)
                flat = p.name if i is None else "%s_%d" % (p.name, i)
                ports.append(Port("%s__%s" % (flat, s.name), s.direction == ast.ArgumentDirection.Out,
                                  s.type.bitWidth, "%s.%s" % (sel, s.name)))
        ifaces.append((p.name, defn, params, idx))
    params = [(q.name, literal(q.value)) for q in inst.body.parameters if q.isPortParam]
    return ports, ifaces, params


def signature(desc):
    ports, ifaces, params = desc
    return ([(p.name, p.out, p.width) for p in ports], ifaces, params)


def wrapper(module, desc):
    ports, ifaces, params = desc
    w = ["// Generated by ooc_wrap.py: %s with plain ports, for its out-of-context synthesis." % module,
         "module %s__ooc (" % module]
    w.append(",\n".join("    " + p.decl() for p in ports))
    w.append(");")
    for name, defn, ps, idx in ifaces:
        pv = ", ".join(".%s(%s)" % kv for kv in ps)
        dim = "" if idx[0] is None else " [%d:%d]" % (idx[0], idx[-1])
        w.append("    %s%s %s%s ();" % (defn, " #(%s)" % pv if pv else "", name, dim))
    for p in ports:
        if p.ref == p.name:
            continue
        w.append("    assign %s = %s;" % ((p.name, p.ref) if p.out else (p.ref, p.name)))
    conns = []
    for p in ports:
        if p.ref == p.name:
            conns.append("        .%s (%s)" % (p.name, p.name))
    for name, _, _, _ in ifaces:
        conns.append("        .%s (%s)" % (name, name))
    pv = ", ".join(".%s(%s)" % kv for kv in params)
    w.append("    %s%s unit (" % (module, " #(%s)" % pv if pv else ""))
    w.append(",\n".join(conns))
    w.append("    );")
    w.append("endmodule")
    return "\n".join(w) + "\n"


def black_box(module, desc):
    ports = desc[0]
    return ("// Generated by ooc_wrap.py: %s__ooc as a black box, read from its own synthesis.\n"
            "(* black_box = \"yes\" *) module %s__ooc (\n%s\n);\nendmodule\n"
            % (module, module, ",\n".join("    " + p.decl() for p in ports)))


def stub_body(module, desc, digest):
    ports = desc[0]
    conns = ",\n".join("        .%s (%s)" % (p.name, p.ref) for p in ports)
    return ("\n    // Generated by ooc_wrap.py: the body is %s__ooc's netlist, read in after synthesis.\n"
            "    // Sources %s: a change to the module's sources changes this file, so\n"
            "    // no cache (the v++ IP cache) takes the parent's netlist for unchanged.\n"
            "    %s__ooc %s__ooc (\n%s\n    );\n" % (module, digest, module, module, conns))


def sources_digest(lines, files):
    """sha256 of the list and of every listed file: what M's netlist is built from."""
    h = hashlib.sha256()
    for l in lines:
        h.update(l.encode() + b"\n")
    for f in files:
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", required=True)
    ap.add_argument("--rtl", required=True, help="the unprocessed RTL, for the modports")
    ap.add_argument("--min-instances", type=int, default=1)
    ap.add_argument("sources")
    ap.add_argument("out")
    ap.add_argument("modules", nargs="+")
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    lines, args, files = read_list(a.sources)
    dr, comp = elaborate(a.top, args, files)
    found = instances_of(comp.getRoot(), a.modules)
    digest = sources_digest(lines, files)

    stubs = {}   # module -> (original file, stubbed text)
    descs = {}
    units = []
    for m in a.modules:
        insts = found[m]
        if not insts:
            sys.exit("ooc_wrap.py: %s has no instance under %s" % (m, a.top))
        if len(insts) < a.min_instances:
            print("out of context: %s left whole, %d instance(s)" % (m, len(insts)))
            continue
        units.append(m)
        mps = modports(a.rtl, m)
        desc = describe(insts[0], mps)
        for i in insts[1:]:
            if signature(describe(i, mps)) != signature(desc):
                sys.exit("ooc_wrap.py: %s and %s are not the same module"
                         % (insts[0].hierarchicalPath, i.hierarchicalPath))
        descs[m] = desc
        syn = insts[0].definition.syntax
        path = dr.sourceManager.getFullPath(syn.sourceRange.start.buffer)
        with open(path) as fh:
            text = fh.read()
        hdr_end = syn.header.sourceRange.end.offset
        end = syn.endmodule.location.offset
        stubs[m] = (str(path), text[:hdr_end] + stub_body(m, desc, digest) + text[end:])
        write(os.path.join(out, m, "%s__ooc.sv" % m), wrapper(m, desc))
        write(os.path.join(out, "bb", "%s__ooc_bb.sv" % m), black_box(m, desc))
        print("out of context: %s, %d instance(s), %d ports, %d bits"
              % (m, len(insts), len(desc[0]), sum(p.width for p in desc[0])))

    def listing(replaced, extra):
        subst = {}
        for m in replaced:
            path, text = stubs[m]
            dst = os.path.join(out, "bb", os.path.basename(path))
            if dst in subst.values():
                sys.exit("ooc_wrap.py: two replaced modules share %s" % os.path.basename(path))
            write(dst, text)
            subst[path] = dst
        res = []
        for l in lines:
            res.append(subst.get(os.path.realpath(l), subst.get(l, l)))
        res += [os.path.join(out, "bb", "%s__ooc_bb.sv" % m) for m in replaced] + extra
        return "\n".join(res) + "\n"

    write(os.path.join(out, "units.txt"), "".join(u + "\n" for u in units))
    write(os.path.join(out, "sources_bb.txt"), listing(units, []))
    for m in units:
        others = [o for o in units if o != m]
        write(os.path.join(out, "sources_%s.txt" % m),
              listing(others, [os.path.join(out, m, "%s__ooc.sv" % m)]))


if __name__ == "__main__":
    main(sys.argv[1:])
