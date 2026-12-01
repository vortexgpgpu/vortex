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
"""Generator of a microcoded (scalar) geometry engine: the same operation graph
geom_setup_gen.py builds for the setup engine (gfx_setup::setup_triangle +
setup_scissor) or geom_prep_prog.py builds for the preparation engine
(gfx_pipe::pipe_prim_setup up to its setup_triangle calls), executed one
primitive at a time on a few shared units instead of a modulo-scheduled
pipeline. The module has the same ports and handshake as the pipelined engine
it replaces (VX_raster_geom_setup / VX_raster_geom_prep), so the same unit
testbenches check it, bit for bit.

Units: F FMA (VX_fma_unit_rtl used without fusion, as add/sub/mul), one
divider, one square root, one conversion unit and one integer multiplier
sharing one issue slot ("misc"), and A ALUs for everything else (compares,
selects, integer and bit logic), one cycle each. Every unit takes its operands
from a register stage, so a unit's result is readable 1 + its latency + 1
cycles after issue. Values live in three register files by type (binary32,
64-bit integers held sign-extended from their width, booleans); the latched
inputs and the constants are read-only entries of the same address spaces.
Registers are allocated by lifetime over the static schedule (linear scan), so
a file holds as many entries as values live at once.

The preparation engine dispatches on the primitive type: one program per type,
each the graph specialized for it (selects on the type folded away, so a
triangle never pays for the line and point quads), all in one microcode ROM.

  geom_useq_gen.py --kernel setup|prep [--fma N] [--alu N] --emit FILE
  geom_useq_gen.py ... --check N --ref geom_setup_ref.so   simulate the
      microcode (schedule + allocation) against the graph's numpy evaluation
"""
import argparse, os, random, struct, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geom_setup_gen as G          # noqa: E402

LAT = {'FMA': 8, 'FDIV': 17, 'FSQRT': 17, 'FCVT': 6, 'IMUL': 2, 'ALU': 0}
MISC = ('FDIV', 'FSQRT', 'FCVT', 'IMUL')


def cls_of(n):
    return {'f': 'F', 'i': 'I', 'b': 'B'}[n.ty]


def unit_of(n):
    c = G.SHARED.get(n.op)
    return c if c else 'ALU'


# ---------------------------------------------------------------------------
# Specialization (constant folding of selects and bool logic on fixed inputs)
# ---------------------------------------------------------------------------

class FoldGraph(G.Graph):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed

    def iin(self, name, w):
        if name in self.fixed:
            return self.ic(self.fixed[name], w)
        return super().iin(name, w)

    def bin_(self, name):
        if name in self.fixed:
            return self.bc(self.fixed[name])
        return super().bin_(name)

    def mk(self, op, args, ty, w=32, attr=None, name=None):
        a = tuple(args)
        C = lambda n: n.op == 'const'
        if op in ('fsel', 'bsel', 'isel') and C(a[0]):
            return a[1] if a[0].attr else a[2]
        if op == 'bnot' and C(a[0]):
            return self.bc(1 - a[0].attr)
        if op in ('band', 'bor'):
            absorb, ident = (0, 1) if op == 'band' else (1, 0)
            if any(C(x) and x.attr == absorb for x in a):
                return self.bc(absorb)
            nc = [x for x in a if not (C(x) and x.attr == ident)]
            if len(nc) == 1:
                return nc[0]
            if not nc:
                return self.bc(ident)
        if op == 'bxor' and all(C(x) for x in a):
            return self.bc(a[0].attr ^ a[1].attr)
        if op == 'ieq' and all(C(x) for x in a):
            return self.bc(int(a[0].attr == a[1].attr))
        if op == 'ilt' and all(C(x) for x in a):
            return self.bc(int(a[0].attr < a[1].attr))
        return super().mk(op, args, ty, w, attr, name)


def build_graph(kernel, fixed=None):
    class M:
        pass
    m = M()
    m.__dict__.update(G.__dict__)
    m.Graph = (lambda: FoldGraph(fixed)) if fixed else G.Graph
    if kernel == 'setup':
        # build() refers to Graph through the module's globals
        saved = G.Graph
        try:
            if fixed:
                G.Graph = lambda: FoldGraph(fixed)
            return G.build()
        finally:
            G.Graph = saved
    import geom_prep_prog
    return geom_prep_prog.build_prep(m)


def live_nodes(g):
    need, stack = set(), [n for _, n in g.outputs]
    while stack:
        n = stack.pop()
        if n.id in need:
            continue
        need.add(n.id)
        stack.extend(n.args)
    return [n for n in g.nodes if n.id in need]


# ---------------------------------------------------------------------------
# One program: list schedule + register allocation
# ---------------------------------------------------------------------------

class Program:
    """Static schedule of graph g on the units, with register allocation.
    ops[t] = list of issued (slot, node); outputs are pre-coloured into the
    output entries `ohome` (name -> (class, entry)) shared by every program."""

    def __init__(self, g, nfma, nalu, ohome, nin, ctl_early=False):
        self.g = g
        live = live_nodes(g)
        self.live = live
        users = {n.id: [] for n in live}
        for n in live:
            for a in n.args:
                if a.id in users:
                    users[a.id].append(n)
        # an output whose node is a constant, an input, or another output's node gets a copy (mov)
        outs, seen = [], {}
        movs = []
        for name, n in g.outputs:
            if n.op in ('in', 'const') or n.id in seen:
                mv = G.Node(-1 - len(movs), 'mov', (n,), n.ty, n.w, None, None)
                mv.users = []
                movs.append(mv)
                users.setdefault(n.id, []).append(mv)
                users[mv.id] = []
                outs.append((name, mv))
            else:
                seen[n.id] = name
                outs.append((name, n))
        self.outs = outs
        ops = [n for n in live if n.op not in ('in', 'const')] + movs
        self.ops = ops
        # priority: longest latency path to the end
        def lat(n):
            return 1 + LAT[unit_of(n)] + 1
        prio = {}
        for n in reversed(ops):
            us = [u for u in users.get(n.id, []) if u.op not in ('in', 'const')]
            prio[n.id] = lat(n) + max([prio[u.id] for u in us] + [0])
        self.users = users
        avail = {}      # node id -> first cycle its value can be read
        for n in live:
            if n.op in ('in', 'const'):
                avail[n.id] = 0
        sched = {}      # node id -> (t, slot)
        pending = {n.id: sum(1 for a in n.args if a.op not in ('in', 'const')) for n in ops}
        ready = [n for n in ops if pending[n.id] == 0]
        byid = {n.id: n for n in ops}
        t = 0
        issued = 0
        self.slots = {'FMA': nfma, 'MISC': 1, 'ALU': nalu}
        busy = {}       # (unitclass, t) -> count, for write-port uniqueness of misc units
        while issued < len(ops):
            cand = sorted([n for n in ready if max([avail[a.id] for a in n.args] + [0]) <= t],
                          key=lambda n: -prio[n.id])
            used = {'FMA': 0, 'MISC': 0, 'ALU': 0}
            for n in cand:
                u = unit_of(n)
                k = 'MISC' if u in MISC else u
                if used[k] >= self.slots[k]:
                    continue
                used[k] += 1
                sched[n.id] = (t, k, used[k] - 1)
                avail[n.id] = t + lat(n)
                ready.remove(n)
                issued += 1
                for us in users.get(n.id, []):
                    if us.id in pending:
                        pending[us.id] -= 1
                        if pending[us.id] == 0:
                            ready.append(byid[us.id])
            t += 1
        self.sched, self.avail = sched, avail
        self.length = max(avail[n.id] for n in ops)   # every result written
        # register allocation: value v occupies its entry from avail(v) to its last read
        last = {}
        for n in ops:
            tn = sched[n.id][0]
            for a in n.args:
                last[a.id] = max(last.get(a.id, -1), tn)
        outids = {n.id: name for name, n in outs}
        self.loc = {}
        nfixed = {c: sum(1 for (cc, _) in ohome.values() if cc == c) for c in 'FIB'}
        events = sorted(ops, key=lambda n: avail[n.id])
        free_at = {c: [] for c in 'FIB'}   # [(free from cycle, entry)]
        top = dict(nfixed)
        for n in events:
            c = cls_of(n)
            if n.id in outids:
                cc, e = ohome[outids[n.id]]
                assert cc == c
                self.loc[n.id] = e
                continue
            a, end = avail[n.id], last.get(n.id, avail[n.id])
            # the write happens at the end of cycle a-1: an entry whose last read is at cycle <= a-1 is free
            pick = None
            for i, (fr, e) in enumerate(free_at[c]):
                # known-bad control (--ctl-early-reuse): reuse an entry in its last read's cycle
                if (fr <= a) if ctl_early else (fr <= a - 1):
                    pick = i
                    break
            if pick is None:
                e = top[c]
                top[c] += 1
            else:
                e = free_at[c].pop(pick)[1]
            self.loc[n.id] = e
            free_at[c].append((end, e))
            free_at[c].sort()
        self.nreg = top


# ---------------------------------------------------------------------------
# The engine: programs, ROM, address spaces
# ---------------------------------------------------------------------------

class Engine:
    def __init__(self, kernel, nfma, nalu, ctl_early=False):
        self.kernel = kernel
        g0 = build_graph(kernel)
        self.g0 = g0
        self.inputs = [n for n in g0.inputs]
        self.outputs = [(name, n) for name, n in g0.outputs]
        # output homes: fixed entries 0.. per class
        self.ohome = {}
        cnt = {'F': 0, 'I': 0, 'B': 0}
        for name, n in self.outputs:
            c = cls_of(n)
            self.ohome[name] = (c, cnt[c])
            cnt[c] += 1
        if kernel == 'prep':
            self.variants = [('prim_type', v) for v in range(4)]
            graphs = [build_graph(kernel, {'prim_type': v}) for v in range(4)]
        else:
            self.variants = [(None, 0)]
            graphs = [g0]
        self.progs = [Program(g, nfma, nalu, self.ohome, len(self.inputs), ctl_early) for g in graphs]
        self.nreg = {c: max(p.nreg[c] for p in self.progs) for c in 'FIB'}
        # read-only entries: inputs by name, constants by (class, value)
        self.in_idx = {c: {} for c in 'FIB'}
        for n in self.inputs:
            c = cls_of(n)
            self.in_idx[c][n.name] = len(self.in_idx[c])
        self.consts = {c: {} for c in 'FIB'}
        for p in self.progs:
            for n in p.live:
                if n.op == 'const':
                    v = n.attr if n.ty != 'i' else n.attr
                    self.consts[cls_of(n)].setdefault(v, len(self.consts[cls_of(n)]))
        self.nfma, self.nalu = nfma, nalu

    def addr(self, prog, n):
        """Read address of value n in its class's address space."""
        c = cls_of(n)
        if n.op == 'in':
            return self.nreg[c] + self.in_idx[c][n.name]
        if n.op == 'const':
            return self.nreg[c] + len(self.in_idx[c]) + self.consts[c][n.attr]
        return prog.loc[n.id]

    def aspace(self, c):
        return self.nreg[c] + len(self.in_idx[c]) + len(self.consts[c])


# ---------------------------------------------------------------------------
# Microcode-level simulation (checks schedule + allocation against evaluate())
# ---------------------------------------------------------------------------

def simulate(eng, prog, inp):
    import numpy as np
    f32 = np.float32
    rf = {c: [None] * eng.nreg[c] for c in 'FIB'}
    g = prog.g

    def rd(n):
        if n.op == 'in':
            v = inp[n.name]
            return _fromb(v) if n.ty == 'f' else _canon(int(v), n)
        if n.op == 'const':
            return _fromb(n.attr) if n.ty == 'f' else n.attr
        v = rf[cls_of(n)][prog.loc[n.id]]
        assert v is not None and v[0] == n.id, (n, v, 'clobbered')
        return v[1]

    pend = []   # (write cycle, class, entry, node id, value)
    order = sorted(prog.ops, key=lambda n: prog.sched[n.id][0])
    T = prog.length
    oi = 0
    for t in range(T + 1):
        # writes due at the end of cycle t-1 become visible at t
        for w in [w for w in pend if w[0] == t]:
            rf[w[1]][w[2]] = (w[3], w[4])
        pend = [w for w in pend if w[0] != t]
        while oi < len(order) and prog.sched[order[oi].id][0] == t:
            n = order[oi]
            oi += 1
            v = _op(n, [rd(a) for a in n.args])
            pend.append((prog.avail[n.id], cls_of(n), prog.loc[n.id], n.id, v))
    for w in pend:
        rf[w[1]][w[2]] = (w[3], w[4])
    res = {}
    for name, n in prog.outs:
        c, e = eng.ohome[name]
        v = rf[c][e]
        assert v is not None and v[0] == n.id, (name, 'output clobbered')
        x = v[1]
        res[name] = _fbits(x) if n.ty == 'f' else (int(x) & 0xffffffff)
    return res


def _fromb(b):
    import numpy as np
    return np.array(b & 0xffffffff, dtype=np.uint32).view(np.float32)[()]


def _fbits(x):
    import numpy as np
    return int(np.array(x, dtype=np.float32).view(np.uint32))


def _wrap(v, w):
    v &= (1 << w) - 1
    return v - (1 << w) if v >> (w - 1) else v


def _canon(v, n):
    return _wrap(v, min(n.w, 64)) if n.ty == 'i' else v


def _op(n, a):
    # one node's value from its operands' values, as geom_setup_gen.evaluate computes it
    import numpy as np
    if n.op == 'mov':
        return a[0]
    g = G.Graph()
    ins = []
    for x, src in zip(a, n.args):
        nm = f'a{len(ins)}'
        if src.ty == 'f':
            ins.append(g.fin(nm))
        elif src.ty == 'b':
            ins.append(g.bin_(nm))
        else:
            ins.append(g.iin(nm, src.w))
    m = G.Node(len(g.nodes), n.op, tuple(ins), n.ty, n.w, n.attr, None)
    g.nodes.append(m)
    g.outputs.append(('r', m))
    vals = {}
    for x, i in zip(a, ins):
        vals[i.name] = _fbits(x) if i.ty == 'f' else int(x)
    import geom_setup_gen
    # evaluate returns u32 for ints; recompute the exact value for ints instead
    if n.ty == 'i':
        r = _int_eval(n, a)
        return r
    r = geom_setup_gen.evaluate(g, vals)['r']
    return _fromb(r) if n.ty == 'f' else r


def _int_eval(n, a):
    import math
    o = n.op
    if o == 'f2i':
        x = float(a[0])
        if x != x:
            v = 2**31 - 1
        else:
            if abs(x) == float('inf'):
                q = x
            elif n.attr == 'rtz':
                q = math.trunc(x)
            elif n.attr == 'rdn':
                q = math.floor(x)
            else:
                q = math.ceil(x)
            v = 2**31 - 1 if q >= 2**31 else (-2**31 if q < -2**31 else int(q))
        return _wrap(v, n.w) if n.w < 32 else v
    if o in ('isel',):
        v = a[1] if a[0] else a[2]
    elif o == 'iadd': v = a[0] + a[1]
    elif o == 'isub': v = a[0] - a[1]
    elif o == 'ineg': v = -a[0]
    elif o == 'iabs': v = abs(a[0])
    elif o == 'imul': v = a[0] * a[1]
    elif o == 'ishl': v = a[0] << n.attr
    elif o == 'ishr': v = a[0] >> n.attr
    elif o == 'ishrv': v = a[0] >> a[1]
    elif o == 'idiv2': x = a[0]; v = -((-x) // 2) if x < 0 else x // 2
    elif o == 'itrunc': v = a[0]
    elif o == 'iand': v = a[0] & n.attr
    elif o == 'ishcnt30':
        x, s = a[0], 0
        while (x >> s) >= (1 << 30):
            s += 1
        v = s
    elif o == 'bool2i': v = a[0]
    elif o == 'fbits': v = _fbits(a[0])
    else:
        raise ValueError(o)
    return _wrap(v, min(n.w, 64))


# ---------------------------------------------------------------------------
# SystemVerilog
# ---------------------------------------------------------------------------

ALU_FOPS = ('fabs', 'fneg', 'fsel', 'ibitsf', 'movf')
ALU_BOPS = ('flt', 'fle', 'feq', 'fisfinite', 'bnot', 'band', 'bor', 'bxor', 'bsel', 'ilt', 'ieq', 'movb')


def alu_kind(n):
    if n.op == 'mov':
        return 'mov' + cls_of(n).lower()
    return n.op


def alu_ports(n):
    """(x, y, z) operands of an ALU op: x drives fa/ia/bb, y fb/ib/bc, z ba."""
    o, a = n.op, n.args
    if o == 'mov':
        c = cls_of(n)
        return (a[0], None, None) if c != 'B' else (None, None, a[0])
    if o in ('fsel', 'isel'):
        return (a[1], a[2], a[0])
    if o == 'bsel':
        return (a[1], a[2], a[0])
    if o in ('band', 'bor', 'bxor'):
        return (a[1], None, a[0])
    if o in ('bnot', 'bool2i'):
        return (None, None, a[0])
    if len(a) == 1:
        return (a[0], None, None)
    if len(a) == 2:
        return (a[0], a[1], None)
    raise ValueError(o)


def emit(eng, path, module, title):
    L = []
    w = L.append
    progs = eng.progs
    kinds = sorted({alu_kind(n) for p in progs for n in p.ops if unit_of(n) == 'ALU'})
    kid = {k: i for i, k in enumerate(kinds)}
    KB = max(1, (len(kinds) - 1).bit_length())
    AW = {c: max(1, (eng.aspace(c) - 1).bit_length()) for c in 'FIB'}
    RW = {c: max(1, (max(eng.nreg[c], 1) - 1).bit_length()) for c in 'FIB'}
    # int widths and immediates
    imm_vals = sorted({(n.op, n.attr) for p in progs for n in p.ops if n.op in ('ishl', 'ishr', 'iand')})
    IMMB = 6
    masks = sorted({n.attr for p in progs for n in p.ops if n.op == 'iand'})
    misc_units = sorted({unit_of(n) for p in progs for n in p.ops if unit_of(n) in MISC})
    has = lambda u: u in misc_units
    imul_wa = max([n.args[0].w for p in progs for n in p.ops if n.op == 'imul'] + [2])
    imul_wb = max([n.args[1].w for p in progs for n in p.ops if n.op == 'imul'] + [2])
    WB = 7   # integer write width field (1..64)

    # ---- microword layout ----
    fields = []    # (name, width)
    def fld(name, wd):
        fields.append((name, wd))
    for s in range(eng.nfma):
        fld(f'fma{s}_v', 1); fld(f'fma{s}_op', 2); fld(f'fma{s}_a', AW['F']); fld(f'fma{s}_b', AW['F'])
        fld(f'fma{s}_we', 1); fld(f'fma{s}_wa', RW['F'])
    fld('mi_v', 1); fld('mi_u', 2); fld('mi_m', 4)
    MA = max(AW['F'], AW['I'])
    fld('mi_a', MA); fld('mi_b', MA)
    for u in misc_units:
        cl = 'F' if u in ('FDIV', 'FSQRT') else ('I' if u == 'IMUL' else None)
        if u == 'FCVT':
            fld('cvt_wef', 1); fld('cvt_wei', 1); fld('cvt_waf', RW['F']); fld('cvt_wai', RW['I']); fld('cvt_ww', WB)
        else:
            fld(f'{u.lower()}_we', 1); fld(f'{u.lower()}_wa', RW[cl])
            if u == 'IMUL':
                fld('imul_ww', WB)
    for s in range(eng.nalu):
        fld(f'alu{s}_v', 1); fld(f'alu{s}_k', KB); fld(f'alu{s}_imm', IMMB)
        XA = max(AW.values())
        fld(f'alu{s}_x', XA); fld(f'alu{s}_y', XA); fld(f'alu{s}_z', AW['B'])
        fld(f'alu{s}_wc', 2); fld(f'alu{s}_wa', max(RW.values())); fld(f'alu{s}_ww', WB)
    fld('last', 1)
    UW = sum(wd for _, wd in fields)
    off = {}
    o = 0
    for name, wd in fields:
        off[name] = (o, wd)
        o += wd

    # ---- ROM contents ----
    rom = []
    entries = []
    misc_code = {'FDIV': 0, 'FSQRT': 1, 'FCVT': 2, 'IMUL': 3}
    for p in progs:
        base = len(rom)
        entries.append(base)
        words = [dict() for _ in range(p.length + 1)]
        for n in p.ops:
            t, k, s = p.sched[n.id]
            u = unit_of(n)
            wt = p.avail[n.id] - 1           # the cycle the result is written (end of)
            c = cls_of(n)
            if u == 'FMA':
                words[t][f'fma{s}_v'] = 1
                words[t][f'fma{s}_op'] = {'fadd': 0, 'fsub': 1, 'fmul': 2}[n.op]
                words[t][f'fma{s}_a'] = eng.addr(p, n.args[0])
                words[t][f'fma{s}_b'] = eng.addr(p, n.args[1])
                words[wt][f'fma{s}_we'] = 1
                words[wt][f'fma{s}_wa'] = p.loc[n.id]
            elif u in MISC:
                words[t]['mi_v'] = 1
                words[t]['mi_u'] = misc_code[u]
                if u == 'FCVT':
                    mode = {'f2i': {'rtz': 0, 'rdn': 1, 'rup': 2}.get(n.attr, 0), 'i2f': 4, 'i2fu': 5}[n.op]
                    words[t]['mi_m'] = mode
                    if n.op == 'f2i':
                        words[t]['mi_a'] = eng.addr(p, n.args[0])
                        words[wt]['cvt_wei'] = 1; words[wt]['cvt_wai'] = p.loc[n.id]; words[wt]['cvt_ww'] = min(n.w, 64)
                    else:
                        words[t]['mi_a'] = eng.addr(p, n.args[0])
                        words[wt]['cvt_wef'] = 1; words[wt]['cvt_waf'] = p.loc[n.id]
                elif u == 'IMUL':
                    words[t]['mi_a'] = eng.addr(p, n.args[0]); words[t]['mi_b'] = eng.addr(p, n.args[1])
                    words[wt]['imul_we'] = 1; words[wt]['imul_wa'] = p.loc[n.id]; words[wt]['imul_ww'] = min(n.w, 64)
                else:
                    words[t]['mi_a'] = eng.addr(p, n.args[0])
                    if u == 'FDIV':
                        words[t]['mi_b'] = eng.addr(p, n.args[1])
                    words[wt][f'{u.lower()}_we'] = 1; words[wt][f'{u.lower()}_wa'] = p.loc[n.id]
            else:
                words[t][f'alu{s}_v'] = 1
                words[t][f'alu{s}_k'] = kid[alu_kind(n)]
                imm = n.attr if n.op in ('ishl', 'ishr') else (masks.index(n.attr) if n.op == 'iand' else 0)
                assert imm < (1 << IMMB)
                words[t][f'alu{s}_imm'] = imm
                x, y, z = alu_ports(n)
                for nm, v in (('x', x), ('y', y)):
                    if v is not None:
                        words[t][f'alu{s}_{nm}'] = eng.addr(p, v)
                if z is not None:
                    assert cls_of(z) == 'B'
                    words[t][f'alu{s}_z'] = eng.addr(p, z)
                words[wt][f'alu{s}_wc'] = {'F': 1, 'I': 2, 'B': 3}[c]
                words[wt][f'alu{s}_wa'] = p.loc[n.id]
                words[wt][f'alu{s}_ww'] = min(n.w, 64) if c == 'I' else 0
        words[-1]['last'] = 1
        for wd in words:
            v = 0
            for name, val in wd.items():
                o_, w_ = off[name]
                assert 0 <= val < (1 << w_), (name, val, w_)
                v |= val << o_
            rom.append(v)
    PCW = max(1, (len(rom) - 1).bit_length())

    w('// Generated by hw/scripts/geom_useq_gen.py -- do not edit.')
    w('//')
    for ln in title:
        w('// ' + ln)
    w(f'// Microcoded: {eng.nfma} FMA, misc slot ({", ".join(misc_units)}), {eng.nalu} ALU; register files '
      f'F {eng.nreg["F"]} x 32, I {eng.nreg["I"]} x 64, B {eng.nreg["B"]} x 1; ROM {len(rom)} x {UW} bits.')
    for (k, v), p in zip(eng.variants, progs):
        w(f'//   program {k}={v}: {p.length + 1} cycles, {len(p.ops)} operations' if k else
          f'//   program: {p.length + 1} cycles, {len(p.ops)} operations')
    w('')
    w('`include "VX_fpu_define.vh"')
    w('')
    w(f'module {module} import VX_gpu_pkg::*; #(')
    w('    parameter USE_DSP = 0')
    w(') (')
    w('    input  wire clk,')
    w('    input  wire reset,')
    w('')
    w('    input  wire in_valid,')
    w('    output wire in_ready,')
    for n in eng.inputs:
        wd = 1 if n.ty == 'b' else (32 if n.ty == 'f' else n.w)
        w(f'    input  wire [{wd - 1}:0] in_{n.name},')
    w('')
    w('    output wire out_valid,')
    w('    input  wire out_ready,')
    outs = []
    for name, n in eng.outputs:
        wd = 1 if n.ty == 'b' else 32
        outs.append(f'    output wire [{wd - 1}:0] out_{name}')
    w(',\n'.join(outs))
    w(');')
    w('    /* verilator lint_off UNUSEDSIGNAL */')
    w('    /* verilator lint_off UNUSEDPARAM */')
    w('    function automatic logic f_nan(input logic [30:0] a);')
    w("        f_nan = (a[30:23] == 8'hff) && (a[22:0] != 0);")
    w('    endfunction')
    w('    function automatic logic f_eq(input logic [31:0] a, input logic [31:0] b);')
    w('        f_eq = !f_nan(a[30:0]) && !f_nan(b[30:0]) && ((a == b) || ((a[30:0] == 0) && (b[30:0] == 0)));')
    w('    endfunction')
    w('    function automatic logic f_lt(input logic [31:0] a, input logic [31:0] b);')
    w('        if (f_nan(a[30:0]) || f_nan(b[30:0]) || ((a[30:0] == 0) && (b[30:0] == 0)))')
    w("            f_lt = 1'b0;")
    w('        else if (a[31] != b[31])')
    w('            f_lt = a[31];')
    w('        else if (a[31] == 0)')
    w('            f_lt = (a[30:0] < b[30:0]);')
    w('        else')
    w('            f_lt = (a[30:0] > b[30:0]);')
    w('    endfunction')
    for ln in G.SV_FAST_INT:
        w(ln)
    w('    // sign-extend the low w bits of x (w = 1..64)')
    w(f'    function automatic logic [63:0] sext(input logic [63:0] x, input logic [{WB - 1}:0] wd);')
    w('        logic [63:0] m;')
    w("        m = (wd >= 64) ? 64'h0 : ({64{1'b1}} << wd);")
    w("        sext = (wd >= 64) ? x : ((x & ~m) | (x[wd - 1] ? m : 64'h0));")
    w('    endfunction')
    w('')
    w(f'    localparam UW = {UW};')
    w(f'    localparam PCW = {PCW};')
    w(f'    localparam ROM_N = {len(rom)};')
    # ROM
    # the ROM's output is registered: the word at pc issues the next cycle
    w(f'    logic [UW-1:0] rom_q, uw;')
    w(f'    logic [PCW-1:0] pc;')
    w('    always_comb begin')
    w("        case (pc)")
    for i, v in enumerate(rom):
        if v:
            w(f"        {PCW}'d{i}: rom_q = {UW}'h{v:x};")
    w("        default: rom_q = '0;")
    w('        endcase')
    w('    end')
    for name, (o_, w_) in off.items():
        w(f'    wire [{w_ - 1}:0] u_{name} = uw[{o_ + w_ - 1}:{o_}];')
    w('')
    # control
    w('    logic busy, done, uwv;')
    w('    assign in_ready = ~busy;')
    w('    assign out_valid = done;')
    w('    wire in_fire = in_valid && in_ready;')
    if eng.kernel == 'prep':
        ent = ', '.join(f"{PCW}'d{e}" for e in reversed(entries))
        w(f'    wire [3:0][PCW-1:0] entry = {{{ent}}};')
        w('    wire [PCW-1:0] pc0 = entry[in_prim_type[1:0]];')
    else:
        w(f"    wire [PCW-1:0] pc0 = {PCW}'d0;")
    w('    always_ff @(posedge clk) begin')
    w('        if (reset) begin')
    w("            busy <= 1'b0;")
    w("            done <= 1'b0;")
    w("            uwv  <= 1'b0;")
    w('        end else begin')
    w('            if (in_fire) begin')
    w("                busy <= 1'b1;")
    w('                pc   <= pc0;')
    w("                uwv  <= 1'b0;")
    w('            end else if (busy && ~done) begin')
    w('                uw  <= rom_q;')
    w("                pc  <= pc + PCW'(1);")
    w("                uwv <= 1'b1;")
    w('                if (uwv && u_last) begin')
    w("                    done <= 1'b1;")
    w("                    uwv  <= 1'b0;")
    w('                end')
    w('            end else if (done && out_ready) begin')
    w("                done <= 1'b0;")
    w("                busy <= 1'b0;")
    w('            end')
    w('        end')
    w('    end')
    w("    wire run = uwv;")
    w('')
    # register files + read-only entries
    for c, wd in (('F', 32), ('I', 64), ('B', 1)):
        nr = max(eng.nreg[c], 1)
        w(f'    logic [{wd - 1}:0] rf{c.lower()} [0:{nr - 1}];')
        ins = [n for n in eng.inputs if cls_of(n) == c]
        w(f'    logic [{wd - 1}:0] in{c.lower()} [0:{max(len(ins), 1) - 1}];')
    w('    always_ff @(posedge clk) begin')
    w('        if (in_fire) begin')
    for n in eng.inputs:
        c = cls_of(n)
        i = eng.in_idx[c][n.name]
        if c == 'I':
            w(f"            ini[{i}] <= 64'(signed'(in_{n.name}));")
        else:
            w(f'            in{c.lower()}[{i}] <= in_{n.name};')
    w('        end')
    w('    end')
    for c, wd in (('F', 32), ('I', 64), ('B', 1)):
        nr, ni = eng.nreg[c], len(eng.in_idx[c])
        lc = c.lower()
        w(f'    function automatic logic [{wd - 1}:0] rd{lc}(input logic [{AW[c] - 1}:0] a);')
        w('        case (a)')
        for e in range(nr):
            w(f"        {AW[c]}'d{e}: rd{lc} = rf{lc}[{e}];")
        for nm, i in eng.in_idx[c].items():
            w(f"        {AW[c]}'d{nr + i}: rd{lc} = in{lc}[{i}];")
        for v, i in eng.consts[c].items():
            lit = f"32'h{v:08x}" if c == 'F' else (f"1'b{v}" if c == 'B' else
                                                     (f"64'sd{v}" if v >= 0 else f"-64'sd{-v}"))
            w(f"        {AW[c]}'d{nr + ni + i}: rd{lc} = {lit};")
        w(f"        default: rd{lc} = 'x;")
        w('        endcase')
        w('    endfunction')
    w('')
    # FMA units
    for s in range(eng.nfma):
        w(f'    logic [31:0] fma{s}_a, fma{s}_b, fma{s}_r;')
        w(f'    logic [1:0] fma{s}_op;')
        w('    always_ff @(posedge clk) begin')
        w(f'        fma{s}_a <= rdf(u_fma{s}_a); fma{s}_b <= rdf(u_fma{s}_b); fma{s}_op <= u_fma{s}_op;')
        w('    end')
        w(f'    `UNUSED_VAR (u_fma{s}_v)')
        w(f'    VX_fma_unit_rtl #(.LATENCY({LAT["FMA"]}), .MAN_BITS(23), .EXP_BITS(8), .USE_DSP(USE_DSP)) fma{s} (')
        w(f"        .clk(clk), .reset(reset), .enable(1'b1), .mask(1'b1),")
        w(f"        .op_type(fma{s}_op[1] ? INST_FPU_MUL : INST_FPU_ADD), .op_mod(fma{s}_op[0]),")
        w(f"        .frm(INST_FRM_RNE), .dataa(fma{s}_a), .datab(fma{s}_b), .datac(32'h0), .result(fma{s}_r), `UNUSED_PIN(fflags));")
    # misc
    w('    logic [31:0] mi_af, mi_bf;')
    w('    logic [63:0] mi_ai, mi_bi;')
    w('    logic [3:0] mi_m;')
    w('    always_ff @(posedge clk) begin')
    w(f"        mi_af <= rdf(u_mi_a[{AW['F'] - 1}:0]); mi_bf <= rdf(u_mi_b[{AW['F'] - 1}:0]);")
    w(f"        mi_ai <= rdi(u_mi_a[{AW['I'] - 1}:0]); mi_bi <= rdi(u_mi_b[{AW['I'] - 1}:0]); mi_m <= u_mi_m;")
    w('    end')
    w('    `UNUSED_VAR ({u_mi_v, u_mi_u})')
    unused_misc = []
    if has('FDIV'):
        w('    logic [31:0] fdiv_r;')
        w(f'    VX_fdiv_unit_rtl #(.LATENCY({LAT["FDIV"]}), .FLEN(32), .USE_DSP(USE_DSP)) fdiv (')
        w("        .clk(clk), .reset(reset), .enable(1'b1), .mask(1'b1), .fmt(INST_FMT_S), .frm(INST_FRM_RNE),")
        w('        .dataa(mi_af), .datab(mi_bf), .result(fdiv_r), `UNUSED_PIN(fflags));')
    else:
        unused_misc.append('mi_bf')
    if has('FSQRT'):
        w('    logic [31:0] fsqrt_r;')
        w(f'    VX_fsqrt_unit_rtl #(.LATENCY({LAT["FSQRT"]}), .FLEN(32), .USE_DSP(USE_DSP)) fsqrt (')
        w("        .clk(clk), .reset(reset), .enable(1'b1), .mask(1'b1), .fmt(INST_FMT_S), .frm(INST_FRM_RNE),")
        w('        .dataa(mi_af), .result(fsqrt_r), `UNUSED_PIN(fflags));')
    if has('FCVT'):
        w('    logic [`VX_CFG_XLEN-1:0] cvt_rx;')
        w('    wire cvt_itof = mi_m[2];')
        w("    wire [INST_FRM_BITS-1:0] cvt_frm = mi_m[2] ? INST_FRM_RNE : (mi_m[1:0] == 2'd1 ? INST_FRM_RDN : (mi_m[1:0] == 2'd2 ? INST_FRM_RUP : INST_FRM_RTZ));")
        w(f'    VX_fcvt_unit #(.LATENCY({LAT["FCVT"]}), .FLEN(32), .OUT_REG(1)) fcvt (')
        w("        .clk(clk), .reset(reset), .enable(1'b1), .mask(1'b1), .frm(cvt_frm),")
        w("        .is_itof(cvt_itof), .is_ftoi(~cvt_itof), .is_f2f(1'b0), .is_signed(~(mi_m[2] & mi_m[0])),")
        w("        .src_fmt(INST_FMT_S), .dst_fmt(INST_FMT_S), .dataa(cvt_itof ? `VX_CFG_XLEN'(mi_ai[31:0]) : `VX_CFG_XLEN'(signed'(mi_af))),")
        w('        .result(cvt_rx), `UNUSED_PIN(fflags));')
        w('    wire [31:0] cvt_r = cvt_rx[31:0];')
        w('    `UNUSED_VAR (cvt_rx)')
    if has('IMUL'):
        w(f'    logic signed [{imul_wa + imul_wb - 1}:0] imul_r;')
        w(f'    VX_raster_geom_imul #(.A_WIDTH({imul_wa}), .B_WIDTH({imul_wb}), .LATENCY({LAT["IMUL"]})) imul (')
        w(f"        .clk(clk), .enable(1'b1), .dataa(mi_ai[{imul_wa - 1}:0]), .datab(mi_bi[{imul_wb - 1}:0]), .result(imul_r));")
    w('    `UNUSED_VAR ({mi_ai, mi_bi, mi_af, mi_bf, mi_m})')
    # ALUs
    for s in range(eng.nalu):
        w(f'    logic [31:0] a{s}_fa, a{s}_fb;')
        w(f'    logic [63:0] a{s}_ia, a{s}_ib;')
        w(f'    logic a{s}_ba, a{s}_bb, a{s}_bc;')
        w(f'    logic [{KB - 1}:0] a{s}_k;')
        w(f'    logic [{IMMB - 1}:0] a{s}_imm;')
        w('    always_ff @(posedge clk) begin')
        w(f"        a{s}_fa <= rdf(u_alu{s}_x[{AW['F'] - 1}:0]); a{s}_fb <= rdf(u_alu{s}_y[{AW['F'] - 1}:0]);")
        w(f"        a{s}_ia <= rdi(u_alu{s}_x[{AW['I'] - 1}:0]); a{s}_ib <= rdi(u_alu{s}_y[{AW['I'] - 1}:0]);")
        w(f"        a{s}_bb <= rdb(u_alu{s}_x[{AW['B'] - 1}:0]); a{s}_bc <= rdb(u_alu{s}_y[{AW['B'] - 1}:0]); a{s}_ba <= rdb(u_alu{s}_z);")
        w(f'        a{s}_k <= u_alu{s}_k; a{s}_imm <= u_alu{s}_imm;')
        w('    end')
        w(f'    `UNUSED_VAR (u_alu{s}_v)')
        w(f'    logic [63:0] a{s}_r;')
        w('    always_comb begin')
        w(f"        a{s}_r = 'x;")
        w(f'        case (a{s}_k)')
        fa, fb, ia, ib, ba, bb, bc = (f'a{s}_fa', f'a{s}_fb', f'a{s}_ia', f'a{s}_ib', f'a{s}_ba', f'a{s}_bb', f'a{s}_bc')
        imm = f'a{s}_imm'
        for k in kinds:
            e = {
                'fabs': f"{{32'h0, 1'b0, {fa}[30:0]}}",
                'fneg': f"{{32'h0, ~{fa}[31], {fa}[30:0]}}",
                'movf': f"{{32'h0, {fa}}}",
                'movi': ia,
                'movb': f"64'({ba})",
                'flt': f'64\'(f_lt({fa}, {fb}))',
                'fle': f'64\'(f_lt({fa}, {fb}) || f_eq({fa}, {fb}))',
                'feq': f'64\'(f_eq({fa}, {fb}))',
                'fisfinite': f"64'({fa}[30:23] != 8'hff)",
                'fsel': f"{{32'h0, ({ba} ? {fa} : {fb})}}",
                'bsel': f"64'({ba} ? {bb} : {bc})",
                'isel': f'({ba} ? {ia} : {ib})',
                'bnot': f"64'(~{ba})",
                'band': f"64'({ba} & {bb})",
                'bor': f"64'({ba} | {bb})",
                'bxor': f"64'({ba} ^ {bb})",
                'iadd': f"64'(f_add({{{ia}[63], {ia}}}, {{{ib}[63], {ib}}}, 1'b0))",
                'isub': f"64'(f_add({{{ia}[63], {ia}}}, ~{{{ib}[63], {ib}}}, 1'b1))",
                'ineg': f"64'(f_add(65'd0, ~{{{ia}[63], {ia}}}, 1'b1))",
                'iabs': f"64'(f_add({{{ia}[63], {ia}}} ^ {{65{{{ia}[63]}}}}, 65'd0, {ia}[63]))",
                'ishl': f'({ia} << {imm})',
                'ishr': f"64'($signed({ia}) >>> {imm})",
                'ishrv': f"64'($signed({ia}) >>> {ib}[6:0])",
                'idiv2': f"64'($signed(f_add({{{ia}[63], {ia}}}, 65'd0, {ia}[63])) >>> 1)",
                'itrunc': ia,
                'iand': f"({ia} & " + ('(' + ' : '.join(f"{imm} == {IMMB}'d{i} ? 64'h{m:x}" for i, m in enumerate(masks)) + " : 64'h0))" if masks else "64'h0)"),
                'ilt': f"64'(f_slt({{{ia}[63], {ia}}}, {{{ib}[63], {ib}}}))",
                'ieq': f"64'({ia} == {ib})",
                'ishcnt30': None,
                'fbits': f"{{32'h0, {fa}}}",
                'ibitsf': f"{{32'h0, {ia}[31:0]}}",
                'bool2i': f"64'({ba})",
            }[k]
            if k == 'ishcnt30':
                e = f"((f_bitlen({ia}) > 7'd30) ? 64'(f_bitlen({ia}) - 7'd30) : 64'd0)"
            w(f"        {KB}'d{kid[k]}: a{s}_r = {e};")
        w('        default:;')
        w('        endcase')
        w('    end')
    w('')
    # writes
    w('    always_ff @(posedge clk) begin')
    w('        if (run) begin')
    for s in range(eng.nfma):
        w(f'            if (u_fma{s}_we) rff[u_fma{s}_wa] <= fma{s}_r;')
    if has('FDIV'):
        w('            if (u_fdiv_we) rff[u_fdiv_wa] <= fdiv_r;')
    if has('FSQRT'):
        w('            if (u_fsqrt_we) rff[u_fsqrt_wa] <= fsqrt_r;')
    if has('FCVT'):
        w('            if (u_cvt_wef) rff[u_cvt_waf] <= cvt_r;')
        w("            if (u_cvt_wei) rfi[u_cvt_wai] <= sext(64'(signed'(cvt_r)), u_cvt_ww);")
    if has('IMUL'):
        w("            if (u_imul_we) rfi[u_imul_wa] <= sext(64'(imul_r), u_imul_ww);")
    for s in range(eng.nalu):
        w(f"            case (u_alu{s}_wc)")
        w(f"            2'd1: rff[u_alu{s}_wa[{RW['F'] - 1}:0]] <= a{s}_r[31:0];")
        w(f"            2'd2: rfi[u_alu{s}_wa[{RW['I'] - 1}:0]] <= sext(a{s}_r, u_alu{s}_ww);")
        w(f"            2'd3: rfb[u_alu{s}_wa[{RW['B'] - 1}:0]] <= a{s}_r[0];")
        w('            default:;')
        w('            endcase')
    w('        end')
    w('    end')
    w('')
    for name, n in eng.outputs:
        c, e = eng.ohome[name]
        if c == 'F':
            w(f'    assign out_{name} = rff[{e}];')
        elif c == 'B':
            w(f'    assign out_{name} = rfb[{e}];')
        else:
            w(f'    assign out_{name} = rfi[{e}][31:0];')
    w('')
    w('endmodule')
    open(path, 'w').write('\n'.join(L) + '\n')
    return len(rom), UW


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kernel', choices=['setup', 'prep'], default='setup')
    ap.add_argument('--fma', type=int, default=1)
    ap.add_argument('--alu', type=int, default=2)
    ap.add_argument('--emit')
    ap.add_argument('--module')
    ap.add_argument('--check', type=int, default=0)
    ap.add_argument('--ref')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--ctl-early-reuse', action='store_true', help='known-bad control: off-by-one register reuse')
    a = ap.parse_args()
    eng = Engine(a.kernel, a.fma, a.alu, a.ctl_early_reuse)
    for (k, v), p in zip(eng.variants, eng.progs):
        cnt = {}
        for n in p.ops:
            u = unit_of(n)
            cnt[u] = cnt.get(u, 0) + 1
        print(f'{a.kernel} {k}={v}: {p.length + 1} cycles, ops {cnt}, regs {p.nreg}')
    print(f'register files {eng.nreg}, address spaces F {eng.aspace("F")} I {eng.aspace("I")} B {eng.aspace("B")}')
    if a.check:
        bad = 0
        if a.kernel == 'setup':
            from geom_setup_vectors import gen_vectors
            vecs = gen_vectors(a.check, a.seed, a.ref)
            for i, inp in enumerate(vecs):
                ref = G.evaluate(eng.g0, inp)
                got = simulate(eng, eng.progs[0], inp)
                if ref != got:
                    bad += 1
                    if bad <= 5:
                        print('mismatch', i, {k: (hex(ref[k]), hex(got[k])) for k in ref if ref[k] != got[k]})
        else:
            import geom_setup_vectors as V
            for i in range(a.check):
                cat, inp = V.prim_vector(a.ref, a.seed, i)
                pin = {n.name: inp[n.name] for n in eng.g0.inputs}
                ref = G.evaluate(eng.g0, pin)
                pt = pin['prim_type'] & 3
                got = simulate(eng, eng.progs[pt], pin)
                if ref != got:
                    bad += 1
                    if bad <= 5:
                        print('mismatch', i, cat, {k: (hex(ref[k]), hex(got[k])) for k in ref if ref[k] != got[k]})
        print(f'check: {a.check - bad}/{a.check} match')
        sys.exit(1 if bad else 0)
    if a.emit:
        title = (['Triangle setup engine of the geometry front end (gfx_setup::setup_triangle, coverage only,',
                  '+ setup_scissor), bit-exact, microcoded: one triangle at a time.'] if a.kernel == 'setup' else
                 ['Primitive preparation engine of the geometry front end (gfx_pipe::pipe_prim_setup up to its',
                  'setup_triangle calls), bit-exact, microcoded: one primitive at a time, one program per type.'])
        n, uw = emit(eng, a.emit, a.module or ('VX_raster_geom_setup' if a.kernel == 'setup' else 'VX_raster_geom_prep'), title)
        print(f'emitted {a.emit}: ROM {n} x {uw}')


if __name__ == '__main__':
    main()
