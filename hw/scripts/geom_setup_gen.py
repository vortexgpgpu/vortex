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
"""Generator of VX_raster_geom_setup.sv, the triangle setup engine of the
geometry front end (VX_raster_geom).

The engine computes exactly what gfx_setup::setup_triangle (sw/common/
gfx_setup.h) computes for a coverage-only triangle (the vortexpipe device front
end), followed by gfx_setup::setup_scissor, with the setup engine's division
policy (setup_div_geom: reciprocals on the TFU's table, VX_fp_rcp). The C source
is transcribed below operation by operation, in the C evaluation order (the
kernel and the SimX model build with -ffp-contract=off): every float add,
subtract, multiply, divide, fused multiply-add and conversion is one IEEE
binary32 operation rounded to nearest even with subnormals, as the C performs
it, and a reciprocal is the TFU's, bit for bit (sw/common/tfu.cpp). Branches become selects: both sides are
computed and the condition picks one, which is exact because the operations
have no side effects. IEEE add and multiply are commutative bit for bit, so
operands are put in a canonical order and equal operations are shared.

The datapath is a modulo-scheduled pipeline with initiation interval II: a new
triangle enters every II cycles. Each expensive operation class (add/sub/mul and
fused multiply-add on VX_fma_unit_rtl, divide on VX_fdiv_unit_rtl, reciprocal on
VX_fp_rcp, conversions on VX_fcvt_unit, 64-bit integer multiply) has ceil(ops/II) units, each running one
operation per phase of the II-cycle round; compares, selects, sign and integer
logic are spatial (one small circuit each, one cycle). A value produced in
round r and read in round r+k sits in a k-deep chain of registers that shifts
once per round. A whole-engine clock enable stalls everything at once.

  geom_setup_gen.py --check N      evaluate the transcription in numpy and
                                   compare N random triangles with the C (needs
                                   the reference library, see --ref)
  geom_setup_gen.py --emit FILE    write the SystemVerilog (--ii, latencies; --trace
                                   adds a $display of every value under
                                   GEOM_SETUP_TRACE, for diffing against
                                   evaluate()); for VX_raster_geom_setup and
                                   VX_raster_geom_prep also <module>_timing.vh
                                   and <module>_timing.h beside it: the engine's
                                   II and latency, which SimX times it by
"""
import argparse, os, struct, sys

F32_ONE = 0x3f800000
BOOL_FANIN = 4  # most values one boolean register takes (its write mux sits behind a compare)
RCP_LAT = 8   # VX_fp_rcp's fixed depth, VX_FP_RCP_LATENCY (the module asserts it)


def f2b(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


def b2f(b):
    return struct.unpack('<f', struct.pack('<I', b & 0xffffffff))[0]


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

SHARED = {  # op -> unit class
    'fadd': 'FMA', 'fsub': 'FMA', 'fmul': 'FMA', 'fmadd': 'FMA', 'fnmsub': 'FMA',
    'fdiv': 'FDIV', 'fsqrt': 'FSQRT', 'frcp': 'RCP',
    'f2i': 'FCVT', 'i2f': 'FCVT', 'i2fu': 'FCVT',
    'imul': 'IMUL',
}
COMMUTATIVE = {'fadd', 'fmul', 'imul', 'iadd', 'band', 'bor', 'bxor', 'feq', 'ieq', 'imax', 'imin'}


class Node:
    __slots__ = ('id', 'op', 'args', 'ty', 'w', 'attr', 'name', 'users')

    def __init__(self, nid, op, args, ty, w, attr, name):
        self.id, self.op, self.args, self.ty, self.w, self.attr, self.name = nid, op, args, ty, w, attr, name
        self.users = []

    def __repr__(self):
        return f'n{self.id}:{self.op}'


class Graph:
    def __init__(self):
        self.nodes, self.memo, self.inputs, self.outputs = [], {}, [], []

    def mk(self, op, args, ty, w=32, attr=None, name=None):
        args = tuple(args)
        if op in COMMUTATIVE:
            args = tuple(sorted(args, key=lambda n: n.id))
        key = (op, tuple(a.id for a in args), ty, w, attr)
        if op != 'in' and key in self.memo:
            return self.memo[key]
        n = Node(len(self.nodes), op, args, ty, w, attr, name)
        self.nodes.append(n)
        if op != 'in':
            self.memo[key] = n
        for a in args:
            a.users.append(n)
        return n

    # inputs / constants
    def fin(self, name):
        n = self.mk('in', (), 'f', 32, name=name); self.inputs.append(n); return n

    def iin(self, name, w):
        n = self.mk('in', (), 'i', w, name=name); self.inputs.append(n); return n

    def bin_(self, name):
        n = self.mk('in', (), 'b', 1, name=name); self.inputs.append(n); return n

    def fc(self, x):
        return self.mk('const', (), 'f', 32, attr=f2b(x) if isinstance(x, float) else x)

    def ic(self, v, w=None):
        if w is None:
            w = max(2, v.bit_length() + 1) if v >= 0 else max(2, (-v - 1).bit_length() + 1)
        return self.mk('const', (), 'i', w, attr=v)

    def bc(self, v):
        return self.mk('const', (), 'b', 1, attr=1 if v else 0)

    def out(self, name, n):
        self.outputs.append((name, n))

    # float
    def fadd(self, a, b): return self.mk('fadd', (a, b), 'f')
    def fsub(self, a, b): return self.mk('fsub', (a, b), 'f')
    def fmul(self, a, b): return self.mk('fmul', (a, b), 'f')
    def fmadd(self, a, b, c): return self.mk('fmadd', (a, b, c), 'f')    # a*b + c, one rounding
    def fnmsub(self, a, b, c): return self.mk('fnmsub', (a, b, c), 'f')  # c - a*b, one rounding
    def fdiv(self, a, b): return self.mk('fdiv', (a, b), 'f')
    def fsqrt(self, a): return self.mk('fsqrt', (a,), 'f')
    def frcp(self, a): return self.mk('frcp', (a,), 'f')            # the TFU's table 1/x (VX_fp_rcp)
    def fabs(self, a): return self.mk('fabs', (a,), 'f')
    def fneg(self, a): return self.mk('fneg', (a,), 'f')            # C unary minus: sign flip
    def i2fu(self, a): return self.mk('i2fu', (a,), 'f')            # uint32 -> float, RNE
    def flt(self, a, b): return self.mk('flt', (a, b), 'b', 1)
    def fle(self, a, b): return self.mk('fle', (a, b), 'b', 1)
    def feq(self, a, b): return self.mk('feq', (a, b), 'b', 1)
    def fne(self, a, b): return self.bnot(self.feq(a, b))   # C !=: true on NaN
    def fisfinite(self, a): return self.mk('fisfinite', (a,), 'b', 1)
    def fsel(self, c, a, b): return a if a is b else self.mk('fsel', (c, a, b), 'f')
    def fmin2(self, a, b): return self.fsel(self.flt(a, b), a, b)   # a < b ? a : b
    def fmax2(self, a, b): return self.fsel(self.flt(b, a), a, b)   # a > b ? a : b
    # float -> int32, saturating as RISC-V fcvt.w.s (NaN -> INT32_MAX); rm rtz/rdn/rup
    def f2i(self, a, rm='rtz', w=32): return self.mk('f2i', (a,), 'i', w, attr=rm)
    def i2f(self, a): return self.mk('i2f', (a,), 'f')            # int32 -> float, RNE
    def bits(self, a): return self.mk('fbits', (a,), 'i', 33)      # the float's bits, zero-extended
    def frombits(self, a): return self.mk('ibitsf', (a,), 'f')     # low 32 bits as a float

    # bool
    def bnot(self, a): return self.mk('bnot', (a,), 'b', 1)
    def band(self, *a):
        r = a[0]
        for x in a[1:]:
            r = self.mk('band', (r, x), 'b', 1)
        return r
    def bor(self, *a):
        r = a[0]
        for x in a[1:]:
            r = self.mk('bor', (r, x), 'b', 1)
        return r
    def bxor(self, a, b): return self.mk('bxor', (a, b), 'b', 1)
    def bsel(self, c, a, b): return a if a is b else self.mk('bsel', (c, a, b), 'b', 1)

    # int (signed, width w; the C's int64 arithmetic never wraps on these ranges)
    def _w(self, w): return min(w, 64)
    def iadd(self, a, b): return self.mk('iadd', (a, b), 'i', self._w(max(a.w, b.w) + 1))
    def isub(self, a, b): return self.mk('isub', (a, b), 'i', self._w(max(a.w, b.w) + 1))
    def ineg(self, a): return self.mk('ineg', (a,), 'i', self._w(a.w + 1))
    def iabs(self, a): return self.mk('iabs', (a,), 'i', self._w(a.w + 1))
    def imul(self, a, b): return self.mk('imul', (a, b), 'i', self._w(a.w + b.w))
    def ishl(self, a, k): return self.mk('ishl', (a,), 'i', self._w(a.w + k), attr=k)
    def ishr(self, a, k): return self.mk('ishr', (a,), 'i', max(2, a.w - k), attr=k)
    def ishrv(self, a, s): return self.mk('ishrv', (a, s), 'i', a.w)     # arithmetic, variable
    def idiv2(self, a): return self.mk('idiv2', (a,), 'i', a.w)          # C a / 2 (toward zero)
    def itrunc(self, a, w): return self.mk('itrunc', (a,), 'i', w)       # keep low w bits (signed)
    def iand(self, a, m, w): return self.mk('iand', (a,), 'i', w, attr=m)  # a & m, m >= 0, as w bits
    def ilt(self, a, b): return self.mk('ilt', (a, b), 'b', 1)
    def ile(self, a, b): return self.bnot(self.ilt(b, a))
    def ieq(self, a, b): return self.mk('ieq', (a, b), 'b', 1)
    def isel(self, c, a, b): return a if a is b else self.mk('isel', (c, a, b), 'i', max(a.w, b.w))
    def imax(self, a, b): return self.isel(self.ilt(b, a), a, b)   # a > b ? a : b
    def imin(self, a, b): return self.isel(self.ilt(a, b), a, b)   # a < b ? a : b
    def ishcnt30(self, a): return self.mk('ishcnt30', (a,), 'i', 7)  # least s with (a >> s) < 2^30, a >= 0
    def bool2i(self, b): return self.mk('bool2i', (b,), 'i', 2)


# ---------------------------------------------------------------------------
# The setup program: gfx_setup.h, coverage_only = true, then setup_scissor
# ---------------------------------------------------------------------------

def build(bin_log=7):
    g = Graph()
    P = [[g.fin(f'v{k}_{c}') for c in 'xyzw'] for k in range(3)]
    vp_en, halfz_in = g.bin_('vp_en'), g.bin_('vp_halfz')
    vsx, vtx, vsy, vty, vminz, vmaxz = (g.fin(f'vp_{n}') for n in ('sx', 'tx', 'sy', 'ty', 'minz', 'maxz'))
    W, H = g.iin('width', 17), g.iin('height', 17)            # 0..65535, signed carrier
    cull = g.iin('cull_mode', 3)
    ffneg = g.bin_('front_neg')
    bias_en, bias_fd = g.bin_('bias_en'), g.bin_('bias_float')
    bconst, bslope, bclamp = g.fin('bias_constant'), g.fin('bias_slope'), g.fin('bias_clamp')
    zbias = g.fin('zbias')
    scx, scy = g.iin('scissor_x', 33), g.iin('scissor_y', 33)  # u32 carriers (zero-extended)

    zero, half, one = g.fc(0.0), g.fc(0.5), g.fc(1.0)
    Wf, Hf = g.i2f(W), g.i2f(H)

    # setup_rect(vp, W, H, SETUP_NEAR, SETUP_FAR)
    L = g.fsel(vp_en, g.fsub(vtx, vsx), zero)
    R = g.fsel(vp_en, g.fadd(vtx, vsx), Wf)
    T = g.fsel(vp_en, g.fsub(vty, vsy), zero)
    B = g.fsel(vp_en, g.fadd(vty, vsy), Hf)
    halfz = g.band(vp_en, halfz_in)
    has_z = g.band(vp_en, g.bor(g.fne(vminz, zero), g.fne(vmaxz, zero)))
    zn = g.fsel(has_z, vminz, zero)
    zf = g.fsel(has_z, vmaxz, one)

    minX = g.fmul(g.fadd(L, R), half)
    scaleX = g.fmul(g.fsub(R, L), half)
    minY = g.fmul(g.fadd(T, B), half)
    scaleY = g.fmul(g.fsub(B, T), half)
    minZ = g.fsel(halfz, zn, g.fmul(g.fadd(zn, zf), half))
    scaleZ = g.fsel(halfz, g.fsub(zf, zn), g.fmul(g.fsub(zf, zn), half))

    def snap_subpixel(s):
        t = g.fmul(s, g.fc(256.0))
        inr = g.flt(g.fabs(t), g.fc(8388608.0))
        r = g.fadd(t, g.fsel(g.flt(t, zero), g.fc(-0.5), half))
        q = g.fmul(g.i2f(g.f2i(r, 'rtz')), g.fc(1.0 / 256.0))
        return g.fsel(inr, q, s)

    def clip_to_hdc(p):   # ClipToHDC(..., snap = true)
        x, y, z, w = p
        hx = g.fadd(g.fmul(x, scaleX), g.fmul(w, minX))
        hy = g.fadd(g.fmul(y, scaleY), g.fmul(w, minY))
        wpos = g.flt(zero, w)
        rw = g.frcp(w)
        hx = g.fsel(wpos, g.fmul(snap_subpixel(g.fmul(hx, rw)), w), hx)
        hy = g.fsel(wpos, g.fmul(snap_subpixel(g.fmul(hy, rw)), w), hy)
        hz = g.fadd(g.fmul(z, scaleZ), g.fmul(w, minZ))
        return (hx, hy, hz, w)

    def clip_to_screen(p):   # ClipToScreen(..., snap = true)
        x, y, z, w = p
        rhw = g.fsel(g.fne(w, zero), g.frcp(w), zero)
        nx, ny, nz = g.fmul(x, rhw), g.fmul(y, rhw), g.fmul(z, rhw)
        sx = g.fadd(g.fmul(nx, scaleX), minX)
        sy = g.fadd(g.fmul(ny, scaleY), minY)
        wpos = g.flt(zero, w)
        sx = g.fsel(wpos, snap_subpixel(sx), sx)
        sy = g.fsel(wpos, snap_subpixel(sy), sy)
        return (sx, sy, g.fadd(g.fmul(nz, scaleZ), minZ), rhw)

    ph = [clip_to_hdc(p) for p in P]

    # EdgeEquation(edges, ph0, ph1, ph2, cull_mode, &back, front_face)
    v0, v1, v2 = ph
    X, Y, Wc = 0, 1, 3
    a0 = g.fsub(g.fmul(v1[Y], v2[Wc]), g.fmul(v2[Y], v1[Wc]))
    a1 = g.fsub(g.fmul(v2[Y], v0[Wc]), g.fmul(v0[Y], v2[Wc]))
    a2 = g.fsub(g.fmul(v0[Y], v1[Wc]), g.fmul(v1[Y], v0[Wc]))
    b0 = g.fsub(g.fmul(v2[X], v1[Wc]), g.fmul(v1[X], v2[Wc]))
    b1 = g.fsub(g.fmul(v0[X], v2[Wc]), g.fmul(v2[X], v0[Wc]))
    b2 = g.fsub(g.fmul(v1[X], v0[Wc]), g.fmul(v0[X], v1[Wc]))
    c0 = g.fsub(g.fmul(v1[X], v2[Y]), g.fmul(v2[X], v1[Y]))
    c1 = g.fsub(g.fmul(v2[X], v0[Y]), g.fmul(v0[X], v2[Y]))
    c2 = g.fsub(g.fmul(v0[X], v1[Y]), g.fmul(v1[X], v0[Y]))
    det = g.fadd(g.fadd(g.fmul(c0, v0[Wc]), g.fmul(c1, v1[Wc])), g.fmul(c2, v2[Wc]))
    degen = g.feq(det, zero)
    neg = g.flt(det, zero)
    back = g.bxor(neg, ffneg)
    culled = g.bor(g.band(g.ieq(cull, g.ic(1, 3)), back),
                   g.band(g.ieq(cull, g.ic(2, 3)), g.bnot(back)),
                   g.ieq(cull, g.ic(3, 3)))
    edge_ok = g.band(g.bnot(degen), g.bnot(culled))
    m1 = g.fc(-1.0)
    edges = [[g.fsel(neg, g.fmul(e, m1), e) for e in row] for row in ((a0, b0, c0), (a1, b1, c1), (a2, b2, c2))]

    # screen bbox
    ps = [clip_to_screen(p) for p in P]
    left = g.fmin2(ps[0][0], g.fmin2(ps[1][0], ps[2][0]))
    right = g.fmax2(ps[0][0], g.fmax2(ps[1][0], ps[2][0]))
    top = g.fmin2(ps[0][1], g.fmin2(ps[1][1], ps[2][1]))
    bottom = g.fmax2(ps[0][1], g.fmax2(ps[1][1], ps[2][1]))
    i0 = g.ic(0, 2)
    bbL = g.imax(g.f2i(left, 'rdn'), i0)
    bbR = g.imin(g.f2i(right, 'rup'), W)
    bbT = g.imax(g.f2i(top, 'rdn'), i0)
    bbB = g.imin(g.f2i(bottom, 'rup'), H)
    bb_empty = g.bor(g.ile(bbR, bbL), g.ile(bbB, bbT))

    # trivialize_edges(edges, W, H)
    triv_fail = g.bc(0)
    tedges = []
    for e in edges:
        ex, ey, ez = e
        def corner(x, y):
            return g.fadd(g.fadd(g.fmul(ex, x), g.fmul(ey, y)), ez)
        c00, c10, c01, c11 = corner(zero, zero), corner(Wf, zero), corner(zero, Hf), corner(Wf, Hf)
        allpos = g.band(g.flt(zero, c00), g.flt(zero, c10), g.flt(zero, c01), g.flt(zero, c11))
        allneg = g.band(g.flt(c00, zero), g.flt(c10, zero), g.flt(c01, zero), g.flt(c11, zero))
        tedges.append([g.fsel(allpos, zero, ex), g.fsel(allpos, zero, ey), g.fsel(allpos, one, ez)])
        triv_fail = g.bor(triv_fail, g.band(g.bnot(allpos), allneg))

    # snapped_edges_fixed(out, ps0, ps1, ps2, tedges, W, H)
    binm = (1 << bin_log) - 1
    walk_w = g.ishl(g.ishr(g.iadd(W, g.ic(binm)), bin_log), bin_log)
    walk_h = g.ishl(g.ishr(g.iadd(H, g.ic(binm)), bin_log), bin_log)
    far = g.bc(0)
    Xi, Yi = [], []
    lim = g.fc(8388608.0)
    for i in range(3):
        fx, fy = g.fmul(ps[i][0], g.fc(256.0)), g.fmul(ps[i][1], g.fc(256.0))
        far = g.bor(far, g.bnot(g.flt(g.fabs(fx), lim)), g.bnot(g.flt(g.fabs(fy), lim)))
        # (int64_t)fx with |fx| < 2^23: a 24-bit integer (unused when `far`)
        Xi.append(g.itrunc(g.f2i(fx, 'rtz'), 24))
        Yi.append(g.itrunc(g.f2i(fy, 'rtz'), 24))
    A, Bv, C = [], [], []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        A.append(g.isub(Yi[j], Yi[k]))
        Bv.append(g.isub(Xi[k], Xi[j]))
        C.append(g.isub(g.imul(Xi[j], Yi[k]), g.imul(Xi[k], Yi[j])))
    D = g.iadd(g.iadd(g.imul(A[0], Xi[0]), g.imul(Bv[0], Yi[0])), C[0])
    dzero = g.ieq(D, g.ic(0))
    dneg = g.ilt(D, g.ic(0))
    sedges = []
    for i in range(3):
        trivial = g.band(g.feq(tedges[i][0], zero), g.feq(tedges[i][1], zero))
        a = g.ishl(g.isel(dneg, g.ineg(A[i]), A[i]), 8)
        b = g.ishl(g.isel(dneg, g.ineg(Bv[i]), Bv[i]), 8)
        c = g.iadd(g.isel(dneg, g.ineg(C[i]), C[i]), g.idiv2(g.iadd(a, b)))
        m = g.imax(g.iabs(a), g.iabs(b))   # mag(a) > mag(b) ? mag(a) : mag(b)
        aw, bh = g.imul(a, walk_w), g.imul(b, walk_h)
        for e in (c, g.iadd(c, aw), g.iadd(c, bh), g.iadd(g.iadd(c, aw), bh)):
            m = g.imax(g.iabs(e), m)       # mag(e) > m ? mag(e) : m
        sh = g.ishcnt30(m)
        q = [g.itrunc(g.ishrv(v, sh), 32) for v in (a, b, c)]
        sedges.append([g.isel(trivial, g.ic(0, 32), q[0]), g.isel(trivial, g.ic(0, 32), q[1]),
                       g.isel(trivial, g.ic(65536, 32), q[2])])
    # exact = far ? -1 : (D == 0 ? 0 : 1)
    snap_zero = g.band(g.bnot(far), dzero)

    # float fallback: half-pixel offset, then EdgeToFixed(per_edge = true)
    fedges = []
    for ex, ey, ez in tedges:
        ez2 = g.fadd(ez, g.fadd(g.fmul(ex, half), g.fmul(ey, half)))
        m = g.fmax2(g.fabs(ex), g.fabs(ey))
        scale = g.fsel(g.fne(m, zero), g.frcp(m), one)
        fedges.append([g.f2i(g.fmul(g.fmul(v, scale), g.fc(65536.0)), 'rtz') for v in (ex, ey, ez2)])
    out_edges = [[g.isel(far, fedges[i][c], sedges[i][c]) for c in range(3)] for i in range(3)]

    # depth_plane_homogeneous(ph0, ph1, ph2, za, zb, kc)
    h0, h1, h2 = ph
    Z = 2
    c0x = g.fsub(g.fmul(h1[Y], h2[Wc]), g.fmul(h1[Wc], h2[Y]))
    c0y = g.fsub(g.fmul(h1[Wc], h2[X]), g.fmul(h1[X], h2[Wc]))
    c0w = g.fsub(g.fmul(h1[X], h2[Y]), g.fmul(h1[Y], h2[X]))
    c1x = g.fsub(g.fmul(h2[Y], h0[Wc]), g.fmul(h2[Wc], h0[Y]))
    c1y = g.fsub(g.fmul(h2[Wc], h0[X]), g.fmul(h2[X], h0[Wc]))
    c1w = g.fsub(g.fmul(h2[X], h0[Y]), g.fmul(h2[Y], h0[X]))
    c2x = g.fsub(g.fmul(h0[Y], h1[Wc]), g.fmul(h0[Wc], h1[Y]))
    c2y = g.fsub(g.fmul(h0[Wc], h1[X]), g.fmul(h0[X], h1[Wc]))
    c2w = g.fsub(g.fmul(h0[X], h1[Y]), g.fmul(h0[Y], h1[X]))
    hdet = g.fadd(g.fadd(g.fmul(h0[X], c0x), g.fmul(h0[Y], c0y)), g.fmul(h0[Wc], c0w))
    hbad = g.bor(g.bnot(g.fne(hdet, zero)), g.bnot(g.fisfinite(hdet)))
    aw0, aw1, aw2 = g.fabs(h0[Wc]), g.fabs(h1[Wc]), g.fabs(h2[Wc])
    s10, s21, s20 = g.flt(aw0, aw1), g.flt(aw1, aw2), g.flt(aw0, aw2)
    # hr = |h1.w| > |h0.w| ? (|h2.w| > |h1.w| ? h2 : h1) : (|h2.w| > |h0.w| ? h2 : h0)
    pick2 = g.bsel(s10, s21, s20)
    hrz = g.fsel(pick2, h2[Z], g.fsel(s10, h1[Z], h0[Z]))
    hrw = g.fsel(pick2, h2[Wc], g.fsel(s10, h1[Wc], h0[Wc]))
    # setup_div_geom::div_rn: one Newton step on the table quotient
    rr = g.frcp(hrw)
    q0 = g.fmul(hrz, rr)
    zr = g.fmadd(g.fnmsub(hrw, q0, hrz), rr, q0)
    r0 = g.fsub(h0[Z], g.fmul(zr, h0[Wc]))
    r1 = g.fsub(h1[Z], g.fmul(zr, h1[Wc]))
    r2 = g.fsub(h2[Z], g.fmul(zr, h2[Wc]))
    def dot3(p, q, r, s, t, u):
        return g.fadd(g.fadd(g.fmul(p, q), g.fmul(r, s)), g.fmul(t, u))
    rdet = g.frcp(hdet)
    ha = g.fmul(dot3(r0, c0x, r1, c1x, r2, c2x), rdet)
    hb = g.fmul(dot3(r0, c0y, r1, c1y, r2, c2y), rdet)
    hc = g.fadd(zr, g.fmul(dot3(r0, c0w, r1, c1w, r2, c2w), rdet))
    hom = g.band(g.bnot(hbad), g.fisfinite(ha), g.fisfinite(hb), g.fisfinite(hc))

    # depth_plane_slopes(ps0, ps1, ps2, za, zb)
    s0, s1, s2 = ps
    dx1, dy1, dz1 = g.fsub(s1[X], s0[X]), g.fsub(s1[Y], s0[Y]), g.fsub(s1[Z], s0[Z])
    dx2, dy2, dz2 = g.fsub(s2[X], s0[X]), g.fsub(s2[Y], s0[Y]), g.fsub(s2[Z], s0[Z])
    twice = g.fsub(g.fmul(dx1, dy2), g.fmul(dx2, dy1))
    inv = g.fsel(g.fne(twice, zero), g.frcp(twice), zero)
    za_s = g.fmul(g.fsub(g.fmul(dz1, dy2), g.fmul(dz2, dy1)), inv)
    zb_s = g.fmul(g.fsub(g.fmul(dz2, dx1), g.fmul(dz1, dx2)), inv)

    za, zb, kc = g.fsel(hom, ha, za_s), g.fsel(hom, hb, zb_s), g.fsel(hom, hc, zero)
    ox = g.fsel(hom, g.i2f(bbL), g.fsub(s0[X], half))
    oy = g.fsel(hom, g.i2f(bbT), g.fsub(s0[Y], half))
    z0 = g.fsel(hom, g.fadd(g.fadd(g.fmul(za, g.fadd(ox, half)), g.fmul(zb, g.fadd(oy, half))), kc), s0[Z])
    hsum = g.fmul(half, g.fadd(za, zb))
    zc = g.fsel(hom, g.fadd(kc, hsum),
                g.fadd(g.fsub(g.fsub(s0[Z], g.fmul(za, s0[X])), g.fmul(zb, s0[Y])), hsum))

    # depth_bias_offset(bias, za, zb, ps0.z, ps1.z, ps2.z)
    zm = g.fmax2(g.fabs(s0[Z]), g.fmax2(g.fabs(s1[Z]), g.fabs(s2[Z])))
    ebits = g.iand(g.ishr(g.bits(zm), 23), 0xff, 10)
    be = g.isub(ebits, g.ic(23))                     # (e - 127) - 23 + 127
    rbits = g.ishl(g.imax(be, g.ic(1)), 23)
    r = g.fsel(bias_fd, g.frombits(rbits), one)
    o = g.fadd(g.fmul(bconst, r), g.fmul(bslope, g.fmax2(g.fabs(za), g.fabs(zb))))
    o = g.fsel(g.flt(zero, bclamp), g.fmin2(o, bclamp), g.fsel(g.flt(bclamp, zero), g.fmax2(o, bclamp), o))
    zo = g.fsel(bias_en, g.fadd(zbias, o), zbias)
    zc = g.fadd(zc, zo)

    def fsat_a(v):
        return g.fmax2(g.fmin2(v, g.fc(127.99999)), g.fc(-127.99999))

    def fixed_a(v):
        return g.f2i(g.fmul(v, g.fc(16777216.0)), 'rtz')

    # setup_scissor(prim, bbox, scissor_x, scissor_y): u32 fields of 16 bits
    def lo16(v): return g.iand(v, 0xffff, 18)
    def hi16(v): return g.iand(g.ishr(v, 16), 0xffff, 18)
    sl, sr = g.imax(bbL, lo16(scx)), g.imin(bbR, hi16(scx))
    st, sb = g.imax(bbT, lo16(scy)), g.imin(bbB, hi16(scy))
    # bbox (bbL..bbB, all within [0, 65535] once kept) shrinks to the scissor
    sc_empty = g.bor(g.ile(sr, sl), g.ile(sb, st))

    kept = g.band(edge_ok, g.bnot(bb_empty), g.bnot(triv_fail), g.bnot(snap_zero), g.bnot(sc_empty))
    g.out('kept', kept)
    g.out('facing', back)
    g.out('bbL', sl); g.out('bbR', sr); g.out('bbT', st); g.out('bbB', sb)
    for i in range(3):
        for c, n in enumerate('xyz'):
            g.out(f'edge{i}_{n}', out_edges[i][c])
    g.out('z_a', fixed_a(fsat_a(za))); g.out('z_b', fixed_a(fsat_a(zb))); g.out('z_c', fixed_a(fsat_a(zc)))
    g.out('zbias_q', fixed_a(fsat_a(zo)))
    g.out('zf_a', za); g.out('zf_b', zb); g.out('zf_c', g.fadd(z0, zo))
    g.out('zo_x', ox); g.out('zo_y', oy)
    return g


# ---------------------------------------------------------------------------
# Reference evaluation (numpy binary32; ints exact)
# ---------------------------------------------------------------------------

# frcp, fmadd and fnmsub on binary32 bit patterns, from the reference library
# (geom_setup_vectors.golden): numpy has neither the TFU's reciprocal nor a
# single-rounding fused multiply-add.
GOLDEN = {}

def evaluate(g, inp):
    import numpy as np
    f32 = np.float32
    val = {}

    def F(n): return val[n.id]

    def fbits(x): return int(np.array(x, dtype=f32).view(np.uint32))

    def fromb(b): return np.array(b & 0xffffffff, dtype=np.uint32).view(f32)[()]

    def sat32(x): return max(-2**31, min(2**31 - 1, x))

    def wrap(v, w):
        v &= (1 << w) - 1
        return v - (1 << w) if v >> (w - 1) else v

    with np.errstate(all='ignore'):
        for n in g.nodes:
            o, a = n.op, n.args
            if o == 'in':
                v = inp[n.name]
                v = fromb(v) if n.ty == 'f' else int(v)
            elif o == 'const':
                v = fromb(n.attr) if n.ty == 'f' else n.attr
            elif o == 'fadd': v = f32(F(a[0]) + F(a[1]))
            elif o == 'fsub': v = f32(F(a[0]) - F(a[1]))
            elif o == 'fmul': v = f32(F(a[0]) * F(a[1]))
            elif o == 'fdiv': v = f32(F(a[0]) / F(a[1]))
            elif o in ('frcp', 'fmadd', 'fnmsub'):
                # the C reference's own functions (tfu.cpp, fmaf), through --ref
                if o not in GOLDEN:
                    sys.exit(f"evaluate: '{o}' needs the reference library: "
                             "GOLDEN.update(geom_setup_vectors.golden(path)) first (--ref)")
                v = fromb(GOLDEN[o](*[fbits(F(x)) for x in a]))
            elif o == 'fsqrt': v = np.sqrt(F(a[0]))
            elif o == 'fabs': v = fromb(fbits(F(a[0])) & 0x7fffffff)
            elif o == 'flt': v = int(bool(F(a[0]) < F(a[1])))
            elif o == 'fle': v = int(bool(F(a[0]) <= F(a[1])))
            elif o == 'feq': v = int(bool(F(a[0]) == F(a[1])))
            elif o == 'fisfinite': v = int(bool(np.isfinite(F(a[0]))))
            elif o in ('fsel', 'bsel', 'isel'): v = F(a[1]) if F(a[0]) else F(a[2])
            elif o == 'f2i':
                x = float(F(a[0]))
                if x != x:
                    v = 2**31 - 1
                else:
                    import math
                    if n.attr == 'rtz': q = math.trunc(x) if abs(x) != float('inf') else x
                    elif n.attr == 'rdn': q = math.floor(x) if abs(x) != float('inf') else x
                    else: q = math.ceil(x) if abs(x) != float('inf') else x
                    v = 2**31 - 1 if q >= 2**31 else (-2**31 if q < -2**31 else int(q))
                v = wrap(v, n.w) if n.w < 32 else v
            elif o == 'i2f': v = f32(wrap(F(a[0]), 32))
            elif o == 'i2fu': v = f32(F(a[0]) & 0xffffffff)
            elif o == 'fneg': v = fromb(fbits(F(a[0])) ^ 0x80000000)
            elif o == 'fbits': v = fbits(F(a[0]))
            elif o == 'ibitsf': v = fromb(F(a[0]))
            elif o == 'bnot': v = 1 - F(a[0])
            elif o == 'band': v = F(a[0]) & F(a[1])
            elif o == 'bor': v = F(a[0]) | F(a[1])
            elif o == 'bxor': v = F(a[0]) ^ F(a[1])
            elif o == 'iadd': v = F(a[0]) + F(a[1])
            elif o == 'isub': v = F(a[0]) - F(a[1])
            elif o == 'ineg': v = -F(a[0])
            elif o == 'iabs': v = abs(F(a[0]))
            elif o == 'imul': v = F(a[0]) * F(a[1])
            elif o == 'ishl': v = F(a[0]) << n.attr
            elif o == 'ishr': v = F(a[0]) >> n.attr
            elif o == 'ishrv': v = F(a[0]) >> F(a[1])
            elif o == 'idiv2': x = F(a[0]); v = -((-x) // 2) if x < 0 else x // 2
            elif o == 'itrunc': v = wrap(F(a[0]), n.w)
            elif o == 'iand': v = F(a[0]) & n.attr
            elif o == 'ilt': v = int(F(a[0]) < F(a[1]))
            elif o == 'ieq': v = int(F(a[0]) == F(a[1]))
            elif o == 'ishcnt30':
                x, s = F(a[0]), 0
                while (x >> s) >= (1 << 30):
                    s += 1
                v = s
            elif o == 'bool2i': v = F(a[0])
            else:
                raise ValueError(o)
            if n.ty == 'i' and o not in ('f2i',):
                v = wrap(v, n.w) if n.w < 64 else wrap(v, 64)
            val[n.id] = v
    res = {}
    for name, n in g.outputs:
        v = val[n.id]
        res[name] = fbits(v) if n.ty == 'f' else (int(v) & 0xffffffff)
    return res


# ---------------------------------------------------------------------------
# Modulo schedule
# ---------------------------------------------------------------------------

class Sched:
    def __init__(self, g, ii, lat, push_late=False):
        self.g, self.ii, self.lat = g, ii, lat
        self.t, self.unit, self.avail = {}, {}, {}
        self.nunits, self.slots = {}, {}
        live = self.live_nodes()
        counts = {}
        for n in live:
            c = SHARED.get(n.op)
            if c:
                counts[c] = counts.get(c, 0) + 1
        for c, k in counts.items():
            self.nunits[c] = -(-k // ii)
            self.slots[c] = [[None] * ii for _ in range(self.nunits[c])]
        for n in live:   # nodes are created in topological order
            if n.op in ('in', 'const'):
                self.t[n.id], self.avail[n.id] = -1, 0
                continue
            e = max([self.avail[a.id] for a in n.args if a.op != 'const'] + [0])
            c = SHARED.get(n.op)
            if c is None:
                self.t[n.id], self.avail[n.id] = e, e + 1
                continue
            t = e
            while True:
                p = t % ii
                free = [u for u in range(self.nunits[c]) if self.slots[c][u][p] is None]
                if free:
                    u = free[0]
                    self.slots[c][u][p] = n
                    break
                t += 1
            self.t[n.id], self.unit[n.id] = t, (c, u)
            self.avail[n.id] = t + lat[c] + 1
        self.tout = max(self.avail[n.id] for _, n in g.outputs)
        self.live = live
        if push_late:
            self.push_late()

    def bits(self):
        return sum((32 if n.ty == 'f' else n.w) * self.depth(n) for n in self.live if n.op != 'const')

    def push_late(self, passes=4):
        # Lifetime-aware placement: move each node, latest consumers first, as late
        # as its consumers allow (into a free unit slot for a shared op) when that
        # shortens the value chains in total: its own chain shrinks, the chains of
        # operands it is the last reader of grow.
        ii = self.ii
        width = lambda n: 32 if n.ty == 'f' else n.w
        is_out = {n.id for _, n in self.g.outputs}
        order = [n for n in reversed(self.live) if n.op not in ('in', 'const')]
        for _ in range(passes):
            moved = 0
            for n in order:
                c = SHARED.get(n.op)
                lat = self.lat[c] if c else 0
                cons = [self.t[u.id] for u in n.users if u.id in self.t and u.op != 'const']
                if n.id in is_out:
                    cons.append(self.tout)
                limit = min(cons) - lat - 1        # latest start: avail <= every consumer
                t0 = self.t[n.id]
                if limit <= t0:
                    continue
                def cost_at(t):
                    a = t + lat + 1
                    own = width(n) * (self.stage(max(cons)) - self.stage(a) + 1)
                    grow = 0
                    for x in n.args:
                        if x.op == 'const':
                            continue
                        others = [self.t[u.id] for u in x.users if u is not n and u.id in self.t and u.op != 'const']
                        if x.id in is_out:
                            others.append(self.tout)
                        last = max(others + [t])
                        grow += width(x) * (self.stage(last) - self.stage(self.avail[x.id]) + 1)
                    return own + grow
                best_t, best = t0, cost_at(t0)
                cands = range(limit, t0, -1)
                for t in cands:
                    if c:
                        p = t % ii
                        cu, u0 = self.unit[n.id]
                        free = [u for u in range(self.nunits[c]) if self.slots[c][u][p] is None or self.slots[c][u][p] is n]
                        if not free:
                            continue
                    v = cost_at(t)
                    if v < best:
                        best_t, best = t, v
                        break   # the latest improving slot
                if best_t != t0:
                    if c:
                        cu, u0 = self.unit[n.id]
                        self.slots[c][u0][t0 % ii] = None
                        p = best_t % ii
                        u = [u for u in range(self.nunits[c]) if self.slots[c][u][p] is None][0]
                        self.slots[c][u][p] = n
                        self.unit[n.id] = (c, u)
                    self.t[n.id] = best_t
                    self.avail[n.id] = best_t + lat + 1
                    moved += 1
            if not moved:
                break

    def live_nodes(self):
        need = set()
        stack = [n for _, n in self.g.outputs]
        while stack:
            n = stack.pop()
            if n.id in need:
                continue
            need.add(n.id)
            stack.extend(n.args)
        return [n for n in self.g.nodes if n.id in need]

    def stage(self, t):
        return t // self.ii

    def last_use(self, n):
        uses = [self.t[u.id] for u in n.users if u.id in self.t and u.op != 'const']
        if any(o is n for _, o in self.g.outputs):
            uses.append(self.tout)
        return max(uses)

    def depth(self, n):   # registers in the chain
        return self.stage(self.last_use(n)) - self.stage(self.avail[n.id]) + 1


# ---------------------------------------------------------------------------
# Register sharing (--share)
# ---------------------------------------------------------------------------
#
# Without sharing every value has its own chain of registers, one per round it
# spans (Sched.depth), which shift once per round. A value's first register
# (the head) holds it only from the cycle it is captured to the end of its
# round, its last (the tail) only from the start of its round to its last
# read; a value within one round holds its register over an interval. The
# registers between are full. Sharing packs those partial occupancies: each
# round looks the same (a modulo schedule), so the intervals of every value
# within the II-cycle round are packed onto as few registers as the most that
# overlap at any cycle (left-edge first fit, per width class), and only the
# full middle registers stay private. A shared register takes each of its
# values at that value's capture phase (or, for a tail, at the round end from
# the value's previous register), so it costs a write mux of one input per
# value it holds; every reader still reads one fixed register. A boolean
# register takes at most BOOL_FANIN values: its write mux sits behind the
# compare that computes the value in the same cycle, and a wider mux makes
# that the engine's deepest path.

def reg_class(n):
    if n.ty == 'b':
        return 1
    w = 32 if n.ty == 'f' else n.w
    return 32 if w <= 32 and w > 16 else (16 if 8 < w <= 16 else (8 if w <= 8 else -(-w // 8) * 8))


class Share:
    """Placement of every value position (node, k) on a physical register."""

    def __init__(self, s, max_fanin=0, ctl_overlap=False):
        self.s = s
        ii = s.ii
        self.loc = {}        # (node id, k) -> register index
        self.regs = []       # [width, [(kind, phase, node, k)]]: kind 'cap' or 'shift'
        segs = {}            # class -> [(start, end, node, k)]
        for n in s.live:
            if n.op == 'const':
                continue
            d = s.depth(n)
            a = s.avail[n.id] % ii
            u = s.last_use(n) % ii
            parts = []
            if d == 1:
                parts.append((a, u, 0))
            else:
                parts.append((a, ii - 1, 0))
                parts.append((0, u, d - 1))
            for k in range(1, d - 1):
                self._new(n, k, private=True)
            for (lo, hi, k) in parts:
                if lo == 0 and hi == ii - 1:
                    self._new(n, k, private=True)
                else:
                    segs.setdefault(reg_class(n), []).append((lo, hi, n, k))
        self.maxlive = sum((32 if n.ty == 'f' else n.w) * self._live_frac(n) for n in s.live if n.op != 'const')
        def cap_phase(n, k):
            if k > 0 or n.op == 'in':
                return ii - 1
            c = SHARED.get(n.op)
            return (s.t[n.id] + s.lat[c]) % ii if c else s.t[n.id] % ii
        phases = {}
        for cls, lst in segs.items():
            cap = BOOL_FANIN if cls == 1 else max_fanin
            lst.sort(key=lambda x: (x[0], x[1]))
            free = []   # [last end, reg index, fanin]
            for lo, hi, n, k in lst:
                pick = None
                for e in free:
                    if ctl_overlap and cap_phase(n, k) in phases.get(e[1], ()):
                        continue
                    # known-bad control (--ctl-share-overlap): let a value take a register in the
                    # cycle the previous one is last read, so the capture clobbers it
                    if (e[0] <= lo if ctl_overlap else e[0] < lo) and (not cap or e[2] < cap):
                        if pick is None or e[0] > pick[0]:   # best fit: the latest free
                            pick = e
                if pick is None:
                    r = len(self.regs)
                    self.regs.append([cls, []])
                    pick = [hi, r, 0]
                    free.append(pick)
                pick[0] = hi
                pick[2] += 1
                phases.setdefault(pick[1], set()).add(cap_phase(n, k))
                self._place(n, k, pick[1])
        for r in self.regs:
            r[0] = max(32 if x.ty == 'f' else (1 if x.ty == 'b' else x.w) for (_, _, x, _) in r[1])

    def _live_frac(self, n):
        return (self.s.last_use(n) - self.s.avail[n.id] + 1) / self.s.ii

    def _new(self, n, k, private):
        r = len(self.regs)
        self.regs.append([0, []])
        self._place(n, k, r)

    def _place(self, n, k, r):
        s = self.s
        if k == 0:
            src = ('cap', None)
        else:
            src = ('shift', None)
        self.loc[(n.id, k)] = r
        self.regs[r][1].append((src[0], None, n, k))
        if self.regs[r][0] == 0:
            self.regs[r][0] = 32 if n.ty == 'f' else (1 if n.ty == 'b' else n.w)

    def stats(self):
        bits = sum(r[0] for r in self.regs)
        srcs = sum(r[0] * max(0, len(r[1]) - 1) for r in self.regs)
        fan = {}
        for r in self.regs:
            fan[len(r[1])] = fan.get(len(r[1]), 0) + 1
        return bits, srcs, fan


# ---------------------------------------------------------------------------
# SystemVerilog
# ---------------------------------------------------------------------------

def emit(g, s, path, lat, trace=False, module='VX_raster_geom_setup', title=None, share=None):
    ii = s.ii
    ulat = lambda c: lat[c] - OREG[0]   # the unit's own pipeline (the schedule adds the operand register)
    oreg_sigs = []                      # (name, decl) of each unit operand, registered with --oreg
    L = []
    w = L.append
    PB = max(1, (ii - 1).bit_length())
    inputs = [n for n in g.inputs if n.id in s.t]

    def sv_ty(n):
        if n.ty == 'b':
            return 'logic'
        if n.ty == 'f':
            return 'logic [31:0]'
        return f'logic signed [{n.w - 1}:0]'

    def ref(n, at):
        if n.op == 'const':
            if n.ty == 'f':
                return f"32'h{n.attr:08x}"
            if n.ty == 'b':
                return f"1'b{n.attr}"
            v = n.attr
            return f"{n.w}'sd{v}" if v >= 0 else f"-{n.w}'sd{-v}"
        k = s.stage(at) - s.stage(s.avail[n.id])
        assert k >= 0, (n, at, s.avail[n.id])
        return f'v{n.id}_r[{k}]'

    def sx(n, at, wdt):   # sign-extend an int operand to wdt bits
        if n.op == 'const' and n.ty == 'i':
            v = n.attr
            return f"{wdt}'sd{v}" if v >= 0 else f"-{wdt}'sd{-v}"
        r = ref(n, at)
        if n.ty == 'i' and n.op != 'const' and n.w < wdt:
            return f"{wdt}'(signed'({r}))"
        return r

    w('// Generated by hw/scripts/geom_setup_gen.py -- do not edit.')
    w('//')
    for ln in (title or ['Triangle setup engine of the geometry front end: triangle setup (coverage',
                         'only) and the scissor, bit-exact, one triangle every II cycles.']):
        w('// ' + ln)
    w(f'// II = {ii}; units: ' + ', '.join(f'{c} x{k}' for c, k in sorted(s.nunits.items())) +
      f'; latency {s.tout} cycles; ' + ', '.join(f'{c} {v}' for c, v in sorted(lat.items())))
    if share is not None:
        bits, _, _ = share.stats()
        w(f'// Value registers shared by lifetime (--share): {len(share.regs)} registers, {bits} bits '
          f'(one chain per value: {s.bits()} bits).')
    if EN_REGS[0]:
        w('// Write enables registered one cycle ahead, operand multiplexers total (--en-regs).')
    if CE_SPLIT[0] and share is not None:
        w('// Clock enable in preserved copies, one per unit and per group of value registers, each a LUT')
        w('// of a flop copy of the output slot (--ce-split).')
    knob = {'VX_raster_geom_setup': 'SETUP', 'VX_raster_geom_prep': 'PREP'}.get(module)
    w('')
    w('`include "VX_fpu_define.vh"')
    if knob:
        w(f'`include "{module}_timing.vh"')
    w('')
    w(f'module {module} import VX_gpu_pkg::*; #(')
    w('    parameter USE_DSP = 0')
    w(') (')
    w('    input  wire clk,')
    w('    input  wire reset,')
    w('')
    w('    input  wire in_valid,')
    w('    output wire in_ready,')
    for n in inputs:
        wd = 1 if n.ty == 'b' else (32 if n.ty == 'f' else n.w)
        w(f'    input  wire [{wd - 1}:0] in_{n.name},')
    w('')
    w('    output wire out_valid,')
    w('    input  wire out_ready,')
    outs = []
    for name, n in g.outputs:
        wd = 1 if n.ty == 'b' else 32
        outs.append(f'    output wire [{wd - 1}:0] out_{name}')
    w(',\n'.join(outs))
    w(');')
    w(f'    localparam II = {ii};')
    w(f'    localparam LATENCY = {s.tout};')
    if knob:
        w(f'    // SimX times the engine by {module}_timing.h, written with this file: it must be what is built')
        for p, k in (('II', 'II'), ('LATENCY', 'LATENCY')):
            w(f'    `STATIC_ASSERT({p} == `VX_GEOM_{knob}_{k}, ("VX_GEOM_{knob}_{k}=%0d, the engine is built with {p} %0d", `VX_GEOM_{knob}_{k}, {p}))')
    else:
        w('    `UNUSED_PARAM (II)')
        w('    `UNUSED_PARAM (LATENCY)')
    if 'RCP' in s.nunits:
        w(f'    `STATIC_ASSERT(`VX_FP_RCP_LATENCY == {ulat("RCP")}, ("VX_FP_RCP_LATENCY=%0d, the schedule takes {ulat("RCP")}", `VX_FP_RCP_LATENCY))')
    w('')
    w('    // IEEE binary32 compares (quiet: false on NaN; -0 == +0)')
    w('    function automatic logic f_nan(input logic [30:0] a);')
    w("        f_nan = (a[30:23] == 8'hff) && (a[22:0] != 0);")
    w('    endfunction')
    w('    function automatic logic f_eq(input logic [31:0] a, input logic [31:0] b);')
    w('        f_eq = !f_nan(a[30:0]) && !f_nan(b[30:0]) && ((a == b) || ((a[30:0] == 0) && (b[30:0] == 0)));')
    w('    endfunction')
    w('    function automatic logic f_lt(input logic [31:0] a, input logic [31:0] b);')
    w('        if (f_nan(a[30:0]) || f_nan(b[30:0]) || ((a[30:0] == 0) && (b[30:0] == 0))) begin')
    w("            f_lt = 1'b0;")
    w('        end else if (a[31] != b[31]) begin')
    w('            f_lt = a[31];')
    w('        end else if (a[31] == 0) begin')
    w('            f_lt = (a[30:0] < b[30:0]);')
    w('        end else begin')
    w('            f_lt = (a[30:0] > b[30:0]);')
    w('        end')
    w('    endfunction')
    if FAST_INT[0]:
        for ln in SV_FAST_INT:
            w(ln)
    w('')
    nce, ucopy, rcopy = ce_plan(s, share)
    cen = (lambda i: 'ce') if nce == 1 else (lambda i: f'ce_v[{i}]')
    w(f'    logic [{PB - 1}:0] phase;')
    # round_end is a flop loaded with the decode of the phase that follows, and in_ready reads
    # it alone where the output slot is another phase (ce is 1 at round_end): the upstream
    # handshake sees a flop, not the phase decode and the output stall.
    en_end = ii > 1
    if en_end:
        w('    logic round_end;   // phase == ' + f"{PB}'d{ii - 1}")
    else:
        w('    wire round_end = (phase == ' + f"{PB}'d{ii - 1});")
    w('    wire ce;')
    nv = s.stage(s.tout) + 1
    w(f'    logic vld_r [0:{nv - 1}];')
    if en_end and (s.tout % ii) != ii - 1:
        w('    assign in_ready = round_end;')
    else:
        w('    assign in_ready = ce && round_end;')
    w('    always_ff @(posedge clk) begin')
    w('        if (reset) begin')
    w("            phase <= '0;")
    if en_end:
        w("            round_end <= 1'b0;")
    w(f'            for (int k = 0; k < {nv}; ++k) begin')
    w("                vld_r[k] <= 1'b0;")
    w('            end')
    w('        end else if (ce) begin')
    w(f"            phase <= round_end ? '0 : phase + {PB}'d1;")
    if en_end:
        w(f"            round_end <= (phase == {PB}'d{ii - 2});")
    w('            if (round_end) begin')
    w('                vld_r[0] <= in_valid;')
    w(f'                for (int k = 1; k < {nv}; ++k) begin')
    w('                    vld_r[k] <= vld_r[k-1];')
    w('                end')
    w('            end')
    w('        end')
    w('    end')
    w(f"    wire out_fire_slot = (phase == {PB}'d{s.tout % ii}) && vld_r[{s.stage(s.tout)}];")
    if nce == 1:
        w('    assign out_valid = out_fire_slot;')
        w('    assign ce = ~(out_fire_slot && ~out_ready);')
    else:
        # --ce-split: the output slot is a flop, loaded under ce with the decode of the cycle that
        # follows (the slot's phase after the phase before it, or after round_end its stage's
        # valid shifting in), in NCE preserved copies; ce_v[i] = ~(slot_q[i] && ~out_ready) is
        # one LUT each, and each unit, operand register and value-register group takes its own.
        # Same cycles: slot_q[i] == out_fire_slot always.
        po, so = s.tout % ii, s.stage(s.tout)
        if po > 0:
            nxt = f"(phase == {PB}'d{po - 1}) && vld_r[{so}]"
        else:
            nxt = f"round_end && {'vld_r[%d]' % (so - 1) if so > 0 else 'in_valid'}"
        w(f'    `PRESERVE_NET logic [{nce - 1}:0] slot_q;')
        w(f'    wire [{nce - 1}:0] ce_v;')
        w('    always_ff @(posedge clk) begin')
        w('        if (reset) begin')
        w("            slot_q <= '0;")
        w('        end else if (ce) begin')
        w(f'            slot_q <= {{{nce}{{{nxt}}}}};')
        w('        end')
        w('    end')
        w(f'    for (genvar i = 0; i < {nce}; ++i) begin : g_ce')
        w('        assign ce_v[i] = ~(slot_q[i] && ~out_ready);')
        w('    end')
        w('    assign out_valid = slot_q[0];')
        w('    assign ce = ce_v[0];')
        w(f'    `RUNTIME_ASSERT(slot_q == {{{nce}{{out_fire_slot}}}}, ("geom engine: output slot copy != live decode"))')
        w('    `UNUSED_VAR (out_fire_slot)')
    w('')

    # value registers
    capture = {}   # node id -> (phase, expr)
    for n in s.live:
        if n.op == 'const':
            continue
        d = s.depth(n)
        if share is None:
            w(f'    {sv_ty(n)} v{n.id}_r [0:{d - 1}];   // {n.op}{" " + n.name if n.name else ""} @{s.t[n.id]}->{s.avail[n.id]}')
        else:
            wt = sv_ty(n).replace('logic', 'wire')
            w(f'    {wt} v{n.id}_r [0:{d - 1}];   // {n.op}{" " + n.name if n.name else ""} @{s.t[n.id]}->{s.avail[n.id]}')
    if share is not None:
        for j, (wd, _) in enumerate(share.regs):
            w(f'    logic [{wd - 1}:0] rg{j};')
        for n in s.live:
            if n.op == 'const':
                continue
            for k in range(s.depth(n)):
                j = share.loc[(n.id, k)]
                wd = 1 if n.ty == 'b' else (32 if n.ty == 'f' else n.w)
                rhs = f'rg{j}[0]' if n.ty == 'b' else f'rg{j}[{wd - 1}:0]'
                if n.ty == 'i':
                    rhs = f"signed'({rhs})"
                w(f'    assign v{n.id}_r[{k}] = {rhs};')

    # unit instances
    w('')
    for c in sorted(s.nunits):
        for u in range(s.nunits[c]):
            slots = s.slots[c][u]
            nm = f'{c.lower()}{u}'
            ue = cen(ucopy.get(nm, 0))
            if c == 'FMA':
                # Only a unit that runs a fused multiply-add gets the third operand.
                fused = any(n is not None and n.op in ('fmadd', 'fnmsub') for n in slots)
                w(f'    logic [31:0] {nm}_a, {nm}_b, {nm}_r;')
                if fused:
                    w(f'    logic [31:0] {nm}_c;')
                w(f'    logic [`FP_FLAGS_BITS-1:0] {nm}_ff;')
                w(f'    logic [INST_FPU_BITS-1:0] {nm}_op;')
                w(f'    logic {nm}_sub;')
                w('    always_comb begin')
                cdef = f" {nm}_c = 'x;" if fused else ''
                w(f"        {nm}_a = 'x; {nm}_b = 'x;{cdef} {nm}_op = INST_FPU_ADD; {nm}_sub = 1'b0;")
                w('        case (phase)')
                arms = []
                # fnmsub is -(a*b) + c: NMADD negates the product and, with op_mod, not c.
                fop = {'fmul': 'INST_FPU_MUL', 'fmadd': 'INST_FPU_MADD', 'fnmsub': 'INST_FPU_NMADD'}
                for p, n in enumerate(slots):
                    if n is None:
                        continue
                    t = s.t[n.id]
                    op = fop.get(n.op, 'INST_FPU_ADD')
                    sub = "1'b1" if n.op in ('fsub', 'fnmsub') else "1'b0"
                    cop = ''
                    if fused:   # c is unused by add, subtract and multiply
                        csrc = ref(n.args[2], t) if len(n.args) > 2 else "'x"
                        cop = f' {nm}_c = {csrc};'
                    arms.append((p, f"begin {nm}_a = {ref(n.args[0], t)}; {nm}_b = {ref(n.args[1], t)};{cop} {nm}_op = {op}; {nm}_sub = {sub}; end"))
                emit_arms(w, arms, PB)
                w('        endcase')
                w('    end')
                Q = oreg(w, ue, [(f'{nm}_a', 'logic [31:0]'), (f'{nm}_b', 'logic [31:0]')] +
                         ([(f'{nm}_c', 'logic [31:0]')] if fused else []) +
                         [(f'{nm}_op', 'logic [INST_FPU_BITS-1:0]'), (f'{nm}_sub', 'logic')])
                inst(w, 'VX_fma_unit_rtl',
                     [('LATENCY', ulat("FMA")), ('MAN_BITS', 23), ('EXP_BITS', 8), ('USE_DSP', 'USE_DSP')], nm,
                     [('clk', 'clk'), ('reset', 'reset'), ('enable', ue), ('mask', "1'b1"), ('op_type', Q(nm + '_op')),
                      ('op_mod', Q(nm + '_sub')), ('frm', 'INST_FRM_RNE'), ('dataa', Q(nm + '_a')), ('datab', Q(nm + '_b')),
                      ('datac', Q(nm + '_c') if fused else "32'h0"), ('result', f'{nm}_r'), ('fflags', f'{nm}_ff')])
                w(f'    `UNUSED_VAR ({nm}_ff)')
            elif c == 'RCP':
                w(f'    logic [31:0] {nm}_a, {nm}_r;')
                w('    always_comb begin')
                w(f"        {nm}_a = 'x;")
                w('        case (phase)')
                arms = []
                for p, n in enumerate(slots):
                    if n is None:
                        continue
                    arms.append((p, f"begin {nm}_a = {ref(n.args[0], s.t[n.id])}; end"))
                emit_arms(w, arms, PB)
                w('        endcase')
                w('    end')
                Q = oreg(w, ue, [(f'{nm}_a', 'logic [31:0]')])
                inst(w, 'VX_fp_rcp', [], nm,
                     [('clk', 'clk'), ('reset', 'reset'), ('enable', ue), ('dataa', Q(nm + '_a')), ('result', f'{nm}_r')])
            elif c in ('FDIV', 'FSQRT'):
                mod = 'VX_fdiv_unit_rtl' if c == 'FDIV' else 'VX_fsqrt_unit_rtl'
                w(f'    logic [31:0] {nm}_a, {nm}_b, {nm}_r;')
                w(f'    logic [`FP_FLAGS_BITS-1:0] {nm}_ff;')
                w(f'    `UNUSED_VAR ({nm}_ff)')
                w('    always_comb begin')
                w(f"        {nm}_a = 'x; {nm}_b = 'x;")
                w('        case (phase)')
                arms = []
                for p, n in enumerate(slots):
                    if n is None:
                        continue
                    t = s.t[n.id]
                    bsrc = ref(n.args[1], t) if c == 'FDIV' else "32'h0"
                    arms.append((p, f"begin {nm}_a = {ref(n.args[0], t)}; {nm}_b = {bsrc}; end"))
                emit_arms(w, arms, PB)
                w('        endcase')
                w('    end')
                Q = oreg(w, ue, [(f'{nm}_a', 'logic [31:0]')] + ([(f'{nm}_b', 'logic [31:0]')] if c == 'FDIV' else []))
                dport = [('datab', Q(nm + '_b'))] if c == 'FDIV' else []
                sp = [('SPLIT', 1)] if FP_SPLIT[0] else []
                inst(w, mod, [('LATENCY', ulat(c)), ('FLEN', 32), ('USE_DSP', 'USE_DSP')] + sp, nm,
                     [('clk', 'clk'), ('reset', 'reset'), ('enable', ue), ('mask', "1'b1"), ('fmt', 'INST_FMT_S'),
                      ('frm', 'INST_FRM_RNE'), ('dataa', Q(nm + '_a'))] + dport + [('result', f'{nm}_r'), ('fflags', f'{nm}_ff')])
                if c == 'FSQRT':
                    w(f'    `UNUSED_VAR ({nm}_b)')
            elif c == 'FCVT':
                w(f'    logic [31:0] {nm}_a;')
                w(f'    logic [`VX_CFG_XLEN-1:0] {nm}_rx;')
                w(f'    wire [31:0] {nm}_r = {nm}_rx[31:0];')
                w(f'    logic {nm}_itof, {nm}_sgn;')
                w(f'    logic [INST_FRM_BITS-1:0] {nm}_frm;')
                w(f'    logic [`FP_FLAGS_BITS-1:0] {nm}_ff;')
                w(f'    `UNUSED_VAR ({nm}_ff)')
                w('    always_comb begin')
                w(f"        {nm}_a = 'x; {nm}_itof = 1'b0; {nm}_sgn = 1'b1; {nm}_frm = INST_FRM_RTZ;")
                w('        case (phase)')
                arms = []
                for p, n in enumerate(slots):
                    if n is None:
                        continue
                    t = s.t[n.id]
                    if n.op in ('i2f', 'i2fu'):
                        sg = "1'b1" if n.op == 'i2f' else "1'b0"
                        arms.append((p, f"begin {nm}_a = {sx(n.args[0], t, 32)}; {nm}_itof = 1'b1; {nm}_sgn = {sg}; {nm}_frm = INST_FRM_RNE; end"))
                    else:
                        frm = {'rtz': 'INST_FRM_RTZ', 'rdn': 'INST_FRM_RDN', 'rup': 'INST_FRM_RUP'}[n.attr]
                        arms.append((p, f"begin {nm}_a = {ref(n.args[0], t)}; {nm}_itof = 1'b0; {nm}_frm = {frm}; end"))
                emit_arms(w, arms, PB)
                w('        endcase')
                w('    end')
                Q = oreg(w, ue, [(f'{nm}_a', 'logic [31:0]'), (f'{nm}_itof', 'logic'), (f'{nm}_sgn', 'logic'),
                             (f'{nm}_frm', 'logic [INST_FRM_BITS-1:0]')])
                inst(w, 'VX_fcvt_unit', [('LATENCY', ulat("FCVT")), ('FLEN', 32), ('OUT_REG', 1)], nm,
                     [('clk', 'clk'), ('reset', 'reset'), ('enable', ue), ('mask', "1'b1"), ('frm', Q(nm + '_frm')),
                      ('is_itof', Q(nm + '_itof')), ('is_ftoi', '~' + Q(nm + '_itof')), ('is_f2f', "1'b0"),
                      ('is_signed', Q(nm + '_sgn')), ('src_fmt', 'INST_FMT_S'), ('dst_fmt', 'INST_FMT_S'),
                      ('dataa', f"`VX_CFG_XLEN'(signed'({Q(nm + '_a')}))"), ('result', f'{nm}_rx'), ('fflags', f'{nm}_ff')])
                w(f'    `UNUSED_VAR ({nm}_rx)')
            elif c == 'IMUL':
                wa = max(n.args[0].w for n in slots if n is not None)
                wb = max(n.args[1].w for n in slots if n is not None)
                w(f'    logic signed [{wa - 1}:0] {nm}_a;')
                w(f'    logic signed [{wb - 1}:0] {nm}_b;')
                wr = max(n.w for n in slots if n is not None)
                w(f'    logic signed [{wa + wb - 1}:0] {nm}_r;')
                if wr < wa + wb:
                    w(f'    `UNUSED_VAR ({nm}_r[{wa + wb - 1}:{wr}])')
                w('    always_comb begin')
                w(f"        {nm}_a = 'x; {nm}_b = 'x;")
                w('        case (phase)')
                arms = []
                for p, n in enumerate(slots):
                    if n is None:
                        continue
                    t = s.t[n.id]
                    arms.append((p, f"begin {nm}_a = {sx(n.args[0], t, wa)}; {nm}_b = {sx(n.args[1], t, wb)}; end"))
                emit_arms(w, arms, PB)
                w('        endcase')
                w('    end')
                Q = oreg(w, ue, [(f'{nm}_a', f'logic signed [{wa - 1}:0]'), (f'{nm}_b', f'logic signed [{wb - 1}:0]')])
                inst(w, 'VX_raster_geom_imul', [('A_WIDTH', wa), ('B_WIDTH', wb), ('LATENCY', ulat("IMUL")), ('USE_DSP', 'USE_DSP')], nm,
                     [('clk', 'clk'), ('enable', ue), ('dataa', Q(nm + '_a')), ('datab', Q(nm + '_b')), ('result', f'{nm}_r')])
            w('')

    # captures
    if share is not None:
        writes = {j: [] for j in range(len(share.regs))}   # reg -> [(phase, expr)]
        for n in s.live:
            if n.op == 'const':
                continue
            if n.op == 'in':
                p, expr = ii - 1, f'in_{n.name}'
            else:
                t = s.t[n.id]
                c = SHARED.get(n.op)
                if c:
                    cl, u = s.unit[n.id]
                    p = (t + lat[cl]) % ii
                    expr = f'{cl.lower()}{u}_r'
                else:
                    # evaluated at the value's own width, as the chain register's capture was
                    p = t % ii
                    w(f'    {sv_ty(n).replace("logic", "wire")} c{n.id} = {spatial(n, t, ref, sx)};')
                    expr = f'c{n.id}'
            writes[share.loc[(n.id, 0)]].append((p, expr, n))
            for k in range(1, s.depth(n)):
                writes[share.loc[(n.id, k)]].append((ii - 1, f'v{n.id}_r[{k - 1}]', n))
        nr = len(share.regs)
        if EN_REGS[0]:
            # en_rg[j] == (phase is one of rg j's write phases), registered: loaded with the decode
            # of the phase that follows, under the same ce as the phase counter.
            def en_mask(q):
                return sum(1 << j for j in range(nr) if any(p == q for p, _, _ in writes[j]))
            w(f'    logic [{nr - 1}:0] en_rg;')
            if nce > 1:
                # the decode in one place, each bit loaded under its value register's ce copy
                w(f'    logic [{nr - 1}:0] en_nx;')
                w('    always_comb begin')
                w('        case (phase)')
                for q in range(ii):
                    w(f"        {PB}'d{q}: en_nx = {nr}'h{en_mask((q + 1) % ii):x};")
                if ii < (1 << PB):
                    w(f"        default: en_nx = {nr}'h{en_mask(0):x};")
                w('        endcase')
                w('    end')
            w('    always_ff @(posedge clk) begin')
            w('        if (reset) begin')
            w(f"            en_rg <= {nr}'h{en_mask(0):x};")
            if nce > 1:
                w('        end else begin')
                for c in sorted(set(rcopy)):
                    w(f'            if ({cen(c)}) begin')
                    for j in range(nr):
                        if rcopy[j] == c:
                            w(f'                en_rg[{j}] <= en_nx[{j}];')
                    w('            end')
                w('        end')
                w('    end')
            else:
                w('        end else if (ce) begin')
                w('            case (phase)')
                for q in range(ii):
                    w(f"            {PB}'d{q}: en_rg <= {nr}'h{en_mask((q + 1) % ii):x};")
                if ii < (1 << PB):
                    w(f"            default: en_rg <= {nr}'h{en_mask(0):x};")
                w('            endcase')
                w('        end')
                w('    end')
        w('    always_ff @(posedge clk) begin')
        # with --ce-split each value register's write is under its own ce copy, not one ce
        w('        if (ce) begin' if nce == 1 else '        begin')
        for j, (wd, _) in enumerate(share.regs):
            ws = writes[j]
            assert len({p for p, _, _ in ws}) == len(ws), (j, [(p, n) for p, _, n in ws])
            ge = '' if nce == 1 else f'{cen(rcopy[j])} && '
            if EN_REGS[0]:
                # a total data multiplexer: the clock enable is ce & en_rg[j], one LUT from a flop
                if len(ws) == 1:
                    w(f'            if ({ge}en_rg[{j}]) begin')
                    w(f"                rg{j} <= {wd}'({ws[0][1]});")
                    w('            end')
                else:
                    w(f'            if ({ge}en_rg[{j}]) begin')
                    w(f'                case (phase)')
                    sw = sorted(ws, key=lambda x: x[0])
                    for p, e, n in sw[:-1]:
                        w(f"                {PB}'d{p}: rg{j} <= {wd}'({e});")
                    w(f"                default: rg{j} <= {wd}'({sw[-1][1]});")
                    w('                endcase')
                    w('            end')
                continue
            if len(ws) == 1:
                p, e, n = ws[0]
                cond = 'round_end' if p == ii - 1 else f"phase == {PB}'d{p}"
                w(f'            if ({ge}({cond})) begin' if ge else f'            if ({cond}) begin')
                w(f"                rg{j} <= {wd}'({e});")
                w('            end')
            else:
                if ge:
                    w(f'            if ({cen(rcopy[j])}) begin')
                w(f'            case (phase)')
                for p, e, n in sorted(ws, key=lambda x: x[0]):
                    w(f"            {PB}'d{p}: rg{j} <= {wd}'({e});")
                w('            default:;')
                w('            endcase')
                if ge:
                    w('            end')
        w('        end')
        w('    end')
    w('    always_ff @(posedge clk) begin')
    w('        if (ce) begin')
    for n in (s.live if share is None else []):
        if n.op == 'const':
            continue
        d = s.depth(n)
        if n.op == 'in':
            src = f'in_{n.name}'
            if n.ty == 'i':
                src = f"{n.w}'(in_{n.name})" if n.ty == 'i' else src
            w('            if (round_end) begin')
            w(f'                v{n.id}_r[0] <= {src};')
            w('            end')
        else:
            t = s.t[n.id]
            c = SHARED.get(n.op)
            if c:
                cl, u = s.unit[n.id]
                p = (t + lat[cl]) % ii
                expr = f'{cl.lower()}{u}_r'
                if n.ty == 'i':
                    expr = f"{n.w}'({expr})"
            else:
                p = t % ii
                expr = spatial(n, t, ref, sx)
            w(f"            if (phase == {PB}'d{p}) begin")
            w(f'                v{n.id}_r[0] <= {expr};')
            w('            end')
            if trace:
                q = (s.t[n.id] + lat[SHARED[n.op]]) if SHARED.get(n.op) else s.t[n.id]
                w(f"`ifdef GEOM_SETUP_TRACE")
                w(f"            if (phase == {PB}'d{p} && vld_r[{s.stage(q)}]) begin")
                w(f'                $display("GS %0d %h", {n.id}, {expr});')
                w('            end')
                w(f"`endif")
        if d > 1:
            w(f'            if (round_end) begin')
            for k in range(1, d):
                w(f'                v{n.id}_r[{k}] <= v{n.id}_r[{k - 1}];')
            w('            end')
    w('        end')
    w('    end')
    w('')
    for name, n in g.outputs:
        r = ref(n, s.tout)
        if n.ty == 'i':
            r = f"32'(signed'({r}))" if n.op != 'const' else f"32'({r})"
        w(f'    assign out_{name} = {r};')
    w('')
    w('endmodule')
    open(path, 'w').write('\n'.join(L) + '\n')
    if knob:
        emit_timing(os.path.join(os.path.dirname(path) or '.', module + '_timing'), module, knob, ii, s.tout)


def emit_timing(base, module, knob, ii, latency):
    """The engine's timing as a Verilog and a C header (base.vh, base.h): the
    module asserts the first, SimX reads the second."""
    guard = f'{module.upper()}_TIMING'
    head = ['// Generated by hw/scripts/geom_setup_gen.py -- do not edit.',
            f'// {module}: a new job every II cycles; its result LATENCY cycles after its issue.']
    vals = [(f'VX_GEOM_{knob}_II', ii), (f'VX_GEOM_{knob}_LATENCY', latency)]
    vh = head + [f'`ifndef {guard}_VH', f'`define {guard}_VH', '']
    vh += [f'`define {n} {v}' for n, v in vals] + ['', '`endif']
    h = head + ['#pragma once', '']
    h += [f'#define {n} {v}' for n, v in vals]
    open(base + '.vh', 'w').write('\n'.join(vh) + '\n')
    open(base + '.h', 'w').write('\n'.join(h) + '\n')

# --oreg: each shared unit's operands are registered (the operand multiplexer and the
# unit's first stage in separate cycles); the schedule counts the register in the unit's
# latency, so every value is the same and only the times move.
OREG = [0]
# --fp-split: the divider and square root take one radix-2 recurrence step (one quotient or
# root bit) per pipeline stage instead of two, and round in a stage of their own
# (VX_fdiv/fsqrt_unit_rtl SPLIT, latency 31 instead of 17).
FP_SPLIT = [0]
# --en-regs: no clock enable decodes the phase. Each shared value register's write enable is
# a flop of its own, loaded one cycle ahead with the decode of the next phase, and every
# unit operand multiplexer is total (its first slot is the default arm, so synthesis has no
# 'x to turn into a phase-decoded hold of the operand register). Same values, same cycles.
EN_REGS = [0]


CE_SPLIT = [0]
CE_GROUP = 32   # value registers per ce copy, at most


def ce_plan(s, share):
    """--ce-split: the ce copies. Copy 0 is the control's; then one per unit (its enable and its
    operand registers), then the value registers, grouped by the unit whose result is their
    first write (so a copy's loads sit together), at most CE_GROUP per copy. Returns (copies,
    {unit name: copy}, [copy of value register j])."""
    if not CE_SPLIT[0] or share is None:
        return 1, {}, []
    units = [f'{c.lower()}{u}' for c in sorted(s.nunits) for u in range(s.nunits[c])]
    ucopy = {nm: 1 + i for i, nm in enumerate(units)}
    first = {}   # reg -> (phase, unit name or '')
    for n in s.live:
        if n.op == 'const':
            continue
        c = SHARED.get(n.op) if n.op != 'in' else None
        un = ''
        if c:
            cl, u = s.unit[n.id]
            un = f'{cl.lower()}{u}'
        for k in range(s.depth(n)):
            j = share.loc[(n.id, k)]
            key = (s.t[n.id] + k * s.ii, un)
            if j not in first or key < first[j]:
                first[j] = key
    groups = {}
    for j in range(len(share.regs)):
        groups.setdefault(first.get(j, (0, ''))[1], []).append(j)
    rcopy = [0] * len(share.regs)
    nce = 1 + len(units)
    for un in sorted(groups):
        js = groups[un]
        for i in range(0, len(js), CE_GROUP):
            for j in js[i:i + CE_GROUP]:
                rcopy[j] = nce
            nce += 1
    return nce, ucopy, rcopy


def inst(w, mod, params, name, ports):
    """Write a module instance, one parameter and one port per line, aligned."""
    if params:
        pw = max(len(k) for k, _ in params)
        w(f'    {mod} #(')
        for i, (k, v) in enumerate(params):
            w(f'        .{k.ljust(pw)} ({v})' + (',' if i < len(params) - 1 else ''))
        w(f'    ) {name} (')
    else:
        w(f'    {mod} {name} (')
    qw = max(len(k) for k, _ in ports)
    for i, (k, v) in enumerate(ports):
        w(f'        .{k.ljust(qw)} ({v})' + (',' if i < len(ports) - 1 else ''))
    w('    );')


def emit_arms(w, arms, pb):
    """Write a unit operand multiplexer's case arms [(phase, body)]."""
    if EN_REGS[0]:
        for p, body in arms[1:]:
            w(f"        {pb}'d{p}: {body}")
        w(f"        default: {arms[0][1]}")
        return
    for p, body in arms:
        w(f"        {pb}'d{p}: {body}")
    w('        default:;')


def oreg(w, en, sigs):
    """Register a unit's operand signals (with --oreg, under clock enable en) and return the name mapper."""
    if not OREG[0]:
        return lambda n: n
    for n, decl in sigs:
        w(f'    {decl} {n}_q;')
    w('    always_ff @(posedge clk) begin')
    w(f'        if ({en}) begin')
    for n, _ in sigs:
        w(f'            {n}_q <= {n};')
    w('        end')
    w('    end')
    return lambda n: n + '_q'


# --fast-int: wide integer adds, subtracts, negations, absolute values and signed
# compares as a 65-bit Kogge-Stone prefix adder (log depth) instead of the ripple
# carry chain the synthesis flow maps `+`/`<` to, and the shift count of the
# snapped-edge normalisation as a binary-search bit length instead of a
# 33-deep priority chain. Same values bit for bit.
FAST_INT = [False]
SV_FAST_INT = [
    '    // 65-bit Kogge-Stone adder: a + b + ci',
    '    function automatic logic [64:0] f_add(input logic [64:0] a, input logic [64:0] b, input logic ci);',
    '        logic [64:0] g, p, gg, pp;',
    '        g = a & b;',
    '        p = a ^ b;',
    '        gg = g;',
    '        pp = p;',
    '        gg[0] = g[0] | (p[0] & ci);',
    '        for (int l = 0; l < 7; ++l) begin  // d = 1, 2, 4, ..., 64 (an additive step: CIRCT unrolls it)',
    '            for (int i = 64; i >= (1 << l); --i) begin',
    '                gg[i] = gg[i] | (pp[i] & gg[i - (1 << l)]);',
    '                pp[i] = pp[i] & pp[i - (1 << l)];',
    '            end',
    '        end',
    "        f_add = p ^ {gg[63:0], ci};",
    '    endfunction',
    '    // signed a < b on 65-bit sign-extended operands',
    '    function automatic logic f_slt(input logic [64:0] a, input logic [64:0] b);',
    "        f_slt = 1'(f_add(a, ~b, 1'b1) >> 64);",
    '    endfunction',
    '    // bit length of x (0 for x == 0)',
    '    function automatic logic [6:0] f_bitlen(input logic [63:0] x);',
    '        logic [63:0] v;',
    '        logic [6:0] n;',
    '        v = x;',
    "        n = 7'd64;",
    "        if (v == 64'h0) begin",
    "            n = 7'd0;",
    "        end else begin",
    "            if (v[63:32] == 32'h0) begin n = n - 7'd32; v = v << 32; end",
    "            if (v[63:48] == 16'h0) begin n = n - 7'd16; v = v << 16; end",
    "            if (v[63:56] == 8'h0) begin n = n - 7'd8; v = v << 8; end",
    "            if (v[63:60] == 4'h0) begin n = n - 7'd4; v = v << 4; end",
    "            if (v[63:62] == 2'h0) begin n = n - 7'd2; v = v << 2; end",
    "            if (v[63] == 1'b0) begin n = n - 7'd1; end",
    "        end",
    '        f_bitlen = n;',
    '    endfunction',
    '    // max(0, bitlen(x) - 30) of x = {xh, 30 bits}: the highest set bit of xh, by a log-depth suffix OR',
    '    function automatic logic [6:0] f_sh30(input logic [33:0] xh);',
    '        logic [33:0] s;',
    '        s = xh;',
    "        // s[i] |= s[i + d] for d = 1, 2, 4, ..., 32, each level on the previous",
    "        // level's bits: a vector shift, not a bit loop (CIRCT unrolls neither form",
    "        // of the bit loop inside this function's callers)",
    '        for (int l = 0; l < 6; ++l) begin',
    '            s = s | (s >> (1 << l));',
    '        end',
    "        f_sh30 = 7'd0;",
    '        // bit 33 apart, and selects rather than ifs: a short-circuit guard of the',
    '        // out-of-range s[34], or a conditional update in the loop, is control flow',
    '        // that CIRCT leaves unlowered (Beacon/logic_gate)',
    "        for (int j = 0; j < 33; ++j) begin",
    "            f_sh30 = f_sh30 | ((s[j] && !s[j + 1]) ? 7'(j + 1) : 7'd0);",
    "        end",
    "        f_sh30 = f_sh30 | (s[33] ? 7'd34 : 7'd0);",
    '    endfunction',
]


def spatial(n, t, ref, sx):
    a = n.args
    R = lambda i: ref(a[i], t)
    o = n.op
    W = n.w
    if o == 'fabs': return f"{{1'b0, {R(0)}[30:0]}}"
    if o == 'fneg': return f"{{~{R(0)}[31], {R(0)}[30:0]}}"
    if o == 'flt': return f'f_lt({R(0)}, {R(1)})'
    if o == 'fle': return f'(f_lt({R(0)}, {R(1)}) || f_eq({R(0)}, {R(1)}))'
    if o == 'feq': return f'f_eq({R(0)}, {R(1)})'
    if o == 'fisfinite': return f"({R(0)}[30:23] != 8'hff)"
    if o in ('fsel', 'bsel'): return f'({R(0)} ? {R(1)} : {R(2)})'
    if o == 'isel': return f'({R(0)} ? {sx(a[1], t, W)} : {sx(a[2], t, W)})'
    if o == 'bnot': return f'~{R(0)}'
    if o == 'band': return f'({R(0)} & {R(1)})'
    if o == 'bor': return f'({R(0)} | {R(1)})'
    if o == 'bxor': return f'({R(0)} ^ {R(1)})'
    X = lambda i: sx(a[i], t, 65) if a[i].ty == 'i' else f"65'({R(i)})"
    if FAST_INT[0] and o in ('iadd', 'isub', 'ineg', 'iabs', 'idiv2', 'ilt') and max(x.w for x in a if x.ty == 'i') > 16:
        if o == 'iadd': return f"{W}'(f_add({X(0)}, {X(1)}, 1'b0))"
        if o == 'isub': return f"{W}'(f_add({X(0)}, ~{X(1)}, 1'b1))"
        if o == 'ineg': return f"{W}'(f_add(65'd0, ~{X(0)}, 1'b1))"
        if o == 'iabs':
            sg = f'{R(0)}[{a[0].w - 1}]'
            return f"{W}'(f_add({X(0)} ^ {{65{{{sg}}}}}, 65'd0, {sg}))"
        if o == 'idiv2':
            sg = f'{R(0)}[{a[0].w - 1}]'
            return f"{W}'($signed(f_add({X(0)}, 65'd0, {sg})) >>> 1)"
        if o == 'ilt':
            return f"f_slt({X(0)}, {X(1)})"
    if o == 'iadd': return f'({sx(a[0], t, W)} + {sx(a[1], t, W)})'
    if o == 'isub': return f'({sx(a[0], t, W)} - {sx(a[1], t, W)})'
    if o == 'ineg': return f'(-{sx(a[0], t, W)})'
    if o == 'iabs': return f'({R(0)} < 0 ? -{sx(a[0], t, W)} : {sx(a[0], t, W)})'
    if o == 'ishl': return f'({sx(a[0], t, W)} <<< {n.attr})'
    if o == 'ishr': return f"{W}'({R(0)} >>> {n.attr})"
    if o == 'ishrv': return f'({R(0)} >>> {R(1)})'
    if o == 'idiv2': return f'(({R(0)} + {W}\'(signed\'({{1\'b0, {R(0)}[{a[0].w - 1}]}}))) >>> 1)'
    if o == 'itrunc': return f"{W}'({R(0)})"
    if o == 'iand':
        return f"{W}'(signed'({{1'b0, {a[0].w}'({R(0)}) & {a[0].w}'({n.attr})}}))"
    if o in ('ilt', 'ieq'):
        wd = max(a[0].w if a[0].ty == 'i' else 1, a[1].w if a[1].ty == 'i' else 1)
        op = '<' if o == 'ilt' else '=='
        return f'({sx(a[0], t, wd)} {op} {sx(a[1], t, wd)})'
    if o == 'ishcnt30' and FAST_INT[0]:
        return f"{W}'(f_sh30(34'(64'({R(0)}) >> 30)))"
    if o == 'ishcnt30':
        # least s with (x >> s) < 2^30, x >= 0 of a[0].w bits: max(0, bitlen(x) - 30)
        aw = a[0].w
        terms = ' : '.join(f"({R(0)}[{b}] ? {W}'d{b - 29}" for b in range(aw - 1, 29, -1))
        close = ')' * (aw - 30)
        return f"({terms} : {W}'d0{close})" if aw > 30 else f"{W}'d0"
    if o == 'fbits': return f"{{1'b0, {R(0)}}}"
    if o == 'ibitsf': return f'{R(0)}[31:0]'
    if o == 'bool2i': return f"{{1'b0, {R(0)}}}"
    raise ValueError(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ii', type=int, default=16)
    ap.add_argument('--bin-log', type=int, default=7)
    ap.add_argument('--fma-lat', type=int, default=8)
    ap.add_argument('--fdiv-lat', type=int, default=17)
    ap.add_argument('--fsqrt-lat', type=int, default=17)
    ap.add_argument('--fcvt-lat', type=int, default=6)
    ap.add_argument('--imul-lat', type=int, default=2)
    ap.add_argument('--emit')
    ap.add_argument('--stats', action='store_true')
    ap.add_argument('--push-late', action='store_true', help='lifetime-aware placement pass (fewer value bits)')
    ap.add_argument('--share', action='store_true', help='share value registers between values whose lifetimes do not overlap')
    ap.add_argument('--fast-int', action='store_true', help='prefix adders for wide integer ops, a balanced bit length (Fmax)')
    ap.add_argument('--fp-split', action='store_true', help='one radix-2 recurrence step (one quotient or root bit) per divider/square-root stage, the rounding in a stage of its own (Fmax; latency 31)')
    ap.add_argument('--oreg', action='store_true', help='register every shared unit\'s operands (Fmax; +1 cycle of unit latency)')
    ap.add_argument('--en-regs', action='store_true', help='registered per-register write enables and total operand multiplexers: no clock enable decodes the phase (Fmax; no cycle)')
    ap.add_argument('--ce-split', action='store_true', help='the clock enable in preserved copies, one per unit and per group of value registers, each from a flop copy of the output slot (Fmax; no cycle; needs --share)')
    ap.add_argument('--ctl-share-overlap', action='store_true', help='known-bad control: off-by-one register sharing')
    ap.add_argument('--module', help='module name (default VX_raster_geom_setup / VX_raster_geom_prep)')
    ap.add_argument('--trace', action='store_true', help='emit `ifdef GEOM_SETUP_TRACE value displays')
    ap.add_argument('--check', type=int, default=0)
    ap.add_argument('--ref', help='reference shared library (geom_setup_ref.so)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--kernel', choices=['setup', 'prep'], default='setup')
    ap.add_argument('--check-prim', type=int, default=0,
                    help='compare N random primitives, prep then setup, with pipe_prim_setup')
    a = ap.parse_args()
    FAST_INT[0] = a.fast_int
    OREG[0] = 1 if a.oreg else 0
    FP_SPLIT[0] = 1 if a.fp_split else 0
    EN_REGS[0] = 1 if a.en_regs else 0
    CE_SPLIT[0] = 1 if a.ce_split else 0
    if a.fp_split:
        a.fdiv_lat = a.fsqrt_lat = 31
    if a.check_prim:
        sys.path.insert(0, __import__('os').path.dirname(__file__))
        import geom_prep_prog, geom_setup_vectors as V
        GOLDEN.update(V.golden(a.ref))
        gs, gp = build(a.bin_log), geom_prep_prog.build_prep(sys.modules[__name__])
        bad, cats = 0, {}
        for i in range(a.check_prim):
            cat, inp = V.prim_vector(a.ref, a.seed, i)
            ref = V.prim_ref(a.ref, inp)
            po = evaluate(gp, {n.name: inp[n.name] for n in gp.inputs})
            dut = V.chain(po, lambda si: evaluate(gs, si), inp)
            d = V.prim_diff(a.ref, ref, dut)
            c = cats.setdefault(cat, [0, 0, 0])
            c[0] += 1; c[1] += ref[0]
            if d:
                bad += 1; c[2] += 1
                if bad <= 10:
                    print(f'mismatch #{i} cat {cat}: words {d[:12]} ref {[hex(ref[k]) for k in d[:6]]} dut {[hex(dut[k] & 0xffffffff) for k in d[:6]]}')
        print('per category (vectors, records, mismatches):', cats)
        print(f'check-prim: {a.check_prim - bad}/{a.check_prim} match')
        sys.exit(1 if bad else 0)
    if a.kernel == 'prep':
        sys.path.insert(0, __import__('os').path.dirname(__file__))
        import geom_prep_prog
        g = geom_prep_prog.build_prep(sys.modules[__name__])
    else:
        g = build(a.bin_log)
    lat = {'FMA': a.fma_lat, 'FDIV': a.fdiv_lat, 'FSQRT': a.fsqrt_lat, 'RCP': RCP_LAT, 'FCVT': a.fcvt_lat,
           'IMUL': a.imul_lat}
    lat = {c: v + OREG[0] for c, v in lat.items()}   # the schedule's unit latency includes the operand register
    if a.check:
        sys.path.insert(0, __import__('os').path.dirname(__file__))
        from geom_setup_vectors import gen_vectors, run_ref, compare, golden
        GOLDEN.update(golden(a.ref))
        bad = 0
        for i, inp in enumerate(gen_vectors(a.check, a.seed, a.ref)):
            r = run_ref(a.ref, inp)
            m = evaluate(g, inp)
            d = compare(r, m)
            if d:
                bad += 1
                if bad <= 10:
                    print(f'mismatch #{i}: {d}\n  in={inp}')
        print(f'check: {a.check - bad}/{a.check} match')
        sys.exit(1 if bad else 0)
    s = Sched(g, a.ii, lat, push_late=a.push_late)
    sh = Share(s, ctl_overlap=a.ctl_share_overlap) if a.share else None
    if a.stats or not a.emit:
        ops = {}
        for n in s.live:
            ops[n.op] = ops.get(n.op, 0) + 1
        regs = sum((32 if n.ty == 'f' else n.w) * s.depth(n) for n in s.live if n.op != 'const')
        print(f'II {a.ii}: {len(s.live)} nodes, latency {s.tout}, units {s.nunits}, value-register bits {regs}')
        print(' ops: ' + ', '.join(f'{k} {v}' for k, v in sorted(ops.items())))
        if sh:
            bits, srcs, fan = sh.stats()
            print(f' shared: {len(sh.regs)} registers, {bits} bits (MaxLive {sh.maxlive:.0f}), extra write-mux input bits {srcs}')
    if a.emit:
        if a.kernel == 'prep':
            emit(g, s, a.emit, lat, a.trace, module=a.module or 'VX_raster_geom_prep',
                 title=['Primitive preparation engine of the geometry front end: gfx_pipe::pipe_prim_setup',
                        '(coverage only) up to its setup_triangle calls -- clip, line/point quads, polygon',
                        'modes -- bit-exact, one primitive every II cycles; up to three setup jobs out.'], share=sh)
        else:
            emit(g, s, a.emit, lat, a.trace, module=a.module or 'VX_raster_geom_setup', share=sh)


if __name__ == '__main__':
    main()
