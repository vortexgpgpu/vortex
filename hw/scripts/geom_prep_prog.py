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
"""The primitive preparation program of the geometry front end (geom_setup_gen.py
--kernel prep): gfx_pipe::pipe_prim_setup (sw/common/gfx_prim_setup.h) for a
coverage-only primitive up to the setup_triangle calls it makes, transcribed
operation by operation in the C order. It turns one primitive into at most three
setup jobs, the triangles the setup engine (VX_raster_geom_setup) then sets up:

  triangle   the near/far clip (clip_near: Sutherland-Hodgman, fanned), 1-3 jobs
  line       clip_line_near, then a Bresenham, rectangular or smooth quad, 2 jobs
  point      the point clip, its quad, 2 jobs
  polygon    triangle_facing and the polygon mode: fill as a triangle, or the
             triangle's edge (line) or vertex (point) sub, with the triangle's
             depth bias and, for an edge, its stipple start

and computes the record words those primitives' records carry beyond setup's
(point, stipple, smooth-line planes), the varying record's barycentric planes and
vertex records, and the strip stipple steps. The stipple plane's constant needs a
stipple start that runs over the strip's primitives in order; the program
outputs the plane's slope term and the writer side subtracts it from the start.
"""


def build_prep(G):
    g = G.Graph()
    X, Y, Z, W = 0, 1, 2, 3
    V = [[g.fin(f'v{k}_{c}') for c in 'xyzw'] for k in range(3)]
    rec = [g.iin(f'rec{k}', 33) for k in range(3)]           # VS record indices (u32 carriers)
    prim_type = g.iin('prim_type', 3)
    sub = g.iin('sub', 3)
    poly_front, poly_back = g.iin('poly_front', 3), g.iin('poly_back', 3)
    provoke_last = g.bin_('provoke_last')
    cull = g.iin('cull_mode', 3)
    ffneg = g.bin_('front_neg')
    bias_en, bias_fd = g.bin_('bias_en'), g.bin_('bias_float')
    bconst, bslope, bclamp = g.fin('bias_constant'), g.fin('bias_slope'), g.fin('bias_clamp')
    line_mode = g.iin('line_mode', 3)
    line_width = g.fin('line_width')
    psize = g.fin('psize')
    near_off = g.bin_('near_clip_off')
    vp_en, halfz_in = g.bin_('vp_en'), g.bin_('vp_halfz')
    vsx, vtx, vsy, vty, vminz, vmaxz = (g.fin(f'vp_{n}') for n in ('sx', 'tx', 'sy', 'ty', 'minz', 'maxz'))
    Wi, Hi = g.iin('width', 17), g.iin('height', 17)

    zero, half, one = g.fc(0.0), g.fc(0.5), g.fc(1.0)
    def ieqc(a, v): return g.ieq(a, g.ic(v, 3))
    is_tri, is_line, is_point, is_poly = ieqc(prim_type, 0), ieqc(prim_type, 1), ieqc(prim_type, 2), ieqc(prim_type, 3)
    bres, smooth = ieqc(line_mode, 1), ieqc(line_mode, 2)

    # setup_rect(vp, W, H, SETUP_NEAR, SETUP_FAR)
    Wf, Hf = g.i2f(Wi), g.i2f(Hi)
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
    halfw = g.fmul(g.fsub(R, L), half)     # (r.R - r.L) * 0.5f in clip_offset (= scaleX)
    halfh = g.fmul(g.fsub(B, T), half)

    def hdc(p):        # ClipToHDC, no snap
        x, y, z, w = p
        return (g.fadd(g.fmul(x, scaleX), g.fmul(w, minX)), g.fadd(g.fmul(y, scaleY), g.fmul(w, minY)),
                g.fadd(g.fmul(z, scaleZ), g.fmul(w, minZ)), w)

    def screen(p):     # ClipToScreen, no snap
        x, y, z, w = p
        rhw = g.fsel(g.fne(w, zero), g.fdiv(one, w), zero)
        nx, ny, nz = g.fmul(x, rhw), g.fmul(y, rhw), g.fmul(z, rhw)
        return (g.fadd(g.fmul(nx, scaleX), minX), g.fadd(g.fmul(ny, scaleY), minY),
                g.fadd(g.fmul(nz, scaleZ), minZ), rhw)

    def clip_offset(v, dx, dy):
        return [g.fadd(v[X], g.fdiv(g.fmul(dx, v[W]), halfw)),
                g.fadd(v[Y], g.fdiv(g.fmul(dy, v[W]), halfh)), v[Z], v[W]]

    def near_dist(v):
        return g.fsel(near_off, g.fsub(v[W], g.fc(1e-6)), g.fsel(halfz, v[Z], g.fadd(v[Z], v[W])))

    def far_dist(v):
        return g.fsub(v[W], v[Z])

    def far_dist_cut(v, fa, fb):   # far_dist_cut: on the side of the far plane the edge's ends share, if they share one
        f = far_dist(v)
        a_in, b_in = g.fle(zero, fa), g.fle(zero, fb)
        return g.fsel(g.band(a_in, b_in), g.fsel(g.fle(zero, f), f, zero),
                      g.fsel(g.band(g.bnot(a_in), g.bnot(b_in)), g.fsel(g.flt(f, zero), f, g.fc(-1.1754943508222875e-38)), f))

    def lerp(a, b, t):   # vertex_lerp, positions (the other fields are zero in a VS-record draw)
        return [g.fadd(a[i], g.fmul(t, g.fsub(b[i], a[i]))) for i in range(4)]

    def vsel(c, a, b):
        assert len(a) == len(b)
        return [g.fsel(c, x, y) for x, y in zip(a, b)]

    def vmux3(k, vs):    # vs[k] for k in 0..2
        return vsel(ieqc(k, 0), vs[0], vsel(ieqc(k, 1), vs[1], vs[2]))

    def imux3(k, xs):
        return g.isel(ieqc(k, 0), xs[0], g.isel(ieqc(k, 1), xs[1], xs[2]))

    def edge_equation(v0, v1, v2):   # (ok, back) as EdgeEquation decides them
        a = lambda p, q: g.fmul(p, q)
        c0 = g.fsub(a(v1[X], v2[Y]), a(v2[X], v1[Y]))
        c1 = g.fsub(a(v2[X], v0[Y]), a(v0[X], v2[Y]))
        c2 = g.fsub(a(v0[X], v1[Y]), a(v1[X], v0[Y]))
        det = g.fadd(g.fadd(g.fmul(c0, v0[W]), g.fmul(c1, v1[W])), g.fmul(c2, v2[W]))
        neg = g.flt(det, zero)
        back = g.bxor(neg, ffneg)
        culled = g.bor(g.band(ieqc(cull, 1), back), g.band(ieqc(cull, 2), g.bnot(back)), ieqc(cull, 3))
        return g.band(g.bnot(g.feq(det, zero)), g.bnot(culled)), back

    def depth_plane_slopes(p0, p1, p2):
        dx1, dy1, dz1 = g.fsub(p1[X], p0[X]), g.fsub(p1[Y], p0[Y]), g.fsub(p1[Z], p0[Z])
        dx2, dy2, dz2 = g.fsub(p2[X], p0[X]), g.fsub(p2[Y], p0[Y]), g.fsub(p2[Z], p0[Z])
        twice = g.fsub(g.fmul(dx1, dy2), g.fmul(dx2, dy1))
        inv = g.fsel(g.fne(twice, zero), g.fdiv(one, twice), zero)
        return (g.fmul(g.fsub(g.fmul(dz1, dy2), g.fmul(dz2, dy1)), inv),
                g.fmul(g.fsub(g.fmul(dz2, dx1), g.fmul(dz1, dx2)), inv))

    def depth_bias_offset(za, zb, z0, z1, z2):
        zm = g.fmax2(g.fabs(z0), g.fmax2(g.fabs(z1), g.fabs(z2)))
        ebits = g.iand(g.ishr(g.bits(zm), 23), 0xff, 10)
        rbits = g.ishl(g.imax(g.isub(ebits, g.ic(23)), g.ic(1)), 23)
        r = g.fsel(bias_fd, g.frombits(rbits), one)
        o = g.fadd(g.fmul(bconst, r), g.fmul(bslope, g.fmax2(g.fabs(za), g.fabs(zb))))
        return g.fsel(g.flt(zero, bclamp), g.fmin2(o, bclamp), g.fsel(g.flt(bclamp, zero), g.fmax2(o, bclamp), o))

    def vary_planes(v0, v1, v2):     # setup_vary_planes: bary[i][0..2]
        p = [hdc(v) for v in (v0, v1, v2)]
        out = []
        for i in range(3):
            a, b = p[(i + 1) % 3], p[(i + 2) % 3]
            ex = g.fsub(g.fmul(a[Y], b[W]), g.fmul(b[Y], a[W]))
            ey = g.fsub(g.fmul(b[X], a[W]), g.fmul(a[X], b[W]))
            ez = g.fsub(g.fmul(a[X], b[Y]), g.fmul(b[X], a[Y]))
            out.append([ex, ey, g.fadd(ez, g.fmul(half, g.fadd(ex, ey)))])
        return out

    def clip_line_plane(a, b, da, db):   # (ok, a', b')
        an, bn = g.flt(da, zero), g.flt(db, zero)
        ok = g.bnot(g.band(an, bn))
        a2 = vsel(an, lerp(a, b, g.fdiv(da, g.fsub(da, db))), a)
        b2 = vsel(g.band(g.bnot(an), bn), lerp(b, a, g.fdiv(db, g.fsub(db, da))), b)
        return ok, a2, b2

    def clip_line_near(a, b):
        ok1, a1, b1 = clip_line_plane(a, b, near_dist(a), near_dist(b))
        ok2, a2, b2 = clip_line_plane(a1, b1, far_dist(a1), far_dist(b1))
        ok = g.band(ok1, g.bor(near_off, ok2))
        return ok, vsel(near_off, a1, a2), vsel(near_off, b1, b2)

    def stipple_steps(a, b):   # pipe_stipple_steps
        ok, ca, cb = clip_line_near(a, b)
        sa, sb = screen(ca), screen(cb)
        dx, dy = g.fabs(g.fsub(sb[X], sa[X])), g.fabs(g.fsub(sb[Y], sa[Y]))
        ln = g.fsel(bres, g.fsel(g.flt(dy, dx), dx, dy), g.fsqrt(g.fadd(g.fmul(dx, dx), g.fmul(dy, dy))))
        return g.isel(ok, g.f2i(ln, 'rup'), g.ic(0, 32))

    def floor_w(f):
        return g.i2f(g.f2i(f, 'rdn'))

    def bresenham_line_ends(ax, ay, bx, by):
        def sgn(x): return g.fle(zero, x)                 # x >= 0.0f
        dx, dy = g.fsub(ax, bx), g.fsub(ay, by)
        x1d = g.fsub(g.fsub(ax, floor_w(ax)), half)
        y1d = g.fsub(g.fsub(ay, floor_w(ay)), half)
        x2d = g.fsub(g.fsub(bx, floor_w(bx)), half)
        y2d0 = g.fsub(g.fsub(by, floor_w(by)), half)
        x2d0 = x2d
        xmajor = g.fle(g.fabs(dy), g.fabs(dx))
        fracf = lambda f: g.fsub(f, floor_w(f))
        mhalf = g.fc(-0.5)
        ndx, ndy = g.fneg(dx), g.fneg(dy)
        def lt05(a, b): return g.flt(g.fadd(g.fabs(a), g.fabs(b)), half)
        def inside01(v): return g.band(g.flt(v, one), g.flt(zero, v))
        # x-major
        dydx = g.fdiv(dy, dx)
        y2d = g.fsel(g.band(g.feq(y2d0, mhalf), g.flt(dy, zero)), half, y2d0)
        ds_x = g.bsel(lt05(x1d, y1d), g.bc(1),
                g.bsel(g.ieq(g.bool2i(sgn(x1d)), g.bool2i(sgn(ndx))), g.bc(0),
                g.bsel(g.bnot(g.ieq(g.bool2i(sgn(g.fneg(y1d))), g.bool2i(sgn(dy)))), g.bc(1),
                       inside01(g.fadd(fracf(ay), g.fmul(x1d, dydx))))))
        de_x = g.bsel(lt05(x2d0, y2d), g.bc(0),
                g.bsel(g.bnot(g.ieq(g.bool2i(sgn(x2d0)), g.bool2i(sgn(ndx)))), g.bc(0),
                g.bsel(g.ieq(g.bool2i(sgn(g.fneg(y2d))), g.bool2i(sgn(dy))), g.bc(1),
                       inside01(g.fadd(fracf(by), g.fmul(x2d0, dydx))))))
        dxneg = g.flt(dx, zero)
        # dx < 0: first_is_a = false; will_start = x1d <= 0; will_end = x2d > 0
        ws_n, we_n = g.fle(x1d, zero), g.flt(zero, x2d0)
        ws_p, we_p = g.flt(zero, x1d), g.fle(x2d0, zero)
        xoe_n = g.fsub(g.fneg(x1d), half); xo_n = g.fsub(g.fneg(x2d0), half)
        xo_p = g.fadd(g.fneg(x1d), half); xoe_p = g.fadd(g.fneg(x2d0), half)
        def ifne(c1, c2, v): return g.fsel(g.bxor(c1, c2), v, zero)
        xm = {}
        xm['xoe'] = g.fsel(dxneg, ifne(ws_n, ds_x, xoe_n), ifne(we_p, de_x, xoe_p))
        xm['yoe'] = g.fsel(dxneg, ifne(ws_n, ds_x, g.fmul(xoe_n, dydx)), ifne(we_p, de_x, g.fmul(xoe_p, dydx)))
        xm['xo'] = g.fsel(dxneg, ifne(we_n, de_x, xo_n), ifne(ws_p, ds_x, xo_p))
        xm['yo'] = g.fsel(dxneg, ifne(we_n, de_x, g.fmul(xo_n, dydx)), ifne(ws_p, ds_x, g.fmul(xo_p, dydx)))
        first_x = g.bnot(dxneg)
        # y-major
        dxdy = g.fdiv(dx, dy)
        x2d = g.fsel(g.band(g.feq(x2d0, mhalf), g.flt(dx, zero)), half, x2d0)
        ds_y = g.bsel(lt05(x1d, y1d), g.bc(1),
                g.bsel(g.ieq(g.bool2i(sgn(g.fneg(y1d))), g.bool2i(sgn(dy))), g.bc(0),
                g.bsel(g.bnot(g.ieq(g.bool2i(sgn(x1d)), g.bool2i(sgn(ndx)))), g.bc(1),
                       inside01(g.fadd(fracf(ax), g.fmul(y1d, dxdy))))))
        xi_e = g.fadd(fracf(bx), g.fmul(y2d0, dxdy))
        de_y = g.bsel(lt05(x2d, y2d0), g.bc(0),
                g.bsel(g.bnot(g.ieq(g.bool2i(sgn(g.fneg(y2d0))), g.bool2i(sgn(dy)))), g.bc(0),
                g.bsel(g.ieq(g.bool2i(sgn(x2d)), g.bool2i(sgn(ndx))), g.bc(1),
                       g.band(g.flt(xi_e, one), g.fle(zero, xi_e)))))
        dypos = g.flt(zero, dy)
        ws_yp, we_yp = g.flt(zero, y1d), g.fle(y2d0, zero)
        ws_yn, we_yn = g.fle(y1d, zero), g.flt(zero, y2d0)
        yoe_p = g.fadd(g.fneg(y1d), half); yo_p = g.fadd(g.fneg(y2d0), half)
        yo_n = g.fsub(g.fneg(y1d), half); yoe_n = g.fsub(g.fneg(y2d0), half)
        ym = {}
        ym['yoe'] = g.fsel(dypos, ifne(ws_yp, ds_y, yoe_p), ifne(we_yn, de_y, yoe_n))
        ym['xoe'] = g.fsel(dypos, ifne(ws_yp, ds_y, g.fmul(yoe_p, dxdy)), ifne(we_yn, de_y, g.fmul(yoe_n, dxdy)))
        ym['yo'] = g.fsel(dypos, ifne(we_yp, de_y, yo_p), ifne(ws_yn, ds_y, yo_n))
        ym['xo'] = g.fsel(dypos, ifne(we_yp, de_y, g.fmul(yo_p, dxdy)), ifne(ws_yn, ds_y, g.fmul(yo_n, dxdy)))
        first_y = g.bnot(dypos)
        sel = lambda k: g.fsel(xmajor, xm[k], ym[k])
        return xmajor, g.bsel(xmajor, first_x, first_y), sel('xo'), sel('yo'), sel('xoe'), sel('yoe')

    # ── polygon: facing, mode, the edge or vertex ──────────────────────
    ph = [hdc(v) for v in V]
    face_ok, face_back = edge_equation(*ph)
    mode = g.isel(face_back, poly_back, poly_front)
    pfill, pline, ppoint = ieqc(mode, 0), ieqc(mode, 1), ieqc(mode, 2)
    psc = [screen(v) for v in V]
    pza, pzb = depth_plane_slopes(*psc)
    poly_zbias = g.fsel(bias_en, depth_bias_offset(pza, pzb, psc[0][Z], psc[1][Z], psc[2][Z]), zero)
    sub1 = g.isel(ieqc(sub, 2), g.ic(0, 3), g.iadd(sub, g.ic(1, 3)))
    e0v, e1v = vmux3(sub, V), vmux3(sub1, V)
    fs = g.isel(provoke_last, g.ic(2, 3), g.ic(0, 3))
    s0 = g.isel(provoke_last, g.ic(0, 3), g.ic(1, 3))
    s1 = g.isel(provoke_last, g.ic(1, 3), g.ic(2, 3))
    steps20, steps01 = stipple_steps(V[2], V[0]), stipple_steps(V[0], V[1])
    poly_start = g.i2fu(g.isel(ieqc(sub, 2), g.ic(0, 32),
                               g.isel(ieqc(sub, 1), g.itrunc(g.iadd(steps20, steps01), 32), steps20)))

    # the kind this primitive is set up as
    poly_tri = g.band(is_poly, face_ok, pfill, ieqc(sub, 0))
    poly_ln = g.band(is_poly, face_ok, pline)
    poly_pt = g.band(is_poly, face_ok, ppoint)
    as_tri = g.bor(is_tri, poly_tri)
    as_line = g.bor(is_line, poly_ln)
    as_point = g.bor(is_point, poly_pt)
    facing_i = g.band(is_poly, face_back)            # a polygon's edge/vertex keeps the triangle's facing
    zbias = g.fsel(is_poly, poly_zbias, zero)

    # ── line ──────────────────────────────────────────────────────────
    la, lb = vsel(is_poly, e0v, V[0]), vsel(is_poly, e1v, V[1])
    lok, ca, cb = clip_line_near(la, lb)
    sa, sb = screen(ca), screen(cb)
    dx, dy = g.fsub(sb[X], sa[X]), g.fsub(sb[Y], sa[Y])
    llen = g.fsqrt(g.fadd(g.fmul(dx, dx), g.fmul(dy, dy)))
    lok = g.band(lok, g.fne(llen, zero))
    xmaj, first_a, fdx, fdy, ldx, ldy = bresenham_line_ends(sa[X], sa[Y], sb[X], sb[Y])
    bhw = g.fmul(half, g.i2f(g.f2i(g.fadd(line_width, half), 'rtz')))
    box = g.fsel(xmaj, zero, bhw)
    boy = g.fsel(xmaj, bhw, zero)
    adx, ady = g.fsel(first_a, fdx, ldx), g.fsel(first_a, fdy, ldy)
    bdx, bdy = g.fsel(first_a, ldx, fdx), g.fsel(first_a, ldy, fdy)
    ux, uy = g.fdiv(dx, llen), g.fdiv(dy, llen)
    shw = g.fsel(smooth, g.fsel(g.flt(one, line_width), g.fadd(g.fmul(half, line_width), half), one),
                 g.fmul(half, line_width))
    ex = g.fsel(smooth, g.fmul(half, ux), zero)
    ey = g.fsel(smooth, g.fmul(half, uy), zero)
    sox = g.fmul(g.fneg(uy), shw)
    soy = g.fmul(ux, shw)
    lq = [vsel(bres, clip_offset(ca, g.fadd(adx, box), g.fadd(ady, boy)), clip_offset(ca, g.fsub(sox, ex), g.fsub(soy, ey))),
          vsel(bres, clip_offset(ca, g.fsub(adx, box), g.fsub(ady, boy)),
               clip_offset(ca, g.fsub(g.fneg(sox), ex), g.fsub(g.fneg(soy), ey))),
          vsel(bres, clip_offset(cb, g.fadd(bdx, box), g.fadd(bdy, boy)), clip_offset(cb, g.fadd(sox, ex), g.fadd(soy, ey))),
          vsel(bres, clip_offset(cb, g.fsub(bdx, box), g.fsub(bdy, boy)),
               clip_offset(cb, g.fadd(g.fneg(sox), ex), g.fadd(g.fneg(soy), ey)))]
    lox, loy = g.fsel(bres, box, sox), g.fsel(bres, boy, soy)
    mx, my = g.fmul(half, g.fadd(sa[X], sb[X])), g.fmul(half, g.fadd(sa[Y], sb[Y]))
    across = [g.fneg(uy), ux, g.fsub(g.fmul(uy, mx), g.fmul(ux, my))]
    along = [ux, uy, g.fneg(g.fadd(g.fmul(ux, mx), g.fmul(uy, my)))]
    ssize = [shw, g.fadd(g.fmul(half, llen), half), llen]
    # stipple slope: Bresenham steps along the major axis
    bxm = g.fle(g.fabs(dy), g.fabs(dx))
    m1 = g.fc(-1.0)
    stx = g.fsel(bres, g.fsel(bxm, g.fsel(g.fle(zero, dx), one, m1), zero), ux)
    sty = g.fsel(bres, g.fsel(bxm, zero, g.fsel(g.fle(zero, dy), one, m1)), uy)
    st_t = g.fadd(g.fmul(stx, sa[X]), g.fmul(sty, sa[Y]))
    lvary = vary_planes(la, lb, clip_offset(lb, lox, loy))
    lend = [g.fadd(lvary[1][c], lvary[2][c]) for c in range(3)]

    # ── point ─────────────────────────────────────────────────────────
    pv = vsel(is_poly, e0v, V[0])
    pw = pv[W]
    pok = g.bnot(g.bor(g.flt(near_dist(pv), zero), g.flt(pv[X], g.fneg(pw)), g.flt(pw, pv[X]),
                       g.flt(pv[Y], g.fneg(pw)), g.flt(pw, pv[Y]), g.fle(psize, zero)))
    hs = g.fmul(half, psize)
    nhs = g.fneg(hs)
    pq = [clip_offset(pv, nhs, nhs), clip_offset(pv, hs, nhs), clip_offset(pv, nhs, hs), clip_offset(pv, hs, hs)]
    pc = screen(pv)

    # ── triangle: near/far clip, fanned ───────────────────────────────
    def clip_poly(inp, valid, dist, nmax):
        # Sutherland-Hodgman over a polygon of up to len(inp) vertices (valid[i]: i < n),
        # each x, y, z, w and its far distance (clip_vertex_t)
        cands = []   # (vertex, valid)
        n = len(inp)
        for i in range(n):
            cur = inp[i]
            # nxt = in[(i + 1) % n]: the next valid vertex, wrapping to in[0]
            if i + 1 < n:
                nxt = vsel(valid[i + 1], inp[i + 1], inp[0])
            else:
                nxt = inp[0]
            fc, fn = dist(cur), dist(nxt)
            ci, ni = g.fle(zero, fc), g.fle(zero, fn)
            cands.append((cur, g.band(valid[i], ci)))
            cut = lerp(cur, nxt, g.fdiv(fc, g.fsub(fc, fn)))
            cands.append((cut + [far_dist_cut(cut, cur[4], nxt[4])], g.band(valid[i], g.bxor(ci, ni))))
        # compact: output slot j takes the j-th valid candidate
        pos, outs, cnt = g.ic(0, 4), [], None
        posl = []
        for v, ok in cands:
            posl.append(pos)
            pos = g.iadd(pos, g.bool2i(ok))
        outv, outok = [], []
        for j in range(nmax):
            sel = None
            okj = g.bc(0)
            for (v, ok), p in zip(cands, posl):
                hit = g.band(ok, g.ieq(p, g.ic(j, 4)))
                sel = v if sel is None else vsel(hit, v, sel)
                okj = g.bor(okj, hit)
            outv.append(sel)
            outok.append(okj)
        return outv, outok

    p0, ok0 = clip_poly([v + [far_dist(v)] for v in V], [g.bc(1)] * 3, near_dist, 4)
    p1, ok1 = clip_poly(p0, ok0, lambda v: v[4], 5)
    poly = [vsel(near_off, p0[i] if i < 4 else p0[0], p1[i])[:4] for i in range(5)]
    pok_ = [g.bsel(near_off, ok0[i] if i < 4 else g.bc(0), ok1[i]) for i in range(5)]
    tjobs = [(poly[0], poly[j + 1], poly[j + 2], pok_[j + 2]) for j in range(3)]
    tvary = vary_planes(*V)

    # ── jobs ──────────────────────────────────────────────────────────
    # quad triangles: tri[0] = (a0, a1, b0), tri[1] = (b0, a1, b1)
    lj = [(lq[0], lq[1], lq[2]), (lq[2], lq[1], lq[3])]
    pj = [(pq[0], pq[1], pq[2]), (pq[2], pq[1], pq[3])]
    for j in range(3):
        tv = tjobs[j]
        verts = []
        for k in range(3):
            if j < 2:
                q = vsel(as_line, lj[j][k], vsel(as_point, pj[j][k], tv[k]))
            else:
                q = tv[k]
            verts.append(q)
        if j < 2:
            valid = g.bor(g.band(as_tri, tv[3]), g.band(as_line, lok), g.band(as_point, pok))
        else:
            valid = g.band(as_tri, tv[3])
        g.out(f'job{j}_valid', valid)
        for k in range(3):
            for c, n in enumerate('xyzw'):
                g.out(f'job{j}_v{k}_{n}', verts[k][c])
    quad = g.bor(as_line, as_point)
    g.out('quad', quad)                    # jobs take cull none, front positive, no bias, zbias, facing_i
    g.out('zbias', zbias)
    g.out('facing', facing_i)
    # record words beyond setup's, written into every record of the primitive
    pl = lambda name, vals: [g.out(f'{name}_{c}', v) for c, v in zip('xyz', vals)]
    pl('point', [g.fsel(as_point, pc[X], zero), g.fsel(as_point, pc[Y], zero), g.fsel(as_point, psize, zero)])
    sm_line = g.band(as_line, smooth)
    sm_point = g.band(as_point, smooth)
    pl('across', [g.fsel(sm_line, v, zero) for v in across])
    pl('along', [g.fsel(sm_line, v, zero) for v in along])
    pl('smooth', [g.fsel(sm_line, ssize[i], g.fsel(sm_point, one, zero)) for i in range(3)])
    g.out('stipple_x', g.fsel(as_line, stx, zero))
    g.out('stipple_y', g.fsel(as_line, sty, zero))
    g.out('stipple_t', st_t)               # the constant is start - t (lines only)
    g.out('as_line', as_line)
    g.out('stipple_poly', is_poly)         # start: the polygon's own, else the strip's run
    g.out('stipple_poly_start', poly_start)
    g.out('strip_steps', steps01)          # pipe_stipple_steps(v0, v1), for the strip's run
    # varying record: barycentric planes and VS records
    lo = g.isel(is_poly, s0, g.ic(0, 3))
    hi = g.isel(is_poly, s1, g.ic(1, 3))
    at = g.isel(is_poly, s0, g.ic(0, 3))
    for i in range(3):
        for c in range(3):
            lv = g.fsel(g.ieq(lo, g.ic(i, 3)), lvary[0][c], g.fsel(g.ieq(hi, g.ic(i, 3)), lend[c], zero))
            pt = g.fsel(g.ieq(at, g.ic(i, 3)), (zero, zero, one)[c], zero)
            g.out(f'bary{i}_{c}', g.fsel(as_line, lv, g.fsel(as_point, pt, tvary[i][c])))
    # vrec: triangle rec[0..2]; polygon edge/vertex: provoking vertex in slot fs, the edge's ends in s0/s1
    re0, re1 = imux3(sub, rec), imux3(sub1, rec)
    flat = g.isel(provoke_last, rec[2], rec[0])
    pe = g.band(is_poly, g.bnot(poly_tri))
    for i in range(3):
        pv_i = g.isel(g.ieq(fs, g.ic(i, 3)), flat,
                      g.isel(g.ieq(s0, g.ic(i, 3)), re0, g.isel(g.bor(as_line, g.bnot(g.ieq(s1, g.ic(i, 3)))), re1, re0)))
        g.out(f'vrec{i}', g.isel(pe, pv_i, rec[i]))
    return g
