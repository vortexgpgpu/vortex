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
"""ctypes bridge to hw/unittest/raster_geom_setup/geom_setup_ref.cpp (built as a
shared library) for geom_setup_gen.py --check: the C reference, its output
comparison and its constrained-random stimulus. Indices mirror geom_setup_ref.h."""
import ctypes

IN_NAMES = ([f'v{k}_{c}' for k in range(3) for c in 'xyzw'] +
            ['vp_en', 'vp_halfz', 'vp_sx', 'vp_tx', 'vp_sy', 'vp_ty', 'vp_minz', 'vp_maxz',
             'width', 'height', 'cull_mode', 'front_neg',
             'bias_en', 'bias_float', 'bias_constant', 'bias_slope', 'bias_clamp',
             'zbias', 'scissor_x', 'scissor_y'])
OUT_NAMES = (['kept', 'facing', 'bbL', 'bbR', 'bbT', 'bbB'] +
             [f'edge{i}_{c}' for i in range(3) for c in 'xyz'] +
             ['z_a', 'z_b', 'z_c', 'zbias_q', 'zf_a', 'zf_b', 'zf_c', 'zo_x', 'zo_y'])
_lib = {}


def lib(path):
    if path not in _lib:
        L = ctypes.CDLL(path)
        L.geom_setup_vector.restype = ctypes.c_uint32
        L.geom_setup_vector.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32)]
        L.geom_setup_diff.restype = ctypes.c_uint32
        _lib[path] = L
    return _lib[path]


_path = [None]


def golden(path):
    """frcp, fmadd and fnmsub on binary32 bit patterns, as the C reference computes
    them (geom_setup_ref.cpp: the TFU's reciprocal, fmaf), for evaluate()."""
    L = lib(path)
    fns = {'frcp': (L.geom_setup_rcp, 1), 'fmadd': (L.geom_setup_fmadd, 3), 'fnmsub': (L.geom_setup_fnmsub, 3)}
    for fn, n in fns.values():
        fn.restype = ctypes.c_uint32
        fn.argtypes = [ctypes.c_uint32] * n
    return {k: fn for k, (fn, _) in fns.items()}


def gen_vectors(n, seed, path=None):
    L = lib(path or _path[0])
    buf = (ctypes.c_uint32 * len(IN_NAMES))()
    for i in range(n):
        L.geom_setup_vector(seed, i, buf)
        yield dict(zip(IN_NAMES, list(buf)))


def run_ref(path, inp):
    _path[0] = path
    L = lib(path)
    a = (ctypes.c_uint32 * len(IN_NAMES))(*[inp[k] & 0xffffffff for k in IN_NAMES])
    o = (ctypes.c_uint32 * len(OUT_NAMES))()
    L.geom_setup_ref(a, o)
    return dict(zip(OUT_NAMES, list(o)))


def compare(ref, dut):
    L = lib(_path[0])
    r = (ctypes.c_uint32 * len(OUT_NAMES))(*[ref[k] for k in OUT_NAMES])
    d = (ctypes.c_uint32 * len(OUT_NAMES))(*[dut[k] & 0xffffffff for k in OUT_NAMES])
    m = L.geom_setup_diff(r, d)
    return {OUT_NAMES[i]: (hex(ref[OUT_NAMES[i]]), hex(dut[OUT_NAMES[i]] & 0xffffffff))
            for i in range(len(OUT_NAMES)) if m >> i & 1}


# ── primitive level (geom_prim_ref.cpp) ─────────────────────────────────────

PIN_NAMES = ([f'v{k}_{c}' for k in range(3) for c in 'xyzw'] + ['rec0', 'rec1', 'rec2'] +
             ['prim_type', 'sub', 'poly_front', 'poly_back', 'provoke_last', 'cull_mode', 'front_neg',
              'bias_en', 'bias_float', 'bias_constant', 'bias_slope', 'bias_clamp',
              'line_mode', 'line_width', 'psize', 'near_clip_off',
              'vp_en', 'vp_halfz', 'vp_sx', 'vp_tx', 'vp_sy', 'vp_ty', 'vp_minz', 'vp_maxz',
              'width', 'height', 'stipple', 'scissor_x', 'scissor_y'])
REC_WORDS, REC_STRIDE = 36, 40
POUT_COUNT = 1 + 3 * REC_STRIDE + 9 + 3 + 1


def plib(path):
    L = lib(path)
    L.geom_prim_vector.restype = ctypes.c_uint32
    L.geom_prim_vector.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32)]
    L.geom_prim_diff.restype = ctypes.c_uint32
    return L


def prim_vector(path, seed, idx):
    L = plib(path)
    buf = (ctypes.c_uint32 * len(PIN_NAMES))()
    cat = L.geom_prim_vector(seed, idx, buf)
    return cat, dict(zip(PIN_NAMES, list(buf)))


def prim_ref(path, inp):
    L = plib(path)
    a = (ctypes.c_uint32 * len(PIN_NAMES))(*[inp[k] & 0xffffffff for k in PIN_NAMES])
    o = (ctypes.c_uint32 * POUT_COUNT)()
    L.geom_prim_ref(a, o)
    return list(o)


def prim_diff(path, ref, dut):
    L = plib(path)
    r = (ctypes.c_uint32 * POUT_COUNT)(*ref)
    d = (ctypes.c_uint32 * POUT_COUNT)(*[x & 0xffffffff for x in dut])
    w = (ctypes.c_uint32 * 64)()
    n = L.geom_prim_diff(r, d, w)
    return [w[i] for i in range(min(n, 64))]


def f32sub(a, b):
    import numpy as np
    x = np.array([a, b], dtype=np.uint32).view(np.float32)
    with np.errstate(all='ignore'):
        return int(np.array(x[0] - x[1], dtype=np.float32).view(np.uint32))


def chain(prep_out, setup_eval, inp):
    """The records a primitive becomes: the prep outputs' jobs through setup
    (setup_eval(setup_inputs) -> outputs), composed as the RTL composes them."""
    out = [0] * POUT_COUNT
    quad = prep_out['quad']
    kept = 0
    start = prep_out['stipple_poly_start'] if prep_out['stipple_poly'] else inp['stipple']
    sc = f32sub(start, prep_out['stipple_t']) if prep_out['as_line'] else 0
    for j in range(3):
        if not prep_out[f'job{j}_valid']:
            continue
        si = {}
        for k in range(3):
            for c in 'xyzw':
                si[f'v{k}_{c}'] = prep_out[f'job{j}_v{k}_{c}']
        for n in ('vp_en', 'vp_halfz', 'vp_sx', 'vp_tx', 'vp_sy', 'vp_ty', 'vp_minz', 'vp_maxz',
                  'width', 'height', 'scissor_x', 'scissor_y', 'bias_float', 'bias_constant', 'bias_slope', 'bias_clamp'):
            si[n] = inp[n]
        si['cull_mode'] = 0 if quad else inp['cull_mode']
        si['front_neg'] = 0 if quad else inp['front_neg']
        si['bias_en'] = 0 if quad else inp['bias_en']
        si['zbias'] = prep_out['zbias'] if quad else 0
        so = setup_eval(si)
        if not so['kept']:
            continue
        rec = ([((so['bbR'] & 0xffff) << 16) | (so['bbL'] & 0xffff), ((so['bbB'] & 0xffff) << 16) | (so['bbT'] & 0xffff)] +
               [so[f'edge{i}_{c}'] for i in range(3) for c in 'xyz'] + [so['z_a'], so['z_b'], so['z_c']] +
               [so['zbias_q']] + [prep_out[f'point_{c}'] for c in 'xyz'] +
               [prep_out['stipple_x'], prep_out['stipple_y'], sc] +
               [prep_out[f'across_{c}'] for c in 'xyz'] + [prep_out[f'along_{c}'] for c in 'xyz'] +
               [prep_out[f'smooth_{c}'] for c in 'xyz'] + [so['zf_a'], so['zf_b'], so['zf_c'], so['zo_x'], so['zo_y']] +
               [prep_out['facing'] if quad else so['facing']] + [so['bbL'], so['bbR'], so['bbT'], so['bbB']])
        assert len(rec) == REC_STRIDE
        out[1 + kept * REC_STRIDE: 1 + (kept + 1) * REC_STRIDE] = rec
        kept += 1
    out[0] = kept
    b = 1 + 3 * REC_STRIDE
    if kept:
        for i in range(3):
            for c in range(3):
                out[b + 3 * i + c] = prep_out[f'bary{i}_{c}']
        for i in range(3):
            out[b + 9 + i] = prep_out[f'vrec{i}'] & 0xffffffff
    if inp['prim_type'] == 1:
        out[b + 12] = prep_out['strip_steps'] & 0xffffffff
    return out
