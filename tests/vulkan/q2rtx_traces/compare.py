#!/usr/bin/env python3
# compare.py <ref-dir> <test-dir> [<sensF-dir>] [frames...]: exact per-pixel comparison of rep.sh screenshots
# (shot_frame_<n>.png). Evidence tool: it applies no tolerance and returns no pass/fail.
#   ref-dir    lavapipe replay (rep.sh lvp)
#   test-dir   Vortex replay (rep.sh vp)
#   sensF-dir  optional: the same trace on lavapipe with GALLIVM_PERF=no_aos_sampling,no_quad_lod. Pixels where lavapipe
#              differs from itself under that switch (dilated by 1 px) are lavapipe's own filter-sensitive mask (onF).
# Per frame: differing pixels, max channel difference, counts above 2 and 8 codes, flat/exc (as the pvr cmpex metric:
# flat = 3x3 reference neighbourhood is one colour; exc = some channel differs by more than the reference's 3x3 local
# range, i.e. not a sub-pixel shift of the sample position), and with sensF: onF and the unexplained (>2, >8 outside
# onF) counts, row-0 means and the share of pure-black pixels.
# Classes used when reading the numbers (README.md): S = arithmetic/encode rounding (+-1..2), F = texture-filter
# precision (onF, or gone when the filtering is done in-shader on both drivers), R = sub-pixel edge or precision
# flips (a 3x3 neighbour holds the other driver's value). Anything else is a candidate bug and needs a root cause.
import sys, os
import numpy as np
from PIL import Image


def img(p):
    return np.asarray(Image.open(p).convert('RGB'), np.int16)


def dil(m):
    p = np.pad(m, 1); H, W = m.shape; o = np.zeros_like(m)
    for dy in range(3):
        for dx in range(3):
            o |= p[dy:dy + H, dx:dx + W]
    return o


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__ or 'usage: compare.py <ref-dir> <test-dir> [<sensF-dir>] [frames...]')
    R, T = a[0], a[1]
    F = a[2] if len(a) > 2 and os.path.isdir(a[2]) else None
    frames = a[3:] if F else a[2:]
    frames = frames or ['1', '2', '3']
    for f in frames:
        n = f'shot_frame_{f}.png'
        if not os.path.exists(os.path.join(T, n)) or not os.path.exists(os.path.join(R, n)):
            print(f'frame {f}: (not written)'); continue
        r, t = img(os.path.join(R, n)), img(os.path.join(T, n))
        if r.shape != t.shape:
            print(f'frame {f}: SHAPE {r.shape} vs {t.shape}'); continue
        d = np.abs(r - t).max(2); H, W = d.shape
        p = np.pad(r, ((1, 1), (1, 1), (0, 0)), mode='edge')
        var = np.zeros((H, W), bool); rng = np.zeros((H, W, 3), np.int16)
        for dy in range(3):
            for dx in range(3):
                nb = p[dy:dy + H, dx:dx + W]
                var |= (nb != r).any(axis=2); rng = np.maximum(rng, np.abs(nb - r))
        flat = int(((d > 0) & ~var).sum()); exc = int((np.abs(r - t) > rng).any(axis=2).sum())
        s = (f'frame {f}: diffpx {int((d > 0).sum())}/{d.size} max {int(d.max())} >2 {int((d > 2).sum())} '
             f'>8 {int((d > 8).sum())} flat {flat} exc {exc}')
        if F:
            sf = img(os.path.join(F, n)); mF = dil(np.abs(sf - r).max(2) > 0)
            s += (f' | onF>2 {int(((d > 2) & mF).sum())} | unexpl >2 {int(((d > 2) & ~mF).sum())} '
                  f'>8 {int(((d > 8) & ~mF).sum())} | row0 mean ref {r[0].mean():.1f} test {t[0].mean():.1f} '
                  f'| black ref {(r.max(2) == 0).mean() * 100:.2f}% test {(t.max(2) == 0).mean() * 100:.2f}%')
        print(s)


if __name__ == '__main__':
    main()
