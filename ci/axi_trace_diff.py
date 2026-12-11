#!/usr/bin/env python3
"""The first difference between two memory-handshake traces (rtlsim's VORTEX_AXI_TRACE, foldsim_mem_fires.py).

    axi_trace_diff.py a.axi b.axi [--context 8] [--gap 1000]

Each trace is cut into launches at idle gaps of at least --gap cycles, and each launch's cycles are counted from its
first handshake, so the two need not start at the same cycle. Reports, per launch, the handshake counts and the first
line where the two differ (cycle, channel, id or address), with the lines before it.
"""

import argparse
import collections


def load(path, gap):
    launches, cur, last = [], [], None
    for line in open(path):
        t = line.split()
        if not t:
            continue
        c = int(t[0])
        if last is not None and c - last >= gap:
            launches.append(cur)
            cur = []
        last = c
        cur.append((c, ' '.join(t[1:])))
    if cur:
        launches.append(cur)
    return launches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--context', type=int, default=8)
    ap.add_argument('--gap', type=int, default=1000)
    a = ap.parse_args()
    la, lb = load(a.a, a.gap), load(a.b, a.gap)
    print(f'launches: {len(la)} vs {len(lb)}')
    for k, (x, y) in enumerate(zip(la, lb)):
        x0, y0 = x[0][0], y[0][0]
        rx = [(c - x0, e) for c, e in x]
        ry = [(c - y0, e) for c, e in y]
        cx = collections.Counter(e.split()[0] for _, e in x)
        cy = collections.Counter(e.split()[0] for _, e in y)
        print(f'launch {k}: start {x0} vs {y0}, span {rx[-1][0]} vs {ry[-1][0]}, counts {dict(cx)} vs {dict(cy)}')
        for i, (p, q) in enumerate(zip(rx, ry)):
            if p != q:
                print(f'  first difference at line {i}: {p} vs {q}')
                for j in range(max(0, i - a.context), min(len(rx), len(ry), i + a.context)):
                    mark = '>' if j == i else ' '
                    print(f'  {mark} {rx[j][0]:>8} {rx[j][1]:<24} | {ry[j][0]:>8} {ry[j][1]}')
                break
        else:
            print('  identical' if len(rx) == len(ry) else f'  identical over {min(len(rx), len(ry))} lines')


if __name__ == '__main__':
    main()
