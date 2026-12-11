#!/usr/bin/env python3
"""The target's memory handshakes from a Foldsim emulator waveform, by target cycle.

    foldsim_mem_fires.py <unfold.vcd> [--scope g_mem[0].mem] [-o fires.txt]

The waveform is the emulator's (sim/foldsim built with VCD=1, run with FOLDSIM_EMUL_VCD=<file>), which dumps once a
host cycle, after the clock edge: a dump shows what the next edge takes. Each dump in which the endpoint's `finish` is
high ends one target cycle, with the handshakes the dump shows. Lines, as rtlsim's VORTEX_AXI_TRACE writes them:
`<target cycle> 0AR <id> <addr>`, `0AW <id> <addr>`, `0W`, `0R <id>`, `0B <id>`; the target cycle counts the
endpoint's finished cycles from 0 (the first after its reset). --stalls adds `0AR-wait` (and AW, W, R, B) a cycle a
channel's valid is up and its ready down, as VORTEX_AXI_TRACE_STALLS does.
"""

import argparse
import sys

SIGS = ['clk', 'finish', 'ar_fire', 'aw_fire', 'w_fire', 'r_fire', 'b_fire',
        'araddr', 'awaddr', 'arid', 'awid', 'bk_r_id', 'bk_b_id',
        'arvalid', 'awvalid', 'wvalid', 'ar_ready', 'aw_ready', 'w_ready', 'r_valid', 'rready', 'b_valid', 'bready']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('vcd')
    ap.add_argument('--scope', default='g_mem[0].mem', help='the endpoint\'s scope, a suffix of its path (dots)')
    ap.add_argument('-o', '--out', default='-')
    ap.add_argument('--stalls', action='store_true', help='also a line `0<ch>-wait` a cycle a channel waits')
    a = ap.parse_args()
    stalls = a.stalls

    ids = {}          # vcd id -> signal name
    path = []
    f = open(a.vcd, 'r', buffering=1 << 22)
    for line in f:
        t = line.split()
        if not t:
            continue
        if t[0] == '$scope':
            path.append(t[2])
        elif t[0] == '$upscope':
            path.pop()
        elif t[0] == '$var':
            name = t[4]
            here = '.'.join(path)
            if here.endswith(a.scope) and name in SIGS:
                ids.setdefault(t[3], name)
        elif t[0] == '$enddefinitions':
            break
    missing = set(SIGS) - set(ids.values()) - {'clk'}
    if missing:
        sys.exit(f'foldsim_mem_fires: not in scope *{a.scope}: {sorted(missing)}')

    val = {n: 0 for n in SIGS}
    out = sys.stdout if a.out == '-' else open(a.out, 'w')
    tc = 0
    have_time = False

    def flush():
        nonlocal tc
        if not val['finish']:
            return
        if val['ar_fire']:
            out.write(f"{tc} 0AR {val['arid']:x} {val['araddr']:x}\n")
        if val['aw_fire']:
            out.write(f"{tc} 0AW {val['awid']:x} {val['awaddr']:x}\n")
        if val['w_fire']:
            out.write(f"{tc} 0W\n")
        if val['r_fire']:
            out.write(f"{tc} 0R {val['bk_r_id']:x}\n")
        if val['b_fire']:
            out.write(f"{tc} 0B {val['bk_b_id']:x}\n")
        if stalls:
            # A request the endpoint is not ready for, a response the target does not take.
            for ch, v, r in (('AR', 'arvalid', 'ar_ready'), ('AW', 'awvalid', 'aw_ready'), ('W', 'wvalid', 'w_ready'),
                             ('R', 'r_valid', 'rready'), ('B', 'b_valid', 'bready')):
                if val[v] and not val[r]:
                    out.write(f"{tc} 0{ch}-wait\n")
        tc += 1

    for line in f:
        c = line[0]
        if c == '#':
            if have_time:
                flush()
            have_time = True
        elif c == 'b':
            v, i = line[1:].split()
            n = ids.get(i)
            if n is not None:
                val[n] = int(v.replace('x', '0').replace('z', '0'), 2)
        elif c in '01xz':
            n = ids.get(line[1:].strip())
            if n is not None:
                val[n] = 1 if c == '1' else 0
    if have_time:
        flush()
    print(f'foldsim_mem_fires: {tc} target cycles', file=sys.stderr)


if __name__ == '__main__':
    main()
