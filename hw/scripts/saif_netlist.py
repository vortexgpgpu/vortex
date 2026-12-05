#!/usr/bin/env python3
# Copyright © 2019-2023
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

# Netlist-level SAIF for Vivado power analysis.
#
# Vivado's read_saif matches activity by net name against the implemented design.
# An RTL SAIF only matches the few nets that survive synthesis with their RTL
# names (ports, some registers), so report_power falls back to vectorless
# activity for almost everything. Simulating the post-route funcsim netlist
# instead gives a SAIF with the implemented design's own net names; these two
# helpers make that netlist simulate under Verilator and make Verilator's SAIF
# readable by read_saif.
#
#   saif_netlist.py shorten <netlist.v> <top> <out.v> <idmap.json>
#       Rename the netlist's escaped identifiers (\a/b.c[0].st ) to short plain
#       names. Verilator mis-handles some of them (internal error "String not in
#       reverse hash map" on part-selects of long escaped names). The top
#       module's ports keep their names so the testbench still connects.
#
#   saif_netlist.py fix <netlist.v> <top> <dut_scope> <in.saif> <out.saif> [--idmap idmap.json]
#       Rewrite a Verilator SAIF of the (shortened) netlist for read_saif:
#        - header fields in the order Vivado's parser requires;
#        - original names restored from idmap.json;
#        - every non-word character in a name escaped, as Vivado expects;
#        - declared bit indices restored: Verilator renumbers vector bits from 0
#          ([24:16] is written as [8:0]) and writes 1-bit vectors as scalars.
#       <netlist.v> is the ORIGINAL netlist, used for the declared ranges.
#       <dut_scope> is the SAIF instance path of the netlist top, e.g. top/tb/dut.

import argparse
import json
import re
import sys
import time

ESCAPED_ID = re.compile(r'\\(\S+)(\s)')
DECL = re.compile(r'^\s*(?:input|output|inout|wire|reg)\s*(?:\[(\d+):(\d+)\])?\s*'
                  r'(\\\S+\s|[A-Za-z_][\w$]*)\s*;')
INST = re.compile(r'^\s*([A-Za-z_][\w$]*)\s+(\\\S+\s|[A-Za-z_][\w$]*)\s*(?:\(|$)')
NOT_INST = {'module', 'wire', 'assign', 'input', 'output', 'reg', 'inout'}
SHORT_PREFIX = 'vlid_'

# Pins the verilator_unisims DSP48E2 model does not implement. An output on this
# list that drives a net, or an input on it that is not a constant 0, would
# simulate wrong without an error, so the netlist is refused instead.
DSP_UNMODELED_OUT = ('ACOUT', 'BCOUT', 'CARRYCASCOUT', 'CARRYOUT', 'MULTSIGNOUT', 'OVERFLOW',
                     'UNDERFLOW', 'PATTERNDETECT', 'PATTERNBDETECT', 'XOROUT')
DSP_UNMODELED_IN = ('ACIN', 'BCIN', 'CARRYCASCIN', 'MULTSIGNIN')
DSP_INST = re.compile(r'\bDSP48E2\s*#\(.*?\)\s*(\\\S+\s|[A-Za-z_][\w$]*)\s*\((.*?)\);', re.S)
PIN = re.compile(r'\.([A-Z0-9_]+)\s*\(')
NET_ID = re.compile(r'\\\S+|[A-Za-z_][\w$]*')
LITERAL = re.compile(r"\d*'[bBhHdDoO]([0-9a-fA-FxXzZ_]+)")


def pin_expr(ports, pin):
    """The connection expression of .pin(...) in an instance's port list, or None."""
    for m in PIN.finditer(ports):
        if m.group(1) != pin:
            continue
        depth, i = 1, m.end()
        while i < len(ports) and depth:
            depth += {'(': 1, ')': -1}.get(ports[i], 0)
            i += 1
        return ports[m.end():i - 1].strip()
    return None


def check_dsp_pins(text):
    """Return one message per DSP48E2 pin the model would get wrong."""
    errors = []
    for m in DSP_INST.finditer(text):
        inst, ports = m.group(1).strip(), m.group(2)
        for pin in DSP_UNMODELED_OUT:
            expr = pin_expr(ports, pin)
            nets = NET_ID.findall(LITERAL.sub('', expr)) if expr else []
            if any(not n.lstrip('\\').startswith('NLW_') for n in nets):
                errors.append(f'{inst}: output {pin} drives {expr}')
        for pin in DSP_UNMODELED_IN:
            expr = pin_expr(ports, pin)
            if not expr:
                continue
            nets = NET_ID.findall(LITERAL.sub('', expr))
            consts = LITERAL.findall(expr)
            if any(n.strip() != '\\<const0>' for n in nets) or \
               any(c.strip('0_') for c in consts):
                errors.append(f'{inst}: input {pin} is driven by {expr}')
    return errors


def shorten(netlist, top, out, idmap):
    text = open(netlist).read()
    errors = check_dsp_pins(text)
    if errors:
        sys.exit('error: the netlist uses DSP48E2 pins hw/scripts/verilator_unisims does not model '
                 '(cascade, carry-out, pattern detect, wide XOR); add them to the model:\n  '
                 + '\n  '.join(errors))
    if SHORT_PREFIX in text:
        sys.exit(f'error: {netlist} already contains "{SHORT_PREFIX}" identifiers')
    m = re.search(r'^module\s+' + re.escape(top) + r'\b(.*?)\);', text, re.S | re.M)
    if not m:
        sys.exit(f'error: module {top} not found in {netlist}')
    keep = set(re.findall(r'\\(\S+)\s', m.group(1)))
    fwd, rev = {}, {}

    def sub(mm):
        name = mm.group(1)
        if name in keep:
            return mm.group(0)
        if name not in fwd:
            fwd[name] = f'{SHORT_PREFIX}{len(fwd)}'
            rev[fwd[name]] = name
        return fwd[name] + mm.group(2)

    open(out, 'w').write(ESCAPED_ID.sub(sub, text))
    json.dump(rev, open(idmap, 'w'))
    print(f'saif_netlist: renamed {len(rev)} escaped identifiers, kept {len(keep)} top ports')


def parse_netlist(netlist):
    """Per module: declared vector ranges and child instance -> module type."""
    mods, cur = {}, None
    for line in open(netlist):
        m = re.match(r'^module\s+([\w$]+)', line)
        if m:
            cur = mods.setdefault(m.group(1), {'rng': {}, 'inst': {}})
            continue
        if line.startswith('endmodule'):
            cur = None
            continue
        if cur is None:
            continue
        m = DECL.match(line)
        if m:
            if m.group(1) is not None:
                name = m.group(3).strip().lstrip('\\')
                cur['rng'][name] = (int(m.group(1)), int(m.group(2)))
            continue
        m = INST.match(line)
        if m and m.group(1) not in NOT_INST:
            cur['inst'][m.group(2).strip().lstrip('\\')] = m.group(1)
    return mods


def escape(name):
    return re.sub(r'([^A-Za-z0-9_])', r'\\\1', name)


def paren_delta(line):
    return line.count('(') - line.count(')')


def fix(netlist, top, scope, src, dst, idmap=None):
    mods = parse_netlist(netlist)
    ids = json.load(open(idmap)) if idmap else {}
    scope = [s for s in scope.split('/') if s]

    def original(name):
        name = name.replace('\\', '')
        m = re.match(r'^(' + SHORT_PREFIX + r'\d+)(.*)$', name)
        return ids[m.group(1)] + m.group(2) if m and m.group(1) in ids else name

    inst_re = re.compile(r'^(\s*\(INSTANCE\s+)(\S+)(.*)$')
    net_re = re.compile(r'^(\s*\()(\S+)( \(T0 .*)$')
    stack, depth, hdr, in_header = [], 0, {}, True
    with open(src) as f, open(dst, 'w') as g:
        for line in f:
            if in_header:
                m = re.match(r'^\s*\((TIMESCALE|DURATION)\s+(.*?)\s*\)\s*$', line)
                if m:
                    hdr[m.group(1)] = m.group(2)
                if 'INSTANCE' not in line:
                    continue
                if 'TIMESCALE' not in hdr or 'DURATION' not in hdr:
                    sys.exit(f'error: {src}: no TIMESCALE/DURATION in the SAIF header')
                ts = re.sub(r'^(\d+)\s*(\w+)$', r'\1 \2', hdr['TIMESCALE'])
                g.write('(SAIFILE\n(SAIFVERSION "2.0")\n(DIRECTION "backward")\n(DESIGN )\n'
                        f'(DATE "{time.ctime()}")\n(VENDOR "Verilator")\n(PROGRAM_NAME "Verilator")\n'
                        f'(VERSION "5")\n(DIVIDER / )\n(TIMESCALE {ts})\n(DURATION {hdr["DURATION"]})\n')
                in_header = False
                depth = 1  # inside (SAIFILE
            mi = inst_re.match(line)
            mn = None if mi else net_re.match(line)
            if mi:
                raw = original(mi.group(2))
                path = [s for s, _, _ in stack] + [raw]
                if path == scope:
                    mod = top
                elif stack and stack[-1][2] in mods:
                    mod = mods[stack[-1][2]]['inst'].get(raw)
                else:
                    mod = None
                stack.append((raw, depth, mod))
                line = mi.group(1) + escape(raw) + mi.group(3) + '\n'
            elif mn:
                raw = original(mn.group(2))
                mod = stack[-1][2] if stack else None
                rng = mods[mod]['rng'] if mod in mods else {}
                b = re.match(r'^(.*)\[(\d+)\]$', raw)
                if b and b.group(1) in rng:
                    msb, lsb = rng[b.group(1)]
                    i = int(b.group(2))
                    raw = f'{b.group(1)}[{lsb + i if msb >= lsb else lsb - i}]'
                elif raw in rng and rng[raw][0] == rng[raw][1]:
                    raw = f'{raw}[{rng[raw][0]}]'
                line = mn.group(1) + escape(raw) + mn.group(3) + '\n'
            g.write(line)
            depth += paren_delta(line)
            while stack and stack[-1][1] >= depth:
                stack.pop()
    print(f'saif_netlist: wrote {dst}; use SAIF_INST={"/".join(scope)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('shorten', help='rename escaped identifiers for Verilator')
    s.add_argument('netlist')
    s.add_argument('top')
    s.add_argument('out')
    s.add_argument('idmap')
    f = sub.add_parser('fix', help='rewrite a Verilator netlist SAIF for Vivado read_saif')
    f.add_argument('netlist')
    f.add_argument('top')
    f.add_argument('dut_scope')
    f.add_argument('src')
    f.add_argument('dst')
    f.add_argument('--idmap')
    a = ap.parse_args()
    if a.cmd == 'shorten':
        shorten(a.netlist, a.top, a.out, a.idmap)
    else:
        fix(a.netlist, a.top, a.dut_scope, a.src, a.dst, a.idmap)


if __name__ == '__main__':
    main()
