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

# Prepare a Vivado funcsim netlist for simulation under Verilator, for netlist-
# level SAIF power analysis (hw/syn/xilinx/dut gate-sim / power).
#
# Vivado's read_saif matches activity by net name against the implemented design.
# An RTL SAIF only matches the few nets that survive synthesis with their RTL
# names (ports, some registers), so report_power falls back to vectorless
# activity for almost everything. Simulating the post-route funcsim netlist
# instead gives a SAIF with the implemented design's own net names;
# saif_filter.py --netlist then writes it the way read_saif reads it.
#
#   saif_netlist.py shorten <netlist.v> <top> <out.v> <idmap.json>
#       Rename the netlist's escaped identifiers (\a/b.c[0].st ) to short plain
#       names. Verilator mis-handles some of them (internal error "String not in
#       reverse hash map" on part-selects of long escaped names). The top
#       module's ports keep their names so the testbench still connects.
#       Refuses a netlist that uses a primitive configuration the models in
#       hw/scripts/verilator_unisims would simulate wrong.

import argparse
import json
import re
import sys

ESCAPED_ID = re.compile(r'\\(\S+)(\s)')
SHORT_PREFIX = 'vlid_'

# Pins the verilator_unisims models do not implement. An output on this list
# that drives a net, or an input on it that is not a constant 0, would simulate
# wrong without an error, so the netlist is refused instead. (Unmodeled
# parameters and control values stop the simulation in the models themselves.)
BRAM_CAS_OUT = ('CASDOUTA', 'CASDOUTB', 'CASDOUTPA', 'CASDOUTPB')
UNMODELED_OUT = {
    'DSP48E2': ('CARRYCASCOUT', 'CARRYOUT', 'MULTSIGNOUT', 'OVERFLOW', 'UNDERFLOW', 'PATTERNDETECT',
                'PATTERNBDETECT', 'XOROUT'),
    'RAMB18E2': BRAM_CAS_OUT,
    'RAMB36E2': BRAM_CAS_OUT + ('CASOUTDBITERR', 'CASOUTSBITERR', 'DBITERR', 'SBITERR', 'ECCPARITY',
                                'RDADDRECC'),
}
UNMODELED_IN = {'DSP48E2': ('CARRYCASCIN', 'MULTSIGNIN')}
PRIM_INST = re.compile(r'\b(' + '|'.join(UNMODELED_OUT) +
                       r')\s*#\(.*?\)\s*(\\\S+\s|[A-Za-z_][\w$]*)\s*\((.*?)\);', re.S)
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


def check_unmodeled_pins(text):
    """Return one message per primitive pin the models would get wrong."""
    errors = []
    for m in PRIM_INST.finditer(text):
        prim, inst, ports = m.group(1), f'{m.group(1)} {m.group(2).strip()}', m.group(3)
        for pin in UNMODELED_OUT[prim]:
            expr = pin_expr(ports, pin)
            nets = NET_ID.findall(LITERAL.sub('', expr)) if expr else []
            if any(not n.lstrip('\\').startswith('NLW_') for n in nets):
                errors.append(f'{inst}: output {pin} drives {expr}')
        for pin in UNMODELED_IN.get(prim, ()):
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
    if re.search(r'^\s*`pragma\s+protect\s+begin_protected', text, re.M):
        sys.exit(f'error: {netlist} contains encrypted IP (`pragma protect), such as the Xilinx '
                 'floating-point cores of FPU_TYPE=DSP; only Vivado\'s simulators can read it. Build '
                 'the DUT with a configuration that does not instantiate vendor IP, e.g. '
                 'CONFIGS="-DVX_CFG_FPU_TYPE=STD".')
    errors = check_unmodeled_pins(text)
    if errors:
        sys.exit('error: the netlist uses primitive pins hw/scripts/verilator_unisims does not model '
                 '(DSP48E2 carry cascade, carry-out, pattern detect, wide XOR; block RAM cascade, ECC); '
                 'add them to the model:\n  ' + '\n  '.join(errors))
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('shorten', help='rename escaped identifiers for Verilator')
    s.add_argument('netlist')
    s.add_argument('top')
    s.add_argument('out')
    s.add_argument('idmap')
    a = ap.parse_args()
    shorten(a.netlist, a.top, a.out, a.idmap)


if __name__ == '__main__':
    main()
