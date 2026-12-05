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
#
#   saif_netlist.py replay <netlist.v> <top> <rtl.saif> <saif_inst> <outdir>
#       Generate a testbench that replays the port recording rtlsim writes next
#       to its SAIF (<rtl>.ports, sim/common/port_recorder.h) into the netlist:
#       the recorded inputs are applied at every evaluation of the run and the
#       netlist's outputs are checked against the recorded ones. Writes
#       <outdir>/replay.sv, replay.stim and replay.f.
#   saif_netlist.py replay --probe <rtl.saif> <saif_inst>
#       Exit 0 when such a recording exists and holds a scope matching
#       <saif_inst>, 1 otherwise (with the reason).

import argparse
import fnmatch
import os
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


def shorten(netlist, top, out, idmap):
    text = open(netlist).read()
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


PORT_DECL = re.compile(r'^\s*(input|output|inout)\s*(?:\[(\d+):(\d+)\])?\s*(\\\S+\s|[A-Za-z_][\w$]*)\s*;')
REPLAY_CLOCK = 'clk'
REPLAY_RESET = 'reset'


def recording_path(saif):
    base = saif[:-len('.saif')] if saif.endswith('.saif') and len(saif) > len('.saif') else saif
    return base + '.ports'


def read_recording_header(path):
    scopes, sigs = [], []
    with open(path) as f:
        if f.readline().split() != ['vxports', '1']:
            sys.exit(f'error: {path} is not a port recording')
        for line in f:
            if line.startswith('#'):
                break
            w = line.split()
            if w[0] == 'scope':
                scopes.append(w[1])
            elif w[0] == 'var':
                sigs.append((int(w[1]), int(w[2]), int(w[3]), w[4]))
    return scopes, sigs


def select_scope(scopes, inst):
    if not inst:
        return scopes if len(scopes) == 1 else []
    pats = {inst, inst.replace('/', '.')}
    return [s for s in scopes if any(fnmatch.fnmatchcase(s, p) for p in pats)]


def probe(saif, inst):
    rec = recording_path(saif)
    if not os.path.exists(rec):
        print(f'saif_netlist: no port recording {rec}; annotating the RTL SAIF directly')
        return 1
    scopes, _ = read_recording_header(rec)
    match = select_scope(scopes, inst)
    if len(match) != 1:
        print(f'saif_netlist: SAIF_INST "{inst}" selects {len(match)} of the recorded scopes '
              f'({", ".join(scopes)}); annotating the RTL SAIF directly')
        return 1
    return 0


def top_ports(netlist, top):
    ports, cur = [], False
    for line in open(netlist):
        if re.match(r'^module\s+' + re.escape(top) + r'\b', line):
            cur = True
            continue
        if cur and line.startswith('endmodule'):
            break
        m = PORT_DECL.match(line) if cur else None
        if m:
            width = abs(int(m.group(2)) - int(m.group(3))) + 1 if m.group(2) else 1
            ports.append((m.group(1), m.group(4).strip().lstrip('\\'), width))
    if not ports:
        sys.exit(f'error: no ports found for module {top} in {netlist}')
    return ports


def map_ports(ports, sigs, scope_id):
    """Netlist port -> (recorded signal id, lsb): by name, or as one element of a
    recorded packed vector the netlist split into per-element ports."""
    rec = {name: (sid, bits) for sid, bits, sc, name in sigs if sc == scope_id}
    elems = {}
    for _, name, width in ports:
        b = re.match(r'^(.*)\[(\d+)\]$', name)
        if b and name not in rec:
            elems.setdefault(b.group(1), []).append((int(b.group(2)), width))
    out, missing = {}, []
    for _, name, width in ports:
        if name in rec:
            sid, bits = rec[name]
            if bits != width:
                sys.exit(f'error: port {name} is {width} bits in the netlist, {bits} in the recording')
            out[name] = (sid, 0)
            continue
        b = re.match(r'^(.*)\[(\d+)\]$', name)
        if b and b.group(1) in rec:
            sid, bits = rec[b.group(1)]
            group = elems[b.group(1)]
            if bits != sum(w for _, w in group) or len({w for _, w in group}) != 1:
                sys.exit(f'error: port {b.group(1)} does not split evenly into the netlist ports')
            out[name] = (sid, (int(b.group(2)) - min(i for i, _ in group)) * width)
            continue
        missing.append(name)
    if missing:
        sys.exit('error: the recorded scope has no signal for netlist port(s) ' + ', '.join(missing[:8]) +
                 (' ...' if len(missing) > 8 else '') + '; SAIF_INST must name an instance of the DUT top')
    return out


def replay(netlist, top, saif, inst, outdir):
    rec = recording_path(saif)
    scopes, sigs = read_recording_header(rec)
    match = select_scope(scopes, inst)
    if len(match) != 1:
        sys.exit(f'error: SAIF_INST "{inst}" selects {len(match)} recorded scopes')
    ports = [p for p in top_ports(netlist, top) if p[0] != 'inout']
    pmap = map_ports(ports, sigs, scopes.index(match[0]))
    ins = [p for p in ports if p[0] == 'input']
    outs = [p for p in ports if p[0] == 'output']
    if REPLAY_CLOCK not in [n for _, n, _ in ins]:
        sys.exit(f'error: netlist top {top} has no "{REPLAY_CLOCK}" input')
    ins.sort(key=lambda p: p[1] != REPLAY_CLOCK)
    # recorded signal -> [(port kind, port index, lsb, width)]
    users = {}
    for kind, plist in (('i', ins), ('o', outs)):
        for k, (_, name, width) in enumerate(plist):
            sid, lsb = pmap[name]
            users.setdefault(sid, []).append((kind, k, lsb, width))
    maxw = max(w for _, _, w in ports)

    os.makedirs(outdir, exist_ok=True)
    steps = 0
    with open(rec) as f, open(os.path.join(outdir, 'replay.stim'), 'w') as g:
        val = {}

        def flush(chg):
            ci = [(k, v) for kind, k, v in chg if kind == 'i']
            co = [(k, v) for kind, k, v in chg if kind == 'o']
            g.write(f'{len(ci)} {len(co)}\n')
            for k, v in ci + co:
                g.write(f'{k} {v:x}\n')

        chg, started = [], False
        for line in f:
            if line.startswith('#'):
                if started:
                    flush(chg)
                    steps += 1
                chg, started = [], True
                continue
            if not started:
                continue
            sid, hexv = line.split()
            sid = int(sid)
            if sid not in users:
                continue
            v = int(hexv, 16)
            for kind, k, lsb, width in users[sid]:
                ev = (v >> lsb) & ((1 << width) - 1)
                if val.get((kind, k)) != ev:
                    val[(kind, k)] = ev
                    chg.append((kind, k, ev))
        if started:
            flush(chg)
            steps += 1

    def esc(name):
        return '\\' + name + ' ' if re.search(r'[^\w]', name) else name

    tb = ['`timescale 1ns/1ps', '', 'module vx_replay_tb;', '  glbl glbl ();']
    for k, (_, name, w) in enumerate(ins):
        tb.append(f'  reg [{w - 1}:0] in{k} = 0;')
        if k:
            tb.append(f'  reg [{w - 1}:0] nx{k} = 0;')
    for k, (_, name, w) in enumerate(outs):
        tb.append(f'  wire [{w - 1}:0] out{k};')
        tb.append(f'  reg [{w - 1}:0] exp{k} = 0;')
    conns = [f'    .{esc(n)}(in{k})' for k, (_, n, _) in enumerate(ins)]
    conns += [f'    .{esc(n)}(out{k})' for k, (_, n, _) in enumerate(outs)]
    tb.append(f'  {top} dut (\n' + ',\n'.join(conns) + '\n  );')
    # Before its first reset the RTL holds simulator-chosen values, so outputs
    # are checked from the end of the first reset when the top has one.
    rst = [k for k, (_, n, _) in enumerate(ins) if n == REPLAY_RESET]
    tb += [f'  reg [{maxw - 1}:0] v;', '  reg clk_next;',
           f'  reg seen_reset = 1\'b0, checking = 1\'b{0 if rst else 1};',
           '  integer fd, r, nin, nout, n, k, steps = 0, mismatches = 0, trace_from = -1, trace_to = -1;',
           f'  integer bad [{len(outs)}], first [{len(outs)}];',
           '  initial begin',
           f'    for (n = 0; n < {len(outs)}; n = n + 1) begin bad[n] = 0; first[n] = -1; end',
           # +REPLAY_TRACE_FROM/TO=<step> print every port over a window, to
           # localize a divergence.
           '    void\'($value$plusargs("REPLAY_TRACE_FROM=%d", trace_from));',
           '    void\'($value$plusargs("REPLAY_TRACE_TO=%d", trace_to));',
           '    fd = $fopen("replay.stim", "r");',
           '    if (fd == 0) $fatal(1, "replay.stim not found");',
           # glbl holds GSR for the first 100 ns; the recording starts after it.
           '    #101;',
           '    $dumpfile("gate_raw.saif");',
           '    $dumpvars(0, dut);',
           '    while ($fscanf(fd, "%d %d\\n", nin, nout) == 2) begin',
           '      clk_next = in0[0];',
           '      for (n = 0; n < nin; n = n + 1) begin',
           '        r = $fscanf(fd, "%d %h\\n", k, v);',
           '        case (k)',
           '          0: clk_next = v[0];']
    for k, (_, _, w) in enumerate(ins[1:], 1):
        tb.append(f'          {k}: nx{k} = v[{w - 1}:0];')
    tb += ['          default: ;', '        endcase', '      end',
           '      for (n = 0; n < nout; n = n + 1) begin',
           '        r = $fscanf(fd, "%d %h\\n", k, v);',
           '        case (k)']
    for k, (_, _, w) in enumerate(outs):
        tb.append(f'          {k}: exp{k} = v[{w - 1}:0];')
    apply = ' '.join(f'in{k} = nx{k};' for k in range(1, len(ins)))
    # The recording holds the inputs the edge samples in the evaluation just
    # before a rising edge, and the values after the edge in the next one: on
    # a rising step the clock goes first, so registered inputs that changed with
    # the edge are not sampled by it.
    tb += ['          default: ;', '        endcase', '      end',
           '      if (clk_next && !in0[0]) begin',
           f'        #1 in0 = 1\'b1;', f'        #1 {apply}', '        #1;',
           '      end else begin',
           f'        {apply}', '        #1 in0 = clk_next;', '        #1;',
           '      end']
    if rst:
        tb += [f'      if (in{rst[0]}[0]) seen_reset = 1\'b1;',
               f'      else if (seen_reset) checking = 1\'b1;']
    # Payload outputs follow the valid/ready convention: <p>_<field> is only
    # defined while <p>_valid is, so it is checked in those evaluations only.
    out_index = {name: k for k, (_, name, _) in enumerate(outs)}

    def qualifier(name):
        m = re.match(r'^(.*)_(\w+?)((?:\[\d+\])?)$', name)
        if not m or m.group(2) in ('valid', 'ready'):
            return ''
        v = out_index.get(f'{m.group(1)}_valid{m.group(3)}')
        return '' if v is None else f' && exp{v}[0]'

    for k, (_, name, _) in enumerate(outs):
        tb += [f'      if (checking{qualifier(name)} && out{k} !== exp{k}) begin',
               '        mismatches = mismatches + 1;',
               f'        if (bad[{k}] == 0) first[{k}] = steps;',
               f'        bad[{k}] = bad[{k}] + 1;',
               f'        if (mismatches <= 10) $display("REPLAY mismatch at step %0d on {name}: %h, recorded %h", '
               f'steps, out{k}, exp{k});',
               '      end']
    tb.append('      if (steps >= trace_from && steps <= trace_to) begin')
    for k, (_, name, _) in enumerate(ins):
        tb.append(f'        $display("REPLAY trace %0d in  {name} %h", steps, in{k});')
    for k, (_, name, _) in enumerate(outs):
        tb.append(f'        $display("REPLAY trace %0d out {name} %h recorded %h", steps, out{k}, exp{k});')
    tb.append('      end')
    tb += ['      steps = steps + 1;', '    end',
           '    $display("REPLAY steps=%0d mismatches=%0d", steps, mismatches);']
    for k, (_, name, _) in enumerate(outs):
        tb.append(f'    if (bad[{k}] != 0) $display("REPLAY   {name}: %0d mismatches from step %0d", '
                  f'bad[{k}], first[{k}]);')
    tb += [
           '    if (mismatches != 0) $fatal(1, "the netlist did not reproduce the recorded outputs");',
           '    $finish;', '  end', 'endmodule', '']
    open(os.path.join(outdir, 'replay.sv'), 'w').write('\n'.join(tb))
    open(os.path.join(outdir, 'replay.f'), 'w').write(os.path.abspath(os.path.join(outdir, 'replay.sv')) + '\n')
    print(f'saif_netlist: replaying {steps} evaluations of {match[0]} into {top} '
          f'({len(ins)} inputs, {len(outs)} outputs checked)')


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
    r = sub.add_parser('replay', help='replay a rtlsim port recording into the netlist')
    r.add_argument('--probe', action='store_true', help='only check that a recording can be replayed')
    r.add_argument('args', nargs='+', help='<netlist.v> <top> <rtl.saif> <saif_inst> <outdir>, '
                   'or with --probe: <rtl.saif> <saif_inst>')
    a = ap.parse_args()
    if a.cmd == 'shorten':
        shorten(a.netlist, a.top, a.out, a.idmap)
    elif a.cmd == 'fix':
        fix(a.netlist, a.top, a.dut_scope, a.src, a.dst, a.idmap)
    elif a.probe:
        if len(a.args) not in (1, 2):
            ap.error('replay --probe takes <rtl.saif> [<saif_inst>]')
        sys.exit(probe(a.args[0], a.args[1] if len(a.args) > 1 else ''))
    else:
        if len(a.args) != 5:
            ap.error('replay takes <netlist.v> <top> <rtl.saif> <saif_inst> <outdir>')
        replay(*a.args)


if __name__ == '__main__':
    main()
