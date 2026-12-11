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

# Record a module's ports cycle by cycle in an RTL simulation, and replay the
# recording into the module's post-route netlist.
#
# A Vivado SAIF only annotates the implemented design where net names match, and
# an RTL SAIF matches few of them. Driving the funcsim netlist with the exact
# port values the RTL instance saw gives the netlist's own activity for the same
# workload (hw/syn/xilinx/dut `power`, docs/synthesis_analysis.md).
#
#   saif_ports.py recorder <module> <preprocessed.sv> -o <out.sv>
#       From the module's header (after `verilator -E`), write a recorder module
#       with the same parameters and ports, all inputs, and a `bind` of it into
#       every instance of <module>. At run time, with +SAIF_PORTS=<prefix>, each
#       instance writes <prefix>.<instance path>.ports: one header line per port,
#       then one line per rising edge of `clk` with every port's value before
#       the edge, in hex, one token per port (one per element of an unpacked
#       array port).
#
#   saif_ports.py replay <recording> <netlist.v> <top> --period-ps <ps> -o <tb.sv>
#       Write a testbench that instantiates <top> from the netlist, drives each
#       recorded input in its cycle, compares every netlist output with the
#       recorded one in the cycles the input `reset` is low (a payload output
#       <channel>_<field> only while the output <channel>_valid is high, and
#       <channel>_data only while <channel>_rw is also high), and
#       writes gate_raw.saif. It fails if any output differs. The recorded ports
#       and widths must equal the netlist top's, or the testbench is refused.

import argparse
import re
import sys

ID = r'[A-Za-z_][\w$]*'
DIRECTIONS = ('input', 'output', 'inout')
REC_PREFIX = 'VX_saif_ports__'
REC_INST = 'saif_ports'
RESET = 'reset'
FORMAT = 'saif_ports 1'


def split_top(text, sep=','):
    """Split at `sep` outside (), [] and {}."""
    out, depth, cur = [], 0, []
    for c in text:
        if c in '([{':
            depth += 1
        elif c in ')]}':
            depth -= 1
        if c == sep and depth == 0:
            out.append(''.join(cur))
            cur = []
        else:
            cur.append(c)
    if ''.join(cur).strip():
        out.append(''.join(cur))
    return [s.strip() for s in out]


def balanced(text, start):
    """Index one past the parenthesis that closes the one at text[start]."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == '(':
            depth += 1
        elif text[i] == ')':
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError('unbalanced parentheses')


def parse_header(text, module):
    """(imports, [parameter decls], [port decls]) of an ANSI module header."""
    text = re.sub(r'//[^\n]*', '', re.sub(r'/\*.*?\*/', '', text, flags=re.S))
    m = re.search(r'\bmodule\s+' + re.escape(module) + r'\b', text)
    if not m:
        sys.exit(f'error: module {module} not found')
    i = m.end()
    imports = []
    while True:
        mi = re.match(r'\s*import\s+([^;]*);', text[i:])
        if not mi:
            break
        imports.append(mi.group(1).strip())
        i += mi.end()
    params = []
    mp = re.match(r'\s*#\s*\(', text[i:])
    if mp:
        open_at = i + mp.end() - 1
        close_at = balanced(text, open_at)
        params = split_top(text[open_at + 1:close_at - 1])
        i = close_at
    mo = re.match(r'\s*\(', text[i:])
    if not mo:
        sys.exit(f'error: module {module} has no port list')
    open_at = i + mo.end() - 1
    ports = split_top(text[open_at + 1:balanced(text, open_at) - 1])
    return imports, params, ports


def param_name(decl):
    lhs = decl.split('=', 1)[0]
    names = re.findall(ID, lhs)
    if not names:
        sys.exit(f'error: cannot read parameter "{decl}"')
    return names[-1]


def parse_ports(decls, module):
    """[(direction, type text, name, unpacked dims text or '')]."""
    ports, direction = [], None
    for d in decls:
        d = d.split('=', 1)[0].strip()
        m = re.match(r'^(' + '|'.join(DIRECTIONS) + r')\b\s*(.*)$', d, re.S)
        if m:
            direction, d = m.group(1), m.group(2)
        if direction is None:
            sys.exit(f'error: {module}: port "{d}" has no direction (non-ANSI header?)')
        if direction == 'inout':
            sys.exit(f'error: {module}: inout port "{d}" cannot be recorded')
        m = re.match(r'^(.*?)(' + ID + r')\s*((?:\[[^\]]*\]\s*)*)$', d, re.S)
        if not m:
            sys.exit(f'error: {module}: cannot read port "{d}"')
        ptype, name, unpacked = m.group(1).strip(), m.group(2), m.group(3).strip()
        if re.search(r'\.\s*' + ID + r'\s*$', ptype) or re.match(r'^' + ID + r'\s*\.', ptype):
            sys.exit(f'error: {module}: interface port {name} cannot be recorded')
        if unpacked.count('[') > 1:
            sys.exit(f'error: {module}: port {name} has more than one unpacked dimension')
        ptype = re.sub(r'\breg\b', 'wire', ptype)
        ports.append((direction, ptype, name, unpacked))
    return ports


def recorder(module, source, out):
    imports, params, decls = parse_header(open(source).read(), module)
    ports = parse_ports(decls, module)
    if not any(p[2] == 'clk' and p[0] == 'input' for p in ports):
        sys.exit(f'error: {module} has no input clk to record on')
    rec = REC_PREFIX + module
    w = []
    w.append(f'// Generated by saif_ports.py recorder from {module}\'s header; do not edit.')
    w.append(f'module {rec}' + (' import ' + ', '.join(imports) + ';' if imports else ''))
    if params:
        w.append('#(\n    ' + ',\n    '.join(params) + '\n)')
    w.append('(\n    ' + ',\n    '.join(f'input {t} {n} {u}'.replace('  ', ' ').rstrip()
                                       for _, t, n, u in ports) + '\n);')
    w.append('    integer fd = 0;')
    w.append('    string prefix, path;')
    w.append('    initial begin')
    w.append('        if ($value$plusargs("SAIF_PORTS=%s", prefix)) begin')
    w.append('            path = $sformatf("%m");')
    w.append(f'            path = path.substr(0, path.len() - {len(REC_INST) + 2});')
    w.append('            fd = $fopen({prefix, ".", path, ".ports"}, "w");')
    w.append('            if (fd == 0) $fatal(1, "saif_ports: cannot write %s.%s.ports", prefix, path);')
    w.append(f'            $fwrite(fd, "# {FORMAT} {module} %s\\n", path);')
    for d, _, n, u in ports:
        if n == 'clk':
            continue
        dr = 'in' if d == 'input' else 'out'
        if u:
            w.append(f'            $fwrite(fd, "# port {n} {dr} %0d %0d %0d\\n", '
                     f'$bits({n}[$left({n})]), $left({n}), $right({n}));')
        else:
            w.append(f'            $fwrite(fd, "# port {n} {dr} %0d\\n", $bits({n}));')
    w.append('        end')
    w.append('    end')
    w.append('    always @(posedge clk) begin')
    w.append('        if (fd != 0) begin')
    for _, _, n, u in ports:
        if n == 'clk':
            continue
        if u:
            w.append(f'            foreach ({n}[i]) $fwrite(fd, " %h", {n}[i]);')
        else:
            w.append(f'            $fwrite(fd, " %h", {n});')
    w.append('            $fwrite(fd, "\\n");')
    w.append('        end')
    w.append('    end')
    w.append('    final begin')
    w.append('        if (fd != 0) $fclose(fd);')
    w.append('    end')
    w.append('endmodule')
    pmap = ', '.join(f'.{param_name(p)}({param_name(p)})' for p in params)
    w.append(f'bind {module} {rec}' + (f' #({pmap})' if pmap else '') + f' {REC_INST} (.*);')
    open(out, 'w').write('\n'.join(w) + '\n')


def read_recording(path):
    """(module, instance, [(name, dir, width, indices or None)], first data line no.)."""
    ports, module, inst, header = [], None, None, 0
    with open(path) as f:
        for line in f:
            if not line.startswith('#'):
                break
            header += 1
            t = line[1:].split()
            if t[:2] == FORMAT.split():
                module, inst = t[2], t[3]
            elif t[0] == 'port':
                name, dr, width = t[1], t[2], int(t[3])
                idx = None
                if len(t) == 6:
                    lo, hi = int(t[4]), int(t[5])
                    idx = list(range(lo, hi + 1)) if lo <= hi else list(range(lo, hi - 1, -1))
                ports.append((name, dr, width, idx))
    if module is None:
        sys.exit(f'error: {path} is not a saif_ports recording')
    return module, inst, ports, header


def netlist_ports(netlist, top):
    """{name: (dir, width)} of the netlist top's ports (escaped names unescaped)."""
    text = open(netlist).read()
    m = re.search(r'^module\s+' + re.escape(top) + r'\b.*?^endmodule', text, re.S | re.M)
    if not m:
        sys.exit(f'error: module {top} not found in {netlist}')
    ports = {}
    for d in re.finditer(r'^\s*(input|output|inout)\s*(?:\[(\d+):(\d+)\])?\s*(\\\S+\s|' + ID + r')\s*;',
                         m.group(0), re.M):
        width = abs(int(d.group(2)) - int(d.group(3))) + 1 if d.group(2) else 1
        ports[d.group(4).strip().lstrip('\\')] = (d.group(1), width)
    return ports


def replay(recording, netlist, top, period_ps, out):
    module, inst, rec, header = read_recording(recording)
    nl = netlist_ports(netlist, top)
    if 'clk' not in nl:
        sys.exit(f'error: netlist top {top} has no clk port')
    tokens, errors, seen = [], [], {'clk'}
    for name, dr, width, idx in rec:
        for i in (idx if idx is not None else [None]):
            pname = name if i is None else f'{name}[{i}]'
            seen.add(pname)
            if pname not in nl:
                errors.append(f'{pname}: recorded, not a port of the netlist top {top}')
                continue
            ndir, nwidth = nl[pname]
            if ndir != ('input' if dr == 'in' else 'output') or nwidth != width:
                errors.append(f'{pname}: recorded {dr} [{width}], netlist {ndir} [{nwidth}]')
            tokens.append((pname, dr, width))
    for pname in sorted(set(nl) - seen):
        errors.append(f'{pname}: a port of the netlist top {top}, not recorded')
    if errors:
        sys.exit(f'error: {recording} ({module} at {inst}) does not match the ports of netlist top {top};\n'
                 '  the recorded instance must have the parameters the DUT was built with:\n  '
                 + '\n  '.join(errors))

    half = max(1, int(round(period_ps / 2)))
    w = []
    w.append(f'// Generated by saif_ports.py replay: {inst} recorded in RTL, replayed into {top}.')
    w.append('`timescale 1ps/1ps')
    w.append('module vx_saif_replay;')
    w.append('    glbl glbl ();')
    w.append('    reg clk = 1\'b0;')
    for k, (pname, dr, width) in enumerate(tokens):
        rng = f'[{width - 1}:0] ' if width > 1 else ''
        if dr == 'in':
            w.append(f'    reg {rng}v{k} = \'0;  // {pname}')
        else:
            w.append(f'    wire {rng}v{k};  // {pname}')
            w.append(f'    reg {rng}x{k};')
    conns = ['        .clk(clk)'] + [f'        .\\{p} (v{k})' if not re.fullmatch(ID, p) else f'        .{p}(v{k})'
                                     for k, (p, _, _) in enumerate(tokens)]
    w.append(f'    {top} dut (\n' + ',\n'.join(conns) + '\n    );')
    args = ', '.join(f'v{k}' if dr == 'in' else f'x{k}' for k, (_, dr, _) in enumerate(tokens))
    fmt = ' '.join('%h' for _ in tokens)
    outs = [(k, pname) for k, (pname, dr, _) in enumerate(tokens) if dr == 'out']
    # Outputs in reset come from state the RTL simulation initializes at
    # random (Verilator --x-initial unique) and the netlist from INIT values.
    rst = [k for k, (pname, dr, width) in enumerate(tokens) if pname == RESET and dr == 'in' and width == 1]
    in_reset = f'v{rst[0]}' if rst else "1'b0"
    # A payload output <channel>_<field> holds no value while the channel's
    # <channel>_valid output is low, nor its <channel>_data on a read
    # (<channel>_rw low): compare it only when it holds one.
    index = {pname: k for k, (pname, _, _) in enumerate(tokens)}

    def out_bit(name):
        k = index.get(name)
        return f'x{k}' if k is not None and tokens[k][1] == 'out' and tokens[k][2] == 1 else None

    qual = {}
    for k, pname in outs:
        m = re.fullmatch(r'(\w+)_(\w+?)(\[\d+\])?', pname)
        if not m or m.group(2) == 'valid':
            continue
        channel, field, elem = m.group(1), m.group(2), m.group(3) or ''
        valid = out_bit(f'{channel}_valid{elem}')
        if valid:
            rw = out_bit(f'{channel}_rw{elem}') if field == 'data' else None
            qual[k] = f'{valid} && {rw}' if rw else valid
    w.append('    integer fd, n, cycles = 0, bad = 0, held = 0, diff;')
    for k, _ in outs:
        w.append(f'    integer bad{k} = 0, first{k} = -1;')
    w.append('    reg [8*1024-1:0] skip;')
    w.append('    string path;')
    w.append('    initial begin')
    w.append('        if (!$value$plusargs("PORTS=%s", path)) $fatal(1, "saif_ports: +PORTS=<recording> is required");')
    w.append('        fd = $fopen(path, "r");')
    w.append('        if (fd == 0) $fatal(1, "saif_ports: cannot read %s", path);')
    w.append(f'        repeat ({header}) n = $fgets(skip, fd);')
    # glbl raises GSR in an initial block: step past time 0 before waiting for
    # its release, or the wait can pass before GSR is first set.
    w.append('        #1;')
    w.append('        wait (glbl.GSR == 1\'b0);')
    w.append('        $dumpfile("gate_raw.saif");')
    w.append('        $dumpvars(0, dut);')
    w.append('        forever begin')
    w.append(f'            n = $fscanf(fd, "{fmt}\\n", {args});')
    w.append(f'            if (n != {len(tokens)}) break;')
    w.append(f'            #{half};')
    w.append('            diff = 0;')
    w.append(f'            if ({in_reset}) held = held + 1;')
    w.append('            else begin')
    for k, pname in outs:
        cond = f'{qual[k]} && v{k} !== x{k}' if k in qual else f'v{k} !== x{k}'
        w.append(f'                if ({cond}) begin')
        w.append(f'                    if (first{k} < 0) begin')
        w.append(f'                        first{k} = cycles;')
        w.append(f'                        $display("saif_ports: cycle %0d: {pname} = %h, recorded %h", '
                 f'cycles, v{k}, x{k});')
        w.append('                    end')
        w.append(f'                    bad{k} = bad{k} + 1;')
        w.append('                    diff = 1;')
        w.append('                end')
    w.append('            end')
    w.append('            bad = bad + diff;')
    w.append('            cycles = cycles + 1;')
    w.append(f'            clk = 1\'b1; #{half}; clk = 1\'b0;')
    w.append('        end')
    for k, pname in outs:
        w.append(f'        if (bad{k} != 0) $display("saif_ports: {pname} differs on %0d cycles, first on cycle %0d", '
                 f'bad{k}, first{k});')
    w.append('        $display("saif_ports: replayed %0d cycles, %0d in reset (not compared); '
             'outputs equal the recording on %0d, differ on %0d", cycles, held, cycles - held - bad, bad);')
    w.append('        if (bad != 0) $fatal(1, "saif_ports: the netlist does not reproduce the recorded outputs, '
             'so its activity is not the workload\'s");')
    w.append('        $finish;')
    w.append('    end')
    w.append('endmodule')
    open(out, 'w').write('\n'.join(w) + '\n')
    print(f'saif_ports: replay of {inst} ({module}) into {top}: {len(tokens)} ports, period {2 * half} ps')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('recorder', help='write a port recorder bound into a module')
    r.add_argument('module')
    r.add_argument('source', help='the module source after verilator -E')
    r.add_argument('-o', '--output', required=True)
    p = sub.add_parser('replay', help='write a testbench replaying a recording into a netlist')
    p.add_argument('recording')
    p.add_argument('netlist')
    p.add_argument('top')
    p.add_argument('--period-ps', type=float, required=True)
    p.add_argument('-o', '--output', required=True)
    a = ap.parse_args()
    if a.cmd == 'recorder':
        recorder(a.module, a.source, a.output)
    else:
        replay(a.recording, a.netlist, a.top, a.period_ps, a.output)


if __name__ == '__main__':
    main()
