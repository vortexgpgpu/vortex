#!/usr/bin/env python3
# Extract an instance subtree from a Verilator master SAIF and re-root it under a
# synthesis top module, so the result can be annotated directly by the hw/syn flows
# (Vivado read_saif, Synopsys read_saif, OpenSTA read_saif).
#
# The master SAIF produced by Verilator (--trace-saif) is rooted at the simulation
# top (e.g. TOP/.../core/execute/tcu_unit/...) and contains the full design.  The
# synthesis DUT is a standalone wrapper (e.g. VX_tcu_unit_top) whose top-level child
# instance matches the extracted scope.  This tool slices the requested subtree
# verbatim -- preserving every nested generate scope and net, regardless of tile size
# or NUM_THREADS -- and wraps it under the named top module.
#
# Usage:
#   saif_filter.py --instance <path> [--top <module>] [-o out.saif] master.saif
#   saif_filter.py --list [--list-depth N] master.saif
#
#   --instance   slash-separated instance path to extract.  Matched as a suffix of the
#                full hierarchy path, so "execute/tcu_unit" or just "tcu_unit" both work.
#   --top        wrapper instance name placed above the extracted subtree (and written
#                as the SAIF DESIGN).  Omit to emit the extracted instance as the root.
#   --rename-root rename the extracted root instance to --top instead of wrapping it.
#   --all        extract every match instead of requiring a unique match.
#   --list       print the instance hierarchy (for discovering paths) and exit.
#   --netlist    the simulated design is a Vivado funcsim netlist: write the SAIF as
#                Vivado read_saif expects it (see netlist_names), with the declared
#                ranges read from this (original, unshortened) netlist. Needs
#                --rename-root with --top set to the netlist's top module.
#   --idmap      the identifier map of saif_netlist.py shorten, to restore the
#                netlist's original names.
#   --ranges     the simulated design is a structural netlist (the Yosys mapped
#                netlist): restore its declared bit indices only, names otherwise as
#                OpenSTA reads them. Verilator writes vector bits from 0 ([15:8] as
#                [7:0]), so without it those nets match the wrong bits or none. Needs
#                --rename-root with --top set to the netlist's top module.

import argparse
import io
import json
import re
import sys
import time

INSTANCE_RE = re.compile(r'^(\s*)\(INSTANCE\s+(\S+)\s*$')
HEADER_KEYS = ('DIVIDER', 'TIMESCALE', 'DURATION', 'DIRECTION', 'SAIFVERSION')


def paren_delta(line):
    """Net change in paren depth on a line, ignoring anything inside double quotes."""
    delta = 0
    in_str = False
    for c in line:
        if c == '"':
            in_str = not in_str
        elif in_str:
            continue
        elif c == '(':
            delta += 1
        elif c == ')':
            delta -= 1
    return delta


def iter_instances(lines):
    """Yield (start_idx, path) for every (INSTANCE ...) opener, tracking hierarchy.

    Depth is the running paren balance *before* the line.  An instance opens one paren
    on its own line, so its body lives one level deeper and closes when the balance
    returns to the opener's level.
    """
    balance = 0
    stack = []  # (name, level) for currently-open instances
    for idx, line in enumerate(lines):
        while stack and balance <= stack[-1][1]:
            stack.pop()
        m = INSTANCE_RE.match(line)
        if m:
            name = m.group(2)
            path = [s[0] for s in stack] + [name]
            yield idx, path
            stack.append((name, balance))
        balance += paren_delta(line)


def capture_subtree(lines, start_idx):
    """Return the list of lines forming the instance subtree opened at start_idx."""
    depth = 0
    out = []
    for line in lines[start_idx:]:
        out.append(line)
        depth += paren_delta(line)
        if depth == 0:
            break
    else:
        raise ValueError("unterminated INSTANCE subtree (unbalanced parens)")
    return out


def dedent(block, pad):
    """Strip the leading indentation of the root line from every line, then re-pad."""
    root_indent = len(block[0]) - len(block[0].lstrip())
    out = []
    for line in block:
        stripped = line[root_indent:] if line[:root_indent].isspace() else line.lstrip()
        out.append(pad + stripped if stripped.strip() else stripped)
    return out


def escape_activity_name(line):
    """Replace Verilator parentheses in activity identifiers for OpenSTA."""
    match = re.match(r'^(\s*)\((.+?)(\s+\(T0\b)', line)
    if not match:
        return line
    name = match.group(2).replace('(', '_').replace(')', '_')
    name = name.replace('\\[', '[').replace('\\]', ']')
    return match.group(1) + '(' + name + line[match.start(3):]


def grab_header(lines):
    """Collect header fields to carry over into the emitted SAIF."""
    hdr = {}
    for line in lines:
        s = line.strip()
        if s.startswith('(INSTANCE'):
            break
        for key in HEADER_KEYS:
            if s.startswith('(' + key):
                hdr[key] = s
    return hdr


NETLIST_DECL = re.compile(r'^\s*(?:input|output|inout|wire|reg)\s*(?:\[(\d+):(\d+)\])?\s*'
                          r'(\\\S+\s|[A-Za-z_][\w$]*)\s*;')
NETLIST_INST = re.compile(r'^\s*([A-Za-z_][\w$]*)\s+(\\\S+\s|[A-Za-z_][\w$]*)\s*(?:\(|$)')
NETLIST_NOT_INST = {'module', 'wire', 'assign', 'input', 'output', 'reg', 'inout'}
SHORT_PREFIX = 'vlid_'


def parse_netlist(netlist):
    """Per module of a funcsim netlist: declared vector ranges and child instance -> module."""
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
        m = NETLIST_DECL.match(line)
        if m:
            if m.group(1) is not None:
                name = m.group(3).strip().lstrip('\\')
                cur['rng'][name] = (int(m.group(1)), int(m.group(2)))
            continue
        m = NETLIST_INST.match(line)
        if m and m.group(1) not in NETLIST_NOT_INST:
            cur['inst'][m.group(2).strip().lstrip('\\')] = m.group(1)
    return mods


def vivado_escape(name):
    return re.sub(r'([^A-Za-z0-9_])', r'\\\1', name)


def declared_bit(name, rng):
    """`name` with Verilator's bit index mapped back to the declared one.

    Verilator renumbers vector bits from 0 ([24:16] is written as [8:0]) and
    writes 1-bit vectors as scalars; rng holds the module's declared ranges.
    """
    b = re.match(r'^(.*)\[(\d+)\]$', name)
    if b and b.group(1) in rng:
        msb, lsb = rng[b.group(1)]
        i = int(b.group(2))
        return f'{b.group(1)}[{lsb + i if msb >= lsb else lsb - i}]'
    if name in rng and rng[name][0] == rng[name][1]:
        return f'{name}[{rng[name][0]}]'
    return name


def netlist_names(lines, out, netlist, top, idmap=None, vivado=True):
    """Rewrite a Verilator SAIF of a structural netlist, rooted at `top`.

    Always: declared bit indices restored (declared_bit). With vivado, for
    Vivado read_saif on a funcsim netlist, also:
    - header fields in the order Vivado's parser requires;
    - original names restored from the saif_netlist.py shorten map;
    - every non-word character in a name escaped, as Vivado expects.
    Without it (OpenSTA on the Yosys netlist) names are otherwise left as given.
    """
    mods = parse_netlist(netlist)
    ids = json.load(open(idmap)) if idmap else {}

    def original(name):
        if not vivado:
            return name
        name = name.replace('\\', '')
        m = re.match(r'^(' + SHORT_PREFIX + r'\d+)(.*)$', name)
        return ids[m.group(1)] + m.group(2) if m and m.group(1) in ids else name

    escape = vivado_escape if vivado else (lambda name: name)
    inst_re = re.compile(r'^(\s*\(INSTANCE\s+)(\S+)(.*)$')
    net_re = re.compile(r'^(\s*\()(\S+)( \(T0 .*)$')
    stack, depth, hdr, in_header = [], 0, {}, vivado
    for line in lines:
        if in_header:
            m = re.match(r'^\s*\((TIMESCALE|DURATION)\s+(.*?)\s*\)\s*$', line)
            if m:
                hdr[m.group(1)] = m.group(2)
            if 'INSTANCE' not in line:
                continue
            if 'TIMESCALE' not in hdr or 'DURATION' not in hdr:
                raise ValueError('no TIMESCALE/DURATION in the SAIF header')
            ts = re.sub(r'^(\d+)\s*(\w+)$', r'\1 \2', hdr['TIMESCALE'])
            out.write('(SAIFILE\n(SAIFVERSION "2.0")\n(DIRECTION "backward")\n(DESIGN )\n'
                      f'(DATE "{time.ctime()}")\n(VENDOR "Verilator")\n(PROGRAM_NAME "Verilator")\n'
                      f'(VERSION "5")\n(DIVIDER / )\n(TIMESCALE {ts})\n(DURATION {hdr["DURATION"]})\n')
            in_header = False
            depth = 1  # inside (SAIFILE
        mi = inst_re.match(line)
        mn = None if mi else net_re.match(line)
        if mi:
            raw = original(mi.group(2))
            if not stack:
                mod = top
            elif stack[-1][2] in mods:
                mod = mods[stack[-1][2]]['inst'].get(raw)
            else:
                mod = None
            stack.append((raw, depth, mod))
            line = mi.group(1) + escape(raw) + mi.group(3) + '\n'
        elif mn:
            raw = original(mn.group(2))
            mod = stack[-1][2] if stack else None
            rng = mods[mod]['rng'] if mod in mods else {}
            line = mn.group(1) + escape(declared_bit(raw, rng)) + mn.group(3) + '\n'
        out.write(line)
        depth += paren_delta(line)
        while stack and stack[-1][1] >= depth:
            stack.pop()


def emit(out, header, top, subtrees, rename_root=False, escape=True):
    w = out.write
    w('(SAIFILE\n')
    w(header.get('SAIFVERSION', '(SAIFVERSION "2.0")') + '\n')
    w(header.get('DIRECTION', '(DIRECTION "backward")') + '\n')
    if top:
        w('(DESIGN "%s")\n' % top)
    w('(VENDOR "Verilator")\n')
    w('(PROGRAM_NAME "Verilator")\n')
    w(header.get('DIVIDER', '(DIVIDER / )') + '\n')
    w(header.get('TIMESCALE', '(TIMESCALE 1ps)') + '\n')
    w(header.get('DURATION', '(DURATION 0)') + '\n')
    if top and not rename_root:
        w(' (INSTANCE %s\n' % top)
        pad = '  '
    else:
        pad = ' '
    for block in subtrees:
        if rename_root:
            block = list(block)
            block[0] = re.sub(r'^(\s*)\(INSTANCE\s+\S+',
                              r'\1(INSTANCE ' + top, block[0])
        for line in dedent(block, pad):
            if escape:
                line = escape_activity_name(line)
            w(line if line.endswith('\n') else line + '\n')
    if top and not rename_root:
        w(' )\n')
    w(')\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('saif', help='master SAIF produced by Verilator --trace-saif')
    ap.add_argument('--instance', help='slash-separated instance path to extract (suffix match)')
    ap.add_argument('--top', help='wrapper top-module/instance name for the extracted subtree')
    ap.add_argument('--rename-root', action='store_true',
                    help='rename the extracted root to --top instead of adding a wrapper')
    ap.add_argument('--all', action='store_true', help='extract every match, not just the first')
    ap.add_argument('-o', '--output', help='output SAIF path (default: stdout)')
    ap.add_argument('--list', action='store_true', help='print the instance hierarchy and exit')
    ap.add_argument('--list-depth', type=int, default=6, help='max depth for --list (default 6)')
    ap.add_argument('--netlist', help='write for Vivado read_saif; ranges from this funcsim netlist')
    ap.add_argument('--idmap', help='identifier map of saif_netlist.py shorten (with --netlist)')
    ap.add_argument('--ranges', help='restore the declared bit indices of this structural netlist')
    args = ap.parse_args()

    with open(args.saif) as f:
        lines = f.readlines()

    if args.list:
        for idx, path in iter_instances(lines):
            if len(path) <= args.list_depth:
                print('  ' * (len(path) - 1) + path[-1])
        return 0

    if not args.instance:
        ap.error('--instance is required unless --list is given')
    if args.rename_root and not args.top:
        ap.error('--rename-root requires --top')
    if args.rename_root and args.all:
        ap.error('--rename-root cannot be combined with --all')
    if args.netlist and not args.rename_root:
        ap.error('--netlist requires --rename-root and --top (the netlist top module)')
    if args.idmap and not args.netlist:
        ap.error('--idmap requires --netlist')
    if args.ranges and not args.rename_root:
        ap.error('--ranges requires --rename-root and --top (the netlist top module)')
    if args.ranges and args.netlist:
        ap.error('--ranges and --netlist are exclusive (--netlist restores the ranges too)')

    target = [p for p in args.instance.strip('/').split('/') if p]
    n = len(target)
    matches = [idx for idx, path in iter_instances(lines) if path[-n:] == target]
    if not matches:
        sys.stderr.write('ERROR: instance path not found: %s\n' % args.instance)
        return 1
    if len(matches) > 1 and not args.all:
        sys.stderr.write('ERROR: instance path is ambiguous (%d matches): %s\n'
                         '       use a longer suffix or pass --all explicitly\n'
                         % (len(matches), args.instance))
        return 1

    subtrees = [capture_subtree(lines, idx) for idx in matches]
    header = grab_header(lines)

    out = open(args.output, 'w') if args.output else sys.stdout
    try:
        if args.netlist:
            buf = io.StringIO()
            emit(buf, header, args.top, subtrees, args.rename_root, escape=False)
            netlist_names(buf.getvalue().splitlines(keepends=True), out, args.netlist, args.top, args.idmap)
        elif args.ranges:
            buf = io.StringIO()
            emit(buf, header, args.top, subtrees, args.rename_root)
            netlist_names(buf.getvalue().splitlines(keepends=True), out, args.ranges, args.top,
                         vivado=False)
        else:
            emit(out, header, args.top, subtrees, args.rename_root)
    finally:
        if args.output:
            out.close()

    fedp = sum(1 for b in subtrees for ln in b if INSTANCE_RE.match(ln) and INSTANCE_RE.match(ln).group(2) == 'fedp')
    sys.stderr.write('saif_filter: extracted %d instance(s) under "%s"; %d fedp leaf instance(s)\n'
                     % (len(subtrees), args.top or target[-1], fedp))
    return 0


if __name__ == '__main__':
    sys.exit(main())
