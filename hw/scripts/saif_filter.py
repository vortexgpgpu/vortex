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
#   --netlist    Vivado funcsim netlist the SAIF was simulated from (requires
#                --rename-root and -o): rewrite the result for Vivado read_saif
#                (saif_netlist.py fix), with --idmap from saif_netlist.py shorten.

import argparse
import os
import re
import sys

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


def emit(out, header, top, subtrees, rename_root=False):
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
    ap.add_argument('--netlist', help='Vivado funcsim netlist: rewrite the output for Vivado read_saif')
    ap.add_argument('--idmap', help='identifier map written by saif_netlist.py shorten')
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
    if args.netlist and not (args.rename_root and args.output):
        ap.error('--netlist requires --rename-root and -o')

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

    dest = args.output + '.raw' if args.netlist else args.output
    out = open(dest, 'w') if dest else sys.stdout
    try:
        emit(out, header, args.top, subtrees, args.rename_root)
    finally:
        if dest:
            out.close()
    if args.netlist:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import saif_netlist
        saif_netlist.fix(args.netlist, args.top, args.top, dest, args.output, args.idmap)
        os.remove(dest)

    fedp = sum(1 for b in subtrees for ln in b if INSTANCE_RE.match(ln) and INSTANCE_RE.match(ln).group(2) == 'fedp')
    sys.stderr.write('saif_filter: extracted %d instance(s) under "%s"; %d fedp leaf instance(s)\n'
                     % (len(subtrees), args.top or target[-1], fedp))
    return 0


if __name__ == '__main__':
    sys.exit(main())
