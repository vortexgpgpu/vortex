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

"""SRAM area of a design whose RAMs are black boxes, from its netlist: the JSON
Yosys writes, or the MLIR Beacon reads (hw/scripts/circt_elaborate.sh).

One RAM costs

    (width x depth x bit area + overhead) x (1 + PORT_AREA x (ports - 1))

where the ports are the address ports connected: one on a single-port RAM
(`addr`), two on a one-read, one-write RAM (`waddr` and `raddr`).
hw/syn/synopsys/sram_area.tcl prices the DC flow's RAMs by the same formula;
ci/test_sram_cost.py holds the two together.
"""

import collections
import json
import re
import sys
import os
import argparse

# Area a second port adds, as a fraction of the single-port macro. Two public
# sources agree on it:
#   - IHP SG13G2 (open PDK) compiled macros, two ports over one at the same
#     words x bits: 1.88-2.05x from 256x16 to 1024x32. Both of these ports read
#     and write; IHP has no one-read, one-write macro.
#   - CACTI 7 at 22 nm, one read and one write port over one shared port:
#     1.98-2.10x from 8 KB x 64 to 32 KB x 256.
# A foundry 8T one-read, one-write bit cell alone is about 1.3-1.4x its 6T cell,
# so a compiler built on one can land lower: PORT_AREA is a planning number for
# macros, not a sign-off figure.
PORT_AREA = 0.9
BIT_AREA = 0.1          # um^2 per bit, single port
OVERHEAD = 100.0        # um^2 per macro
W_PORTS = ("wdata", "rdata", "din", "dout")
A_PORTS = ("addr", "waddr", "raddr", "address")

def port_factor(ports, port_area=PORT_AREA):
    """Area of a RAM of `ports` ports over the single-port RAM of its shape."""
    return 1.0 + port_area * (max(1, ports) - 1)

def macro_area(width, depth, ports, bit_area=BIT_AREA, overhead=OVERHEAD,
               port_area=PORT_AREA):
    return (width * depth * bit_area + overhead) * port_factor(ports, port_area)

# -----------------------------------------------------------------------------
# Robustness Helper
# -----------------------------------------------------------------------------
def get_connection_width(cell, port_candidates):
    """
    Determines the width of a port by looking at what is physically connected.
    Tries a list of potential port names (e.g., ['wdata', 'rdata']).
    """
    connections = cell.get("connections", {})

    for port in port_candidates:
        # Yosys JSON keys might be escaped (e.g., "\wdata" or "wdata")
        candidates = [port, f"\\{port}"]

        for c in candidates:
            if c in connections:
                # The connection value is a list of bits. Length = Width.
                conn_bits = connections[c]
                if len(conn_bits) > 0:
                    return len(conn_bits)
    return 0

def count_ports(cell, addr_ports):
    """The RAM's ports: its connected address ports."""
    connections = cell.get("connections", {})
    return sum(1 for p in addr_ports
               if connections.get(p) or connections.get("\\" + p))

def target_of(cell_type, target_modules):
    """The black-box RAM a cell is an instance of, or None. Yosys names a
    parameterised one '$paramod$<hash>\\VX_sp_ram_asic' or
    '$paramod\\VX_sp_ram_asic\\SIZE=...'."""
    return next((n for n in cell_type.split("\\") if n in target_modules), None)

def get_arg_list(arg_list):
    """
    Helper to flatten mixed space/comma separated args.
    Input: ['modA,modB', 'modC'] -> Output: ['modA', 'modB', 'modC']
    """
    if not arg_list: return []
    result = []
    for item in arg_list:
        # Split by comma and strip whitespace
        for sub_item in item.split(','):
            if sub_item.strip():
                result.append(sub_item.strip())
    return result

# -----------------------------------------------------------------------------
# Macro tiling on the ASAP7 SRAM generator's banks
# -----------------------------------------------------------------------------
# Banks of ASAP7_SRAM_0p0 (generated/LIB/srambank_<rows>x4x<width>_6t122.lib,
# the "area" of each): words = rows x 4 (column mux 4), so the smallest bank is
# 256 words. An array is a grid of banks: the fewest words that hold its depth
# (1,024 per bank beyond that) and the cheapest set of bank widths covering its
# width.
BANK_WIDTHS = (16, 18, 20, 32, 34, 36, 40, 48, 64, 72, 74, 80)
BANK_AREA = {
    256:  (249.1, 269.9, 290.7, 415.2, 436.0, 456.8, 498.3, 581.3, 747.4, 830.5, 851.2, 913.5),
    512:  (414.7, 449.3, 483.8, 691.2, 725.8, 760.3, 829.4, 967.7, 1244.2, 1382.4, 1417.0, 1520.6),
    1024: (786.6, 852.2, 917.7, 1311.0, 1376.6, 1442.1, 1573.2, 1835.4, 2359.9, 2622.1, 2687.6, 2884.3),
}

def tile(depth, width):
    """(area, words per bank, depth banks, bank widths) of the cheapest grid."""
    words = next((n for n in sorted(BANK_AREA) if n >= depth), max(BANK_AREA))
    rows = -(-depth // words)
    area = dict(zip(BANK_WIDTHS, BANK_AREA[words]))
    best = [(0.0, ())] + [None] * width     # best[x]: cheapest cover of x bits
    for x in range(1, width + 1):
        for bw in BANK_WIDTHS:
            a, ws = best[max(0, x - bw)]
            if best[x] is None or a + area[bw] < best[x][0]:
                best[x] = (a + area[bw], ws + (bw,))
    a, ws = best[width]
    return a * rows, words, rows, ws

def param_int(cell, name):
    v = cell.get("parameters", {}).get(name)
    if v is None:
        return 0
    try:
        # Yosys writes a parameter as its 32 bits, Beacon's netlist in decimal.
        v = str(v)
        return int(v, 2) if len(v) >= 32 and set(v) <= {"0", "1"} else int(v)
    except ValueError:
        return 0

# -----------------------------------------------------------------------------
# Hierarchical Calculation
# -----------------------------------------------------------------------------
def ram_shape(cell, w_ports, a_ports):
    """(words, width, ports) of a RAM instance, or None."""
    width = get_connection_width(cell, w_ports)
    addr_bits = get_connection_width(cell, a_ports)
    # The words built, where the netlist keeps the parameter: an 800-word RAM
    # has 10 address bits and is not a 1,024-word one.
    depth = param_int(cell, "SIZE") or (1 << addr_bits if addr_bits else 0)
    if not width or not depth:
        return None
    return depth, width, count_ports(cell, a_ports)

def count_rams(top, modules, target_modules, w_ports=W_PORTS, a_ports=A_PORTS):
    """How many RAMs of each (module, words, width, ports) are in `top`. A RAM
    whose shape cannot be read is an error, never a free one."""
    memo = {}

    def below(name):
        if name not in memo:
            rams = collections.Counter()
            for cell_name, cell in modules[name].get("cells", {}).items():
                kind = target_of(cell["type"], target_modules)
                if kind:
                    shape = ram_shape(cell, w_ports, a_ports)
                    if shape is None:
                        raise ValueError("%s/%s: cannot read the RAM's width and depth" % (name, cell_name))
                    rams[(kind,) + shape] += 1
                elif cell["type"] in modules:
                    rams.update(below(cell["type"]))
            memo[name] = rams
        return memo[name]

    return below(top)

def total_area(rams, **price):
    """Area of `count_rams`'s RAMs."""
    return sum(n * macro_area(width, depth, ports, **price)
               for (_, depth, width, ports), n in rams.items())

# -----------------------------------------------------------------------------
# Netlist readers
# -----------------------------------------------------------------------------
MLIR_MODULE = re.compile(r'\s*hw\.module(?:\.extern)?\s+(?:private\s+)?@("[^"]+"|[\w$.]+)')
MLIR_INSTANCE = re.compile(r'hw\.instance\s+"([^"]*)"\s+(?:sym\s+@\S+\s+)?'
                           r'@("[^"]+"|[\w$.]+)(?:<([^>]*)>)?\((.*?)\)\s*->')
MLIR_PARAM = re.compile(r'(\w+):\s*\w+\s*=\s*(\d+)')
MLIR_PORT = re.compile(r'(\w+):\s*%[\w$.#-]+:\s*i(\d+)')

def read_mlir(path, target_modules):
    """The hierarchy of an hw-dialect netlist in the shape of Yosys's JSON:
    every instance with its module, and a RAM's parameters and connections.
    CIRCT declares a black box once per shape and numbers the names after the
    first (VX_dp_ram_asic, VX_dp_ram_asic_104); all are the one RAM kind."""
    modules, cells = {}, None
    with open(path) as f:
        for line in f:
            if "hw.module" in line:
                m = MLIR_MODULE.match(line)
                if m:
                    cells = {}
                    modules[m[1].strip('"')] = {"cells": cells}
            elif "hw.instance" in line:
                m = MLIR_INSTANCE.search(line)
                if not m or cells is None:
                    raise ValueError("%s: cannot read the instance: %s" % (path, line.strip()[:200]))
                module = m[2].strip('"')
                kind = re.sub(r"_\d+$", "", module)
                if kind in target_modules:
                    module = kind
                cell = {"type": module}
                if module in target_modules:
                    cell["parameters"] = dict(MLIR_PARAM.findall(m[3] or ""))
                    # An output is a result: its width is after the arrow.
                    cell["connections"] = {p: range(int(n)) for p, n in MLIR_PORT.findall(m[4])}
                name = m[1]
                while name in cells:
                    name += "'"
                cells[name] = cell
    return modules

def read_netlist(path, target_modules):
    if path.endswith(".mlir"):
        return read_mlir(path, target_modules)
    with open(path) as f:
        return json.load(f).get("modules", {})

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Robust SRAM Area Estimator via Port Inference")
    parser.add_argument("netlist", help="Yosys JSON, or a .mlir netlist")
    parser.add_argument("--top", required=True)
    parser.add_argument("-m", "--modules", nargs='+', required=True,
                        help="Blackbox Module names (comma or space separated)")
    parser.add_argument("--width-ports", nargs='+', default=W_PORTS,
                        help="Data ports to infer width (comma or space separated)")
    parser.add_argument("--addr-ports", nargs='+', default=A_PORTS,
                        help="Address ports to infer depth (comma or space separated)")
    parser.add_argument("--bit-area", type=float, default=BIT_AREA)
    parser.add_argument("--overhead", type=float, default=OVERHEAD)
    parser.add_argument("--port-area", type=float, default=PORT_AREA,
                        help="area each port past the first adds, over the single-port macro")

    args = parser.parse_args()

    if not os.path.exists(args.netlist):
        print(f"Error: File {args.netlist} not found.")
        sys.exit(1)

    # Clean up input lists (handle commas)
    target_modules = set(get_arg_list(args.modules))
    modules_dict = read_netlist(args.netlist, target_modules)
    w_ports = get_arg_list(args.width_ports)
    a_ports = get_arg_list(args.addr_ports)

    # Robust Top Module Lookup
    real_top = args.top
    if real_top not in modules_dict:
        for m in modules_dict.keys():
            if m == args.top or m.endswith(f"\\{args.top}"):
                real_top = m
                break

    if real_top not in modules_dict:
        print(f"Error: Top module '{args.top}' not found in the netlist.")
        sys.exit(1)

    print("\n" + "="*80)
    print(f"SRAM AREA ESTIMATION")
    print(f"  Top Module  : {real_top}")
    print(f"  Target RAMs : {list(target_modules)}")
    print(f"  Scanning    : Data Ports={w_ports} | Addr Ports={a_ports}")
    print("-" * 80)

    price = dict(bit_area=args.bit_area, overhead=args.overhead, port_area=args.port_area)
    rams = count_rams(real_top, modules_dict, target_modules, w_ports, a_ports)

    # The estimate, and beside it the same RAMs tiled on the generator's banks;
    # the gates read the first total.
    tiled = 0.0
    for (kind, depth, width, ports), n in sorted(rams.items(), key=lambda r: (-r[0][1] * r[0][2] * r[1], r[0])):
        area = macro_area(width, depth, ports, **price)
        t_area, words, rows, ws = tile(depth, width)
        t_area *= port_factor(ports, args.port_area)
        tiled += n * t_area
        grid = "%d x [%s] of %d words" % (rows, "+".join(map(str, ws)), words)
        print(f"  {n:5d} of {depth:6d} x {width:5d}  {ports} port(s)  "
              f"est {area:10.1f}  tiled {t_area:10.1f}  {grid:40s} {kind}")

    print("-" * 80)
    print(f"TOTAL SRAM ESTIMATED AREA: {total_area(rams, **price):.4f} um^2")
    print(f"TOTAL SRAM TILED AREA (ASAP7 generator banks, {sum(rams.values())} macros): "
          f"{tiled:.4f} um^2")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
