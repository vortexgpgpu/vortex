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

# Check every model in this directory against Vivado's UNISIM primitive in xsim.
#
# For each case below, a testbench instantiates the UNISIM primitive and the
# model (renamed) with the same parameters, drives both with the same random
# inputs for --cycles clock cycles after the global set/reset, and compares
# every output half a cycle after each rising edge. Output bits the UNISIM
# model leaves X (a read/write collision on a block RAM port, say) are not
# compared; the count of such cycles is reported. Needs Vivado's xvlog, xelab
# and xsim on PATH (source the Vivado settings first).
#
#   check_models.py [--cycles N] [--seed S] [--work DIR] [case-name-substring ...]
#
# Prints one line per case and exits non-zero if any case has a mismatch.

import argparse
import pathlib
import random
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import saif_ports  # noqa: E402  (parse_header / parse_ports)

CLOCK_PINS = {'C', 'CLK', 'WCLK', 'CLKARDCLK', 'CLKBWRCLK'}
CLOCK_PINS_OF = {'DSP48E2': {'CLK'}}     # where C is not a clock


def case(name, prim, params=None, const=None, rare=None, mask=None, choice=None, ignore=(), extra=()):
    """A check: `const` pins are held, `rare` pins are 1 with probability p,
    `mask` pins are random ANDed with a constant, `choice` pins take one of a
    list of values (to keep them in a legal range); `ignore` outputs are the
    unmodeled ones, which are not compared; `extra` are the helper modules the
    model instantiates."""
    return dict(name=name, prim=prim, params=params or {}, const=const or {},
                rare=rare or {}, mask=mask or {}, choice=choice or {}, ignore=set(ignore), extra=extra)


def init(ports, width):
    """Random INIT_<port> parameters, one per port letter."""
    rng = random.Random(width)
    return {f'INIT_{p}': f"{width}'h{rng.getrandbits(width):x}" for p in ports}


RST = {'R': 0.05, 'S': 0.05, 'CLR': 0.02, 'PRE': 0.02}

# DSP48E2: the pins and controls the model refuses are held at their modeled
# values (saif_netlist.py and the model's run-time checks enforce that in a netlist).
DSP_UNMODELED = ('CARRYCASCOUT', 'CARRYOUT', 'MULTSIGNOUT', 'OVERFLOW', 'UNDERFLOW', 'PATTERNDETECT',
                 'PATTERNBDETECT', 'XOROUT')
DSP_TIED = {'CARRYCASCIN': "1'b0", 'MULTSIGNIN': "1'b0", 'ALUMODE': "4'h0", 'CARRYINSEL': "3'h0"}
DSP_RST = {p: 0.03 for p in ('RSTA', 'RSTB', 'RSTC', 'RSTM', 'RSTP', 'RSTCTRL', 'RSTALUMODE',
                             'RSTINMODE', 'RSTALLCARRYIN', 'RSTD')}


# Block RAM: cascade, ECC, address-enable and sleep inputs held off; addresses
# confined to a small window so reads often hit written words.
BRAM_UNMODELED = ('CASDOUTA', 'CASDOUTB', 'CASDOUTPA', 'CASDOUTPB', 'CASOUTDBITERR', 'CASOUTSBITERR',
                  'DBITERR', 'SBITERR', 'ECCPARITY', 'RDADDRECC')
BRAM_TIED = {p: "'0" for p in ('ADDRENA', 'ADDRENB', 'CASDIMUXA', 'CASDIMUXB', 'CASDINA', 'CASDINB', 'CASDINPA',
                               'CASDINPB', 'CASDOMUXA', 'CASDOMUXB', 'CASDOMUXEN_A', 'CASDOMUXEN_B',
                               'CASOREGIMUXA', 'CASOREGIMUXB', 'CASOREGIMUXEN_A', 'CASOREGIMUXEN_B',
                               'CASINDBITERR', 'CASINSBITERR', 'ECCPIPECE', 'INJECTDBITERR', 'INJECTSBITERR',
                               'SLEEP')}
BRAM_RST = {'RSTRAMARSTRAM': 0.03, 'RSTRAMB': 0.03, 'RSTREGARSTREG': 0.03, 'RSTREGB': 0.03}


def bram(name, prim, **params):
    rng = random.Random(name)
    init = {f'INIT_{i:02X}': f"256'h{rng.getrandbits(256):x}" for i in range(2)}
    init['INITP_00'] = f"256'h{rng.getrandbits(256):x}"
    w = 18 if prim == 'RAMB18E2' else 36
    for p in ('INIT_A', 'INIT_B', 'SRVAL_A', 'SRVAL_B'):
        init[p] = f"{w}'h{rng.getrandbits(w):x}"
    params = {k: (f'"{v}"' if isinstance(v, str) else v) for k, v in params.items()}
    amask = "14'h01FF" if prim == 'RAMB18E2' else "15'h03FF"
    return case(f'{prim}_{name}', prim, {**init, **params}, const=BRAM_TIED, rare=BRAM_RST,
                mask={'ADDRARDADDR': amask, 'ADDRBWRADDR': amask}, ignore=BRAM_UNMODELED,
                extra=('unisim_bram_core',))


def dsp_opmodes(preg):
    """Every OPMODE the DSP48E2 model accepts: X and Y both M or neither, and no
    P feedback without PREG."""
    out = []
    for wm in range(4):
        for zm in range(8):
            for ym in range(4):
                for xm in range(4):
                    if (xm == 1) != (ym == 1):
                        continue
                    if not preg and (xm == 2 or zm in (2, 4, 6, 7) or wm == 1):
                        continue
                    out.append(wm << 7 | zm << 4 | ym << 2 | xm)
    return out

CASES = [
    *[case(f'LUT{n}', f'LUT{n}', {'INIT': f"{1 << n}'h{random.Random(n).getrandbits(1 << n):x}"})
      for n in range(1, 7)],
    case('MUXF7', 'MUXF7'), case('MUXF8', 'MUXF8'), case('MUXF9', 'MUXF9'),
    case('GND', 'GND'), case('VCC', 'VCC'),
    case('FDRE', 'FDRE', rare=RST), case('FDRE_inv', 'FDRE', {'INIT': "1'b1", 'IS_D_INVERTED': "1'b1",
                                                               'IS_R_INVERTED': "1'b1"}, rare={'R': 0.95}),
    case('FDSE', 'FDSE', {'INIT': "1'b1"}, rare=RST), case('FDCE', 'FDCE', rare=RST),
    case('FDPE', 'FDPE', {'INIT': "1'b1"}, rare=RST),
    case('CARRY8_single', 'CARRY8', {'CARRY_TYPE': '"SINGLE_CY8"'}),
    case('CARRY8_dual', 'CARRY8', {'CARRY_TYPE': '"DUAL_CY4"'}),
    case('SRL16E', 'SRL16E', {'INIT': "16'hA5C3"}),
    case('SRLC32E', 'SRLC32E', {'INIT': "32'h1234ABCD"}),
    case('RAM32M', 'RAM32M', init('ABCD', 64)),
    case('RAM32M16', 'RAM32M16', init('ABCDEFGH', 64)),
    case('RAM64M', 'RAM64M', init('ABCD', 64)),
    case('RAM64X1D', 'RAM64X1D', {'INIT': "64'h0123456789ABCDEF"}),
    case('RAM32X1D', 'RAM32X1D', {'INIT': "32'h89ABCDEF"}),
    case('RAM128X1D', 'RAM128X1D', {'INIT': "128'h0123456789ABCDEF0F1E2D3C4B5A6978"}),
    *[case(f'DSP48E2_{name}', 'DSP48E2', params, const=DSP_TIED,
           rare={**DSP_RST, **{p[3:-9]: 0.97 for p in params if p.startswith('IS_RST')}},
           choice={'OPMODE': dsp_opmodes(params.get('PREG', 1) != 0)}, ignore=DSP_UNMODELED)
      for name, params in [
          ('comb', dict(AREG=0, BREG=0, ACASCREG=0, BCASCREG=0, MREG=0, PREG=0, CREG=0, OPMODEREG=0,
                        ALUMODEREG=0, INMODEREG=0, CARRYINREG=0, CARRYINSELREG=0)),
          ('pipe', dict(AREG=2, BREG=2, ACASCREG=2, BCASCREG=2)),
          ('mixed', dict(AREG=1, BREG=0, BCASCREG=0, MREG=1, CREG=0, OPMODEREG=0, INMODEREG=0,
                         PREADDINSEL='"B"', IS_INMODE_INVERTED="5'b10001", IS_CARRYIN_INVERTED="1'b1",
                         IS_RSTP_INVERTED="1'b1", IS_RSTA_INVERTED="1'b1", RND="48'h123456789ABC")),
          ('cascade', dict(AREG=2, BREG=1, ACASCREG=2, BCASCREG=1, MREG=1, PREG=0, OPMODEREG=0,
                           ALUMODEREG=0, INMODEREG=0, CARRYINREG=0, CARRYINSELREG=0)),
          ('acin', dict(A_INPUT='"CASCADE"', B_INPUT='"CASCADE"', AREG=0, ACASCREG=0, BREG=1, BCASCREG=1,
                        MREG=0, OPMODEREG=0, ALUMODEREG=0, INMODEREG=0, CARRYINREG=0, CARRYINSELREG=0)),
          ('acout1', dict(A_INPUT='"CASCADE"', AREG=2, ACASCREG=1, BREG=2, BCASCREG=1, MREG=0, PREG=0,
                          OPMODEREG=0, INMODEREG=0)),
      ]],
    bram('tdp18', 'RAMB18E2', READ_WIDTH_A=18, WRITE_WIDTH_A=18, READ_WIDTH_B=18, WRITE_WIDTH_B=18,
         WRITE_MODE_A='READ_FIRST', WRITE_MODE_B='WRITE_FIRST', DOA_REG=0, DOB_REG=1),
    bram('tdp_mixed', 'RAMB18E2', READ_WIDTH_A=9, WRITE_WIDTH_A=9, READ_WIDTH_B=4, WRITE_WIDTH_B=4,
         WRITE_MODE_A='NO_CHANGE', WRITE_MODE_B='WRITE_FIRST', DOA_REG=1, DOB_REG=0, RSTREG_PRIORITY_A='REGCE'),
    bram('sdp36', 'RAMB18E2', READ_WIDTH_A=36, WRITE_WIDTH_B=36, WRITE_MODE_A='READ_FIRST',
         WRITE_MODE_B='READ_FIRST', DOA_REG=1, DOB_REG=0),
    bram('sdp36_rf', 'RAMB18E2', READ_WIDTH_A=36, WRITE_WIDTH_B=36, WRITE_MODE_A='READ_FIRST',
         WRITE_MODE_B='READ_FIRST', DOA_REG=0, DOB_REG=0),
    bram('sdp36_noreg', 'RAMB18E2', READ_WIDTH_A=36, WRITE_WIDTH_B=36, WRITE_MODE_A='READ_FIRST',
         WRITE_MODE_B='WRITE_FIRST', DOA_REG=0, DOB_REG=0),
    bram('tdp36', 'RAMB36E2', READ_WIDTH_A=36, WRITE_WIDTH_A=36, READ_WIDTH_B=36, WRITE_WIDTH_B=36,
         WRITE_MODE_A='READ_FIRST', WRITE_MODE_B='WRITE_FIRST', DOA_REG=0, DOB_REG=0),
    bram('tdp_mixed', 'RAMB36E2', READ_WIDTH_A=18, WRITE_WIDTH_A=18, READ_WIDTH_B=2, WRITE_WIDTH_B=2,
         WRITE_MODE_A='WRITE_FIRST', WRITE_MODE_B='NO_CHANGE', DOA_REG=1, DOB_REG=1, RSTREG_PRIORITY_B='REGCE'),
    bram('sdp72', 'RAMB36E2', READ_WIDTH_A=72, WRITE_WIDTH_B=72, WRITE_MODE_A='READ_FIRST',
         WRITE_MODE_B='READ_FIRST', DOA_REG=0, DOB_REG=0),
    bram('sdp72_reg', 'RAMB36E2', READ_WIDTH_A=72, WRITE_WIDTH_B=72, WRITE_MODE_A='READ_FIRST',
         WRITE_MODE_B='WRITE_FIRST', DOA_REG=1, DOB_REG=0, RSTREG_PRIORITY_A='REGCE'),
]


def ports_of(prim):
    src = HERE / f'{prim}.v'
    _, params, decls = saif_ports.parse_header(src.read_text(), prim)
    out = []
    for d, ptype, name, _ in saif_ports.parse_ports(decls, prim):
        m = re.search(r'\[(\d+):(\d+)\]', ptype)
        width = abs(int(m.group(1)) - int(m.group(2))) + 1 if m else 1
        out.append((d, name, width))
    return out


def rand_expr(width):
    words = (width + 31) // 32
    parts = ', '.join('$urandom' for _ in range(words))
    return f"{width}'({{{parts}}})" if words > 1 else f"{width}'($urandom)"


def testbench(c, cycles):
    prim, ports = c['prim'], ports_of(c['prim'])
    clocks = CLOCK_PINS_OF.get(prim, CLOCK_PINS)
    plist = ', '.join(f'.{k}({v})' for k, v in c['params'].items())
    pinst = f' #({plist})' if plist else ''
    w = ['`timescale 1ps/1ps', 'module tb;', '    reg clk = 1\'b0;', '    always #5000 clk = ~clk;']
    for d, n, width in ports:
        rng = f'[{width - 1}:0] '
        if d == 'input' and n not in clocks:
            w.append(f'    reg {rng}i_{n} = \'0;')
        elif d == 'output':
            w.append(f'    wire {rng}r_{n}, d_{n};')
    conn = lambda side: ', '.join(
        f'.{n}(clk)' if (d == 'input' and n in clocks) else
        (f'.{n}(i_{n})' if d == 'input' else f'.{n}({side}_{n})') for d, n, _ in ports)
    w.append(f'    {prim}{pinst} u_ref ({conn("r")});')
    w.append(f'    VXM_{prim}{pinst} u_dut ({conn("d")});')
    w.append('    integer cyc, bad = 0, xcyc = 0, k, m, x;')
    w.append('    task automatic drive;')
    for d, n, width in ports:
        if d != 'input' or n in clocks:
            continue
        if n in c['const']:
            w.append(f'        i_{n} = {c["const"][n]};')
        elif n in c['rare']:
            p = int(c['rare'][n] * 1000)
            w.append(f'        i_{n} = {{{width}{{($urandom % 1000) < {p}}}}};')
        elif n in c['choice']:
            vals = c['choice'][n]
            w.append(f'        case ($urandom % {len(vals)})')
            w.extend(f"            {k}: i_{n} = {width}'d{v};" for k, v in enumerate(vals))
            w.append(f"            default: i_{n} = '0;")
            w.append('        endcase')
        elif n in c['mask']:
            w.append(f'        i_{n} = {rand_expr(width)} & {c["mask"][n]};')
        else:
            w.append(f'        i_{n} = {rand_expr(width)};')
    w.append('    endtask')
    w.append('    initial begin')
    w.append('        drive();')
    w.append('        wait (glbl.GSR == 1\'b0);')
    w.append(f'        for (cyc = 0; cyc < {cycles}; cyc = cyc + 1) begin')
    w.append('            @(negedge clk);')
    w.append('            m = 0; x = 0;')
    for d, n, width in ports:
        if d != 'output' or n in c['ignore']:
            continue
        w.append(f'            for (k = 0; k < {width}; k = k + 1) begin')
        w.append(f'                if ($isunknown(r_{n}[k])) x = 1;')
        w.append(f'                else if (r_{n}[k] !== d_{n}[k]) begin')
        w.append(f'                    if (bad < 5 && m == 0) $display("MISMATCH cycle %0d {n}: unisim %h model %h", '
                 f'cyc, r_{n}, d_{n});')
        w.append('                    m = 1;')
        w.append('                end')
        w.append('            end')
    w.append('            bad = bad + m; xcyc = xcyc + x;')
    w.append('            #1 drive();')
    w.append('        end')
    w.append(f'        $display("RESULT {c["name"]} cycles=%0d mismatches=%0d x_cycles=%0d", cyc, bad, xcyc);')
    w.append('        $finish;')
    w.append('    end')
    w.append('endmodule')
    return '\n'.join(w) + '\n'


def run_case(c, cycles, seed, work):
    d = work / c['name']
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    model = (HERE / f'{c["prim"]}.v').read_text()
    model = re.sub(r'\bmodule\s+' + c['prim'] + r'\b', f'module VXM_{c["prim"]}', model)
    (d / 'model.v').write_text('\n'.join([model] + [(HERE / f'{x}.v').read_text() for x in c['extra']]))
    (d / 'tb.sv').write_text(testbench(c, cycles))
    vivado = pathlib.Path(shutil.which('xvlog')).resolve().parent.parent
    glbl = vivado / 'data/verilog/src/glbl.v'
    steps = [['xvlog', '--sv', 'model.v', 'tb.sv', str(glbl)],
             ['xelab', '-L', 'unisims_ver', '--timescale', '1ps/1ps', '-s', 'sim', 'tb', 'glbl'],
             ['xsim', 'sim', '-R', '-sv_seed', str(seed)]]
    log = []
    for s in steps:
        r = subprocess.run(s, cwd=d, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        log.append(r.stdout)
        if r.returncode != 0:
            return f'ERROR {c["name"]}: {" ".join(s[:1])} failed (see {d})', False
    out = log[-1]
    (d / 'xsim.out').write_text(out)
    res = re.search(r'RESULT (\S+) cycles=(\d+) mismatches=(\d+) x_cycles=(\d+)', out)
    if not res:
        return f'ERROR {c["name"]}: no result (see {d}/xsim.out)', False
    first = re.findall(r'MISMATCH .*', out)[:1]
    line = f'{res.group(1)}: {res.group(2)} cycles, {res.group(3)} mismatches, {res.group(4)} cycles with X in UNISIM'
    if first:
        line += f'\n    first: {first[0]}'
    return line, int(res.group(3)) == 0 and int(res.group(2)) == cycles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cycles', type=int, default=200000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--work', default='check_models', help='scratch directory (default ./check_models)')
    ap.add_argument('--list', action='store_true', help='list the cases and exit')
    ap.add_argument('filter', nargs='*', help='run only cases whose name contains one of these')
    a = ap.parse_args()
    cases = [c for c in CASES if not a.filter or any(f in c['name'] for f in a.filter)]
    if a.list:
        print('\n'.join(c['name'] for c in cases))
        return 0
    if not shutil.which('xvlog'):
        sys.exit('error: xvlog not on PATH; source the Vivado settings first')
    work = pathlib.Path(a.work).resolve()
    ok = True
    for c in cases:
        line, good = run_case(c, a.cycles, a.seed, work)
        print(line, flush=True)
        ok &= good
    print('all cases match' if ok else 'MISMATCH in at least one case')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
