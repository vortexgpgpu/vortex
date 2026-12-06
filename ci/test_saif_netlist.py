#!/usr/bin/env python3

import json
import pathlib
import subprocess
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOL = ROOT / 'hw/scripts/saif_netlist.py'

# A miniature Vivado funcsim netlist: escaped top ports, a non-zero-LSB vector,
# a 1-bit vector, and a child instance with an escaped name whose module
# declares the same net name with a different range.
NETLIST = r'''`timescale 1 ps / 1 ps
module sub
   (\o[0] );
  output [0:0]\o[0] ;
  wire [7:4]\g_lane[1].add_raw ;
  wire [0:0]D;
endmodule
module top
   (clk,
    \a_row[0] ,
    d_val);
  input clk;
  input [7:0]\a_row[0] ;
  output [3:0]d_val;
  wire [24:16]\g_lane[1].add_raw ;
  wire [0:0]D;
  wire \acc/sig_neg ;
  sub \g_sub[0].u
       (.\o[0] (D));
endmodule
module glbl ();
endmodule
'''

# A DSP48E2 as Vivado's funcsim writes it: unused outputs on NLW_*_UNCONNECTED
# nets, unused cascade inputs tied to constants. {carryout} and {carrycascin} select a
# connection the verilator_unisims model does not implement.
DSP_NETLIST = r"""`timescale 1 ps / 1 ps
module top
   (clk,
    p);
  input clk;
  output [47:0]p;
  wire \<const0> ;
  wire \mul/c_hi ;
  (* box_type = "PRIMITIVE" *)
  DSP48E2 #(
    .AREG(0),
    .BREG(0),
    .USE_MULT("MULTIPLY"))
    \mul/prod
       (.A({{3{\<const0> }},27'h1}),
        .ACIN({30{1'b0}}),
        .ACOUT(NLW_mul_prod_ACOUT_UNCONNECTED[29:0]),
        .B(18'h3),
        .BCIN({18{1'b0}}),
        .BCOUT(NLW_mul_prod_BCOUT_UNCONNECTED[17:0]),
        .CARRYCASCIN({{carrycascin}}),
        .CARRYCASCOUT(NLW_mul_prod_CARRYCASCOUT_UNCONNECTED),
        .CARRYOUT({{carryout}}),
        .CLK(clk),
        .MULTSIGNIN(\<const0> ),
        .P(p),
        .XOROUT(NLW_mul_prod_XOROUT_UNCONNECTED[7:0]));
  GND GND
       (.G(\<const0> ));
endmodule
module glbl ();
endmodule
"""
DSP_UNUSED_CARRYOUT = 'NLW_mul_prod_CARRYOUT_UNCONNECTED[3:0]'

# A RAMB36E2 in simple dual-port mode with its ECC status output in use.
BRAM_NETLIST = r"""module top
   (clk,
    q,
    err);
  input clk;
  output [31:0]q;
  output err;
  RAMB36E2 #(
    .INIT_00(256'h0000000000000000000000000000000000000000000000000000000000000001),
    .READ_WIDTH_A(72),
    .WRITE_WIDTH_B(72))
    \mem/ram_reg
       (.CASDOUTA(NLW_mem_ram_reg_CASDOUTA_UNCONNECTED[31:0]),
        .CLKARDCLK(clk),
        .DOUTADOUT(q),
        .SBITERR(err));
endmodule
"""
DSP_UNUSED_CARRYCASCIN = "1'b0"


class SaifNetlistTest(unittest.TestCase):
    def run_tool(self, *args):
        result = subprocess.run([str(TOOL), *args], text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def test_shorten_keeps_top_ports(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            (tmp / 'n.v').write_text(NETLIST)
            self.run_tool('shorten', str(tmp / 'n.v'), 'top', str(tmp / 's.v'), str(tmp / 'm.json'))
            out = (tmp / 's.v').read_text()
            ids = json.loads((tmp / 'm.json').read_text())
            self.assertIn(r'\a_row[0] ', out)           # top port kept
            self.assertNotIn(r'\g_lane[1].add_raw', out)
            self.assertNotIn(r'\acc/sig_neg', out)
            self.assertIn('g_lane[1].add_raw', ids.values())
            self.assertIn('o[0]', ids.values())          # a child's port is renamed too

    def test_shorten_refuses_encrypted_ip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            text = NETLIST.replace('module glbl ();',
                                   '`pragma protect begin_protected\n`pragma protect end_protected\nmodule glbl ();')
            (tmp / 'n.v').write_text(text)
            r = subprocess.run([str(TOOL), 'shorten', str(tmp / 'n.v'), 'top', str(tmp / 's.v'),
                                str(tmp / 'm.json')], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn('contains encrypted IP', r.stderr)

    def shorten_dsp(self, carryout, carrycascin):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            text = DSP_NETLIST.replace('{{carryout}}', carryout).replace('{{carrycascin}}', carrycascin)
            (tmp / 'n.v').write_text(text)
            return subprocess.run([str(TOOL), 'shorten', str(tmp / 'n.v'), 'top', str(tmp / 's.v'),
                                   str(tmp / 'm.json')], text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def test_shorten_accepts_dsp_with_unmodeled_pins_unused(self):
        r = self.shorten_dsp(DSP_UNUSED_CARRYOUT, DSP_UNUSED_CARRYCASCIN)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_shorten_refuses_dsp_carryout_in_use(self):
        r = self.shorten_dsp(r'{\mul/c_hi ,NLW_mul_prod_CARRYOUT_UNCONNECTED[2:0]}', DSP_UNUSED_CARRYCASCIN)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('output CARRYOUT drives', r.stderr)

    def test_shorten_refuses_dsp_cascade_input_driven(self):
        r = self.shorten_dsp(DSP_UNUSED_CARRYOUT, r'\mul/c_hi ')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('input CARRYCASCIN is driven', r.stderr)

    def test_shorten_refuses_bram_ecc_output_in_use(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            (tmp / 'n.v').write_text(BRAM_NETLIST)
            r = subprocess.run([str(TOOL), 'shorten', str(tmp / 'n.v'), 'top', str(tmp / 's.v'),
                                str(tmp / 'm.json')], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(r'RAMB36E2 \mem/ram_reg: output SBITERR drives err', r.stderr)
        self.assertNotIn('CASDOUTA', r.stderr)


if __name__ == '__main__':
    unittest.main()
