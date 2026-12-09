#!/usr/bin/env python3

import pathlib
import subprocess
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOL = ROOT / 'hw/scripts/saif_ports.py'

# A module header as `verilator -E` leaves it: package import, parameters, an
# unpacked-array port, a packed 2-D port and an `output reg`.
HEADER = '''
module dut import p_pkg::*; #(
    parameter W = 3,
    parameter type T = logic [1:0]
) (
    input  wire clk,
    input  wire reset,
    input  wire [W-1:0] a [N],   // comment
    output wire [1:0][W-1:0] y,
    output reg  v
);
endmodule
'''

# What the recorder writes for that module, W=4, N=2.
RECORDING = '''# saif_ports 1 dut TOP.top.u
# port reset in 1
# port a in 4 0 1
# port y out 8
# port v out 1
 1 0 f f0 0
 0 2 d d2 1
'''

# Its funcsim netlist: the unpacked port split into one escaped port per element.
NETLIST = r'''module dut
   (clk,
    reset,
    \a[0] ,
    \a[1] ,
    y,
    v);
  input clk;
  input reset;
  input [3:0]\a[0] ;
  input [3:0]\a[1] ;
  output [7:0]y;
  output v;
endmodule
module glbl ();
endmodule
'''

# A channel's payload: compared only while it is valid, its data only on a write.
CHANNEL_RECORDING = '''# saif_ports 1 mem TOP.top.m
# port reset in 1
# port req_valid out 1
# port req_rw out 1
# port req_data out 8
# port req_tag out 2
# port rsp_ready out 1
 1 0 0 00 0 1
'''

CHANNEL_NETLIST = r'''module mem
   (clk, reset, req_valid, req_rw, req_data, req_tag, rsp_ready);
  input clk;
  input reset;
  output req_valid;
  output req_rw;
  output [7:0]req_data;
  output [1:0]req_tag;
  output rsp_ready;
endmodule
'''


class SaifPortsTest(unittest.TestCase):
    def run_tool(self, *args):
        return subprocess.run([str(TOOL), *args], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def recorder(self, header):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            (tmp / 'h.sv').write_text(header)
            r = self.run_tool('recorder', 'dut', str(tmp / 'h.sv'), '-o', str(tmp / 'r.sv'))
            return r, (tmp / 'r.sv').read_text() if r.returncode == 0 else ''

    def test_recorder_mirrors_the_header_and_binds(self):
        r, out = self.recorder(HEADER)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('module VX_saif_ports__dut import p_pkg::*;', out)
        self.assertIn('parameter type T = logic [1:0]', out)
        self.assertIn('input wire [W-1:0] a [N]', out)
        self.assertIn('input wire v', out)                        # output reg -> input wire
        self.assertIn('bind dut VX_saif_ports__dut #(.W(W), .T(T)) saif_ports (.*);', out)
        self.assertIn('$fwrite(fd, "# port a in %0d %0d %0d\\n"', out)
        self.assertIn('foreach (a[i]) $fwrite(fd, " %h", a[i]);', out)
        self.assertNotIn('"# port clk', out)                     # the clock is not recorded

    def test_recorder_refuses_interface_ports(self):
        r, _ = self.recorder('module dut (input wire clk, VX_mem_bus_if.slave bus);\nendmodule\n')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('interface port bus', r.stderr)

    def test_recorder_needs_a_clock(self):
        r, _ = self.recorder('module dut (input wire clock, output wire q);\nendmodule\n')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('no input clk', r.stderr)

    def replay(self, netlist):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            (tmp / 'rec.ports').write_text(RECORDING)
            (tmp / 'n.v').write_text(netlist)
            r = self.run_tool('replay', str(tmp / 'rec.ports'), str(tmp / 'n.v'), 'dut',
                              '--period-ps', '3333', '-o', str(tmp / 'tb.sv'))
            return r, (tmp / 'tb.sv').read_text() if r.returncode == 0 else ''

    def test_replay_maps_elements_to_netlist_ports(self):
        r, tb = self.replay(NETLIST)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(r'.\a[1] (v2)', tb)
        self.assertIn('repeat (5) n = $fgets(skip, fd);', tb)     # the five header lines
        self.assertIn('n = $fscanf(fd, "%h %h %h %h %h\\n", v0, v1, v2, x3, x4);', tb)
        self.assertIn('#1666;', tb)                               # half of the netlist clock
        self.assertIn('glbl glbl ();', tb)

    def test_replay_compares_payloads_only_when_they_hold_a_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            (tmp / 'rec.ports').write_text(CHANNEL_RECORDING)
            (tmp / 'n.v').write_text(CHANNEL_NETLIST)
            r = self.run_tool('replay', str(tmp / 'rec.ports'), str(tmp / 'n.v'), 'mem',
                              '--period-ps', '2000', '-o', str(tmp / 'tb.sv'))
            self.assertEqual(r.returncode, 0, r.stderr)
            tb = (tmp / 'tb.sv').read_text()
        self.assertIn('if (v0) held = held + 1;', tb)              # not compared in reset
        self.assertIn('if (v1 !== x1) begin', tb)                  # the valid itself
        self.assertIn('if (x1 && v2 !== x2) begin', tb)            # rw while valid
        self.assertIn('if (x1 && x2 && v3 !== x3) begin', tb)      # data while valid and writing
        self.assertIn('if (x1 && v4 !== x4) begin', tb)            # tag while valid
        self.assertIn('if (v5 !== x5) begin', tb)                  # a ready is no payload
        self.assertIn('#1;\n        wait (glbl.GSR == 1\'b0);', tb)  # past glbl's time-0 initial
        self.assertIn('if (bad != 0) $fatal(1,', tb)

    def test_replay_refuses_a_width_mismatch(self):
        r, _ = self.replay(NETLIST.replace('output [7:0]y;', 'output [5:0]y;'))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('y: recorded out [8], netlist output [6]', r.stderr)

    def test_replay_refuses_an_unrecorded_port(self):
        r, _ = self.replay(NETLIST.replace('  output v;', '  output v;\n  output busy;'))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('busy: a port of the netlist top dut, not recorded', r.stderr)


if __name__ == '__main__':
    unittest.main()
