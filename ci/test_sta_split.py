#!/usr/bin/env python3
"""hw/syn/yosys/sta_split.py against whole-design STA on a two-level design.

A leaf with registers inside and a combinational path through it, instanced
twice in a mid module that also drives a leaf input from its own register,
instanced twice at the top. Each unit's internal paths are timed once, and
the paths through its ports at the level above, through its interface logic
model (ILM); the worst slack and the TNS must equal the flat netlist's:

- a path through two leaf instances in series (a comb arc an abstract would
  time with the wrong slew);
- a mid register whose net loads both mid cells and leaf cells (the ILM must
  keep every load, across the alias flatten puts between the two);
- a leaf output that the top consumes;
- a high-fanout leaf net on the side input of the gates an input path takes:
  OpenSTA carries the worst slew over a cell's inputs to its output, and the
  ILM drops that net's driver, or keeps it only as a load with part of its
  own load gone, so the slew there comes from the leaf's own run.

Needs yosys with the slang frontend and OpenSTA ($TOOLDIR/{yosys,sta}/bin, or
YOSYS/STA, or PATH).
"""

import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SYN = ROOT / "hw/syn/yosys"

DESIGN = """
module leaf(input clk, input [7:0] a, b, output [7:0] y, output logic [7:0] q);
  logic [7:0] q1, q2, q4, q5;
  // en loads many cells inside leaf, so its slew is large; the input paths
  // through q4's gates see it on their side input.
  wire en = q2[0] ^ q1[7];
  always_ff @(posedge clk) begin
    q1 <= a * b; q2 <= q1 * q1 + q2; q <= q2 ^ q1 ^ q5;
    q4 <= (a + 8'd3) & {8{en}};
    q5 <= q5 * {8{en}} + {q5[3:0], 4'b0} * {8{en}} + q4;
  end
  assign y = q2 + a;
endmodule
module mid(input clk, input [7:0] a, output logic [7:0] o, output [7:0] z);
  logic [7:0] r, y0, y1, q0, q1, s;
  always_ff @(posedge clk) begin r <= a; s <= s * r + q0; end
  leaf l0(.clk, .a(r), .b(a), .y(y0), .q(q0));
  leaf l1(.clk, .a(y0), .b(s), .y(y1), .q(q1));
  always_ff @(posedge clk) o <= y1 * q1;
  assign z = q0 * s;
endmodule
module top(input clk, input [7:0] a, output logic [7:0] o);
  logic [7:0] ra, mi [2], mo [2], mz [2];
  always_ff @(posedge clk) ra <= a;
  assign mi[0] = ra;
  assign mi[1] = mz[0];
  // A generate loop: yosys-slang names mid after g[0].m, brackets included.
  for (genvar i = 0; i < 2; i++) begin : g
    mid m(.clk, .a(mi[i]), .o(mo[i]), .z(mz[i]));
  end
  always_ff @(posedge clk) o <= mo[0] * mo[1] + mz[1];
endmodule
"""

# Cells with load- and slew-dependent delays, so a missing load or a
# wrong input slew moves the slack.
TABLE = """      %s(t) { index_1("0.01, 0.2"); index_2("1, 20");
        values("%s, %s", "%s, %s"); }"""


def arc(related, sense, d0, k):
    out = ["    timing() {", '      related_pin : "%s";' % related,
           "      timing_sense : %s;" % sense]
    for kind in ("cell_rise", "cell_fall"):
        out.append(TABLE % (kind, d0, d0 + 20 * k, d0 + 0.05, d0 + 0.05 + 20 * k))
    for kind in ("rise_transition", "fall_transition"):
        out.append(TABLE % (kind, 0.02, 0.02 + 20 * k, 0.04, 0.04 + 20 * k))
    out.append("    }")
    return "\n".join(out)


def liberty():
    cells = []
    for name, fn, ins in (("INV", "!A", "A"), ("NAND2", "!(A&B)", "AB"), ("NOR2", "!(A|B)", "AB")):
        pins = "\n".join('  pin(%s) { direction : input; capacitance : 1.5; }' % p for p in ins)
        arcs = "\n".join(arc(p, "negative_unate", 0.02, 0.004) for p in ins)
        cells.append("cell(%s) { area : %d;\n%s\n  pin(Y) { direction : output; function : \"%s\";\n%s\n  }\n}"
                     % (name, len(ins), pins, fn, arcs))
    cells.append("""cell(DFF) { area : 5;
  ff(IQ, IQN) { next_state : "D"; clocked_on : "CLK"; }
  pin(CLK) { direction : input; capacitance : 1; clock : true; }
  pin(D) { direction : input; capacitance : 1;
    timing() { related_pin : "CLK"; timing_type : setup_rising;
      rise_constraint(scalar) { values("0.02"); } fall_constraint(scalar) { values("0.02"); } }
  }
  pin(Q) { direction : output; function : "IQ";
""" + arc("CLK", "non_unate", 0.05, 0.003).replace(
        "timing_sense : non_unate;", "timing_sense : non_unate; timing_type : rising_edge;") + "\n  }\n}")
    return """library(toy) {
  delay_model : table_lookup;
  time_unit : "1ns"; voltage_unit : "1V"; current_unit : "1mA";
  capacitive_load_unit(1, ff); pulling_resistance_unit : "1kohm"; leakage_power_unit : "1nW";
  input_threshold_pct_rise : 50; input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50; output_threshold_pct_fall : 50;
  slew_lower_threshold_pct_rise : 20; slew_lower_threshold_pct_fall : 20;
  slew_upper_threshold_pct_rise : 80; slew_upper_threshold_pct_fall : 80;
  nom_voltage : 1; nom_temperature : 25; nom_process : 1;
  lu_table_template(t) { variable_1 : input_net_transition; variable_2 : total_output_net_capacitance;
    index_1("0.01, 0.2"); index_2("1, 20"); }
%s
}
""" % "\n".join(cells)


GATE_MAP = """
module \\$_NAND_ (input A, B, output Y); NAND2 _TECHMAP_REPLACE_ (.A(A), .B(B), .Y(Y)); endmodule
module \\$_NOR_ (input A, B, output Y); NOR2 _TECHMAP_REPLACE_ (.A(A), .B(B), .Y(Y)); endmodule
module \\$_NOT_ (input A, output Y); INV _TECHMAP_REPLACE_ (.A(A), .Y(Y)); endmodule
"""


def tool(name):
    path = os.environ.get(name.upper())
    if path:
        return path
    tooldir = os.environ.get("TOOLDIR")
    if tooldir and os.access(os.path.join(tooldir, name, "bin", name), os.X_OK):
        return os.path.join(tooldir, name, "bin", name)
    return shutil.which(name)


YOSYS, STA = tool("yosys"), tool("sta")


def number(path, kind):
    m = re.search(r"^\s*%s\s+max\s+(-?[\d.eE+]+)" % kind, pathlib.Path(path).read_text(), re.M)
    return float(m.group(1)) if m else None


@unittest.skipUnless(YOSYS and STA, "needs yosys (slang frontend) and OpenSTA")
class SplitMatchesFlat(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="sta_split_"))
        d = cls.tmp
        (d / "t.sv").write_text(DESIGN)
        (d / "toy.lib").write_text(liberty())
        sdc = (SYN / "project.sdc").read_text()
        (d / "r.sdc").write_text("set target_period 0.6\nset target_uncertainty 0.02\n"
                                 "set target_io_delay 0.05\nset extra_clocks { }\n" + sdc)
        (d / "map.v").write_text(GATE_MAP)
        lib = d / "toy.lib"
        # ABC's own Liberty reader is not needed: it maps to NAND/NOR/NOT, and
        # map.v puts the toy cells in their place.
        script = ("read_liberty -lib {l}; read_slang --top top --best-effort-hierarchy "
                  "--disable-instance-caching=false {d}/t.sv; hierarchy -top top; proc; opt; "
                  "techmap; opt; dfflibmap -liberty {l}; abc -g NAND,NOR; opt_clean; "
                  "techmap -map {d}/map.v; opt_clean -purge; rename -enumerate; "
                  "write_verilog -noattr -noexpr {d}/hier.v; write_rtlil -readable {d}/hier.il; "
                  "flatten; hierarchy -top top; "
                  "write_verilog -noattr -noexpr {d}/flat.v").format(l=lib, d=d)
        p = subprocess.run([YOSYS, "-q", "-p", script], capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
        env = dict(os.environ, LIB_TGT=str(lib), SDC_FILE=str(d / "r.sdc"))
        (d / "flat").mkdir()
        cls.flat = subprocess.run(
            [STA, str(SYN / "run_sta.tcl")], capture_output=True, text=True,
            env=dict(env, TOP="top", NETLIST=str(d / "flat.v"), RPT_DIR=str(d / "flat")))
        # The ILMs cut from the Verilog netlist, and from the RTLIL one.
        cls.split = {}
        for run, extra in (("split", []), ("split_il", ["--rtlil", str(d / "hier.il")])):
            (d / run).mkdir()
            cls.split[run] = subprocess.run(
                ["python3", str(SYN / "sta_split.py"), "--netlist", str(d / "hier.v"),
                 "--top", "top", "--sta", STA, "--yosys", YOSYS,
                 "--tcl", str(SYN / "run_sta.tcl"), "--rpt-dir", str(d / run)] + extra,
                capture_output=True, text=True, env=env)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def ran(self):
        self.assertEqual(self.flat.returncode, 0, self.flat.stdout[-3000:])
        for run, p in self.split.items():
            self.assertEqual(p.returncode, 0, run + ": " + p.stdout[-3000:])

    def test_hierarchy_was_kept(self):
        self.ran()
        for run in self.split:
            report = (self.tmp / run / "sta_split.rpt").read_text()
            self.assertRegex(report, r"leaf\S*\s+4\s", run)
            self.assertRegex(report, r"mid\S*\s+2\s", run)

    def test_worst_slack_equals_flat(self):
        self.ran()
        flat = number(self.tmp / "flat/worst_slack.rpt", "worst slack")
        self.assertLess(flat, 0, "the design must violate, or the comparison proves nothing")
        for run in self.split:
            split = number(self.tmp / run / "worst_slack.rpt", "worst slack")
            self.assertAlmostEqual(split, flat, places=4, msg=run)

    def test_tns_equals_flat(self):
        self.ran()
        for run in self.split:
            self.assertAlmostEqual(number(self.tmp / run / "tns.rpt", "tns"),
                                   number(self.tmp / "flat/tns.rpt", "tns"), places=3, msg=run)


if __name__ == "__main__":
    unittest.main()
