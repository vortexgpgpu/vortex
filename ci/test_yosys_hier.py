#!/usr/bin/env python3
"""The unique-module flow's scripts (hw/syn/yosys), on a toy design.

keep_plan.py: of three blocks of one size, it keeps only the one replicated as
independent copies.
- `lane`, four instances, each on its own operands: kept.
- `bcast`, four instances reading one operand (flat, structural hashing would
  share their logic): not kept.
- `solo`, one instance: not kept, nothing to map once.

boundary_bufs.py: a buffer goes in front of every input pin of every kept
instance (one per bit: 9 instances x 16 bits), the kept types are restored,
and ABC folds the buffers away into an equivalent design.

rtlil_dedup.py: the two parameterizations of `pipe` that differ only in a
parameter nothing reads become one module, the three of `blk`, each with its
own constant, stay three, and both designs stay equivalent.
"""
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SYN = ROOT / "hw/syn/yosys"
TOOLDIR = os.environ.get("TOOLDIR", "")
YOSYS = shutil.which("yosys", path=os.pathsep.join(
    [os.path.join(TOOLDIR, "yosys/bin"), os.environ.get("PATH", "")]))

DESIGN = """
module blk #(parameter K = 0) (input logic [7:0] a, b, output logic [7:0] y);
  assign y = a * b + 8'(K);
endmodule
module pipe #(parameter TAG = 0) (input logic clk, input logic [7:0] d, output logic [7:0] q);
  always_ff @(posedge clk) q <= d;
endmodule
module dtop (input logic clk, input logic [7:0] d, output logic [7:0] q);
  logic [7:0] m;
  pipe #(.TAG(1)) p1 (.clk, .d, .q(m));
  pipe #(.TAG(2)) p2 (.clk, .d(m + 8'd1), .q);
endmodule
module top (input logic [7:0] a [8], output logic [7:0] y [9]);
  for (genvar i = 0; i < 4; ++i) begin : g
    blk #(.K(1)) lane (.a(a[2*i]), .b(a[2*i+1]), .y(y[i]));
    blk #(.K(2)) bcast (.a(a[0]), .b(a[1] ^ a[4+i]), .y(y[4+i]));
  end
  blk #(.K(3)) solo (.a(a[2]), .b(a[5]), .y(y[8]));
endmodule
"""


@unittest.skipUnless(YOSYS, "needs yosys (slang frontend)")
class KeepPlan(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="keep_plan_"))
        d = cls.tmp
        (d / "t.sv").write_text(DESIGN)
        script = ("read_slang --top top --best-effort-hierarchy --disable-instance-caching=false "
                  "{d}/t.sv; hierarchy -top top; proc; opt; "
                  "tee -q -o {d}/costs.log keep_hierarchy -min_cost 1; "
                  "setattr -mod -unset keep_hierarchy; write_rtlil {d}/design.il").format(d=d)
        p = subprocess.run([YOSYS, "-q", "-p", script], capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
        cls.plan = subprocess.run(
            ["python3", str(SYN / "keep_plan.py"), str(d / "design.il"), str(d / "costs.log"),
             "top", "1", str(d / "keep.ys")], capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def kept(self):
        self.assertEqual(self.plan.returncode, 0, self.plan.stdout + self.plan.stderr)
        return re.findall(r"keep_hierarchy 1 (\S+)", (self.tmp / "keep.ys").read_text())

    def test_independent_copies_are_kept(self):
        self.assertEqual(len(self.kept()), 1, self.plan.stdout)
        self.assertRegex(self.plan.stdout, r"\s4 x .* shared\s+0%")

    def test_shared_operand_copies_are_not_kept(self):
        self.kept()
        self.assertRegex(self.plan.stdout, r"not kept:\s+4 x .* shared\s+[5-9]\d%")


@unittest.skipUnless(YOSYS, "needs yosys (slang frontend)")
class BoundaryBuffers(unittest.TestCase):

    def test_a_buffer_per_kept_input_pin(self):
        d = pathlib.Path(tempfile.mkdtemp(prefix="boundary_bufs_"))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "t.sv").write_text(DESIGN)
        p = subprocess.run([YOSYS, "-q", "-p", (
            "read_slang --top top --best-effort-hierarchy --disable-instance-caching=false "
            "{d}/t.sv; hierarchy -top top; proc; opt; setattr -mod -set keep_hierarchy 1 blk*; "
            "techmap; opt; write_rtlil {d}/gold.il; "
            "tee -q -o {d}/ports.v portlist -m A:keep_hierarchy; "
            "exec -- python3 {s}/boundary_bufs.py {d}/ports.v {d}/map.v {d}/rename.ys; "
            "techmap -map {d}/map.v; script {d}/rename.ys; "
            "tee -q -o {d}/bufs.txt select -count top/t:$_BUF_; "
            "tee -q -o {d}/kept.txt select -count top/t:blk*; "
            "abc -g AND,NAND,OR,NOR,XOR,XNOR,MUX A:keep_hierarchy; "
            "abc -g AND,NAND,OR,NOR,XOR,XNOR,MUX A:keep_hierarchy %n; opt_clean; "
            "write_rtlil {d}/gate.il").format(d=d, s=SYN)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("144 objects", (d / "bufs.txt").read_text())
        self.assertIn("9 objects", (d / "kept.txt").read_text())
        p = subprocess.run([YOSYS, "-q", "-p", (
            "read_rtlil {d}/gold.il; flatten; rename top gold; design -stash gold; "
            "read_rtlil {d}/gate.il; flatten; rename top gate; design -stash gate; "
            "design -copy-from gold -as gold gold; design -copy-from gate -as gate gate; "
            "equiv_make gold gate eq; equiv_simple; equiv_status -assert").format(d=d)],
            capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)


@unittest.skipUnless(YOSYS, "needs yosys (slang frontend)")
class Dedup(unittest.TestCase):

    def dedup(self, top):
        """{"in": modules before, "out": modules after}; the merged design is
        checked equivalent to the original, flattened."""
        d = pathlib.Path(tempfile.mkdtemp(prefix="rtlil_dedup_"))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "t.sv").write_text(DESIGN)
        p = subprocess.run([YOSYS, "-q", "-p", (
            "read_slang --top {t} --best-effort-hierarchy --disable-instance-caching=false "
            "{d}/t.sv; hierarchy -top {t}; proc; opt; write_rtlil {d}/in.il").format(d=d, t=top)],
            capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        p = subprocess.run(["python3", str(SYN / "rtlil_dedup.py"), str(d / "in.il"),
                            str(d / "out.il")], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        p = subprocess.run([YOSYS, "-q", "-p", (
            "read_rtlil {d}/in.il; flatten; rename {t} gold; design -stash gold; "
            "read_rtlil {d}/out.il; flatten; rename {t} gate; design -stash gate; "
            "design -copy-from gold -as gold gold; design -copy-from gate -as gate gate; "
            "equiv_make gold gate eq; equiv_simple -seq 2; equiv_induct; "
            "equiv_status -assert").format(d=d, t=top)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return {f: sorted(re.findall(r"^module \\(\S+)", (d / (f + ".il")).read_text(), re.M))
                for f in ("in", "out")}

    def test_identical_bodies_merge(self):
        mods = self.dedup("dtop")
        self.assertEqual(len(mods["in"]), 3)
        self.assertEqual(mods["out"], ["dtop", "pipe"])

    def test_different_bodies_stay_apart(self):
        # blk at K = 1, 2 and 3: three bodies, each its own constant.
        mods = self.dedup("top")
        self.assertEqual(len(mods["in"]), 4)
        self.assertEqual(len(mods["out"]), 4)


if __name__ == "__main__":
    unittest.main()
