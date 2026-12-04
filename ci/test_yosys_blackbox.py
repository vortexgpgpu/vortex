#!/usr/bin/env python3
"""hw/syn/yosys/run_synth.sh on a design with two SRAM black boxes of
different shapes: every instance must keep its own port widths.

read_slang alone gives every instance of a black-box module the ports of the
first instance it elaborates, and `hierarchy -check` then resizes the other
instances' connections to those widths (yosys warns "Resizing cell port").
A 41-bit macro read as 512 bits, or a 512-bit read cut to 41, changes the
SRAM estimate and drops the logic fed by the cut bits from the cell area.

The second instance also has WRENW > 1, so its stub's localparam (WSELW) is
part of the elaborated parameters and must not reach the black box.

Needs yosys with the slang frontend (YOSYS, $TOOLDIR/yosys/bin, or PATH).
"""

import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN_SYNTH = ROOT / "hw/syn/yosys/run_synth.sh"
STUB_DIR = ROOT / "hw/syn/libs/no_mem"

# (instance, DATAW, SIZE, WRENW); the first instance is the widest, so a
# resize cuts the second one's ports to 512/10 bits.
RAMS = [("r_wide", 512, 1024, 1), ("r_narrow", 40, 256, 4)]

LIBERTY = "library (stub) { }\n"


def yosys_bin():
    path = os.environ.get("YOSYS")
    if path:
        return path
    tooldir = os.environ.get("TOOLDIR")
    if tooldir and os.access(os.path.join(tooldir, "yosys/bin/yosys"), os.X_OK):
        return os.path.join(tooldir, "yosys/bin/yosys")
    return shutil.which("yosys")


def clog2(n):
    return max(1, (n - 1).bit_length())


def design():
    ports, insts = ["input wire clk"], []
    for name, dw, size, ww in RAMS:
        aw = clog2(size)
        ports += [f"input wire [{aw-1}:0] {name}_a", f"input wire [{ww-1}:0] {name}_we",
                  f"input wire [{dw-1}:0] {name}_d", f"output wire [{dw-1}:0] {name}_q"]
        insts.append(
            f"  VX_dp_ram_asic #(.DATAW({dw}), .SIZE({size}), .WRENW({ww})) {name} (\n"
            f"    .clk(clk), .reset(1'b0), .read(1'b1), .write(1'b1), .wren({name}_we),\n"
            f"    .waddr({name}_a), .wdata({name}_d), .raddr({name}_a), .rdata({name}_q));\n")
    return "module bb_top (\n  " + ",\n  ".join(ports) + "\n);\n" + "".join(insts) + "endmodule\n"


def pint(v):
    s = str(v)
    return int(s, 2) if set(s) <= {"0", "1"} else int(s)


YOSYS = yosys_bin()


@unittest.skipUnless(YOSYS, "needs yosys with the slang frontend")
class BlackBoxWidths(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="yosys_bb_")
        d = pathlib.Path(cls.tmp)
        (d / "bb_top.sv").write_text(design())
        (d / "stub.lib").write_text(LIBERTY)
        (d / "files.f").write_text(f"{STUB_DIR / 'VX_dp_ram_asic.v'}\n{STUB_DIR / 'VX_sp_ram_asic.v'}\n{d / 'bb_top.sv'}\n")
        env = dict(os.environ, TOP="bb_top", SRC_FILE=str(d / "files.f"), LIB_TGT=str(d / "stub.lib"),
                   OUT_DIR=str(d / "out"), RPT_DIR=str(d / "rpt"), RUN_SYNTH="1", RUN_MAP="0",
                   RUN_STA="0", BB_MODULES="VX_dp_ram_asic,VX_sp_ram_asic", YOSYS=YOSYS)
        cls.proc = subprocess.run(["bash", str(RUN_SYNTH)], cwd=cls.tmp, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        cls.log = (d / "rpt/yosys.log").read_text() if (d / "rpt/yosys.log").exists() else ""
        jpath = d / "out/bb_top.json"
        cls.netlist = json.loads(jpath.read_text()) if jpath.exists() else None

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def cells(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stdout[-4000:])
        self.assertIsNotNone(self.netlist)
        found = {}
        for mod in self.netlist["modules"].values():
            for cname, cell in mod.get("cells", {}).items():
                if cell["type"].startswith("VX_dp_ram_asic"):
                    found[cname] = cell
        return found

    def test_no_port_resized(self):
        self.cells()
        resized = [l for l in self.log.splitlines() if "Resizing cell port" in l]
        self.assertEqual(resized, [], "\n".join(resized))

    def test_each_instance_keeps_its_widths(self):
        cells = self.cells()
        self.assertEqual(sorted(cells), sorted(name for name, *_ in RAMS))
        for name, dw, size, ww in RAMS:
            conn = {p: len(b) for p, b in cells[name]["connections"].items()}
            want = {"wdata": dw, "rdata": dw, "waddr": clog2(size), "raddr": clog2(size), "wren": ww}
            self.assertEqual({p: conn[p] for p in want}, want, name)

    def test_black_box_keeps_only_its_parameters(self):
        for name, dw, size, ww in RAMS:
            params = self.cells()[name]["parameters"]
            self.assertNotIn("WSELW", params, name)
            self.assertEqual((pint(params["DATAW"]), pint(params["SIZE"]), pint(params["WRENW"])),
                             (dw, size, ww), name)


if __name__ == "__main__":
    unittest.main()
