#!/usr/bin/env python3
"""The SRAM price of the three ASIC flows: a second port costs what
hw/syn/yosys/sram_cost.py says, every instance is counted, and Yosys's JSON,
Beacon's netlist and the Synopsys flow's Tcl agree.

  python3 -m pytest -p no:xdist ci/test_sram_cost.py
"""

import importlib.util
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import unittest.mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import change_impact  # noqa: E402

# the sources: a build tree has a copy of ci/ only
ROOT = pathlib.Path(change_impact.ROOT)
RAMS = ("VX_dp_ram_asic", "VX_sp_ram_asic")

spec = importlib.util.spec_from_file_location("sram_cost", ROOT / "hw/syn/yosys/sram_cost.py")
cost = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cost)

ONE_PORT = 64 * 800 * 0.1 + 100

# Two banks of an 800 x 64 one-read, one-write RAM and one single-port RAM, as
# circt_elaborate.sh writes them.
DP = ('hw.instance "ram" @VX_dp_ram_asic<DATAW: i32 = 64, SIZE: i32 = 800, WRENW: i32 = 8, ADDRW: i32 = 10>'
      '(clk: %clk: i1, reset: %false: i1, read: %read: i1, write: %write: i1, wren: %wren: i8, '
      'waddr: %waddr: i10, wdata: %wdata: i64, raddr: %raddr: i10) -> (rdata: i64) loc(#loc1)')
SP = ('hw.instance "ram" @VX_sp_ram_asic<DATAW: i32 = 64, SIZE: i32 = 800, WRENW: i32 = 8, ADDRW: i32 = 10>'
      '(clk: %clk: i1, reset: %false: i1, read: %read: i1, write: %write: i1, wren: %wren: i8, '
      'addr: %addr: i10, wdata: %wdata: i64) -> (rdata: i64) loc(#loc1)')
MLIR = f"""module {{
  hw.module.extern @VX_dp_ram_asic<DATAW: i32, SIZE: i32>(in %clk : i1, out rdata : i64)
  hw.module private @bank(in %clk : i1) {{
    %ram.rdata = {DP}
    hw.output
  }}
  hw.module private @single(in %clk : i1) {{
    %ram.rdata = {SP}
    hw.output
  }}
  hw.module @top(in %clk : i1) {{
    hw.instance "b0" @bank(clk: %clk: i1) -> ()
    hw.instance "b1" sym @keep @bank(clk: %clk: i1) -> ()
    hw.instance "s" @single(clk: %clk: i1) -> ()
    hw.output
  }}
}}
"""


def yosys_cell(kind, addr_ports, **params):
    conn = {"wdata": list(range(64)), "rdata": list(range(64))}
    conn.update((p, list(range(10))) for p in addr_ports)
    return {"type": kind, "connections": conn,
            "parameters": {k: format(v, "032b") for k, v in params.items()}}


def yosys_json():
    return {"modules": {
        "bank": {"cells": {"ram": yosys_cell(RAMS[0], ("waddr", "raddr"), SIZE=800)}},
        "single": {"cells": {"ram": yosys_cell("$paramod\\VX_sp_ram_asic\\SIZE=s32'800", ("addr",), SIZE=800)}},
        "top": {"cells": {"b0": {"type": "bank"}, "b1": {"type": "bank"},
                          "s": {"type": "single"}, "g": {"type": "$and"}}}}}


class SramCost(unittest.TestCase):

    def netlist(self, suffix, text):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / ("top" + suffix)
            path.write_text(text)
            return cost.read_netlist(str(path), RAMS)

    def test_second_port_costs_ninety_percent(self):
        self.assertAlmostEqual(cost.macro_area(64, 800, 1), ONE_PORT)
        self.assertAlmostEqual(cost.macro_area(64, 800, 2), 1.9 * ONE_PORT)

    def test_both_netlists_count_every_instance_by_ports(self):
        want = {(RAMS[0], 800, 64, 2): 2, (RAMS[1], 800, 64, 1): 1}
        for suffix, text in ((".mlir", MLIR), (".json", json.dumps(yosys_json()))):
            rams = cost.count_rams("top", self.netlist(suffix, text), RAMS)
            self.assertEqual(dict(rams), want, suffix)
            self.assertAlmostEqual(cost.total_area(rams), (2 * 1.9 + 1) * ONE_PORT)

    def test_numbered_ram_of_a_later_shape_is_counted(self):
        # CIRCT numbers a black box's declaration for every shape past the first
        i = MLIR.index("@VX_dp_ram_asic<DATAW: i32 = ")
        text = MLIR[:i] + MLIR[i:].replace("ram_asic<", "ram_asic_104<", 1).replace("= 800", "= 512", 1)
        rams = cost.count_rams("top", self.netlist(".mlir", text), RAMS)
        self.assertEqual(dict(rams), {(RAMS[0], 512, 64, 2): 2, (RAMS[1], 800, 64, 1): 1})

    def test_logic_gate_reads_the_price_of_a_run(self):
        import synth_gate
        with tempfile.TemporaryDirectory() as tmp:
            run = pathlib.Path(tmp) / "beacon"
            run.mkdir()
            (run / "netlist.mlir").write_text(MLIR)
            beacon = types.SimpleNamespace(netlist_top=lambda run_dir: "top")
            with unittest.mock.patch.multiple(synth_gate, beacon_module=lambda: beacon,
                                               source_root=lambda: str(ROOT)):
                got = synth_gate.sram_area(tmp)
        self.assertAlmostEqual(got["sram_area_um2"], (2 * 1.9 + 1) * ONE_PORT)

    def test_a_ram_without_a_shape_is_an_error(self):
        modules = {"top": {"cells": {"ram": {"type": RAMS[0], "connections": {}}}}}
        with self.assertRaises(ValueError):
            cost.count_rams("top", modules, RAMS)

    def test_run_synth_defaults(self):
        text = (ROOT / "hw/syn/yosys/run_synth.sh").read_text()
        for name, value in (("BIT_AREA", cost.BIT_AREA), ("OVERHEAD", cost.OVERHEAD),
                            ("PORT_AREA", cost.PORT_AREA)):
            self.assertEqual(float(re.search(r"SRAM_%s:-([\d.]+)" % name, text)[1]), value, name)

    @unittest.skipUnless(shutil.which("tclsh"), "needs tclsh")
    def test_synopsys_formula(self):
        script = f"source {ROOT / 'hw/syn/synopsys/sram_area.tcl'}\n" + """
set a {addr waddr raddr}
puts [sram_port_count {clk {waddr[0]} {waddr[1]} {raddr[0]} {raddr[1]} {wdata[0]}} $a]
puts [sram_port_count {clk {addr[0]} {addr[1]} {wdata[0]}} $a]
puts [sram_port_count {clk waddr raddr} $a]
puts [sram_macro_area 64 800 1]
puts [sram_macro_area 64 800 2]
"""
        out = subprocess.run(["tclsh"], input=script, capture_output=True, text=True, check=True).stdout
        got = [float(x) for x in out.split()]
        self.assertEqual(got[:3], [2, 1, 2])
        self.assertAlmostEqual(got[3], cost.macro_area(64, 800, 1))
        self.assertAlmostEqual(got[4], cost.macro_area(64, 800, 2))


if __name__ == "__main__":
    unittest.main()
