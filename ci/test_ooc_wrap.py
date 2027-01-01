#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""hw/scripts/ooc_wrap.py: the split design behaves as the whole one.

  python3 -m pytest ci/test_ooc_wrap.py

A module with interface ports, instanced twice at interface parameters other
than the interface's defaults, is split as the Vivado flows split it: the
parent keeps a stub of the module whose body is the black box M__ooc, and
M__ooc (the wrapper, the top of the module's own synthesis) holds the module.
Simulated with the wrapper standing in for the black box, the split design
prints the same trace as the whole one. Instances that differ are refused,
and --min-instances leaves a module whole.

Needs pyslang and Verilator (VERILATOR or PATH).
"""

import os
import re
import shutil
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WRAP = os.path.join(REPO, "hw", "scripts", "ooc_wrap.py")
VERILATOR = os.environ.get("VERILATOR") or shutil.which("verilator")

pytestmark = [
    pytest.mark.skipif(VERILATOR is None, reason="needs Verilator"),
    pytest.mark.skipif(subprocess.run([sys.executable, "-c", "import pyslang"]).returncode != 0,
                       reason="needs pyslang"),
]

BUS_IF = r'''
interface bus_if #(parameter W = 8) ();
    logic [W-1:0] data;
    logic valid;
    logic ready;
    modport master (output data, output valid, input ready);
    modport slave (input data, input valid, output ready);
endinterface
'''

UNIT = r'''
module unit #(parameter N = 1) (
    input wire clk,
    input wire reset,
    input wire [3:0] id,
    bus_if.slave in_if,
    bus_if.master out_if
);
    localparam W = $bits(in_if.data);
    logic [W-1:0] data_r;
    logic valid_r;
    always_ff @(posedge clk) begin
        if (reset) begin
            valid_r <= 0;
            data_r <= '0;
        end else if (out_if.ready || ~valid_r) begin
            valid_r <= in_if.valid;
            data_r <= in_if.data * N + W'(id);
        end
    end
    assign in_if.ready = out_if.ready || ~valid_r;
    assign out_if.valid = valid_r;
    assign out_if.data = data_r;
endmodule
'''

TOP = r'''
module top #(parameter N1 = 3) (
    input wire clk,
    input wire reset,
    input wire [11:0] din,
    input wire din_valid,
    output wire din_ready,
    input wire dout_ready,
    output wire [11:0] dout,
    output wire dout_valid
);
    bus_if #(.W(12)) a_if ();
    bus_if #(.W(12)) b_if ();
    bus_if #(.W(12)) c_if ();
    assign a_if.data = din;
    assign a_if.valid = din_valid;
    assign din_ready = a_if.ready;
    unit #(.N(3)) u0 (.clk(clk), .reset(reset), .id(4'd5), .in_if(a_if), .out_if(b_if));
    unit #(.N(N1)) u1 (.clk(clk), .reset(reset), .id(4'd9), .in_if(b_if), .out_if(c_if));
    assign dout = c_if.data;
    assign dout_valid = c_if.valid;
    assign c_if.ready = dout_ready;
endmodule
'''

TB = r'''
module tb;
    logic clk = 0, reset = 1;
    logic [15:0] lfsr = 16'hACE1;
    wire din_ready, dout_valid;
    wire [11:0] dout;
    top dut (.clk(clk), .reset(reset), .din(lfsr[11:0]), .din_valid(lfsr[12]),
             .din_ready(din_ready), .dout_ready(lfsr[14]), .dout(dout), .dout_valid(dout_valid));
    always #5 clk = ~clk;
    always @(posedge clk) begin
        lfsr <= {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
        $display("%0t %h %b %b", $time, dout, dout_valid, din_ready);
    end
    initial begin
        #20 reset = 0;
        #2000 $finish;
    end
endmodule
'''


def design(tmp_path, top=TOP):
    rtl = tmp_path / "rtl"
    rtl.mkdir()
    files = []
    for name, text in (("bus_if.sv", BUS_IF), ("unit.sv", UNIT), ("top.sv", top)):
        (rtl / name).write_text(text)
        files.append(str(rtl / name))
    (tmp_path / "sources.txt").write_text("\n".join(files) + "\n")
    return rtl


def wrap(tmp_path, rtl, *extra):
    return subprocess.run([sys.executable, WRAP, "--top", "top", "--rtl", str(rtl), *extra,
                           str(tmp_path / "sources.txt"), str(tmp_path / "ooc"), "unit"],
                          capture_output=True, text=True)


def simulate(tmp_path, tag, files):
    obj = tmp_path / ("obj_" + tag)
    subprocess.run([VERILATOR, "--binary", "--timing", "-Wno-fatal", "-Wno-lint", "--top-module", "tb",
                    "-Mdir", str(obj), "-o", "sim", *files], check=True, capture_output=True)
    out = subprocess.run([str(obj / "sim")], check=True, capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if not l.startswith("- ")]  # Verilator's run report


def test_split_design_matches_whole(tmp_path):
    rtl = design(tmp_path)
    r = wrap(tmp_path, rtl)
    assert r.returncode == 0, r.stderr
    ooc = tmp_path / "ooc"
    assert (ooc / "units.txt").read_text() == "unit\n"
    tb = tmp_path / "tb.sv"
    tb.write_text(TB)

    bb_list = (ooc / "sources_bb.txt").read_text().split()
    stub = ooc / "bb" / "unit.sv"
    assert str(stub) in bb_list
    assert re.search(r"^\s*unit__ooc unit__ooc \(", stub.read_text(), re.M)

    # The black box declares the wrapper's ports: the netlist read into it fits.
    def ports(text):
        return re.findall(r"^\s+((?:input|output)\b[^,\n]*)", text, re.M)
    wrapper = (ooc / "unit" / "unit__ooc.sv").read_text()
    black_box = ooc / "bb" / "unit__ooc_bb.sv"
    assert ports(black_box.read_text()) == ports(wrapper)
    assert "bus_if #(.W(12))" in wrapper

    # The wrapper stands in for the black box; the module it holds is renamed so
    # it does not meet the parent's stub of the same name.
    impl = tmp_path / "unit_impl.sv"
    impl.write_text(re.sub(r"\bmodule unit\b", "module unit_impl", UNIT))
    inner = tmp_path / "unit__ooc.sv"
    inner.write_text(re.sub(r"^(\s*)unit\b", r"\1unit_impl", wrapper, flags=re.M))
    split = [f for f in bb_list if f != str(black_box)] + [str(inner), str(impl), str(tb)]

    whole = simulate(tmp_path, "whole", [str(rtl / f) for f in ("bus_if.sv", "unit.sv", "top.sv")] + [str(tb)])
    assert len(whole) > 150
    assert simulate(tmp_path, "split", split) == whole


def test_different_instances_are_refused(tmp_path):
    rtl = design(tmp_path, TOP.replace("parameter N1 = 3", "parameter N1 = 2"))
    r = wrap(tmp_path, rtl)
    assert r.returncode != 0
    assert "are not the same module" in r.stderr


def test_min_instances_leaves_the_module_whole(tmp_path):
    rtl = design(tmp_path)
    r = wrap(tmp_path, rtl, "--min-instances", "3")
    assert r.returncode == 0, r.stderr
    assert "left whole" in r.stdout
    assert (tmp_path / "ooc" / "units.txt").read_text() == ""
