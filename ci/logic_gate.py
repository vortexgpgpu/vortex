#!/usr/bin/env python3
"""logic_gate — logic-level and area regression gate (Beacon).

Gates the depth of every RTL unit of the DUT catalog, and each DUT's area:
Beacon (https://github.com/orcaslab/beacon: beacon-estimate-timing) counts the
logic levels of every register-to-register
path of the CIRCT netlist the Xilinx flow elaborates, as Vivado counts them on
DEVICE's family, and beacon-estimate-area its LUTs, flip-flops, distributed
and block RAM and DSPs, without running Vivado. A unit that gets one level
deeper than its baseline fails, by name, and a resource more than 5% larger,
in seconds -- where ci/fpga_gate.py finds the Fmax or area it costs the next
night. The
gating machinery is shared with the synthesis gates and lives in
ci/synth_gate.py; this entry point only pins the tool.

  Spec      : ci/testcases/logic_gate.yaml                (what to measure)
  Baselines : ci/baselines/synthesis/beacon/<group>.json   (last accepted levels)
  Builds    : hw/syn/xilinx/dut/logic_gate_<dut>          (no Vivado)
  Metrics   : <build>/beacon_summary.csv, beacon_units.json, beacon_area.txt
              (written by hw/syn/xilinx/dut's `beacon` target), and
              beacon_risk.txt: the learned calibration's slowest registers
              and its Fmax, reported, not gated

The spec's `platforms:` manifest names two platforms: fpga (this tool) and
asic (--tool beacon_asic: hw/syn/yosys/dut, ASAP7 cell stages, flip-flops and
SRAM macros; baselines in ci/baselines/synthesis/beacon_asic/), with each
one's flow, device, clock, gated metrics and thresholds; a build runs on the
platforms it lists. With
--against-rev REV, each build is also compared register by register with the
same build on REV's RTL, measured under this checkout's flow: CI passes a
pull request's merge base (BEACON_AGAINST_REV).

It needs CIRCT and Beacon (ci/toolchain_install.sh --circt --beacon, or
BEACON_PATH naming a Beacon build or installation); the
Xilinx environment is not used.

Usage (from a source checkout):
  ci/logic_gate.py --list
  ci/logic_gate.py                       # all builds, gate against baselines
  ci/logic_gate.py -b cache -b tcu       # explicit builds
  ci/logic_gate.py --tool beacon_asic    # the asic platform's builds
  ci/logic_gate.py --against-rev $(git merge-base HEAD origin/master)
  ci/logic_gate.py --update-baseline     # re-record (human-reviewed, never in CI)

Beacon runs by hand through the flow's own entry point --
`make -C hw/syn/xilinx/dut cache-beacon` -- so the gate adds no second way to
build.

See docs/designs/continuous_integration.md 3.5.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth_gate  # noqa: E402

if __name__ == "__main__":
    sys.exit(synth_gate.main(default_tool="beacon"))
