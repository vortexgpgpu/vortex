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

# -----------------------------------------------------------------------------
# xilinx_funcsim.tcl — export the implemented design as a funcsim netlist
#
# The netlist is simulated (Verilator, hw/scripts/verilator_unisims) to produce a
# SAIF whose net names match the implemented design, for xilinx_power_analysis.tcl.
# The clock period goes to netlist_clock.txt (ps), so a testbench can run the
# netlist at the frequency the power analysis assumes.
#
# Environment variables:
#   DCP_FILE      Post-implementation checkpoint (default: post_impl.dcp)
#   NETLIST_FILE  Output netlist (default: netlist_funcsim.v)
# -----------------------------------------------------------------------------

set checkpoint "post_impl.dcp"
if {[info exists ::env(DCP_FILE)] && $::env(DCP_FILE) ne ""} {
  set checkpoint $::env(DCP_FILE)
}
set netlist "netlist_funcsim.v"
if {[info exists ::env(NETLIST_FILE)] && $::env(NETLIST_FILE) ne ""} {
  set netlist $::env(NETLIST_FILE)
}
if {![file exists $checkpoint]} {
  puts "ERROR: Checkpoint not found: $checkpoint"
  puts "       Run 'make build' first."
  exit 1
}
open_checkpoint $checkpoint
write_verilog -mode funcsim -force $netlist
set clocks [get_clocks]
if {[llength $clocks] == 0} {
  puts "ERROR: the design has no clock"
  exit 1
}
set fh [open [file join [file dirname $netlist] netlist_clock.txt] w]
puts $fh [expr {[get_property PERIOD [lindex $clocks 0]] * 1000.0}]
close $fh
puts "INFO: funcsim netlist ([get_property TOP [current_design]]) -> $netlist"
