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

# run_sta.tcl — OpenSTA 2.7.0 compatible (no update_timing, no report_clocks)

# ---- env ----
proc getenv {name {default ""}} {
  if {[info exists ::env($name)] && $::env($name) ne ""} { return $::env($name) }
  return $default
}
proc ensure_file {path msg} { if {![file exists $path]} { puts stderr "FATAL: $msg ($path)"; exit 1 } }
proc has_cmd {name} { expr {[llength [info commands $name]] > 0} }

set TOP      [getenv TOP]
set NETLIST  [getenv NETLIST]
set LIB_TGT  [getenv LIB_TGT]
set LIB_ROOT [getenv LIB_ROOT]
set SDC_FILE [getenv SDC_FILE]
set RPT_DIR  [getenv RPT_DIR "."]
set SAIF_FILE [getenv SAIF_FILE]
# The SAIF scope defaults to the top module: gate-saif and normalize-saif root
# their SAIF there, and read_saif without -scope matches no instance.
set SAIF_INST [getenv SAIF_INST [getenv TOP]]

if {$TOP eq ""}     { puts stderr "FATAL: env TOP is required"; exit 1 }
if {$NETLIST eq ""} { puts stderr "FATAL: env NETLIST is required"; exit 1 }
# NETLIST may list several files: sta_split.py adds the interface logic of the
# units a level instantiates.
foreach f $NETLIST { ensure_file $f "NETLIST not found" }

file mkdir $RPT_DIR

# ---- liberty ----
if {$LIB_ROOT ne "" && [file isdirectory $LIB_ROOT]} {
  foreach lib [split [exec bash -lc "shopt -s nullglob globstar; printf '%s\n' $LIB_ROOT/**/*.lib | sort -u"] "\n"] {
    if {$lib ne ""} { puts "read_liberty $lib"; read_liberty $lib }
  }
}
if {$LIB_TGT ne "" && [file exists $LIB_TGT]} {
  puts "read_liberty $LIB_TGT"
  read_liberty $LIB_TGT
}

# SDC values are expressed in ns regardless of the selected Liberty time unit.
set_cmd_units -time ns -capacitance fF -voltage V -current mA -resistance kOhm -power mW -distance um

# ---- netlist ----
foreach f $NETLIST {
  puts "read_verilog $f"
  read_verilog $f
}
puts "link_design $TOP"
if {[catch {link_design $TOP} err]} { puts stderr "FATAL: link_design $TOP: $err"; exit 1 }

# ---- SDC ----
if {$SDC_FILE ne "" && [file exists $SDC_FILE]} {
  # A unit of a split STA (sta_split.py) takes the clocks but no I/O delays.
  set ::sdc_unit [getenv STA_UNIT 0]
  puts "read_sdc $SDC_FILE"
  read_sdc $SDC_FILE
}

# sta_split.py: the slews a child unit's own run measured on the pins of its
# interface logic whose drivers the model left out. OpenSTA carries the worst
# slew over all of a cell's inputs to its output, so a side input's slew moves
# the delay of the path through the cell's other pins.
set SLEW_ANNOTATE [getenv SLEW_ANNOTATE]
if {$SLEW_ANNOTATE ne ""} {
  set fh [open $SLEW_ANNOTATE r]
  while {[gets $fh line] >= 0} {
    lassign $line name rise fall
    set p [get_pins -quiet [list $name]]
    if {$p eq ""} { puts stderr "FATAL: SLEW_ANNOTATE: no pin $name"; exit 1 }
    set_assigned_transition -rise -max $rise $p
    set_assigned_transition -fall -max $fall $p
  }
  close $fh
}

# IMPORTANT: do NOT propagate virtual clocks
# If you use set_propagated_clock, restrict to real on-chip clocks, e.g.:
# set_propagated_clock [get_clocks core_clk]

# ---- timing reports (no 'update_timing' needed) ----
report_units
set clks [get_clocks *]
if {[llength $clks] > 0} { report_clock_properties $clks } else { puts "No clocks defined." }

# -digits 4, not the default 2: ABC maps to the target period and stops, so the
# design closes with picoseconds of margin (0.032 ns on a 1.25 ns period is
# typical). At 2 digits that rounds to 0.00 and "met with margin" becomes
# indistinguishable from "missed by 4 ps" -- which is the whole signal, since
# Fmax is derived from this slack.
report_wns -digits 4
report_tns -digits 4
report_wns -digits 4 > [file join $RPT_DIR "wns.rpt"]
report_tns -digits 4 > [file join $RPT_DIR "tns.rpt"]

# report_wns is worst NEGATIVE slack: it clamps at 0, so a design that closes
# reports 0 no matter how much margin it has, and an Fmax derived from it is
# just the target clock read back. report_worst_slack is signed, so it is what
# says how fast the netlist can actually go.
report_worst_slack -digits 4
# With other clocks (EXTRA_CLOCKS, <port>=<MHz>), worst_slack.rpt is the
# target clock's -- every path group but theirs -- and aux_slack.rpt theirs:
# they run at the fixed period of the interface they drive, so their margin is
# not the design's Fmax.
set aux_clocks {}
foreach c [getenv EXTRA_CLOCKS] { lappend aux_clocks [lindex [split $c "="] 0] }
proc worst_of {groups} {
  set worst ""
  foreach g $groups {
    foreach pe [find_timing_paths -path_delay max -group_path_count 1 -path_group $g] {
      set s [get_property $pe slack]
      if {$s ne "" && ($worst eq "" || $s < $worst)} { set worst $s }
    }
  }
  return $worst
}
if {[llength $aux_clocks] > 0} {
  set main_groups {}
  foreach clk [get_clocks *] {
    set n [get_name $clk]
    if {[lsearch -exact $aux_clocks $n] < 0} { lappend main_groups $n }
  }
  foreach {file groups} [list worst_slack.rpt $main_groups aux_slack.rpt $aux_clocks] {
    set s [worst_of $groups]
    set fh [open [file join $RPT_DIR $file] w]
    if {$s ne ""} { puts $fh [format "worst slack max %.4f" $s] }
    close $fh
    puts "$file: [join $groups { }]: $s"
  }
} else {
  report_worst_slack -digits 4 > [file join $RPT_DIR "worst_slack.rpt"]
}

# Keep report_checks options conservative for 2.7.0 compatibility
report_checks -path_delay max -digits 3 -format full_clock_expanded
report_checks -path_delay min -digits 3 -format full_clock_expanded
report_checks -path_delay max -digits 3 -format full_clock_expanded > [file join $RPT_DIR "setup.rpt"]
report_checks -path_delay min -digits 3 -format full_clock_expanded > [file join $RPT_DIR "hold.rpt"]

# A requested SAIF must be annotated; vectorless power is used only when none is requested.
if {$SAIF_FILE ne "" && [file exists $SAIF_FILE]} {
  if {![has_cmd read_saif]} {
    puts stderr "FATAL: this OpenSTA build has no read_saif command"
    exit 1
  }
  if {$SAIF_INST ne ""} {
    puts "read_saif -scope $SAIF_INST $SAIF_FILE"
    read_saif -scope $SAIF_INST $SAIF_FILE
  } else {
    puts "read_saif $SAIF_FILE"
    read_saif $SAIF_FILE
  }
} elseif {$SAIF_FILE ne ""} {
  puts stderr "FATAL: SAIF_FILE not found: $SAIF_FILE"
  exit 1
} elseif {[getenv POWER_ACTIVITY] ne ""} {
  # A fixed toggle rate on every pin. OpenSTA's default (0.1 at the inputs,
  # propagated) compounds through deep logic -- 53 transitions per cycle out of
  # a 16-bit multiplier -- and, under sta_split.py, would depend on where the
  # units' boundaries fall; a fixed rate does not.
  set_power_activity -global -activity [getenv POWER_ACTIVITY] -duty 0.5
  puts "INFO: SAIF_FILE not provided; power is vectorless, [getenv POWER_ACTIVITY] toggles per cycle on every pin."
} else {
  puts "INFO: SAIF_FILE not provided; power is vectorless/default."
}

if {$SAIF_FILE ne ""} {
  if {![has_cmd report_activity_annotation]} {
    puts stderr "FATAL: this OpenSTA build cannot report SAIF annotation coverage"
    exit 1
  }
  report_activity_annotation -report_annotated > [file join $RPT_DIR "saif_annotated.rpt"]
  report_activity_annotation -report_unannotated > [file join $RPT_DIR "saif_unannotated.rpt"]
}

# ---- power reports (always) ----
if {[has_cmd report_power]} {
  report_power > [file join $RPT_DIR "power.rpt"]
  catch { report_power -hier > [file join $RPT_DIR "power_hier.rpt"] }
} else {
  puts "WARNING: 'report_power' not available in this STA build."
}

# sta_split.py: each violated endpoint and its slack, so the design's TNS
# counts an endpoint timed at two levels once, at its worse slack.
set SLEW_PINS [getenv SLEW_PINS]
if {$SLEW_PINS ne ""} {
  set in [open $SLEW_PINS r]
  set fh [open [getenv SLEW_OUT] w]
  while {[gets $in name] >= 0} {
    set p [get_pins -quiet [list $name]]
    if {$p eq ""} { puts stderr "FATAL: SLEW_PINS: no pin $name"; exit 1 }
    puts $fh [list $name [get_property $p slew_max_rise] [get_property $p slew_max_fall]]
  }
  close $in
  close $fh
}

set ENDPOINTS_OUT [getenv ENDPOINTS_OUT]
if {$ENDPOINTS_OUT ne ""} {
  set fh [open $ENDPOINTS_OUT w]
  foreach p [sta::endpoints] {
    set s [get_property $p slack_max]
    if {$s ne "INF" && $s ne "Inf" && $s < 0} { puts $fh "[get_full_name $p] $s" }
  }
  close $fh
}

# sta_split.py: the power of this level's own cells, not of the interface
# logic of the units it instantiates, which their own runs count.
set OWN_POWER [getenv OWN_POWER]
if {$OWN_POWER ne ""} {
  set sum {0.0 0.0 0.0 0.0}
  foreach c [get_cells *] {
    if {[get_property $c is_hierarchical]} continue
    set sum [lmap a $sum b [sta::instance_power $c [sta::cmd_scene]] {expr {$a + $b}}]
  }
  set fh [open $OWN_POWER w]
  puts $fh $sum
  close $fh
}

puts "STA done."

# exit the application
exit
