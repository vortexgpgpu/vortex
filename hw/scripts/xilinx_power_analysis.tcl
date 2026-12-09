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
# xilinx_power_analysis.tcl — Shared SAIF-annotated power analysis
#
# Used by both the DUT standalone flow and the XRT Vitis flow.
# Run via "make power SAIF_FILE=<path>" after a successful build.
#
# Required environment variable:
#   SAIF_FILE       Path to the SAIF produced by rtlsim/xrtsim with SAIF=1
#                   (verilator --trace-saif)
#
# Checkpoint resolution (first match wins):
#   DCP_FILE        Explicit path to the post-implementation checkpoint.
#   BUILD_DIR       Vitis build root — script searches for the routed DCP under
#                   <BUILD_DIR>/_x/link/vivado/vpl/prj/prj.runs/impl_1/.
#   (fallback)      post_impl.dcp in the current working directory (DUT flow).
#
# Optional environment variables:
#   SAIF_INST       Instance path prefix to strip from SAIF signal names so they
#                   match the synthesized netlist hierarchy.  E.g.:
#                     DUT flow: TOP.rtlsim_shim.vortex
#                     XRT flow: TOP.vortex_afu_shim.vortex_afu
#                   Dots are read as the SAIF's hierarchy divider ("/" in a
#                   Verilator SAIF), which read_saif -strip_path requires.
#                   Leave unset if the SAIF root scope already matches.
#                   If left unset, the script will attempt to auto-detect this.
#   OUT_DIR         Directory for output reports.
#                   Defaults to <BUILD_DIR>/bin if BUILD_DIR is set,
#                   otherwise the current working directory.
#   SAIF_MIN_MATCH  Percentage of the design nets the SAIF must match
#                   (default 0.1, which an RTL SAIF clears and a wrong
#                   SAIF_INST does not). The script fails below it.
#
# Outputs:
#   power_vectorless.rpt   Baseline vectorless estimate (12.5% toggle rate)
#   power_saif.rpt         SAIF-annotated estimate
#   read_saif_mismatch.rpt Mismatched nets log for debugging SAIF_INST alignment
# -----------------------------------------------------------------------------

# ---- Resolve checkpoint -----------------------------------------------------

set checkpoint ""

if {[info exists ::env(DCP_FILE)] && $::env(DCP_FILE) ne ""} {
  set checkpoint $::env(DCP_FILE)
} elseif {[info exists ::env(BUILD_DIR)] && $::env(BUILD_DIR) ne ""} {
  set impl_dir "$::env(BUILD_DIR)/_x/link/vivado/vpl/prj/prj.runs/impl_1"
  set candidates [glob -nocomplain "$impl_dir/*.dcp"]
  if {[llength $candidates] == 0} {
    puts "ERROR: No implementation checkpoint found under: $impl_dir"
    puts "       Run 'make all TARGET=hw' before running 'make power'."
    exit 1
  }
  # Prefer the routed checkpoint if multiple exist.
  set routed [lsearch -inline $candidates "*routed*"]
  set checkpoint [expr {$routed ne "" ? $routed : [lindex $candidates 0]}]
} else {
  set checkpoint "post_impl.dcp"
}

if {![file exists $checkpoint]} {
  puts "ERROR: Checkpoint not found: $checkpoint"
  puts "       Run 'make build' (DUT) or 'make all TARGET=hw' (XRT) first."
  exit 1
}

# ---- Resolve SAIF file -------------------------------------------------------

if {![info exists ::env(SAIF_FILE)] || $::env(SAIF_FILE) eq ""} {
  puts "ERROR: SAIF_FILE environment variable is not set."
  puts "       Usage: make power SAIF_FILE=<path/to/trace.saif>"
  exit 1
}
set saif_file $::env(SAIF_FILE)
if {![file exists $saif_file]} {
  puts "ERROR: SAIF file not found: $saif_file"
  exit 1
}

set strip_path ""
if {[info exists ::env(SAIF_INST)] && $::env(SAIF_INST) ne ""} {
  set strip_path $::env(SAIF_INST)
}

# ---- Resolve output directory -----------------------------------------------

if {[info exists ::env(OUT_DIR)] && $::env(OUT_DIR) ne ""} {
  set out_dir $::env(OUT_DIR)
} elseif {[info exists ::env(BUILD_DIR)] && $::env(BUILD_DIR) ne ""} {
  set out_dir "$::env(BUILD_DIR)/bin"
} else {
  set out_dir "."
}
file mkdir $out_dir

# ---- SAIF header ------------------------------------------------------------
# read_saif requires the header entries DESIGN, DATE or VENDOR, and VERSION,
# which Verilator's --trace-saif does not write ("unexpected PROGRAM_NAME,
# expecting DESIGN"). Read a copy with the header saif_filter.py --netlist
# writes; the body is copied unchanged.

set fp [open $saif_file r]
set header {}
while {[gets $fp line] >= 0} {
  lappend header $line
  if {[regexp {^\s*\(INSTANCE\s} $line] || [llength $header] > 64} { break }
}
if {[lsearch -regexp $header {^\s*\(DESIGN\s}] < 0} {
  set fixed $out_dir/[file rootname [file tail $saif_file]]_vivado.saif
  set out [open $fixed w]
  puts $out "(SAIFILE\n(SAIFVERSION \"2.0\")\n(DIRECTION \"backward\")\n(DESIGN )"
  puts $out "(DATE \"[clock format [clock seconds]]\")\n(VENDOR \"Verilator\")"
  puts $out "(PROGRAM_NAME \"Verilator\")\n(VERSION \"5\")"
  foreach line $header {
    if {![regexp {^\s*(//|\((SAIFILE|SAIFVERSION|DIRECTION|DATE|VENDOR|PROGRAM_NAME|VERSION)\M)} $line]} {
      puts $out $line
    }
  }
  fconfigure $fp -translation binary
  fconfigure $out -translation binary
  fcopy $fp $out
  close $out
  puts "INFO: $saif_file has no DESIGN entry; reading $fixed, a copy with the header read_saif expects"
  set saif_file $fixed
}
close $fp

# read_saif -strip_path takes the SAIF's own hierarchy divider.
set divider [lsearch -inline -regexp $header {^\s*\(DIVIDER\s}]
if {[regexp {\(DIVIDER\s+(\S)\s*\)} $divider -> div] && $div ne "." &&
    [string first "." $strip_path] >= 0 && [string first $div $strip_path] < 0} {
  set strip_path [string map [list . $div] $strip_path]
  puts "INFO: SAIF_INST in the SAIF's divider: $strip_path"
}

# ---- Open the post-implementation checkpoint --------------------------------

puts "INFO: Opening checkpoint: $checkpoint"
open_checkpoint $checkpoint

# ---- Auto-detect SAIF Instance Path -----------------------------------------
# If SAIF_INST wasn't explicitly provided, parse the SAIF file to find the
# hierarchical path leading to the current Vivado top-level module.

if {$strip_path eq ""} {
  puts "INFO: SAIF_INST not provided. Auto-detecting SAIF path prefix..."

  set synth_top [string tolower [get_property TOP [current_design]]]
  set current_path_list {}
  set fp [open $saif_file r]

  while {[gets $fp line] >= 0} {
    if {[regexp {\(SCOPE\s+\(INSTANCE\s+([^\s\)]+)} $line match inst_name]} {
      lappend current_path_list $inst_name
      # Check if the SAIF instance name matches Vivado's top module
      if {[string tolower $inst_name] eq $synth_top} {
        set strip_path [join $current_path_list "."]
        puts "INFO: Auto-detected SAIF path prefix: $strip_path"
        break
      }
    } elseif {[regexp {\(UPSCOPE} $line]} {
      # Pop the stack if we exit a scope before finding our module
      if {[llength $current_path_list] > 0} {
        set current_path_list [lreplace $current_path_list end end]
      }
    }
  }
  close $fp

  if {$strip_path eq ""} {
    puts "WARNING: Could not auto-detect SAIF path prefix for top module '$synth_top'."
  }
}

# ---- Vectorless baseline ----------------------------------------------------
# Provides a reference so SAIF and vectorless results can be compared.

puts "INFO: Generating vectorless baseline power report..."
reset_switching_activity -all
set_switching_activity -default_toggle_rate 0.125 -default_static_probability 0.5
set_switching_activity -deassert_resets
report_power -file $out_dir/power_vectorless.rpt
puts "INFO: Vectorless report written to: $out_dir/power_vectorless.rpt"

# ---- SAIF-annotated power ---------------------------------------------------
# read_saif annotates toggle rates for every signal present in the SAIF file.
# Signals absent from the SAIF retain Vivado's default activity model.

puts "INFO: Reading SAIF: $saif_file"
reset_switching_activity -all
if {$strip_path ne ""} {
  puts "INFO: Stripping SAIF path prefix: $strip_path"
  read_saif -strip_path $strip_path -out_file $out_dir/read_saif_mismatch.rpt $saif_file
} else {
  read_saif -out_file $out_dir/read_saif_mismatch.rpt $saif_file
}
puts "INFO: SAIF mismatch report written to: $out_dir/read_saif_mismatch.rpt"

# Deassert resets to avoid inflating steady-state power from reset pulses.
set_switching_activity -deassert_resets

puts "INFO: Generating SAIF-annotated power report..."
report_power -file $out_dir/power_saif.rpt

set fh [open $out_dir/power_saif.rpt r]
set body [read $fh]
close $fh

# Coverage: the nets read_saif matched, as report_power counts them. A net it
# did not match keeps vectorless activity.
set nets_matched 0
set nets_total 0
if {[regexp {Design Nets Matched\s*\|[^|\n]*?(\d+)\s*/\s*(\d+)} $body -> nets_matched nets_total]} {
} elseif {![regexp {Design Nets Matched} $body]} {
  puts "ERROR: power_saif.rpt has no 'Design Nets Matched' line"
  exit 1
}
set match_pct [expr {$nets_total > 0 ? 100.0 * $nets_matched / $nets_total : 0.0}]
set coverage [format "SAIF coverage: %d of %d design nets matched (%.1f%%)" $nets_matched $nets_total $match_pct]

# Both SAIF sources (rtlsim, the Verilator netlist simulation) are zero-delay:
# they count settled per-cycle transitions, so glitch power is not included.
set fh [open $out_dir/power_saif.rpt w]
puts $fh "NOTE: activity from a zero-delay simulation (settled per-cycle toggles); glitch power is not included."
puts $fh "NOTE: $coverage"
puts -nonewline $fh $body
close $fh
puts "INFO: SAIF-annotated report written to: $out_dir/power_saif.rpt"
puts "INFO: $coverage"

set min_match 0.1
if {[info exists ::env(SAIF_MIN_MATCH)] && $::env(SAIF_MIN_MATCH) ne ""} {
  set min_match $::env(SAIF_MIN_MATCH)
}
if {$nets_matched == 0 || $match_pct < $min_match} {
  puts "ERROR: the SAIF matches [format %.1f $match_pct]% of the design nets (at least $min_match% required);"
  puts "       check SAIF_INST against the hierarchy in $saif_file and $out_dir/read_saif_mismatch.rpt"
  exit 1
}

# ---- Summary ----------------------------------------------------------------

puts ""
puts "Power analysis complete."
puts "  Vectorless baseline : $out_dir/power_vectorless.rpt"
puts "  SAIF-annotated      : $out_dir/power_saif.rpt"
puts ""
puts "Tip: diff the two reports to see which modules' activity differs most"
puts "     from the 12.5% vectorless assumption."