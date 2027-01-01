# Copyright © 2019-2026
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

# Links the out-of-context netlists of replicated modules into the open design:
# each pair is "<module>=<netlist>", outermost module first, and every
# black-box instance of <module> (ooc_wrap.py's plain-port wrapper) reads
# <netlist>. A module's netlist can hold black boxes of a later module, which
# the later pair then fills.
#
# Sourced by a synthesis run's post-synthesis hook with OOC_DIR set, it links
# every module of OOC_DIR, then writes the run's checkpoint and utilization
# report again: the run wrote them, with the black boxes, before the hook.

proc ooc_link {pairs} {
    foreach pair $pairs {
        lassign [split $pair "="] module netlist
        if {![file exists $netlist]} {
            error "\[OOC\] no netlist for $module: $netlist"
        }
        # By instance name, which ooc_wrap.py gives the module's name: a
        # synthesis run renames and uniquifies the modules before the hook.
        # Names, not objects: update_design invalidates the design's objects.
        set names {}
        foreach c [get_cells -quiet -hierarchical -filter "IS_BLACKBOX && NAME =~ */$module"] {
            lappend names [get_property NAME $c]
        }
        if {[llength $names] == 0} {
            error "\[OOC\] no black-box cell of $module to link $netlist into"
        }
        # One call reads the netlist once for every instance.
        set t0 [clock seconds]
        update_design -cells [get_cells $names] -from_file $netlist
        puts "INFO: \[OOC\] $module: [llength $names] cell(s) linked in [expr {[clock seconds] - $t0}] s from $netlist"
    }
}

proc ooc_read {path} {
    set fh [open $path r]
    set text [string trim [read $fh]]
    close $fh
    return $text
}

# The background build of the netlists (xilinx_ooc_build.sh --background)
# writes its pid to build.pid and, when it ends, its exit status to build.rc;
# the link waits for the status. A build that died without one, or that runs
# past OOC_WAIT_MAX_S (default 4 h), fails the link.
proc ooc_wait {dir} {
    set done $dir/build.rc
    set max 14400
    if {[info exists ::env(OOC_WAIT_MAX_S)]} { set max $::env(OOC_WAIT_MAX_S) }
    set t0 [clock seconds]
    while {![file exists $done]} {
        if {![file exists $dir/build.pid]} {
            error "\[OOC\] no out-of-context build was started: no $dir/build.pid"
        }
        if {[catch {exec kill -0 [ooc_read $dir/build.pid]}] && ![file exists $done]} {
            error "\[OOC\] the out-of-context build died without a status: see $dir/build.log"
        }
        if {[clock seconds] - $t0 > $max} {
            error "\[OOC\] the out-of-context build still runs after $max s (OOC_WAIT_MAX_S): see $dir/build.log"
        }
        after 10000
    }
    set rc [ooc_read $done]
    if {$rc ne "0"} {
        error "\[OOC\] out-of-context synthesis failed (status $rc): see $dir/build.log"
    }
    puts "INFO: \[OOC\] waited [expr {[clock seconds] - $t0}] s for the out-of-context netlists"
}

# The synthesis run's own outputs, in its directory: one checkpoint and its
# utilization report.
proc ooc_rewrite_run_outputs {} {
    set dcps [glob -nocomplain *.dcp]
    if {[llength $dcps] != 1} {
        error "\[OOC\] expected the synthesis run's one checkpoint in [pwd], found: $dcps"
    }
    write_checkpoint -force -noxdef [lindex $dcps 0]
    foreach rpt [glob -nocomplain *_utilization_synth.rpt] {
        report_utilization -file $rpt -pb [file rootname $rpt].pb
    }
}

# OOC_DIR: ooc_wrap.py's directory, whose units.txt names the modules and
# where xilinx_ooc_build.sh leaves each one's netlist and its exit status
# (build.rc).
if {[info exists ::env(OOC_DIR)] && [string trim $::env(OOC_DIR)] ne ""} {
    set ooc_dir $::env(OOC_DIR)
    set ooc_units [ooc_read $ooc_dir/units.txt]
    if {$ooc_units ne ""} {
        ooc_wait $ooc_dir
        set pairs {}
        foreach u $ooc_units { lappend pairs ${u}__ooc=$ooc_dir/$u.edf }
        ooc_link $pairs
        ooc_rewrite_run_outputs
    }
}
