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

# Out-of-context synthesis of one replicated module, for xilinx_ooc_link.tcl to
# read into every instance of it.
#
#   vivado -mode batch -source xilinx_ooc_synth.tcl -tclargs \
#     <top> <part> <vcs_file> <out.edf> [<inner tops>]
#
# <top> is the module's plain-port wrapper and <vcs_file> its list, both from
# ooc_wrap.py. <inner tops> are the wrappers of the modules it instantiates
# that stay black boxes here, linked in after it; any other black box left in
# the netlist fails the run. OOC_SYNTH_ARGS adds synth_design options, so the
# module is synthesized as its parent is; SYNTH_MAX_THREADS caps its threads
# (default 4). The floating-point cores are generated for <part> beside
# <out.edf> and synthesized with the module. Every module of the netlist but
# <top> is renamed <top>_<name>, so none collides with a module of the parent
# it is read into. The netlist is EDIF: a synthesis run's in-memory project
# cannot read a checkpoint into a cell (read_checkpoint -cell), only a netlist
# (update_design -from_file).

if { $::argc < 4 || $::argc > 5 } {
    puts "ERROR: Usage: $::argv0 <module> <part> <vcs_file> <out.edf> \[<inner modules>\]"
    exit 1
}
lassign $::argv ooc_top ooc_part ooc_vcs ooc_edf ooc_inner

set tool_dir [file dirname [file normalize [info script]]]
set t0 [clock seconds]

set ooc_ip_dir [file join [file dirname [file normalize $ooc_edf]] ip_${ooc_top}]
set argv [list $ooc_ip_dir $ooc_part]
set argc 2
source ${tool_dir}/xilinx_ip_gen.tcl

source ${tool_dir}/parse_vcs_list.tcl
lassign [parse_vcs_list $ooc_vcs] ooc_sources ooc_includes ooc_defines

create_project -in_memory -part $ooc_part
add_files -norecurse $ooc_sources
foreach xci [glob -nocomplain ${ooc_ip_dir}/*/*.xci] {
    read_ip $xci
}
if {[llength [get_files -quiet *.xci]] > 0} {
    set_property generate_synth_checkpoint false [get_files *.xci]
    generate_target all [get_files *.xci]
}
set_property include_dirs   $ooc_includes [current_fileset]
set_property verilog_define $ooc_defines  [current_fileset]

set ooc_threads 4
if {[info exists ::env(SYNTH_MAX_THREADS)]} { set ooc_threads $::env(SYNTH_MAX_THREADS) }
set_param general.maxThreads $ooc_threads

set ooc_args {}
if {[info exists ::env(OOC_SYNTH_ARGS)]} { set ooc_args $::env(OOC_SYNTH_ARGS) }
synth_design -top $ooc_top -part $ooc_part -mode out_of_context {*}$ooc_args

# Black boxes the build asks for (BLACKBOX, e.g. a DUT's) stay black boxes in
# the module too.
set ooc_allowed $ooc_inner
if {[info exists ::env(BLACKBOX)]} { lappend ooc_allowed {*}$::env(BLACKBOX) }
set ooc_left {}
foreach c [get_cells -quiet -hierarchical -filter {IS_BLACKBOX}] {
    set ref [get_property REF_NAME $c]
    if {[lsearch -exact $ooc_allowed $ref] < 0} { lappend ooc_left "[get_property NAME $c] ($ref)" }
}
if {[llength $ooc_left] > 0} {
    puts "ERROR: \[OOC\] $ooc_top keeps [llength $ooc_left] unexpected black box(es): [join $ooc_left {, }]"
    exit 1
}

rename_ref -prefix_all ${ooc_top}_

write_edif -force $ooc_edf
report_utilization -file [file rootname $ooc_edf]_util.rpt
puts "INFO: \[OOC\] $ooc_top synthesized in [expr {[clock seconds] - $t0}] s -> $ooc_edf"
