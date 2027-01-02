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

if { $::argc != 4 } {
    puts "ERROR: Program \"$::argv0\" requires 4 arguments!\n"
    puts "Usage: $::argv0 <xoname> <krnl_name> <vcs_file> <build_dir>\n"
    exit 1
}

# <vcs_file> is what the kernel is packaged from: with out-of-context modules,
# the sources with those modules black boxes (ooc_wrap.py).
set xoname    [lindex $::argv 0]
set krnl_name [lindex $::argv 1]
set vcs_file  [lindex $::argv 2]
set build_dir [lindex $::argv 3]

set tool_dir $::env(TOOL_DIR)
set script_dir [ file dirname [ file normalize [ info script ] ] ]

if {[file exists "${xoname}"]} {
    file delete -force "${xoname}"
}

set argv [list ${build_dir}/ip]
set argc 1
source ${tool_dir}/xilinx_ip_gen.tcl

# The module interface check runs beside v++ (interface_check.tcl), not here:
# it elaborates the whole kernel for minutes that packaging need not wait for.

set argv [list ${krnl_name} ${vcs_file} ${build_dir}]
set argc 3
source ${script_dir}/package_kernel.tcl

# User-managed control protocol: the AFU is a CP-driven.
package_xo -xo_path ${xoname} -kernel_name ${krnl_name} -ctrl_protocol user_managed -ip_directory "${build_dir}/xo/packaged_kernel"