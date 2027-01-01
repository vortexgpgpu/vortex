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

# The module interface check (xilinx_elab_check.tcl) of the whole kernel, run
# beside v++ (hw/scripts/run_gated.sh), which it fails:
#
#   vivado -mode batch -source interface_check.tcl -tclargs \
#     <krnl_name> <vcs_file> <build_dir>
#
# <build_dir>/ip holds the IP gen_xo.tcl generated, which the check reads as
# black-box stubs.

if { $::argc != 3 } {
    puts "ERROR: Usage: $::argv0 <krnl_name> <vcs_file> <build_dir>"
    exit 1
}
lassign $::argv krnl_name vcs_file build_dir
set tool_dir $::env(TOOL_DIR)
source ${tool_dir}/xilinx_elab_check.tcl
