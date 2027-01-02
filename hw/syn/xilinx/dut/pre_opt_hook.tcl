set tool_dir $::env(TOOL_DIR)
source ${tool_dir}/xilinx_slr_pblocks.tcl

# A DUT with black boxes (the catalog's <dut>_BLACKBOX, e.g. gpu_shell) is
# implemented around them: their contents are measured by their own builds, so
# an undefined cell is expected here, not an error (INBB-3 stops opt_design).
if {[info exists ::env(BLACKBOX)] && [string trim $::env(BLACKBOX)] ne ""} {
  puts "Black boxes: $::env(BLACKBOX)"
  set_property SEVERITY {Warning} [get_drc_checks INBB-3]
}
