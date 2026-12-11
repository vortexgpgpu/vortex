# Runs on impl_1 immediately before opt_design.

report_utilization -file hier_utilization.rpt -hierarchical -hierarchical_percentages

# Implementation thread cap; unset, the tools pick their own thread count.
if { [info exists ::env(IMPL_MAX_THREADS)] } {
  set_param general.maxThreads $::env(IMPL_MAX_THREADS)
  puts "INFO: \[KRIA\] implementation threads capped at $::env(IMPL_MAX_THREADS)"
}

# A module that preprocesses to an empty body (e.g. VX_sfu_shared in a core
# with no shared SFU units) elaborates to a black box with no output pins.
# Synthesis of a standalone top deletes such cells in its final netlist
# cleanup; inside a block-design module reference they survive and fail
# opt_design's DRC INBB-3. They drive nothing, so removing them is exact.
set n 0
foreach c [get_cells -quiet -hierarchical -filter {IS_BLACKBOX}] {
  if {[llength [get_pins -quiet -of_objects $c -filter {DIRECTION == OUT}]] == 0} {
    puts "INFO: \[KRIA\] removing output-less black box [get_property REF_NAME $c] $c"
    remove_cell $c
    incr n
  }
}
puts "INFO: \[KRIA\] removed $n output-less black box cell(s)"
