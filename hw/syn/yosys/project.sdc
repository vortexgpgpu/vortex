set clk_names [list \
  clk clock clk_i clock_i clk_in clock_in \
]

set reset_names [list \
  rst rst_i rst_in rst_n_i rst_ni rst_n_in \
  reset reset_i reset_in reset_n_i reset_ni reset_n_in \
]

# sta_split.py times each kept unit of a hierarchical netlist on its own
# (sdc_unit 1): the same clocks on the unit's own ports, but no I/O delays, since
# a path through a unit's port is timed one level up, through the unit's timing
# model; a unit with no clock port, or without an extra clock's port, is timed
# without that clock.
if {![info exists sdc_unit]} { set sdc_unit 0 }

set clk_port ""
foreach n $clk_names {
  set p [get_ports -quiet $n]
  if {$p ne "" && [llength $p] > 0} {
    set clk_port $p
    set clk_port_name $n
    break
  }
}

if {$clk_port eq "" && $sdc_unit} {
  puts "INFO: No clock port on this unit; clk is virtual"
  create_clock -name clk -period $target_period
} elseif {$clk_port eq ""} {
  puts "ERROR: No clock port found. Tried: $clk_names"
  exit 1
} else {
  puts "INFO: Using clock port: $clk_port_name"
  create_clock -name clk -period $target_period $clk_port
}
set_clock_uncertainty $target_uncertainty [get_clocks clk]

# Clock gating (VX_CFG_CLOCK_GATING_ENABLE): a gate's enable settles before the
# clock edge it passes and holds past the falling edge that closes it.
set_clock_gating_check -setup 0 -hold 0

# Virtual Clock (for I/O)
create_clock -name ext_clk -period $target_period

# The design's other clocks ({port period_ns ...}, from EXTRA_CLOCKS through
# run_synth.sh), each at the fixed period of the interface it drives and
# unrelated to clk and to each other: the design crosses between them through
# its own synchronizers. The I/O delays below stay on ext_clk, in clk's group,
# so a port another clock drives or samples is not timed against it.
if {![info exists extra_clocks]} { set extra_clocks {} }
set extra_ports {}
set clock_groups [list -group [list clk ext_clk]]
foreach {name period} $extra_clocks {
  set p [get_ports -quiet $name]
  if {($p eq "" || [llength $p] == 0) && $sdc_unit} { continue }
  if {$p eq "" || [llength $p] == 0} {
    puts "ERROR: extra clock port '$name' not found"
    exit 1
  }
  create_clock -name $name -period $period $p
  set_clock_uncertainty [expr {$period * $target_uncertainty / $target_period}] [get_clocks $name]
  lappend extra_ports $p
  lappend clock_groups -group [list $name]
  puts "INFO: Using clock port: $name (period $period ns, asynchronous to clk)"
}
if {[llength $extra_ports] > 0} {
  set_clock_groups -asynchronous {*}$clock_groups
}

# I/O Delays — apply to non-clock inputs only (OpenSTA lacks
# remove_from_collection, so filter via TCL).
set in_ports {}
foreach p [all_inputs] {
  if {$p ne $clk_port && [lsearch -exact $extra_ports $p] < 0} { lappend in_ports $p }
}
if {!$sdc_unit} {
  set_input_delay  $target_io_delay -clock ext_clk $in_ports
  set_output_delay $target_io_delay -clock ext_clk [all_outputs]
}

# Prevent synthesis from trying to buffer the global reset tree
set rst_ports [get_ports -quiet $reset_names]
if {$rst_ports ne "" && [llength $rst_ports] > 0} {
  puts "INFO: Found reset ports: $rst_ports"
  set_ideal_network $rst_ports
} else {
  puts "WARNING: No reset ports found matching your list."
}