# Area estimate of the black-box RAMs of the `synthesis-estsram` flow. The
# formula, its constants and where they come from are hw/syn/yosys/sram_cost.py's;
# ci/test_sram_cost.py holds the two together.

set SRAM_BIT_AREA  0.1   ; # um^2 per bit, single port
set SRAM_OH_AREA   100.0 ; # um^2 overhead per macro (decoders, sense amps)
set SRAM_PORT_AREA 0.9   ; # area each port past the first adds, over the single-port macro

# One RAM of `depth` words of `width` bits with `ports` address ports.
proc sram_macro_area {width depth ports} {
  global SRAM_BIT_AREA SRAM_OH_AREA SRAM_PORT_AREA
  set extra [expr {$ports > 1 ? $ports - 1 : 0}]
  return [expr {($width * $depth * $SRAM_BIT_AREA + $SRAM_OH_AREA) * (1.0 + $SRAM_PORT_AREA * $extra)}]
}

# How many of a RAM's address ports (`addr_ports`) are among its pins. A bus is
# one pin per bit, named with its index.
proc sram_port_count {pins addr_ports} {
  set ports 0
  foreach p $addr_ports {
    if {[lsearch -regexp $pins "^${p}(\\\[|\$)"] >= 0} { incr ports }
  }
  return $ports
}
