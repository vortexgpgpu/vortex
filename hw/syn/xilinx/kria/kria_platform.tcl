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
#
# Kria platform: the Zynq UltraScale+ PS with an AFU in the PL, as a block
# design, built to a bitstream and a fixed XSA. For the Vortex AFU
# (hw/rtl/afu/kria/vortex_afu.v, the defaults):
#
#   PS HPM0_FPD -> s_axi_ctrl                    (0xA000_0000, 64 KB)
#   m_axi_mem_<i> -> S_AXI_HP<i>_FPD             (device memory, SMMU-translated)
#   m_axi_disp    -> S_AXI_HP2_FPD               (scanout, raised DDR QoS)
#   m_axi_host    -> S_AXI_HPC0_FPD              (host memory, coherent)
#   pl_clk0 -> MMCM -> KERNEL_FREQ               (ap_clk, every AXI port)
#   dp_video_ref_clk -> vid_clk, dp_video_in_clk (pixel clock)
#   vid_* -> dp_live_video_in_*                  (DisplayPort live input)
#   {disp_interrupt, interrupt} -> pl_ps_irq0[1:0] (GIC SPI 90, 89)
#
# Another AFU (a Foldsim kernel, ...) names its module, control slave, masters
# and their PS ports, interrupts and whether it drives the live video:
#   AFU_MODULE   the AFU's module (a block-design module reference)
#   AFU_CTRL     its AXI4-Lite control slave, at 0xA000_0000 (64 KB)
#   AFU_MASTERS  "<master>:<port> ...", port one of HPC0 HPC1 HP0 HP1 HP2 HP3,
#                each port taking one master
#   AFU_IRQS     its interrupt outputs, in pl_ps_irq0 order (may be empty)
#   AFU_VIDEO    1: vid_clk, vid_rst_n and vid_* to the DisplayPort live input
#   APP_NAME     the outputs' name
#
# usage: vivado -mode batch -source kria_platform.tcl -tclargs <validate|impl> <sources.txt> <ip_dir>
# environment: TOOL_DIR, KRIA_PART, KRIA_BOARD, KRIA_BOARD_CONNECTIONS,
#   KERNEL_FREQ (MHz), AFU_MODULE, AFU_CTRL, AFU_MASTERS, AFU_IRQS, AFU_VIDEO,
#   APP_NAME, JOBS, [IMPL_STRATEGY], [IMPL_MAX_THREADS], [SYNTH_ARGS], [OPT_ARGS],
#   [PLACE_DIRECTIVE]
# For a design near the part's capacity: SYNTH_ARGS are added to synth_design
# (e.g. "-control_set_opt_threshold 16"), OPT_ARGS to opt_design (e.g.
# "-control_set_merge -merge_equivalent_drivers"), PLACE_DIRECTIVE is
# place_design's -directive (e.g. AltSpreadLogic_high).
# outputs (current directory): <APP_NAME>.xsa, <APP_NAME>.bit, reports/

if { $::argc != 3 } {
  error "usage: kria_platform.tcl <validate|impl> <sources.txt> <ip_dir>"
}
set step     [lindex $::argv 0]
set vcs_file [file normalize [lindex $::argv 1]]
set ip_dir   [file normalize [lindex $::argv 2]]
if {$step ni {validate impl}} {
  error "step must be validate or impl (got '$step')"
}

set src_dir    [file dirname [file normalize [info script]]]
set tool_dir   $::env(TOOL_DIR)
set part       $::env(KRIA_PART)
set board      $::env(KRIA_BOARD)
set board_conn $::env(KRIA_BOARD_CONNECTIONS)
set kfreq      $::env(KERNEL_FREQ)
set afu_module $::env(AFU_MODULE)
set afu_ctrl   $::env(AFU_CTRL)
set afu_irqs   $::env(AFU_IRQS)
set afu_video  $::env(AFU_VIDEO)
set app        $::env(APP_NAME)
set jobs       $::env(JOBS)

# The PS's AXI slave ports a PL master can use: <name> {<zynq_ultra_ps_e
# S_AXI_GP index> <interface> <clock pin>}.
set ps_ports {
  HPC0 {0 S_AXI_HPC0_FPD saxihpc0_fpd_aclk}
  HPC1 {1 S_AXI_HPC1_FPD saxihpc1_fpd_aclk}
  HP0  {2 S_AXI_HP0_FPD  saxihp0_fpd_aclk}
  HP1  {3 S_AXI_HP1_FPD  saxihp1_fpd_aclk}
  HP2  {4 S_AXI_HP2_FPD  saxihp2_fpd_aclk}
  HP3  {5 S_AXI_HP3_FPD  saxihp3_fpd_aclk}
}
# AFU_MASTERS: <master> -> <port>, one master per port. A one-master
# SmartConnect forwards every address to the port (below); the device
# addresses are IOVAs the SMMU translates, outside the PS segments.
set masters {}
set used_ports {}
foreach m $::env(AFU_MASTERS) {
  lassign [split $m :] bif port
  if {$bif eq "" || ![dict exists $ps_ports $port]} {
    error "AFU_MASTERS: '$m' is not <master>:<port> with a port of [dict keys $ps_ports]"
  }
  if {$port in $used_ports} {
    error "AFU_MASTERS: port $port takes one master ('$m')"
  }
  lappend masters $bif $port
  lappend used_ports $port
}
if {[llength $masters] == 0} {
  error "AFU_MASTERS names no master"
}

# The MMCM input. The PS derives it from the IOPLL by an integer divide, so it
# is exact; the MMCM then reaches KERNEL_FREQ, which pl_clk0 alone cannot
# (a 200 MHz request gives 187.5 MHz).
set pl0_mhz 100

file mkdir reports

create_project -force kria_vortex kria_vortex -part $part
set_property board_part $board [current_project]
if {$board_conn ne ""} {
  set_property board_connections $board_conn [current_project]
}

# AFU sources: the preprocessed list gen_sources.sh writes (the AFU top is a
# block-design module reference), plus the vendor floating-point cores the
# sources instantiate.
source $tool_dir/parse_vcs_list.tcl
set vlist [parse_vcs_list $vcs_file]
add_files -norecurse [lindex $vlist 0]
set_property include_dirs   [lindex $vlist 1] [current_fileset]
set_property verilog_define [lindex $vlist 2] [current_fileset]
# The headers in the include directories: a module reference elaborates only
# from files in the project ([filemgmt 56-591] otherwise), and a list that is
# not preprocessed (a Foldsim kernel's) still includes them.
foreach d [lindex $vlist 1] {
  foreach h [glob -nocomplain -directory $d *.vh *.svh] {
    if {[llength [get_files -quiet $h]] == 0} {
      add_files -norecurse $h
      set_property file_type {Verilog Header} [get_files $h]
    }
  }
}
set used_ips {}
foreach ip {xil_fma xil_fdiv xil_fsqrt xil_fmul xil_fadd} {
  foreach f [lindex $vlist 0] {
    set fh [open $f]; set txt [read $fh]; close $fh
    if {[regexp "\\m${ip}\\M" $txt]} { lappend used_ips $ip; break }
  }
}
foreach ip $used_ips {
  add_files -norecurse $ip_dir/$ip/$ip.xci
}
puts "INFO: \[KRIA\] vendor floating-point cores: [expr {[llength $used_ips] ? $used_ips : {none}}]"
update_compile_order -fileset sources_1

# ---------------------------------------------------------------------------
# Block design
# ---------------------------------------------------------------------------
create_bd_design kria_vortex

set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e ps]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} $ps
set ps_cfg [list \
  CONFIG.PSU__USE__M_AXI_GP0 {1} CONFIG.PSU__MAXIGP0__DATA_WIDTH {32} \
  CONFIG.PSU__USE__M_AXI_GP1 {0} CONFIG.PSU__USE__M_AXI_GP2 {0} \
  CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $pl0_mhz]
foreach port $used_ports {
  set gp [lindex [dict get $ps_ports $port] 0]
  lappend ps_cfg CONFIG.PSU__USE__S_AXI_GP$gp {1} CONFIG.PSU__SAXIGP${gp}__DATA_WIDTH {128}
}
if {$afu_video} {
  lappend ps_cfg CONFIG.PSU__USE__VIDEO {1}
}
if {[llength $afu_irqs] > 0} {
  lappend ps_cfg CONFIG.PSU__USE__IRQ0 {1}
}
set_property -dict $ps_cfg $ps

# HPC0 is the I/O-coherent port: the host master's transactions are snooped
# (the AFU marks them AxCACHE 1111, AxPROT 010).
#
# A Kria app inherits the PS configuration of the board's boot firmware: of
# the PS settings here only the AFI port widths reach the board (through the
# overlay); psu_init register settings such as DDR QoS never do. Scanout
# priority on HP2 (AFIFM4 RDQoS/WRQoS) is therefore set by the driver, not
# here.
if {"HPC0" in $used_ports} {
  set_property CONFIG.PSU__AFI0_COHERENCY {1} $ps
}

# Kernel clock and its reset.
set clk_wiz [create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz clk_wiz]
set_property -dict [list \
  CONFIG.PRIM_SOURCE {No_buffer} \
  CONFIG.CLKOUT1_REQUESTED_OUT_FREQ $kfreq \
  CONFIG.USE_RESET {true} CONFIG.RESET_TYPE {ACTIVE_LOW} \
  CONFIG.USE_LOCKED {true}] $clk_wiz
connect_bd_net [get_bd_pins ps/pl_clk0]    [get_bd_pins clk_wiz/clk_in1]
connect_bd_net [get_bd_pins ps/pl_resetn0] [get_bd_pins clk_wiz/resetn]

set rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst]
set kclk [get_bd_pins clk_wiz/clk_out1]
connect_bd_net $kclk [get_bd_pins rst/slowest_sync_clk]
connect_bd_net [get_bd_pins ps/pl_resetn0] [get_bd_pins rst/ext_reset_in]
connect_bd_net [get_bd_pins clk_wiz/locked] [get_bd_pins rst/dcm_locked]

# The AFU.
set afu [create_bd_cell -type module -reference $afu_module afu]
set busifs [list $afu_ctrl]
foreach {bif port} $masters { lappend busifs $bif }
set_property CONFIG.ASSOCIATED_BUSIF [join $busifs :] [get_bd_pins afu/ap_clk]

# The PS ports take their memory attributes from the AFU: every master must
# have come out of interface inference with its AxCACHE and AxPROT.
foreach bif [lsearch -all -inline $busifs m_axi_*] {
  set intf [get_bd_intf_pins afu/$bif]
  foreach attr {HAS_CACHE HAS_PROT} {
    if {[get_property CONFIG.$attr $intf] != 1} {
      error "\[KRIA\] afu/$bif has no [string range $attr 4 end] signals; the PS port would see default attributes"
    }
  }
}

connect_bd_net $kclk [get_bd_pins afu/ap_clk]
connect_bd_net [get_bd_pins rst/peripheral_aresetn] [get_bd_pins afu/ap_rst_n]

# Pixel clock: the PS video PLL, programmed per display mode by Linux.
if {$afu_video} {
  set vrst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset vrst]
  set vclk [get_bd_pins ps/dp_video_ref_clk]
  connect_bd_net $vclk [get_bd_pins ps/dp_video_in_clk]
  connect_bd_net $vclk [get_bd_pins vrst/slowest_sync_clk]
  connect_bd_net [get_bd_pins ps/pl_resetn0] [get_bd_pins vrst/ext_reset_in]
  connect_bd_net $vclk [get_bd_pins afu/vid_clk]
  connect_bd_net [get_bd_pins vrst/peripheral_aresetn] [get_bd_pins afu/vid_rst_n]
  connect_bd_net [get_bd_pins afu/vid_pixel] [get_bd_pins ps/dp_live_video_in_pixel1]
  connect_bd_net [get_bd_pins afu/vid_hsync] [get_bd_pins ps/dp_live_video_in_hsync]
  connect_bd_net [get_bd_pins afu/vid_vsync] [get_bd_pins ps/dp_live_video_in_vsync]
  connect_bd_net [get_bd_pins afu/vid_de]    [get_bd_pins ps/dp_live_video_in_de]
}
# Interrupts, AFU_IRQS in order on pl_ps_irq0 (GIC SPI 89 up). The Vortex
# AFU's: the CP's (a held pulse) on pl_ps_irq0[0] = GIC SPI 89, the display's
# (a level) on pl_ps_irq0[1] = SPI 90.
if {[llength $afu_irqs] > 0} {
  set irqs [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat irqs]
  set_property CONFIG.NUM_PORTS [llength $afu_irqs] $irqs
  set n 0
  foreach irq $afu_irqs {
    connect_bd_net [get_bd_pins afu/$irq] [get_bd_pins irqs/In$n]
    incr n
  }
  connect_bd_net [get_bd_pins irqs/dout] [get_bd_pins ps/pl_ps_irq0]
}

# AXI: one SmartConnect per link. Each converts the AFU's 512-bit masters to
# the PS ports' 128 bits and compacts their wide AXI IDs (the AFU carries
# request tags in them) to the PS ports' 6. Device addresses are IOVAs the
# SMMU translates, so they need not fall in the PS segments the address map
# below lists: a one-master SmartConnect has no decode error path
# (C_SUPPORTS_READ_DECERR/WRITE_DECERR = 0 in its generated MMU) and forwards
# every address to its single master port.
proc vx_link {name master slave} {
  set sc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect $name]
  set_property -dict {CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}} $sc
  connect_bd_intf_net [get_bd_intf_pins $master] [get_bd_intf_pins $name/S00_AXI]
  connect_bd_intf_net [get_bd_intf_pins $name/M00_AXI] [get_bd_intf_pins $slave]
  return $sc
}
set links [list [vx_link sc_ctrl ps/M_AXI_HPM0_FPD afu/$afu_ctrl]]
set ps_clk_pins {maxihpm0_fpd_aclk}
foreach {bif port} $masters {
  lassign [dict get $ps_ports $port] gp intf clk_pin
  # sc_<master without m_axi_ and underscores>: sc_host, sc_mem0, ...
  set sc sc_[string map {_ ""} [regsub {^m_axi_} $bif ""]]
  lappend links [vx_link $sc afu/$bif ps/$intf]
  lappend ps_clk_pins $clk_pin
}
foreach p $ps_clk_pins { connect_bd_net $kclk [get_bd_pins ps/$p] }
foreach sc $links {
  connect_bd_net $kclk [get_bd_pins $sc/aclk]
  connect_bd_net [get_bd_pins rst/interconnect_aresetn] [get_bd_pins $sc/aresetn]
}

# ---------------------------------------------------------------------------
# Address map
# ---------------------------------------------------------------------------
assign_bd_address
# The AFU's one slave, its control port (SEG_afu_reg0 for a module
# reference's AXI4-Lite slave).
set ctrl_seg [get_bd_addr_segs ps/Data/SEG_afu_*]
if {[llength $ctrl_seg] != 1} {
  error "\[KRIA\] expected one AFU segment in the PS's address space, found '$ctrl_seg'"
}
set_property OFFSET 0xA0000000 $ctrl_seg
set_property RANGE 64K $ctrl_seg

set fh [open reports/address_map.txt w]
foreach space [get_bd_addr_spaces -of_objects [get_bd_cells {ps afu}]] {
  foreach seg [lsort [get_bd_addr_segs -quiet -of_objects $space]] {
    puts $fh [format "%-45s offset=%-14s range=%s" $seg [get_property OFFSET $seg] [get_property RANGE $seg]]
  }
}
close $fh

validate_bd_design

# The kernel clock is what the MMCM delivers, not what was asked of it:
# refuse a design whose clock is off the target.
set kclk_hz [get_property CONFIG.FREQ_HZ $kclk]
set want_hz [expr {$kfreq * 1000000.0}]
if {abs($kclk_hz - $want_hz) > 0.001 * $want_hz} {
  error "\[KRIA\] kernel clock is [expr {$kclk_hz / 1e6}] MHz, KERNEL_FREQ is $kfreq MHz"
}
puts "INFO: \[KRIA\] kernel clock [expr {$kclk_hz / 1e6}] MHz (KERNEL_FREQ $kfreq)"

save_bd_design
set wrapper [make_wrapper -files [get_files kria_vortex.bd] -top]
add_files -norecurse $wrapper
set_property top kria_vortex_wrapper [current_fileset]
update_compile_order -fileset sources_1

# The pixel clock and its asynchrony to the kernel clock.
if {$afu_video} {
  add_files -fileset constrs_1 -norecurse $src_dir/kria_platform.xdc
  set_property used_in_synthesis false [get_files $src_dir/kria_platform.xdc]
}

puts "INFO: \[KRIA\] block design validated"
if {$step eq "validate"} {
  exit 0
}

# ---------------------------------------------------------------------------
# Synthesis, implementation, bitstream
# ---------------------------------------------------------------------------

# Global synthesis: the AFU module reference is synthesized with the rest of
# the design rather than out of context.
set_property synth_checkpoint_mode None [get_files kria_vortex.bd]
generate_target all [get_files kria_vortex.bd]

if {[info exists ::env(SYNTH_ARGS)] && $::env(SYNTH_ARGS) ne ""} {
  set_property -name {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} -value $::env(SYNTH_ARGS) -objects [get_runs synth_1]
  puts "INFO: \[KRIA\] synth_design $::env(SYNTH_ARGS)"
}
launch_runs synth_1 -jobs $jobs
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} {
  error "\[KRIA\] synthesis failed"
}

set impl [get_runs impl_1]
if {[info exists ::env(IMPL_STRATEGY)] && $::env(IMPL_STRATEGY) ne ""} {
  set_property strategy $::env(IMPL_STRATEGY) $impl
  puts "INFO: \[KRIA\] implementation strategy $::env(IMPL_STRATEGY)"
}
if {[info exists ::env(OPT_ARGS)] && $::env(OPT_ARGS) ne ""} {
  set_property -name {STEPS.OPT_DESIGN.ARGS.MORE OPTIONS} -value $::env(OPT_ARGS) -objects $impl
  puts "INFO: \[KRIA\] opt_design $::env(OPT_ARGS)"
}
if {[info exists ::env(PLACE_DIRECTIVE)] && $::env(PLACE_DIRECTIVE) ne ""} {
  set_property STEPS.PLACE_DESIGN.ARGS.DIRECTIVE $::env(PLACE_DIRECTIVE) $impl
  puts "INFO: \[KRIA\] place_design -directive $::env(PLACE_DIRECTIVE)"
}
set_property STEPS.OPT_DESIGN.TCL.PRE $src_dir/pre_opt_hook.tcl $impl
set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true $impl
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED true $impl

launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
open_run impl_1

report_utilization -file reports/utilization_routed.rpt
report_utilization -hierarchical -hierarchical_depth 6 -file reports/utilization_hier_routed.rpt
report_timing_summary -max_paths 20 -report_unconstrained -file reports/timing_summary_routed.rpt
report_clock_utilization -file reports/clock_utilization.rpt
report_route_status -file reports/route_status.rpt
report_cdc -file reports/cdc_summary.rpt
report_cdc -details -file reports/cdc_details.rpt
report_ram_utilization -file reports/ram_utilization.rpt

# The kernel clock as implemented, and timing met in every clock domain.
set kclock [get_clocks -quiet clk_out1_kria_vortex_clk_wiz_*]
if {[llength $kclock] != 1} {
  error "\[KRIA\] cannot identify the kernel clock (found '$kclock')"
}
set kperiod [get_property PERIOD $kclock]
if {abs($kperiod - 1000.0 / $kfreq) > 0.001 * 1000.0 / $kfreq} {
  error "\[KRIA\] kernel clock [get_property NAME $kclock] implemented at $kperiod ns, KERNEL_FREQ $kfreq MHz is [expr {1000.0 / $kfreq}] ns"
}
set wns [get_property SLACK [lindex [get_timing_paths -max_paths 1 -nworst 1 -setup] 0]]
set whs [get_property SLACK [lindex [get_timing_paths -max_paths 1 -nworst 1 -hold] 0]]
puts "INFO: \[KRIA\] kernel clock [get_property NAME $kclock] $kperiod ns; WNS $wns ns, WHS $whs ns"
if {$wns < 0 || $whs < 0} {
  error "\[KRIA\] timing not met: WNS $wns ns, WHS $whs ns (see reports/timing_summary_routed.rpt)"
}

set bits [glob -nocomplain [get_property DIRECTORY $impl]/*.bit]
if {[llength $bits] != 1} {
  error "\[KRIA\] expected one bitstream in [get_property DIRECTORY $impl], found [llength $bits]"
}
file copy -force [lindex $bits 0] $app.bit
write_hw_platform -fixed -force -include_bit $app.xsa
puts "INFO: \[KRIA\] wrote $app.bit and $app.xsa"
