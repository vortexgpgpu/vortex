# The kernel's synthesis run. vpl caps every synthesis run at one thread, since
# it runs several at once, but the kernel's run is the long pole of the link:
# give it back the threads the implementation runs with (SYNTH_MAX_THREADS,
# default 4).
set vx_synth_threads 4
if { [info exists ::env(SYNTH_MAX_THREADS)] } {
  set vx_synth_threads $::env(SYNTH_MAX_THREADS)
}
set_param general.maxThreads $vx_synth_threads
puts "INFO: \[VORTEX\] kernel synthesis threads: $vx_synth_threads"

# The replicated modules' wrappers are black boxes until the post-synthesis
# hook links their netlists in (OOC_DIR), so their critical warning is a false
# alarm.
if {[info exists ::env(OOC_DIR)] && [string trim $::env(OOC_DIR)] ne ""} {
  set_msg_config -id {Project 1-560} -new_severity WARNING
}

# The SLR floorplan (USE_SLR_PBLOCKS=1) places each socket whole, so synthesis
# keeps each socket's logic its own (keep_sockets.xdc); the implementation does
# not read it.
if { [info exists ::env(USE_SLR_PBLOCKS)] && $::env(USE_SLR_PBLOCKS) eq "1" } {
  set vx_keep [file join [file dirname [info script]] keep_sockets.xdc]
  read_xdc $vx_keep
  set_property used_in_implementation false [get_files $vx_keep]
  puts "INFO: \[VORTEX\] sockets keep their hierarchy through synthesis (USE_SLR_PBLOCKS=1)"
}
