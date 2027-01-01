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
