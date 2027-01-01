# Synthesis only (pre_synth_hook.tcl, with USE_SLR_PBLOCKS=1): each socket keeps
# its own logic, so the SLR floorplan can place it whole. Without it synthesis
# shares the logic identical sockets compute from the same broadcast inputs
# (DCR decodes, configuration registers), and a net then runs from one socket's
# SLR to the other's. SOFT: opt_design may still optimize across the boundary.
set_property KEEP_HIERARCHY SOFT [get_cells -quiet -hierarchical -filter {ORIG_REF_NAME == VX_socket || REF_NAME == VX_socket}]
