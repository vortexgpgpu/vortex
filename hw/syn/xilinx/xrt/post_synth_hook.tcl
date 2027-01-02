# The kernel's synthesis run, after its checkpoint: link the replicated
# modules' out-of-context netlists (OOC_DIR, ooc_wrap.py) into their black
# boxes and write the checkpoint again, so it holds the whole kernel.
source $::env(TOOL_DIR)/xilinx_ooc_link.tcl
