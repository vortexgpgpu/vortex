# Per-DUT entry point for the Yosys/OpenSTA flow.
#
# One Makefile, no subdirectories: a DUT is a top module plus an include path
# plus defines (see catalog.mk), forwarded to ../Makefile. The same command a
# human runs is the one asic_gate runs, so the two cannot diverge.
#
#   make -C hw/syn/yosys/dut gfx                  synthesize + STA (TARGET=timing)
#   make -C hw/syn/yosys/dut tcu TARGET=synthesis synthesis only
#   make -C hw/syn/yosys/dut om CLOCK_FREQ=500    override the target clock
#   make -C hw/syn/yosys/dut om CONFIGS=-DFOO     extra defines, on top of the DUT's
#   make -C hw/syn/yosys/dut core CONFIGS=-DVX_CFG_NUM_THREADS=4   resize the DUT
#   make -C hw/syn/yosys/dut list                 what is available
#
# The DUT's defines go down as EXTRA_CONFIGS, never as CONFIGS: ../Makefile
# accumulates its own mandatory defines (SYNTHESIS/ASIC/YOSYS) with `+=`, and a
# CONFIGS on a make command line overrides that whole chain silently.
#
# PREFIX defaults to the DUT name so each DUT gets its own build tree. That is
# not cosmetic: hw/syn/yosys/Makefile caches $(BUILD_DIR)/src and does not
# regenerate it when EXTRA_INCLUDE changes, so sharing one tree across DUTs
# silently reuses the previous DUT's source set. Override it to keep an
# automated sweep's trees away from a hand-run build of the same DUT (ci/
# asic_gate.py passes PREFIX=asic_gate_<build-id>).

ROOT_DIR := $(realpath ../../../..)
include $(ROOT_DIR)/config.mk

include catalog.mk

TARGET ?= timing
PREFIX ?=

# CONFIGS (config.mk folds the profile into them) layers ON TOP OF the DUT's
# own defines, so a knob the caller sets REPLACES the catalog's value rather
# than sitting beside it: gen_config.py merges them as config.mk merges a
# profile, by knob (X_DISABLE replaces X_ENABLE, X_<v> replaces X=<w>). Dropping
# the losing copy is not tidiness: verilator's preprocessor makes a
# redefinition with a different value an error, and a knob both enabled and
# disabled builds whichever the RTL tests first.
merge_defines = $(shell python3 $(VORTEX_HOME)/ci/gen_config.py --config=$(VORTEX_HOME)/VX_config.toml --merge-configs --cflags='$1')$(if $(filter 0,$(.SHELLSTATUS)),,$(error gen_config.py rejected the build's defines))

.PHONY: list $(DUTS)

$(DUTS):
	$(MAKE) -C .. $(TARGET) PREFIX=$(or $(PREFIX),$@) \
	  TOP_LEVEL_ENTITY=$($@_TOP) \
	  EXTRA_INCLUDE="$($@_INC)" \
	  EXTRA_CLOCKS="$($@_CLOCKS)" \
	  EXTRA_CONFIGS="$(call merge_defines,$($@_CFG) $(CONFIGS))"

list:
	@echo $(DUTS) | tr ' ' '\n'
