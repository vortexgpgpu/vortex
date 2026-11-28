ROOT_DIR := $(realpath ../../../..)
include $(ROOT_DIR)/config.mk

PREFIX ?= build

SAIF_FILE ?=
SAIF_INST ?=

# Netlist-level SAIF power (see common.mk / docs/synthesis_analysis.md).
NETLIST_TB ?=
NETLIST_TB_TOP ?=
NETLIST_DUT ?= dut
NETLIST_SAIF_START ?= 0
NETLIST_SIM_ARGS ?=

# Synthesis optimization level (standardized across hw/syn):
#   0 -- fastest compile (no opt), 3 -- default. Forwarded to each sub-build.
OPT_LEVEL ?= 3
export OPT_LEVEL

# DUTS + the per-DUT definitions. Adding a DUT touches catalog.mk only.
include catalog.mk

# Each DUT builds out-of-tree in its own <PREFIX>_<dut>/ so parallel builds (and
# a hand-run synthesis on the same machine) cannot collide. build.mk is copied
# in as the Makefile, exactly as the per-DUT Makefiles used to be.
.PHONY: $(DUTS)
$(DUTS):
	mkdir -p $(PREFIX)_$@
	cp build.mk $(PREFIX)_$@/Makefile
	$(MAKE) -C $(PREFIX)_$@ DUT=$@ clean && $(MAKE) -C $(PREFIX)_$@ DUT=$@ > $(PREFIX)_$@/build.log 2>&1 &

# Beacon on one DUT, in the foreground: make tcu-beacon
%-beacon:
	mkdir -p $(PREFIX)_$*
	cp build.mk $(PREFIX)_$*/Makefile
	$(MAKE) -C $(PREFIX)_$* DUT=$* clean beacon

# Re-run power analysis on an existing build without rebuilding the design.
# Usage: make <target>-power SAIF_FILE=<saif-path> [SAIF_INST=<top-module-instance-path>]
%-power:
	@if [ ! -d $(PREFIX)_$* ]; then \
	  echo "ERROR: $(PREFIX)_$* not found. Run 'make $*' first."; exit 1; \
	fi
	$(MAKE) -C $(PREFIX)_$* DUT=$* power SAIF_FILE=$(SAIF_FILE) SAIF_INST=$(SAIF_INST)

# Netlist-level SAIF power on an existing build: simulate the post-route netlist
# with a testbench, then annotate. Usage:
#   make <target>-netlist-power NETLIST_TB=<tb.sv> NETLIST_TB_TOP=<module> [NETLIST_DUT=dut]
%-netlist-power:
	@if [ ! -d $(PREFIX)_$* ]; then \
	  echo "ERROR: $(PREFIX)_$* not found. Run 'make $*' first."; exit 1; \
	fi
	$(MAKE) -C $(PREFIX)_$* DUT=$* netlist-power NETLIST_TB=$(abspath $(NETLIST_TB)) \
	  NETLIST_TB_TOP=$(NETLIST_TB_TOP) NETLIST_DUT=$(NETLIST_DUT) \
	  NETLIST_SAIF_START=$(NETLIST_SAIF_START) NETLIST_SIM_ARGS="$(NETLIST_SIM_ARGS)"

.PHONY: list
list:
	@echo $(DUTS) | tr ' ' '\n'
