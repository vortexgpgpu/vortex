ROOT_DIR := $(realpath ../..)
include $(ROOT_DIR)/config.mk

# The simulator compiles, and keys its config stamp on, the flags it can read
# (vx_sim_configs, config.mk); the origin test is config.mk's profile fold's.
ifneq ($(filter command line override,$(origin CONFIGS)),)
override CONFIGS := $(call vx_sim_configs,$(CONFIGS))
else
CONFIGS := $(call vx_sim_configs,$(CONFIGS))
endif

HW_DIR := $(VORTEX_HOME)/hw
RTL_DIR := $(HW_DIR)/rtl
DPI_DIR := $(HW_DIR)/dpi
SCRIPT_DIR := $(HW_DIR)/scripts

# The engine a driver simulates its RTL with, behind its own top and harness:
# verilator (the default; also the one for waveforms, SAIF and debug builds)
# or fsim (Foldsim's cycle-based engine: no waveform, 2-state).
SIM_TOOL ?= verilator
ifeq ($(filter verilator fsim,$(SIM_TOOL)),)
$(error SIM_TOOL must be verilator or fsim (got '$(SIM_TOOL)'))
endif

# `make lint`: Verilator's lint of the driver's top as its Verilator build sees
# it (-Wall; the driver's VL_FLAGS without the build's own), whatever SIM_TOOL.
# A Verilator build stops on any warning; an fsim build does not lint, so CI
# lints the builds it runs on fsim apart (ci/testcase.py rtl-lint).
VL_LINT = MAKEFLAGS= $(VERILATOR_PATH)/bin/verilator --lint-only \
          $(filter-out --exe --cc --build --top-module -MAKEFLAGS OPT_% $(TOP),$(VL_FLAGS)) $(TOP) --top-module $(TOP)
