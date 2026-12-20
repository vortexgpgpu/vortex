ROOT_DIR := $(realpath ../..)
include $(ROOT_DIR)/config.mk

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
