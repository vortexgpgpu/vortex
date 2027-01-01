# Per-DUT build makefile for the Xilinx flow.
#
# Copied into <PREFIX>_<dut>/ by the dispatcher and run there with DUT=<name>,
# so this file plays the role the former dut/<name>/Makefile did. Everything it
# needs comes from catalog.mk; nothing here is DUT-specific.
#
# Ordering matters and mirrors the old per-DUT Makefiles exactly:
#   PROJECT/CONFIGS  ->  common.mk (computes XCONFIGS, RTL_DIR, ...)  ->
#   RTL_INCLUDE/RTL_PKGS (which read XCONFIGS)  ->  extensions.mk

ifndef DUT
$(error DUT is not set; run this through dut/Makefile, e.g. `make -C dut tcu`)
endif

include ../catalog.mk

ifeq ($(filter $(DUT),$(DUTS)),)
$(error unknown DUT '$(DUT)'; see DUTS in dut/catalog.mk)
endif

PROJECT           = $($(DUT)_PRJ)
TOP_LEVEL_ENTITY  = $(PROJECT)
SRC_FILE          = $(PROJECT).sv
FPU_IP            = $($(DUT)_IP)
# The catalog's defines go under the caller's, so a build's own flags win
# (config.mk folds the profile under both; common.mk merges them without one).
override CONFIGS := $($(DUT)_CFG) $(CONFIGS)
# The catalog's replicated modules, built out of context with OOC=1
# (common.mk).
OOC ?= 0
OOC_UNITS ?= $(if $(filter 1,$(OOC)),$($(DUT)_OOC))

include ../common.mk

# The DUT's clocks besides clk (project.tcl constrains them), the modules
# Vivado builds as black boxes (BLACKBOX), and how Beacon's elaboration treats
# its RAMs (circt_elaborate.sh -m) and which modules it leaves as black boxes
# (-b). After common.mk: config.mk folds the PROFILE into CONFIGS, which these
# may read.
export EXTRA_CLOCKS := $($(DUT)_CLOCKS)
export BLACKBOX := $($(DUT)_BLACKBOX)
BEACON_MEM_MODE := $(or $($(DUT)_BEACON_MEM),off)
BEACON_BLACKBOX := $($(DUT)_BEACON_BLACKBOX)

RTL_INCLUDE = $($(DUT)_INC)
RTL_PKGS   += $($(DUT)_PKG)

# Every DUT, as in the Yosys flow: BASE_INC copies hw/rtl/*.sv into each
# project, and under a profile those files reference the package of every
# extension the profile enables. Vivado analyzes every file it is given, so a
# DUT without those packages fails on files its top never instantiates.
include $(VORTEX_HOME)/hw/syn/extensions.mk

# An AFU build reads the platform tops too, which declare one AXI master per
# GPU memory port literally: resolve the count from the elaborated
# configuration, as the xrt flow does.
ifeq ($($(DUT)_AFU),1)
AFU_MEM_PORTS := $(shell $(SCRIPT_DIR)/afu_mem_ports.sh -c .afu_mem_ports $(VERILATOR_PATH)/bin/verilator $(filter-out -J% -DSYNTHESIS -DVIVADO,$(CFLAGS)) $(RTL_PKGS))
ifeq ($(AFU_MEM_PORTS),)
$(error cannot resolve the AFU memory port count for this configuration)
endif
CFLAGS += -DAFU_MEM_PORTS=$(AFU_MEM_PORTS)
endif
