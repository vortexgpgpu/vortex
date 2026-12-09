ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := cache_req_flush

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common

SRCS := $(SRC_DIR)/main.cpp

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/mem -I$(RTL_DIR)/cache -I$(SRC_DIR)

# MUTANT=1: a release never walks a write-back level; MUTANT=2: a system-scope
# token stops at the shared LLC. Both must FAIL.
ifneq ($(MUTANT),)
MUT_DIR := $(CURDIR)/mutant
MUT_SED_1 := s/(flush_op.acq || ((WRITEBACK != 0) \&\& flush_op.rel));/flush_op.acq; \`UNUSED_PARAM (WRITEBACK)/
MUT_SED_2 := s/(SHARED_LLC == 0) || flush_op.sys;/(SHARED_LLC == 0);/
$(shell mkdir -p $(MUT_DIR) && sed "$(MUT_SED_$(MUTANT))" $(RTL_DIR)/cache/VX_cache_req_port.sv > $(MUT_DIR)/VX_cache_req_port.sv)
ifeq ($(shell cmp -s $(RTL_DIR)/cache/VX_cache_req_port.sv $(MUT_DIR)/VX_cache_req_port.sv && echo same),same)
$(error MUTANT=$(MUTANT) did not change VX_cache_req_port.sv)
endif
RTL_INCLUDE := -I$(MUT_DIR) $(RTL_INCLUDE)
endif

TOP := VX_cache_req_flush_top

CONFIGS += -DSIMULATION

include ../common.mk

# A build is one MUTANT choice: clean before changing it.
clean: clean-mutant
clean-mutant:
	rm -rf mutant
