ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := tcu_umma
RTL_DIR := $(VORTEX_HOME)/hw/rtl
SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

# UMMA has a TCU block per issue slot.
ISSUE_WIDTH ?= 2

CONFIGS += -DVX_CFG_NUM_THREADS=8 -DVX_CFG_ISSUE_WIDTH=$(ISSUE_WIDTH) -DVX_CFG_LMEM_NUM_BANKS=8
CONFIGS += -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_TYPE_UMMA -DVX_CFG_TCU_FEDP_TYPE_DSP
SRCS := $(SRC_DIR)/main.cpp
RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/tcu/VX_tcu_pkg.sv
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(VORTEX_HOME)/hw/dpi -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/mem -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/tcu -I$(SRC_DIR)
TOP := VX_tcu_umma_top
include ../common.mk

# Every issue width, one build each.
run-widths:
	$(foreach w,1 2 4,$(MAKE) clean && $(MAKE) run ISSUE_WIDTH=$(w) &&) true
