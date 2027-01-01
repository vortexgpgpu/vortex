ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := tcu_uops

RTL_DIR := $(VORTEX_HOME)/hw/rtl

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

# The machine shape comes from CONFIGS (NUM_THREADS, TCU_TYPE, FEDP2K); the
# expanders' tables are checked against SimX's fragment layout at this XLEN.
override CONFIGS += -DSIMULATION -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_LDST_MATRIX_ENABLE -DVX_CFG_EXT_LDST_WIDE_ENABLE

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR) -I$(ROOT_DIR)/sw
CXXFLAGS += -I$(VORTEX_HOME)/sim/simx

SRCS += $(SRC_DIR)/main.cpp

DBG_TRACE_FLAGS :=

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/tcu/VX_tcu_pkg.sv

# MUTANT_DIR: a directory whose RTL files shadow the tree's (mutation checks)
RTL_INCLUDE := $(if $(MUTANT_DIR),-I$(MUTANT_DIR))
RTL_INCLUDE += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/core -I$(RTL_DIR)/tcu -I$(SRC_DIR)

TOP := VX_tcu_uops_top

include ../common.mk
