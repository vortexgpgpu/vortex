ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := fp_rcp

RTL_DIR := $(VORTEX_HOME)/hw/rtl
SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR) -I$(ROOT_DIR)/sw

CONFIGS += -DSIMULATION

SRCS += $(SW_COMMON_DIR)/tfu.cpp
SRCS += $(SRC_DIR)/main.cpp

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(RTL_DIR) -I$(RTL_DIR)/libs

# Generated headers (VX_config.vh, VX_types.vh) live in the build tree; add them
# as an include-search path only, not a source-discovery root.
VL_FLAGS += -I$(ROOT_DIR)/hw

TOP := VX_fp_rcp

include ../common.mk
