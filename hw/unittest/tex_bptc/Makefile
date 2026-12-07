ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := tex_bptc

RTL_DIR := $(VORTEX_HOME)/hw/rtl
SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(THIRD_PARTY_DIR)

SRCS := $(SRC_DIR)/main.cpp

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/tex -I$(SRC_DIR)
VL_FLAGS += -I$(ROOT_DIR)/hw
VL_FLAGS += -DVX_CFG_EXT_TEX_ENABLE -DVX_CFG_EXT_TEX_FMT_ENABLE
# the pipelined BC6H instance's registers (6; 7 = the FPGA-only TEX_XCUTS product cut)
BC6_PLAT ?= 6
VL_FLAGS += -DBC6_PLAT=$(BC6_PLAT)
CXXFLAGS += -DBC6_PLAT=$(BC6_PLAT)

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/tex/VX_tex_pkg.sv

TOP := VX_tex_bptc_top

include ../common.mk
