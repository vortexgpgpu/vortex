ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := dxa_half_wr

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)

SRCS := $(SRC_DIR)/main.cpp

DBG_TRACE_FLAGS :=

# the 128 B swizzle (WGMMA) on a 128-byte LMEM row of 16 banks (XLEN 64)
VL_FLAGS += -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_TCU_SWIZZLE_ENABLE -DVX_CFG_LMEM_NUM_BANKS=16
# single-port banks, row writes in DMA turns; FP=1: the fill port (fill buffers on single-port sub-banks)
ifeq ($(FP),1)
VL_FLAGS += -DVX_CFG_LMEM_FILL_PORT_ENABLE
override PARAMS += -GFILL_PORT=1
else
override PARAMS += -GFILL_PORT=0
endif
# the packages' parameters the two units do not read (after -Wall; a NEG=1/2 negative control comes in PARAMS)
override PARAMS += -Wno-UNUSEDPARAM

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/dxa/VX_dxa_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs -I$(SRC_DIR)
RTL_INCLUDE += -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/mem -I$(RTL_DIR)/dxa

TOP := VX_dxa_half_wr_top

include ../common.mk
