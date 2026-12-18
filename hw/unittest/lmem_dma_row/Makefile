ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := lmem_dma_row

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw

SRCS += $(SRC_DIR)/main.cpp
SRCS += $(SIM_COMMON_DIR)/mem.cpp $(VORTEX_HOME)/sim/simx/mem/local_mem.cpp
CXXFLAGS += -I$(SIM_COMMON_DIR) -I$(VORTEX_HOME)/sim/simx
CONFIGS += -DVX_CFG_LMEM_WR_ROW=1 -DVX_CFG_LMEM_RD_ROW=1 -DVX_CFG_LMEM_DMA_RD_OVERLAP=1
CONFIGS += -DVX_CFG_LMEM_NUM_BANKS=8 -DVX_CFG_NUM_LSU_BLOCKS=1 -DVX_CFG_NUM_LSU_LANES=2

DBG_TRACE_FLAGS :=

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/cache -I$(VORTEX_HOME)/hw/unittest/lmem_unit

TOP := VX_lmem_unit_top

include ../common.mk
