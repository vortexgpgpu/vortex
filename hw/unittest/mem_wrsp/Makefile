ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := mem_wrsp
RTL_DIR := $(VORTEX_HOME)/hw/rtl
SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(VORTEX_HOME)/hw/unittest/common
SRCS := $(SRC_DIR)/main.cpp
RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv
RTL_INCLUDE := -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/mem -I$(SRC_DIR)

# the acknowledgement path exists in GEOM builds only
CONFIGS += -DVX_CFG_EXT_RASTER_ENABLE -DVX_CFG_EXT_GEOM_ENABLE

TOP := VX_mem_wrsp_top
include ../common.mk
