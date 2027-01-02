ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := geom_cull

RTL_DIR := $(VORTEX_HOME)/hw/rtl
SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR) -I$(ROOT_DIR)/sw

SRCS := $(SRC_DIR)/main.cpp

VL_FLAGS += -DVX_CFG_EXT_RASTER_ENABLE
# VX_raster_pkg localparams this unit does not use
PARAMS += -Wno-UNUSEDPARAM
RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/raster/VX_raster_pkg.sv
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/raster -I$(RTL_DIR)/geom -I$(ROOT_DIR)/hw/geom -I$(SRC_DIR)
VL_FLAGS += -I$(ROOT_DIR)/hw

TOP := VX_geom_cull

include ../common.mk
