ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := geom_writer

RTL_DIR := $(VORTEX_HOME)/hw/rtl
SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common

SRCS := $(SRC_DIR)/main.cpp

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/raster -I$(RTL_DIR)/geom -I$(ROOT_DIR)/hw/geom -I$(SRC_DIR)
VL_FLAGS += -I$(ROOT_DIR)/hw

# CONTROL=1: the known-bad control, a release window shorter than a line's span
ifdef CONTROL
PARAMS += -GRELEASE_AHEAD=1 -GDBG_UNSAFE_RELEASE=1
endif

TOP := VX_geom_writer

include ../common.mk
