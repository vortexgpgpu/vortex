ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := geom_engine

RTL_DIR := $(VORTEX_HOME)/hw/rtl
SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)
REF_DIR := $(VORTEX_HOME)/hw/unittest/geom_setup

# The C reference is the setup source itself, built as the SimX model builds it.
CXXFLAGS := -I$(SRC_DIR) -I$(REF_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR) -I$(ROOT_DIR)/sw
CXXFLAGS += -ffp-contract=off

SRCS := $(REF_DIR)/geom_prim_ref.cpp $(SRC_DIR)/main.cpp $(SW_COMMON_DIR)/tfu.cpp

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/fpu/VX_fpu_pkg.sv
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/fpu -I$(RTL_DIR)/raster -I$(RTL_DIR)/geom -I$(ROOT_DIR)/hw/geom -I$(SRC_DIR)
VL_FLAGS += -I$(ROOT_DIR)/hw

TOP := VX_geom_engine

include ../common.mk
