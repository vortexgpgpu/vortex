ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := dxa_lmem_arb_eq

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)

SRCS := $(SRC_DIR)/main.cpp

# Arbiter inputs and parts per row; `make clean` between shapes.
ARB_INPUTS ?= 16
ARB_PARTS ?= 2
CXXFLAGS += -DARB_INPUTS=$(ARB_INPUTS) -DARB_PARTS=$(ARB_PARTS)
PARAMS += -GNUM_INPUTS=$(ARB_INPUTS) -GPARTS=$(ARB_PARTS)

DBG_TRACE_FLAGS :=

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/mem -I$(RTL_DIR)/dxa -I$(SRC_DIR)

TOP := VX_dxa_lmem_arb_eq_top

include ../common.mk
