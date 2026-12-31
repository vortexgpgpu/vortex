ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := dxa_row_buf

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)

SRCS := $(SRC_DIR)/main.cpp

# Cycles a lone head waits, and entries; `make clean` between values.
ROW_HOLD ?= 4
ROW_DEPTH ?= 2
CXXFLAGS += -DROW_HOLD=$(ROW_HOLD) -DROW_DEPTH=$(ROW_DEPTH)
PARAMS += -GHOLD=$(ROW_HOLD) -GDEPTH=$(ROW_DEPTH)

DBG_TRACE_FLAGS :=

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/dxa -I$(SRC_DIR)

TOP := VX_dxa_row_buf_top

include ../common.mk
