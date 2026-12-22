ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# 0 = socket engine (4 accumulator banks), 1 = cluster engine (16 banks)
ENGINE ?= 0

PROJECT := dtcu_store

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -DENGINE=$(ENGINE)

PARAMS := -GENGINE=$(ENGINE)

# VX_dtcu_pkg takes the FEDP width from VX_tcu_pkg: same setting as the DTCU
# array test (32 threads per warp gives TCU_TC_K = 4).
CONFIGS += -DSIMULATION -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_NUM_THREADS=32

SRCS += $(SRC_DIR)/main.cpp

RTL_PKGS += $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/tcu/VX_tcu_pkg.sv $(RTL_DIR)/dtcu/VX_dtcu_pkg.sv
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/tcu -I$(RTL_DIR)/dtcu -I$(SRC_DIR)

TOP := VX_dtcu_store_top

OPTS ?=

include ../common.mk
