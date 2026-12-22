ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# 0 = socket engine (A streams, B stationary, C lines on the D port),
# 1 = cluster engine (B streams, A stationary, one memory port)
ENGINE ?= 0

PROJECT := dtcu_load

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -DENGINE=$(ENGINE)

PARAMS := -GENGINE=$(ENGINE)

# Same configuration as the DTCU compute core: the package takes the FEDP
# width from the in-core TCU at the paper machine's setting (NUM_THREADS=32).
CONFIGS += -DSIMULATION -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_NUM_THREADS=32

SRCS += $(SRC_DIR)/main.cpp

RTL_PKGS += $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/tcu/VX_tcu_pkg.sv $(RTL_DIR)/dtcu/VX_dtcu_pkg.sv
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/tcu -I$(RTL_DIR)/dtcu -I$(SRC_DIR)

TOP := VX_dtcu_load_top

OPTS ?=

include ../common.mk
