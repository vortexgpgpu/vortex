ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# requesters of the arbiter: 2 = the dcache lane the D port shares with a core
# (no response buffer), 4 = L2 lane 0 with all engines (with one)
INPUTS ?= 4
LIMIT  ?= 8
# a hold gives way after 2^HOLD cycles; short here, so that the test gets there
HOLD   ?= 4

PROJECT := dtcu_lane

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

RSP_BUF := $(if $(filter 2,$(INPUTS)),0,1)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -DINPUTS=$(INPUTS) -DLIMIT=$(LIMIT) -DHOLD=$(HOLD)

PARAMS := -GNUM_INPUTS=$(INPUTS) -GBYPASS_LIMIT=$(LIMIT) -GHOLD_BITS=$(HOLD) -GRSP_OUT_BUF=$(RSP_BUF)

CONFIGS += -DSIMULATION -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DTCU_ENABLE -DVX_CFG_NUM_THREADS=32

SRCS += $(SRC_DIR)/main.cpp

RTL_PKGS += $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/tcu/VX_tcu_pkg.sv $(RTL_DIR)/dtcu/VX_dtcu_pkg.sv
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/interfaces
# MUT_DIR: a directory with a changed copy of an RTL file, searched before the
# tree (fault-injection runs)
ifdef MUT_DIR
RTL_INCLUDE += -I$(MUT_DIR)
endif
RTL_INCLUDE += -I$(RTL_DIR)/mem -I$(RTL_DIR)/tcu -I$(RTL_DIR)/dtcu -I$(SRC_DIR)

TOP := VX_dtcu_lane_top

OPTS ?=

include ../common.mk

# every build variant, each with the three initial-value settings
.PHONY: run-all
run-all:
	for cfg in "INPUTS=4 LIMIT=8" "INPUTS=2 LIMIT=8" "INPUTS=3 LIMIT=1"; do \
	  $(MAKE) clean && $(MAKE) $$cfg || exit 1; \
	  ./$(PROJECT) $(OPTS) || exit 1; \
	  DTCU_RAND_RESET=0 ./$(PROJECT) $(OPTS) || exit 1; \
	  DTCU_RAND_RESET=1 ./$(PROJECT) $(OPTS) || exit 1; \
	done
