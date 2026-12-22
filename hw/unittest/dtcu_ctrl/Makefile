ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# 0 = socket engine, 1 = cluster engine
ENGINE ?= 0

# control unit parameters; the defaults are the engine's
LOOKAHEAD ?= 1
DONE_LOAD_GATE ?= 0

PROJECT := dtcu_ctrl

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -DENGINE=$(ENGINE) -DLOOKAHEAD=$(LOOKAHEAD) -DDONE_LOAD_GATE=$(DONE_LOAD_GATE)

PARAMS := -GENGINE=$(ENGINE) -GLOOKAHEAD=$(LOOKAHEAD) -GDONE_LOAD_GATE=$(DONE_LOAD_GATE)

# The DTCU packages are elaborated at the paper machine's setting
# (32 threads per warp, 4-word FEDP), as in the other DTCU unit tests.
CONFIGS += -DSIMULATION -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_NUM_THREADS=32

SRCS += $(SRC_DIR)/main.cpp

RTL_PKGS += $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/tcu/VX_tcu_pkg.sv $(RTL_DIR)/dtcu/VX_dtcu_pkg.sv
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/tcu -I$(RTL_DIR)/dtcu -I$(SRC_DIR)

TOP := VX_dtcu_ctrl_top

OPTS ?=

include ../common.mk

# The default build has the lookahead and no load gate. This builds and runs
# the control unit's two other parameter sets as well, for the same ENGINE.
run-all:
	$(MAKE) clean
	$(MAKE) run LOOKAHEAD=1 DONE_LOAD_GATE=0
	DTCU_RAND_RESET=0 $(MAKE) run LOOKAHEAD=1 DONE_LOAD_GATE=0
	DTCU_RAND_RESET=1 $(MAKE) run LOOKAHEAD=1 DONE_LOAD_GATE=0
	$(MAKE) clean
	$(MAKE) run LOOKAHEAD=0 DONE_LOAD_GATE=0
	$(MAKE) clean
	$(MAKE) run LOOKAHEAD=1 DONE_LOAD_GATE=1
