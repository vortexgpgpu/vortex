ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# SFU lanes per packet. 32 = one packet per instruction (the paper machine);
# 8 = an instruction of a 32-thread warp arrives in up to four packets.
LANES ?= 32

# 0 = the socket engine is absent: its start requests get ticket 0
HAS_SOCKET ?= 1

PROJECT := dtcu_unit

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -DLANES=$(LANES) -DHAS_SOCKET=$(HAS_SOCKET)

PARAMS := -GHAS_SOCKET=$(HAS_SOCKET)

CONFIGS += -DSIMULATION -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DTCU_ENABLE -DVX_CFG_NUM_THREADS=32
CONFIGS += -DVX_CFG_NUM_SFU_LANES=$(LANES)

SRCS += $(SRC_DIR)/main.cpp

RTL_PKGS += $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/tcu/VX_tcu_pkg.sv $(RTL_DIR)/dtcu/VX_dtcu_pkg.sv
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/interfaces
# MUT_DIR: a directory with a changed copy of an RTL file, searched before the
# tree (fault-injection runs)
ifdef MUT_DIR
RTL_INCLUDE += -I$(MUT_DIR)
endif
RTL_INCLUDE += -I$(RTL_DIR)/tcu -I$(RTL_DIR)/dtcu -I$(SRC_DIR)

TOP := VX_dtcu_unit_top

OPTS ?=

include ../common.mk

# every build variant, each with the three initial-value settings
.PHONY: run-all
run-all:
	for cfg in "LANES=32 HAS_SOCKET=1" "LANES=8 HAS_SOCKET=1" "LANES=32 HAS_SOCKET=0"; do \
	  $(MAKE) clean && $(MAKE) $$cfg || exit 1; \
	  ./$(PROJECT) $(OPTS) || exit 1; \
	  DTCU_RAND_RESET=0 ./$(PROJECT) $(OPTS) || exit 1; \
	  DTCU_RAND_RESET=1 ./$(PROJECT) $(OPTS) || exit 1; \
	done
