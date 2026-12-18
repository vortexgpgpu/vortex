ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := kmu_mask
SIMX_DIR := $(VORTEX_HOME)/sim/simx

SRCS := $(VORTEX_HOME)/tests/unittest/$(PROJECT)/main.cpp
SRCS += $(SIMX_DIR)/kmu/kmu.cpp
CXXFLAGS += -I$(SIMX_DIR) -I$(SIM_COMMON_DIR) -DVX_CFG_KMU_CORE_MASK_ENABLE -DVX_CFG_NUM_CLUSTERS=2 -DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2
CXXFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN)
LDFLAGS += -pthread -Wl,--wrap=_Znwm

include ../common.mk

# SimX register layouts use GNU anonymous structs.
CXXFLAGS := $(filter-out -pedantic,$(CXXFLAGS))
