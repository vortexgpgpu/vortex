ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

CONFIGS := $(if $(findstring -DVX_CFG_EXT_TCU_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_TCU_ENABLE)
# USE_DXA=1 stages through DXA (the default copies through the LSU)
ifneq ($(findstring -DUSE_DXA=1,$(CONFIGS)),)
CONFIGS := $(if $(findstring -DVX_CFG_EXT_DXA_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_DXA_ENABLE)
endif

PROJECT := sgemmx_tcu_wg

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp $(SW_COMMON_DIR)/rvfloats.cpp $(SW_COMMON_DIR)/softfloat_ext.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

# a producer and two consumer warpgroups of ISSUE_WIDTH warps
CONFIGS := $(if $(findstring -DVX_CFG_NUM_WARPS=,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_NUM_WARPS=16)
CONFIGS := $(if $(findstring -DVX_CFG_ISSUE_WIDTH=,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_ISSUE_WIDTH=4)
# STAGES full barriers, the two consumers' STAGES-deep commit-group rings and their two order barriers
CONFIGS := $(if $(findstring -DVX_CFG_NUM_BARRIERS=,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_NUM_BARRIERS=16)
CONFIGS += -DVX_CFG_TCU_WGMMA_ENABLE

CXXFLAGS += -I$(THIRD_PARTY_DIR)/softfloat/source/include

LDFLAGS += $(SOFTFLOAT_LIB)

KERNEL_LIB := vortex2

include ../common.mk
