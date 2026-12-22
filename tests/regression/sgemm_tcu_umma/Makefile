ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# UMMA GEMM: a producer warp stages the K loop through the DXA for an MMA
# warp's tc.mma ops, the accumulator in tensor memory. MX inputs take the
# mx_ kernel, with the TCU's MX path and its FP8 datapath.
MX_ITYPE := $(filter -DITYPE=mxfp8 -DITYPE=mxbf8 -DITYPE=mxfp4 -DITYPE=nvfp4 -DITYPE=lnsf4,$(CONFIGS))

CONFIGS := $(if $(findstring -DVX_CFG_EXT_TCU_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_TCU_ENABLE)
ifneq ($(MX_ITYPE),)
CONFIGS := $(if $(findstring -DVX_CFG_TCU_MX_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_TCU_MX_ENABLE)
CONFIGS := $(if $(findstring -DVX_CFG_TCU_FP8_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_TCU_FP8_ENABLE)
endif
CONFIGS += -DVX_CFG_TCU_TYPE_UMMA -DVX_CFG_EXT_DXA_ENABLE
CONFIGS := $(if $(findstring -DVX_CFG_NUM_WARPS=,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_NUM_WARPS=4)
CONFIGS := $(if $(findstring -DVX_CFG_ISSUE_WIDTH=,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_ISSUE_WIDTH=4)

PROJECT := sgemm_tcu_umma

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

VARIANT := $(if $(MX_ITYPE),mx_,)

SRCS := $(SRC_DIR)/$(VARIANT)main.cpp $(SW_COMMON_DIR)/rvfloats.cpp $(SW_COMMON_DIR)/softfloat_ext.cpp

VX_SRCS := $(SRC_DIR)/$(VARIANT)kernel.cpp

DIM := $(if $(MX_ITYPE),64,16)
OPTS := $(OPTS) $(if $(findstring -m,$(OPTS)),,-m $(DIM))
OPTS := $(OPTS) $(if $(findstring -n,$(OPTS)),,-n $(DIM))
OPTS := $(OPTS) $(if $(findstring -k,$(OPTS)),,-k $(DIM))

CXXFLAGS += -I$(THIRD_PARTY_DIR)/softfloat/source/include

LDFLAGS += $(SOFTFLOAT_LIB)

KERNEL_LIB := vortex2

include ../common.mk
