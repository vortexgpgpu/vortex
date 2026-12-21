ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# A knob the configuration names (_ENABLE or _DISABLE) is left as named.
named = $(findstring -D$(1)_,$(CONFIGS))

CONFIGS := $(if $(findstring -DVX_CFG_EXT_TCU_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_TCU_ENABLE)
# MX inputs take the TCU's MX path and its FP8 datapath, which the MX formats
# have always been built and tested with, unless the configuration names them.
ifneq ($(filter -DITYPE=mxfp8 -DITYPE=mxbf8 -DITYPE=mxfp4 -DITYPE=nvfp4 -DITYPE=lnsf4,$(CONFIGS)),)
CONFIGS := $(if $(findstring -DVX_CFG_TCU_MX_,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_TCU_MX_ENABLE)
CONFIGS := $(if $(findstring -DVX_CFG_TCU_FP8_,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_TCU_FP8_ENABLE)
endif
MX_ITYPE := $(filter -DITYPE=mxfp8 -DITYPE=mxbf8 -DITYPE=mxfp4 -DITYPE=nvfp4 -DITYPE=lnsf4,$(CONFIGS))

ifneq ($(filter -DUMMA -DVX_CFG_TCU_TYPE_UMMA,$(CONFIGS)),)
# UMMA: a producer warp stages the K loop for an MMA warp's tc.mma ops, the
# accumulator in tensor memory; MX inputs take the MX variant.
VARIANT := $(if $(MX_ITYPE),umma_mx_,umma_)
CONFIGS += -DVX_CFG_TCU_TYPE_UMMA -DVX_CFG_EXT_DXA_ENABLE
CONFIGS := $(if $(findstring -DVX_CFG_NUM_WARPS=,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_NUM_WARPS=4)
UMMA_DIM := $(if $(MX_ITYPE),64,16)
OPTS := $(OPTS) $(if $(findstring -m,$(OPTS)),,-m $(UMMA_DIM))
OPTS := $(OPTS) $(if $(findstring -n,$(OPTS)),,-n $(UMMA_DIM))
OPTS := $(OPTS) $(if $(findstring -k,$(OPTS)),,-k $(UMMA_DIM))
else
CONFIGS += -DVX_CFG_TCU_TYPE_WGMMA
# Fragments move with vx_ldm/vx_stm, wide loads and stores on.
CONFIGS := $(if $(call named,VX_CFG_EXT_LDST_MATRIX),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_LDST_MATRIX_ENABLE)
CONFIGS := $(if $(call named,VX_CFG_EXT_LDST_WIDE),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_LDST_WIDE_ENABLE)
# USE_DXA=1 stages through DXA (the default copies through the LSU), with its
# performance features: arrive.expect_tx in one instruction and the swizzled
# shared-memory layout.
ifneq ($(findstring -DUSE_DXA=1,$(CONFIGS)),)
CONFIGS := $(if $(call named,VX_CFG_EXT_DXA),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_DXA_ENABLE)
CONFIGS := $(if $(call named,VX_CFG_BAR_ARRIVE_TX),$(CONFIGS),$(CONFIGS) -DVX_CFG_BAR_ARRIVE_TX_ENABLE)
CONFIGS := $(if $(call named,VX_CFG_TCU_SWIZZLE),$(CONFIGS),$(CONFIGS) -DVX_CFG_TCU_SWIZZLE_ENABLE)
endif
# SPARSE=1 takes a 2:4 sparse A.
ifneq ($(findstring -DSPARSE=1,$(CONFIGS)),)
CONFIGS := $(if $(call named,VX_CFG_TCU_SPARSE),$(CONFIGS),$(CONFIGS) -DVX_CFG_TCU_SPARSE_ENABLE)
endif
# a producer and two consumer warpgroups of ISSUE_WIDTH warps
CONFIGS := $(if $(findstring -DVX_CFG_NUM_WARPS=,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_NUM_WARPS=16)
# STAGES full barriers, the consumers' STAGES-deep commit-group rings and their two order barriers
CONFIGS := $(if $(findstring -DVX_CFG_NUM_BARRIERS=,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_NUM_BARRIERS=16)
endif

PROJECT := sgemm_tcu_wg

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/$(VARIANT)main.cpp $(SW_COMMON_DIR)/rvfloats.cpp $(SW_COMMON_DIR)/softfloat_ext.cpp

VX_SRCS := $(SRC_DIR)/$(VARIANT)kernel.cpp

CONFIGS := $(if $(findstring -DVX_CFG_ISSUE_WIDTH=,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_ISSUE_WIDTH=4)

CXXFLAGS += -I$(THIRD_PARTY_DIR)/softfloat/source/include

LDFLAGS += $(SOFTFLOAT_LIB)

KERNEL_LIB := vortex2

include ../common.mk
