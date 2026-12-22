ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

CONFIGS := $(if $(findstring -DVX_CFG_EXT_TCU_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_TCU_ENABLE)
# MX inputs take the TCU's MX path and its FP8 datapath, which the MX formats
# have always been built and tested with, unless the configuration names them.
ifneq ($(filter -DITYPE=mxfp8 -DITYPE=mxbf8 -DITYPE=mxfp4 -DITYPE=nvfp4 -DITYPE=lnsf4,$(CONFIGS)),)
CONFIGS := $(if $(findstring -DVX_CFG_TCU_MX_,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_TCU_MX_ENABLE)
CONFIGS := $(if $(findstring -DVX_CFG_TCU_FP8_,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_TCU_FP8_ENABLE)
endif
# Fragments move with vx_ldm/vx_stm and the stage copy with wide loads and
# stores unless the configuration names either knob (_ENABLE or _DISABLE).
CONFIGS := $(if $(findstring -DVX_CFG_EXT_LDST_MATRIX_,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_LDST_MATRIX_ENABLE)
CONFIGS := $(if $(findstring -DVX_CFG_EXT_LDST_WIDE_,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_LDST_WIDE_ENABLE)
# SPARSE=1 takes a 2:4 sparse A.
ifneq ($(findstring -DSPARSE=1,$(CONFIGS)),)
CONFIGS := $(if $(findstring -DVX_CFG_TCU_SPARSE_,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_TCU_SPARSE_ENABLE)
endif

PROJECT := sgemm_tcu

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp $(SW_COMMON_DIR)/rvfloats.cpp $(SW_COMMON_DIR)/softfloat_ext.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

CXXFLAGS += -I$(THIRD_PARTY_DIR)/softfloat/source/include

LDFLAGS += $(SOFTFLOAT_LIB)

KERNEL_LIB := vortex2

include ../common.mk
