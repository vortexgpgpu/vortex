ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

CONFIGS := $(if $(findstring -DVX_CFG_EXT_TCU_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_TCU_ENABLE)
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
