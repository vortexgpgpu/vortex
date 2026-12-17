ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# The device's global barrier unit takes part only with several cores, so default
# to 2 cores unless the caller pinned a core count already.
CONFIGS := $(if $(findstring -DVX_CFG_NUM_CORES,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_NUM_CORES=2)

PROJECT := gbar_retire

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

OPTS ?=

KERNEL_LIB := vortex2

include ../common.mk
