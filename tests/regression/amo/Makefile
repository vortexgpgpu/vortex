ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := amo

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

# Per-hart iters — small enough to run quickly under simx, big enough
# to actually exercise contention.
OPTS ?= -n32

KERNEL_LIB := vortex2

# The kernel's launch bounds (kernel_regs_for_warps, common.mk): every hart
# of every warp runs (main.cpp counts num_harts from the core's warps, and the
# LR/SC tests key their reservations to the physical hart), so all NUM_WARPS
# warps fit, as __launch_bounds__ with a full-occupancy minimum.
KERNEL_MAX_REGS ?= $(call kernel_regs_for_warps,$(call vx_cfg_value,VX_CFG_NUM_WARPS))

include ../common.mk
