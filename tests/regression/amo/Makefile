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

# The kernel's launch bounds: every hart of every warp runs (main.cpp counts
# num_harts from the core's warps, and the LR/SC tests key their reservations
# to the physical hart), so the kernel is built for at most the registers at
# which every warp's set fits the register file, as __launch_bounds__ with a
# full-occupancy minimum caps nvcc's register count. Warp w takes set w / NC
# of collector w mod NC: NUM_WARPS / NC sets of GPR_ROWS. The count is 32,
# 64, 128 or 256 (the counts -riscv-vortex-max-regs takes), at most
# NUM_RV_REGS, which a full file leaves it at. KERNEL_MAX_REGS on the command
# line or in the environment wins.
cfg_value = $(patsubst -D$(1)=%,%,$(filter -D$(1)=%,$(XCONFIGS)))
KERNEL_MAX_REGS ?= $(shell \
  nc=$$(( $(call cfg_value,VX_CFG_ISSUE_WIDTH) * $(call cfg_value,VX_CFG_NUM_OPCS) )); \
  sets=$$(( ($(call cfg_value,VX_CFG_NUM_WARPS) + nc - 1) / nc )); \
  r=$$(( $(call cfg_value,VX_CFG_GPR_ROWS) / sets / 32 * 32 )); \
  for m in 256 128 64 32; do [ $$m -le $$r ] && [ $$m -le $(NUM_RV_REGS) ] && break; done; echo $$m)

include ../common.mk
