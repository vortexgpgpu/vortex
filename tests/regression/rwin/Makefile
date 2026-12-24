ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

CONFIGS := $(if $(findstring -DVX_CFG_EXT_RWIN_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_RWIN_ENABLE)
# The probes name windows up to 7 (x255), so the test needs 256 registers:
# it defaults to 256, and kernel.cpp stops the build at fewer.
CONFIGS := $(if $(findstring -DVX_CFG_NUM_RV_REGS=,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_NUM_RV_REGS=256)

PROJECT := rwin

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

VX_HDRS := $(SRC_DIR)/common.h

OPTS ?= -n2

KERNEL_LIB := vortex2

include ../common.mk

# The kernel keeps values in x200 and x225 across asm statements, out of the
# compiler's sight; compiled code stays in window 0 so it cannot overwrite them.
LLVM_CFLAGS += -mllvm -riscv-vortex-max-regs=32
