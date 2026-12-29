ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := kernel_regs

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

VX_HDRS := $(SRC_DIR)/common.h

# The kernel names x31 of register window KERNEL_WIN, so it needs
# 32 x (KERNEL_WIN + 1) registers per thread: 256 by default.
KERNEL_WIN ?= 7
KERNEL_REGS := $(shell echo $$((32 * ($(KERNEL_WIN) + 1))))
# the register the kernel's asm writes: x31 of window KERNEL_WIN
KERNEL_X31 := $(shell echo $$((32 * $(KERNEL_WIN) + 31)))

OPTS ?= -n64

KERNEL_LIB := vortex2

include ../common.mk

VX_CFLAGS += -DKERNEL_WIN=$(KERNEL_WIN) -DKERNEL_X31=$(KERNEL_X31)
CXXFLAGS += -DKERNEL_REGS=$(KERNEL_REGS)
# Compiled code stays in window 0, so the asm's register is the kernel's alone.
# KERNEL_MAX_REGS above 32 builds it as a kernel of a register-window device
# (the compiler then records the registers it names, so a KERNEL_WIN=0 image
# counts 32 registers rather than every register).
KERNEL_MAX_REGS ?= 32
LLVM_CFLAGS += -mllvm -riscv-vortex-max-regs=$(KERNEL_MAX_REGS)
