ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

CONFIGS := $(if $(findstring -DVX_CFG_EXT_TFU_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_TFU_ENABLE)

PROJECT := tfu

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp $(SW_COMMON_DIR)/tfu.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

VX_HDRS := $(VORTEX_HOME)/sw/kernel/include/vx_tfu.h $(SRC_DIR)/common.h

OPTS ?= -n4096

KERNEL_LIB := vortex2

include ../common.mk

# vx_tfu.h's .insn fallback, for compilers without the xvortextfu extension:
# compiled only, so that it keeps building.
kernel_insn.o: $(VX_SRCS) $(VX_HDRS) $(CONFIG_STAMP)
	$(VX_CXX) $(VX_CFLAGS) -U__riscv_xvortextfu -c $(VX_SRCS) -o $@

run-simx run-rtlsim: kernel_insn.o
