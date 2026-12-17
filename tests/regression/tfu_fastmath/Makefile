ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

CONFIGS := $(if $(findstring -DVX_CFG_EXT_TFU_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_TFU_ENABLE)

PROJECT := tfu_fastmath

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

HDRS := $(SRC_DIR)/common.h

VX_SRCS := $(SRC_DIR)/kernel.cpp

VX_HDRS := $(SRC_DIR)/common.h

# Fast math lowers the libm calls to the TFU, except sqrtf; -mrecip=div,sqrt
# also divide and reciprocal square root.
FASTMATH_FLAGS := -ffast-math -mrecip=div,sqrt
VX_CFLAGS += $(FASTMATH_FLAGS)

OPTS ?= -n4096

KERNEL_LIB := vortex2

include ../common.mk

CHECK_LOWERING := $(SRC_DIR)/check_lowering.sh

# The same kernel with fast math but no -mrecip, and with neither, compiled
# only to check what they keep on the FPU and in libm.
kernel_nomrecip.o: $(VX_SRCS) $(VX_HDRS) $(CONFIG_STAMP)
	$(VX_CXX) $(filter-out -mrecip=%,$(VX_CFLAGS)) -c $(VX_SRCS) -o $@

kernel_ieee.o: $(VX_SRCS) $(VX_HDRS) $(CONFIG_STAMP)
	$(VX_CXX) $(filter-out $(FASTMATH_FLAGS),$(VX_CFLAGS)) -c $(VX_SRCS) -o $@

# Each operation but sqrtf lowers to its own TFU instruction; without -mrecip
# divide and reciprocal square root stay on the FPU too; without fast math
# nothing uses the TFU.
tfu-lowered: vx_start.o kernel_nomrecip.o kernel_ieee.o
	@fail=0; \
	$(CHECK_LOWERING) tfu $(LLVM_PATH)/bin kernel.o || fail=1; \
	$(CHECK_LOWERING) fpu $(LLVM_PATH)/bin kernel_nomrecip.o || fail=1; \
	$(CHECK_LOWERING) none $(LLVM_PATH)/bin kernel_ieee.o || fail=1; \
	exit $$fail

run-simx run-rtlsim: tfu-lowered

.PHONY: tfu-lowered
