ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := fmaf

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

OPTS ?= -n256

KERNEL_LIB := vortex2

include ../common.mk

# fmaf and __builtin_fmaf must compile to an inline fmadd.s: a kernel that links
# libm's fmaf (the call -fmath-errno makes) fails before it runs.
fmaf-inline: kernel.dump
	@if grep -q '<fmaf>' kernel.dump; then \
		echo "FAILED: the kernel calls libm fmaf instead of an inline fmadd.s"; exit 1; \
	fi

run-simx run-rtlsim: fmaf-inline

.PHONY: fmaf-inline
