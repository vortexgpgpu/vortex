# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# 32-bit exp2, log2, pow, divide, inversesqrt and sqrt within Vulkan's precision,
# computed on the device without libm's soft-double routines, each on the unit
# the driver should choose for the device (TFU_OPS).
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- 4096 inputs per function checked against double references

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := transc

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

# One shader per operation: in a shader of several, an operation that left the TFU
# would not show next to another that uses the same instruction.
SHADERS := exp2 log2 pow div rcp rsqrt sqrt precise_div precise_rcp precise_rsqrt precise_sqrt

LDLIBS := -lm

# The whole run retires about 0.71M instructions without the TFU; through libm's
# powf/exp2f/log2f (double arithmetic in software on a core without D), exp2,
# log2 and pow alone retired 13.2M.
EXPECT_MAX_INSTRS := 1000000

include ../common.mk

$(SPVS): %.spv: $(SRC_DIR)/transc.comp
	$(GLSLC) -DOP=f_$* $< -o $@

# sqrt stays on the FPU whatever the device's rates, and so does every divide
# the shader marks precise.
TFU_OPS := exp2/:ex2 log2/:lg2 pow/:ex2,lg2 div/:rcp rcp/:rcp rsqrt/:rsqrt sqrt/:fsqrt \
           precise_div/:fdiv precise_rcp/:fdiv precise_rsqrt/:fdiv,fsqrt precise_sqrt/:fsqrt
TFU_RUN_TARGETS := run run-simx
include $(VORTEX_HOME)/tests/tfu_check.mk
