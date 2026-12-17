# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# 32-bit sin, cos and tan within Vulkan's precision, computed on the device
# without libm's soft-double routines.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- 4096 triples checked against double references

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := trig

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

# One shader per operation: in a shader of several, an operation that left the TFU
# would not show next to another that uses the same instruction.
SHADERS := sin cos tan

LDLIBS := -lm

# The whole run retires about 0.28M instructions with sin/cos inline;
# through libm's sinf/cosf (double arithmetic in software on a core without D)
# it retired 36.0M.
EXPECT_MAX_INSTRS := 1000000

include ../common.mk

$(SPVS): %.spv: $(SRC_DIR)/trig.comp
	$(GLSLC) -DOP=f_$* $< -o $@

# tan is sin / cos, an approximate divide.
TFU_OPS := sin/:sinpi cos/:cospi tan/:sinpi,cospi,rcp
TFU_RUN_TARGETS := run run-simx
include $(VORTEX_HOME)/tests/tfu_check.mk
