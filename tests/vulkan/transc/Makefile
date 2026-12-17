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

SHADERS := $(SRC_DIR)/transc.comp $(SRC_DIR)/divsqrt.comp $(SRC_DIR)/precise.comp

LDLIBS := -lm

# exp2, log2 and pow retire about 0.36M instructions inline;
# through libm's powf/exp2f/log2f (double arithmetic in software on a core
# without D) it retired 13.2M.
EXPECT_MAX_INSTRS := 1000000

include ../common.mk

# sqrt stays on the FPU whatever the device's rates, and so does every divide
# the shader marks precise.
TFU_OPS := transc/:ex2,lg2 divsqrt/:rcp,rsqrt,fsqrt precise/:fdiv,fsqrt
include $(VORTEX_HOME)/tests/tfu_check.mk
