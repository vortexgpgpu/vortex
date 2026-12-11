# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# 32-bit exp2, log2 and pow within Vulkan's precision, computed on the device
# without libm's soft-double routines.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- 4096 triples checked against double references

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := transc

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/transc.comp

LDLIBS := -lm

# The whole run retires about 0.36M instructions with exp2/log2/pow inline;
# through libm's powf/exp2f/log2f (double arithmetic in software on a core
# without D) it retired 13.2M.
EXPECT_MAX_INSTRS := 1000000

include ../common.mk
