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

SHADERS := $(SRC_DIR)/trig.comp

LDLIBS := -lm

# The whole run retires about 0.17M instructions with sin/cos inline;
# through libm's sinf/cosf (double arithmetic in software on a core without D)
# it retired 36.0M.
EXPECT_MAX_INSTRS := 1000000

include ../common.mk

# tan is sin / cos, an approximate divide.
TFU_OPS := trig/:trig,rcp
include $(VORTEX_HOME)/tests/tfu_check.mk
