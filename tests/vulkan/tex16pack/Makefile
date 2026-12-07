# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Texel fetches narrowed to 16-bit destinations (results feeding only
# packHalf2x16) return the texels' half values.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- fetch every texel two ways + check the packed half bits

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := tex16pack

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/tex16pack.comp

include ../common.mk
