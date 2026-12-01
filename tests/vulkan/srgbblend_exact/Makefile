# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Blending into an sRGB attachment must keep every 8-bit sRGB code: identity
# blends (src ONE + dst ONE over a zero source, src ONE + dst ZERO) of all 256
# codes, RGBA and BGRA sRGB.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- run and check every texel

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := srgbblend_exact

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/srgbblend_exact.vert $(SRC_DIR)/srgbblend_exact.frag

LDLIBS += -lm

include ../common.mk
