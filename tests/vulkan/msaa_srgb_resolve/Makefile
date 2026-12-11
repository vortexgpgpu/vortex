# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# A 4x resolve of an sRGB attachment must keep every 8-bit sRGB code: all 256
# codes drawn with identical samples, resolved at the end of the subpass, RGBA
# and BGRA sRGB, plus a UNORM control.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- draw, resolve and check every texel

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := msaa_srgb_resolve

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/msaa_srgb_resolve.vert $(SRC_DIR)/msaa_srgb_resolve.frag

LDLIBS += -lm

include ../common.mk
