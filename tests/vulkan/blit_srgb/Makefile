# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# vkCmdBlitImage between sRGB images must not lose precision: a mirrored NEAREST
# blit of every 8-bit sRGB code into the same format must reproduce each texel.
#
#   make            -- build the host binary
#   make run-simx   -- run every case and check every texel

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := blit_srgb

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS :=

include ../common.mk
