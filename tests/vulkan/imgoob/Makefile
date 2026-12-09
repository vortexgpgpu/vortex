# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Storage-image stores outside the view, with no robustness asked for, are
# discarded: they must not land in the neighbouring images or rows.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- store past every edge + check nothing moved

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := imgoob

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

# The 16x16 workgroup the shape comes from (Quake II RTX's bloom blur) fits one
# CTA only on 32 warps x 32 threads.
WIDE := 1

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/imgoob.comp

include ../common.mk
