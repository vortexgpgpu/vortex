# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Short and narrow colour attachments (256x1, 128x16, 16x256, 300x17, ...) must be
# drawn in full: one full-screen triangle, every pixel checked exactly.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- draw every target shape and check every pixel

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := short_rt

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/short_rt.vert $(SRC_DIR)/short_rt.frag

include ../common.mk
