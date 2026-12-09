# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# ubo8 -- uniform buffers smaller than a dword (a 2-byte i8vec2 block and a
# 3-byte block of three int8_t), read on the device and checked exactly.
# UBO8_BITE=1 builds every expectation wrong: the known-bad control.

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := ubo8

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/ubo8.comp

GLSLC := glslc --target-env=vulkan1.2

include ../common.mk
