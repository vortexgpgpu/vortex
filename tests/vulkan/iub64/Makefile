# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# iub64 -- 64-bit members of an inline uniform block that the driver packs at
# an offset that is 4 modulo 8 in its descriptor-set storage, read on the
# device and checked exactly. IUB64_BITE=1 builds every expectation wrong:
# the known-bad control.

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := iub64

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/iub64.comp

GLSLC := glslc --target-env=vulkan1.3

include ../common.mk
