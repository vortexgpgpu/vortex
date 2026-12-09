# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# UNORM8 colour store rounds to nearest on the output merger path.

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := unorm_round

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/unorm_round.vert $(SRC_DIR)/unorm_round.frag

FF_OM := 1

include ../common.mk

# The shared boilerplate is part of the program.
$(PROJECT): $(VORTEX_HOME)/tests/vulkan/vkmini.h
