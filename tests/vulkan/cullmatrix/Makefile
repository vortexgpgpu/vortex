# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Face culling and gl_FrontFacing: cull mode x front face x viewport sign,
# against the Vulkan area rule.

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := cullmatrix

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/cullmatrix.vert $(SRC_DIR)/cullmatrix.frag

FF_RASTER := 1

include ../common.mk

# The shared boilerplate is part of the program.
$(PROJECT): $(VORTEX_HOME)/tests/vulkan/vkmini.h
