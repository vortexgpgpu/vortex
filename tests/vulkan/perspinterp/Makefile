# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Perspective-correct varyings and texture coordinates under a large w spread
# (guards the 2DH barycentric planes against an affine screen-space rewrite).

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := perspinterp

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c
LDLIBS += -lm

SHADERS := $(SRC_DIR)/perspinterp.vert $(SRC_DIR)/perspinterp.frag

include ../common.mk

# The shared boilerplate is part of the program.
$(PROJECT): $(VORTEX_HOME)/tests/vulkan/vkmini.h
