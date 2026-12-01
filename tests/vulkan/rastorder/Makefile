# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Primitive order through the RASTER unit's record fetch: a later primitive
# whose record is already in the rcache must not overtake earlier ones whose
# records miss. FF_RASTER: the subject is the hardware rasterizer.
#
#   make run-simx / make run-rtlsim

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := rastorder

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/rastorder.vert $(SRC_DIR)/rastorder.frag

FF_RASTER := 1

include ../common.mk

# The shared boilerplate is part of the program.
$(PROJECT): $(VORTEX_HOME)/tests/vulkan/vkmini.h
