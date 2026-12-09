# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Signed quad derivatives (fine + coarse), fwidth and implicit-LOD sampling at
# every pixel. The bug it guards against shows
# only where the RASTER unit pushes the fragment warps on the RTL, so CI runs it
# on rtlsim as well as SimX. FF_RASTER: a software-rasterized draw would launch
# its own one-warp CTAs and test nothing.
#
#   make run-simx / make run-rtlsim

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := quadderiv

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/quadderiv.vert $(SRC_DIR)/quadderiv.frag

FF_RASTER := 1

include ../common.mk

# The shared boilerplate is part of the program.
$(PROJECT): $(VORTEX_HOME)/tests/vulkan/vkmini.h
