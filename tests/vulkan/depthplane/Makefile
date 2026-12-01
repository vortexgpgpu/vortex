# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Depth-plane precision test for the vortexpipe driver: triangles the far
# plane clips under a reversed-depth projection, leaving a vertex tens of
# thousands of pixels off screen, must still get the exact window depth at
# every covered pixel, in a D32_SFLOAT and a D24_UNORM_S8_UINT attachment.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- run the case via vortexpipe on SimX

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := depthplane

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/depthplane.vert \
           $(SRC_DIR)/depthplane.frag

LDLIBS += -lm

include ../common.mk
