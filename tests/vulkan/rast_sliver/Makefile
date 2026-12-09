# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Near-degenerate triangles (two vertices a thousandth of a pixel apart) must not
# cover any pixel outside their own bounding box.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- draw the slivers and check every pixel

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := rast_sliver

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/rast_sliver.vert $(SRC_DIR)/rast_sliver.frag

LDLIBS += -lm

include ../common.mk
