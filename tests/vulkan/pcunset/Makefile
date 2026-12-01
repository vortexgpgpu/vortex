# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Unset push constants read as 0, as on lavapipe.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- run the case via vortexpipe on SimX

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := pcunset

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/pcunset.comp

include ../common.mk
