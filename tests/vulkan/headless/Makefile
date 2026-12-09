# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Headless presentation test for the vortexpipe driver: a swapchain on a
# VK_EXT_headless_surface, three frames cleared, read back and presented,
# and images released unpresented (VK_EXT_swapchain_maintenance1).
#
#   make            -- build the host binary
#   make run-simx   -- run the case via vortexpipe on SimX

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := headless

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS :=

include ../common.mk
