# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# twoinst -- two VkInstances, each with a device, in one process on the
# Vortex device: the second instance's device runs while the first is alive,
# the first runs again after the second's teardown, and a third instance runs
# after the last one went. TWOINST_BITE=1 builds every expectation wrong: the
# known-bad control.

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := twoinst

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/add1.comp

include ../common.mk
