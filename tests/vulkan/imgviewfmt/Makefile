# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Storage-image stores through a format qualifier other than the view's encode
# the view's format and stay inside the image.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- store every texel + check the view encodings and the guard

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := imgviewfmt

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/imgviewfmt.comp

include ../common.mk
