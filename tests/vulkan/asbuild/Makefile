# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Acceleration structures built, copied and serialized on the device, traced
# by ray queries on the RTU: build -> trace; the TLAS rebuilt with its instances
# moved; compacted copies; serialize -> deserialize with the BLAS moved; the
# compacted and serialization sizes; triangle positions fetched from the BLAS.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- trace on the RTU via vortexpipe and compare

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

CONFIGS := $(if $(findstring -DVX_CFG_EXT_RTU_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_RTU_ENABLE)
CONFIGS := $(if $(findstring VX_CFG_RTU_BVH_WIDTH,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_RTU_BVH_WIDTH=4)

# The build kernels need a 1024-wide workgroup to run on the device: the 32x32
# core, with STRICT holding every launch -- builds, encodes and queries -- there.
WIDE := 1
STRICT := 1

PROJECT := asbuild

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/asbuild.comp

GLSLC := glslc --target-env=vulkan1.2

include ../common.mk
