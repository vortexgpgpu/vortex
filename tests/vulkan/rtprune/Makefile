# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# VK_KHR_ray_query on the PRISM RTU: traversal pruning against the held
# candidate. A stack of non-opaque triangles (the dEQP-VK.ray_query.stress
# geometry); each ray's query skips its own triangle and must commit the next
# one up, which its first walk pruned while it held the skipped candidate. The
# rq_* intrinsics are lowered to RTU vx_rt_* ops and the host AS is transcoded
# to a CW-BVH4 scene; see main.c.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- trace the rays on the RTU via vortexpipe
#
# NOTE: requires an RTU-enabled mesa-vortex install (pass MESA_PATH=<rtu
# prefix>); the RTU simx is selected by the EXT_RTU_ENABLE config below.

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# Build the simx runtime with the RTU extension so the device advertises
# VX_ISA_EXT_RTU; without it vortexpipe sees has_rtu=0 and lavapipe expands
# the ray query to a software BVH walk that falls back to llvmpipe.
CONFIGS := $(if $(findstring -DVX_CFG_EXT_RTU_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_RTU_ENABLE)

PROJECT := rtprune

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/rtprune.comp

LDLIBS := -lm

# rayQueryEXT needs SPIR-V 1.4 -- compile against the Vulkan 1.2 env.
GLSLC := glslc --target-env=vulkan1.2

# The acceleration-structure build kernels need a 1024-wide workgroup to run on
# the device, so the test runs on the 32x32 core and STRICT holds every launch
# -- the builds, the encode and the query -- to the device.
WIDE := 1
STRICT := 1

# Box tests per traced ray, from the RTU counters: a walk that pruned nothing
# would visit every box up the stack before offering each candidate: 107 a ray
# with pruning, 341 without (VX_DBG_RTU_NO_PRUNE).
EXPECT_RTU_MAX_BOX_PER_RAY := 160

include ../common.mk
