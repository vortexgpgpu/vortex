# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# VK_KHR_ray_query test that actually runs on the PRISM RTU, with a ray
# configuration that differs between the lanes of a warp: each invocation picks
# its own TLAS, cull mask and ray flags, so the driver traces with the per-lane
# form (TRACE.PL). A 4x4=16-thread workgroup fits one Vortex CTA at the default
# 4 threads x 4 warps, so the ray-query compute shader is dispatched on the
# Vortex cores. The rq_* intrinsics are lowered to RTU vx_rt_* ops
# (vp_nir_lower_ray_tracing_to_rtu), and the host AS is transcoded to a CW-BVH4
# scene (vp_launch.c); the RTU walker resolves the hits, and every pixel is
# checked against the host's own intersection.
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

PROJECT := rtquery

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/rtquery.comp

LDLIBS := -lm

# rayQueryEXT needs SPIR-V 1.4 -- compile against the Vulkan 1.2 env.
GLSLC := glslc --target-env=vulkan1.2

# The ray-query compute shader runs on the RTU. On the default core lavapipe's
# acceleration-structure build kernels are wider than a workgroup the device
# runs, so they fall back to llvmpipe and STRICT stays 0. WIDE=1 fits them, and
# STRICT then makes a build that did not run on the device fail the test.
ifeq ($(WIDE),1)
STRICT := 1
else
STRICT := 0
endif

include ../common.mk
