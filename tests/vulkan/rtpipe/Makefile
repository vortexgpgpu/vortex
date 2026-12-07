# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# vkCmdTraceRaysKHR with raygen, miss, closest-hit, any-hit, intersection and
# callable shaders: any-hit alpha test and terminate, procedural hits with and
# without any-hit, both miss shaders, closest-hit shaders that trace again
# (recursion depth 3), a callable calling a callable, sbtRecordOffset/stride
# indexing and shader-record data, an opaque/non-opaque tie at one distance and
# per-lane ray flags within a warp. Every launch cell's record is compared
# against the host's own traversal.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- trace on the RTU via vortexpipe and compare

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# The device advertises VX_ISA_EXT_RTU only when the runtime is built with it.
CONFIGS := $(if $(findstring -DVX_CFG_EXT_RTU_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_RTU_ENABLE)
CONFIGS := $(if $(findstring VX_CFG_RTU_BVH_WIDTH,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_RTU_BVH_WIDTH=4)

# The acceleration-structure build kernels need a 1024-wide workgroup to run on
# the device, so the test runs on the 32x32 core and STRICT holds every launch
# -- the builds and the trace -- to the device.
WIDE := 1

# RQFALL=1: chit0 holds five ray queries open at once (rtpipe_chit0_rq.rchit),
# more traces than a warp may hold; the launch must fall back to llvmpipe with
# lavapipe's software traversal, while the acceleration-structure builds stay on
# the device.
RQFALL ?= 0
ifeq ($(RQFALL),1)
CHIT0 := rtpipe_chit0_rq.rchit
STRICT := 0
EXPECT_ATTRIB := launches=28/32_draws=0/0
else
CHIT0 := rtpipe_chit0.rchit
STRICT := 1
# The indirect traces take their size from device memory on the command
# processor: nothing reads the records on the host.
EXPECT_NO_HOSTREAD := 1
endif

# Without the RTU (NO_RTU=1) the device offers no ray-tracing pipeline --
# lavapipe's own is a recursive call graph the device does not run -- so the
# run checks that VK_KHR_ray_tracing_pipeline and its dependents are absent
# instead of tracing.
ifeq ($(NO_RTU),1)
OPTS += --expect-no-rtpipe
EXPECT_NO_HOSTREAD :=
EXPECT_ATTRIB :=
endif

PROJECT := rtpipe

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

# Order matters: main.c takes the stages in this order.
SHADERS := $(SRC_DIR)/rtpipe.rgen \
           $(SRC_DIR)/rtpipe_miss0.rmiss \
           $(SRC_DIR)/rtpipe_miss1.rmiss \
           $(SRC_DIR)/$(CHIT0) \
           $(SRC_DIR)/rtpipe_chit1.rchit \
           $(SRC_DIR)/rtpipe_chit2.rchit \
           $(SRC_DIR)/rtpipe_ahit1.rahit \
           $(SRC_DIR)/rtpipe_ahit2.rahit \
           $(SRC_DIR)/rtpipe.rint \
           $(SRC_DIR)/rtpipe_call0.rcall \
           $(SRC_DIR)/rtpipe_call1.rcall

GLSLC := glslc --target-env=vulkan1.2

LDLIBS += -lm

include ../common.mk

$(SPVS): $(SRC_DIR)/rtpipe.glsl $(SRC_DIR)/rtpipe_hit.glsl
