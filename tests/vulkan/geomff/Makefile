# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Geometry front-end cases (small-primitive cull under 4x MSAA, primitive order
# of neighbouring records, record coherence for the fragment stage, the
# guard-band fallback to float edges), each against a host reference. OPTS="-c
# <case>" runs one. With GEOM=1 the run must show the small-primitive cull
# dropping records (the launch log's geom_small_culled).
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- run the cases via vortexpipe on SimX

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := geomff

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/geomff.vert \
           $(SRC_DIR)/geomff.frag

LDLIBS += -lm

GEOM_CULL_CHECK := $(and $(filter 1,$(GEOM)),$(filter smallcull,$(OPTS)))
ifneq ($(GEOM_CULL_CHECK),)
EXPECT_MATCH := geom_small_culled=[1-9]
endif

include ../common.mk

ifneq ($(GEOM_CULL_CHECK),)
RUN_ENV += VX_SIMX_LAUNCH_LOG=1
endif
