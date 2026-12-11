# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Anisotropic filtering composed from vx_tex probes on the TEX unit
# (VORTEXPIPE_TEX_ANISO=a_lazy), byte-equal to the software route, over probe
# counts, filters, wraps, formats, NPOT, bias and LOD clamps; three cases also
# carry an absolute answer for the footprint both routes share.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- every case at 64x64 (the CI mode), on functional 32x32 SimX
#   make run-rtlsim OPTS="-q" -- the 9-case rtlsim subset at 32x32
#
# SimX runs it functionally (TIMED=1 for the timed model) on a 32x32 core (WIDE,
# the CTS device shape: 32-lane warps, so N diverges across eight quads): the
# subject is the bytes the two routes produce, which timing does not change, and
# the software route's footprint walks are the cost (~40 min per route on the
# timed 4x4 model, ~10 min here). Cycle counts come from tex_aniso_perf. rtlsim
# keeps the default core.
TIMED ?= 0
ifneq ($(TIMED),1)
CONFIGS += -DSIMX_FUNCTIONAL
endif
ifeq ($(filter run-rtlsim,$(MAKECMDGOALS)),)
WIDE ?= 1
endif

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := tex_aniso_ff

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/tex_aniso_ff.vert \
           $(SRC_DIR)/tex_aniso_ff.frag \
           $(SRC_DIR)/tex_aniso_ff_bias.frag

LDLIBS += -lm

include ../common.mk

$(PROJECT): $(VORTEX_HOME)/tests/vulkan/vkmini.h
