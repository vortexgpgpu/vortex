# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# PERF WORKLOAD ONLY -- not a correctness test, and deliberately absent from the
# suite list (tests/vulkan/Makefile) and from CI: its only check is that the
# plane drew. Anisotropic correctness is tests/vulkan/tex_aniso_ff (byte-equal to
# the software route, with negative controls) and tests/vulkan/tex_aniso.
#
# Anisotropic-filtering workload: a ground plane in perspective (and a
# two-texture material variant), maxAnisotropy from TEXAN_N; the raw image goes
# to TEXAN_DUMP for offline comparison. See main.c.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- run via vortexpipe on SimX

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := tex_aniso_perf

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/tex_aniso_perf.vert \
           $(SRC_DIR)/tex_aniso_perf.frag \
           $(SRC_DIR)/tex_aniso_mat.frag

include ../common.mk
