# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Bindless textureLod in a compute shader -- the samples descriptor-mode TEX
# serves (VX_ISA_EXT_TEX_DESC): five formats (8-bit, sRGB, half floats, BC1),
# NPOT shapes, 2D-array views, depth compare (sampler2DShadow, four compare
# ops), 1/2/4/32 handles per warp, nested divergence, a
# dynamically uniform index (fixed, and changing per loop trip) and
# descriptors rewritten between submissions (update-after-bind), against
# exact references within the TEX unit's
# precision classes. Runs on any device: without the extension the software
# sampler serves the same samples.
#
#   make run-simx                          -- all cases
#   make run-simx TEX_FMT=1                -- on descriptor-mode TEX (XLEN 32); the
#                                             run must report descriptor lookups
#   NO_TEX_DESC=1                          -- the driver's software fallback
#   OPTS="<case>"                          -- one case (h1 h2 h4 h32 nest array
#                                             uni rewrite rewrite4 alias lvl
#                                             shadow uniloop)
#   OPTS="-k"                              -- known-bad control: the reference
#                                             reads the next texture
#   TEX_DESC_SLOTS=<n>                     -- an <n>-slot descriptor cache
#   TEX_DESC_BAD=<n> / TEX_DESC_BAD_CSRW=1 -- the descriptor cache's / the
#                                             driver's known-bad controls
#                                             (tests/vulkan/common.mk)

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := tex_desc

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/tex_desc.comp

LDLIBS += -lm

# Descriptor mode comes with TEX_FMT at XLEN 32 (misa bit 32+22).
ifeq ($(XLEN),32)
ifeq ($(filter 1,$(NO_TEX) $(NO_TEX_DESC))$(filter 0,$(TEX_FMT)),)
EXPECT_TEX_DESC := 1
endif
endif

include ../common.mk
