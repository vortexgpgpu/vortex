# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Sampling of the formats the TEX format extension decodes (BC1-7, half and
# packed float, sRGB, snorm, 8-bit and packed 16-bit, A8): nearest passes within
# each format's representation bound and filtered passes within its class's
# precision contract, against references from the format definitions. Runs on
# any device: without the extension the software sampler serves these formats.
#
#   make run-simx               -- the smoke group (rgba8 bc1 rgba16f), the
#                                  suite's and isa runs' default
#   make run-simx OPTS=all      -- full mode: all 41 formats (about 41 x 3-5 min
#                                  of SimX on a loaded host; outside CI's 1800 s)
#   make run-simx TEX_FMT=1     -- on the TEX format extension, and bit-exact
#                                  against the unit's golden decode (-g)
#   OPTS="<group>"              -- one CI group: narrow8 pack565 pack4444 bc123
#                                  bc123s bc45 half srgbsn bptc (together all 41
#                                  formats; ci/testcases/vulkan.yaml tex_fmt-*)
#   OPTS="<case>"               -- one format
#   OPTS="<case> -n 16 -r 32"   -- TEX-bound timing: 16 samples per fragment
#   OPTS="-k"                   -- known-bad control: a reference one texel off
#   OPTS="<group> -i"           -- the implicit-LOD passes: the route vortexpipe
#                                  composes on the TEX unit (isotropic arm and
#                                  4 anisotropic probes), same bounds

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := tex_fmt

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/tex_fmt.vert $(SRC_DIR)/tex_fmt.frag $(SRC_DIR)/tex_fmt_arr.frag $(SRC_DIR)/tex_fmt_imp.frag

LDLIBS += -lm

ifeq ($(TEX_FMT),1)
override OPTS += -g
# Without the unit's BC6H/BC7 decoders those formats sample in software: -g
# (the unit's golden decode) does not apply to them.
ifeq ($(TEX_FMT_BPTC),0)
override OPTS += -b
endif
endif

include ../common.mk
