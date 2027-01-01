# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Device / llvmpipe / device interleave against one storage buffer, and within
# one transform-feedback capture segment. Covers the driver's invalidation of
# its device copy when work runs on the CPU fallback, which writes host memory
# with no gallium transfer to interpose on, and the capture's filled sizes
# handed from the device to llvmpipe and back.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- run the three dispatches + check the result is i+3

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := fallback_mix

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

# Where the 128-wide middle dispatch does not fit one CTA it MUST really execute
# on llvmpipe: strict mode turns the fallback into a no-op, and a no-op cannot
# write the host buffer behind the driver's back, which is the exact situation
# under test. Set before common.mk.
STRICT := 0
# The compute part: dispatches 1 and 3 on the device, 2 on llvmpipe. The
# capture part: draws 1, 2 and 4 on the device, 3 (its vertex buffer is null)
# on llvmpipe. Dispatch 2's 128-wide workgroup reaches llvmpipe only where it
# does not fit one CTA; on a core that holds it (a part profile, WIDE) all three
# dispatches run on the device.
EXPECT_ATTRIB = $(if $(call cta_fits,128),launches=3/3_draws=0/0,launches=2/3_draws=0/0) launches=0/0_draws=3/4
EXPECT_CPU = $(if $(call cta_fits,128),,workgroup-size=1) vertex-input=1

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/add1.comp $(SRC_DIR)/add1_shared.comp \
           $(SRC_DIR)/xfbmix_a.vert $(SRC_DIR)/xfbmix_b.vert $(SRC_DIR)/xfbmix.frag \
           $(SRC_DIR)/xfbmix_c.vert \
           $(SRC_DIR)/xfbmix_gv.vert $(SRC_DIR)/xfbmix_ga.geom $(SRC_DIR)/xfbmix_gb.geom \
           $(SRC_DIR)/xfbmix_gc.vert

include ../common.mk
