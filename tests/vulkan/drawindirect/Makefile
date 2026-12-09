# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# vkCmdDrawIndirect for the vortexpipe driver: two draws whose parameters come
# from a buffer, each compared against the direct draw of the same triangle,
# and two vkCmdDrawIndirectCount draws whose count comes from a buffer.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- run the cases via vortexpipe on SimX

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := drawindirect

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

SHADERS := $(SRC_DIR)/drawindirect.vert \
           $(SRC_DIR)/drawindirect_xfb.vert \
           $(SRC_DIR)/drawindirect.frag

# The byte-count draws read their counter on the device. BYTECOUNT_BOUND sizes
# the driver's device draw (VORTEXPIPE_BYTECOUNT_BOUND); past it the host reads
# the counter and draws the rest.
ifndef BYTECOUNT_BOUND
# The device read the counters: a driver that reports no byte-count reads at
# all (one that reads them on the host) does not pass.
EXPECT_NO_HOSTREAD := 1
EXPECT_LINES ?= vortexpipe-hostread:_dispatch=0_cond=0_mesh=0_bytecount=0
endif

include ../common.mk

# After common.mk, which sets RUN_ENV afresh.
ifdef BYTECOUNT_BOUND
RUN_ENV += VORTEXPIPE_BYTECOUNT_BOUND=$(BYTECOUNT_BOUND)
endif
