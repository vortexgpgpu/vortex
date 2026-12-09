# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Part 2 of 2 of tex_aniso_ff for the FPGA backends (opae, xrt): the same
# program, run on the odd-numbered of its 32 cases (-c). The two parts
# together compare every case once, each case on every route as the whole test
# does; simx and rtlsim run the whole test.
#
#   make            -- build the host binary + SPIR-V
#   make run-xrt    -- run under vortexpipe and compare

TIMED ?= 0
ifneq ($(TIMED),1)
CONFIGS += -DSIMX_FUNCTIONAL
endif
ifeq ($(filter run-rtlsim,$(MAKECMDGOALS)),)
WIDE ?= 1
endif

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := tex_aniso_ff_p2
SRC_DIR := $(VORTEX_HOME)/tests/vulkan/tex_aniso_ff
SRCS := $(SRC_DIR)/main.c
SHADERS := $(SRC_DIR)/tex_aniso_ff.vert \
           $(SRC_DIR)/tex_aniso_ff.frag \
           $(SRC_DIR)/tex_aniso_ff_bias.frag
OPTS ?= -c 1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31
LDLIBS += -lm

include ../common.mk

$(PROJECT): $(VORTEX_HOME)/tests/vulkan/vkmini.h
