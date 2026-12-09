# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Fragment colour outputs past the bound attachments are discarded and the draw
# stays on the output merger. FF_OM: the subject
# is which merger the draw takes, so a software merge fails the run.
#
#   make run-simx / make run-rtlsim

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := fsout_unbound

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c
LDLIBS += -lm

SHADERS := $(SRC_DIR)/fsout_unbound.vert $(SRC_DIR)/fsout_one.frag $(SRC_DIR)/fsout_two.frag \
           $(SRC_DIR)/fsout_four.frag

FF_OM := 1

include ../common.mk

# The shared boilerplate is part of the program.
$(PROJECT): $(VORTEX_HOME)/tests/vulkan/vkmini.h
