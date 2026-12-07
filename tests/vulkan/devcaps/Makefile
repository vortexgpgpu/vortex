# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Which devices vortexpipe offers: a device
# without the RISC-V A extension is refused at open, with an error naming it.
#
#   make run-simx            -- A on, no VM: offered, and draws correctly
#   make run-simx NO_A=1     -- no A: no physical device, refusal logged

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := devcaps

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c
LDLIBS += -lm

SHADERS := $(SRC_DIR)/devcaps.vert $(SRC_DIR)/devcaps.frag

ifeq ($(NO_A),1)
OPTS += --expect-refusal
endif

include ../common.mk

# The shared boilerplate is part of the program.
$(PROJECT): $(VORTEX_HOME)/tests/vulkan/vkmini.h
