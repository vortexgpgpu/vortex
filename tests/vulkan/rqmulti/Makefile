# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Two VK_KHR_ray_query queries open at once and proceeded in turn, on the PRISM
# RTU: the warp holds two traces, and each query's records reach the hit window
# between the other's. Runs on the 32x32 core so lavapipe's acceleration
# structure build runs on the device too, and STRICT holds every launch there.
#
#   make            -- build the host binary + SPIR-V
#   make run-simx   -- trace the rays on the RTU via vortexpipe

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

CONFIGS := $(if $(findstring -DVX_CFG_EXT_RTU_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_RTU_ENABLE)

PROJECT := rqmulti

SRC_DIR := $(VORTEX_HOME)/tests/vulkan/$(PROJECT)

SRCS := $(SRC_DIR)/main.c

# STAGGERED=1: rqmulti_staggered.comp, whose warp may hold more traces than
# the RTU gives it; vortexpipe must run its dispatch on llvmpipe, and the
# acceleration-structure builds stay on the device.
STAGGERED ?= 0
# ARRAY=1: rqmulti_array.comp, whose run-time loop initializes more queries
# than the RTU gives a warp; like STAGGERED, it must run elsewhere.
ARRAY ?= 0
# LAZY=1: rqmulti_lazy.comp, rqmulti_array.comp with its queries proceeded one
# after the other: each traces at its first proceed, and it runs on the device.
LAZY ?= 0
# LAZYBRK=1: rqmulti_lazybrk.comp, rqmulti_lazy.comp with a divergent break
# out of a proceed loop: lanes leaving take the loop's trace with them and the
# rest issue none anew; it runs on the device.
LAZYBRK ?= 0
# INDEX=1: rqmulti_index.comp, its queries in an array proceeded through an
# index that differs between lanes; it runs on the device.
INDEX ?= 0
# BREAKLOOP=1 / LAZY2=1 / LAZY3=1 / FIRSTHIT=1: rqmulti_breakloop.comp,
# rqmulti_lazy2.comp, rqmulti_lazy3.comp, rqmulti_firsthit.comp, whose warps
# may hold more traces than the RTU gives them (lanes leaving a loop with
# their trace while the others trace again; a proceed half the lanes reach
# first, with or without loops finishing the queries; a loop left on the
# first candidate);
# like STAGGERED, they must run elsewhere.
BREAKLOOP ?= 0
# LAZYLOOP=1: rqmulti_lazyloop.comp, a lazy trace the lanes going round a
# divergent loop take into a round that traces four more queries; like
# STAGGERED, it must run elsewhere.
LAZYLOOP ?= 0
# LAZYBACK=1: rqmulti_lazyback.comp, LAZYLOOP with the four fresh queries
# stopped on their candidates at once, so the five traces really overlap; it
# must run elsewhere too.
LAZYBACK ?= 0
LAZY2 ?= 0
LAZY3 ?= 0
FIRSTHIT ?= 0
# BARRIER=1|2|3: rqmulti_barN.comp, the two queries around a workgroup barrier
# (a trace issued before it, a trace with lanes still to read their terminal,
# a candidate awaiting its CONTINUE). Run without WIDE, so a workgroup spans
# several warps of one core; on the default 4x4 core the acceleration-structure
# builds then run on llvmpipe and only the query dispatch must run on the device.
BARRIER ?= 0
ifneq ($(BARRIER),0)
SHADERS := $(SRC_DIR)/rqmulti_bar$(BARRIER).comp
STRICT := 0
# The builds' 1024-wide workgroups reach llvmpipe only where they do not fit one
# CTA; on a core that holds them (a part profile) all 19 launches run on the
# device.
EXPECT_ATTRIB = $(if $(call cta_fits,1024),launches=19/19_draws=0/0,launches=1/19_draws=0/0)
EXPECT_RTU_EVICTIONS := 1
else ifeq ($(LAZY),1)
SHADERS := $(SRC_DIR)/rqmulti_lazy.comp
STRICT := 1
else ifeq ($(LAZYBRK),1)
SHADERS := $(SRC_DIR)/rqmulti_lazybrk.comp
STRICT := 1
else ifeq ($(INDEX),1)
SHADERS := $(SRC_DIR)/rqmulti_index.comp
STRICT := 1
else ifeq ($(BREAKLOOP),1)
SHADERS := $(SRC_DIR)/rqmulti_breakloop.comp
STRICT := 0
EXPECT_ATTRIB := launches=18/19_draws=0/0
else ifeq ($(LAZY2),1)
SHADERS := $(SRC_DIR)/rqmulti_lazy2.comp
STRICT := 0
EXPECT_ATTRIB := launches=18/19_draws=0/0
else ifeq ($(LAZY3),1)
SHADERS := $(SRC_DIR)/rqmulti_lazy3.comp
STRICT := 0
EXPECT_ATTRIB := launches=18/19_draws=0/0
else ifeq ($(LAZYLOOP),1)
SHADERS := $(SRC_DIR)/rqmulti_lazyloop.comp
STRICT := 0
EXPECT_ATTRIB := launches=18/19_draws=0/0
else ifeq ($(LAZYBACK),1)
SHADERS := $(SRC_DIR)/rqmulti_lazyback.comp
STRICT := 0
EXPECT_ATTRIB := launches=18/19_draws=0/0
else ifeq ($(FIRSTHIT),1)
SHADERS := $(SRC_DIR)/rqmulti_firsthit.comp
STRICT := 0
EXPECT_ATTRIB := launches=18/19_draws=0/0
else ifeq ($(ARRAY),1)
SHADERS := $(SRC_DIR)/rqmulti_array.comp
STRICT := 0
EXPECT_ATTRIB := launches=18/19_draws=0/0
else ifeq ($(STAGGERED),1)
SHADERS := $(SRC_DIR)/rqmulti_staggered.comp
STRICT := 0
EXPECT_ATTRIB := launches=18/19_draws=0/0
else
SHADERS := $(SRC_DIR)/rqmulti.comp
STRICT := 1
endif

LDLIBS := -lm

# rayQueryEXT needs SPIR-V 1.4 -- compile against the Vulkan 1.2 env.
GLSLC := glslc --target-env=vulkan1.2

ifeq ($(BARRIER),0)
WIDE := 1
endif

# The variants above that must run elsewhere do so because the RTU (misa ext
# bit 11) gives a warp a bounded number of open traces. Without it (NO_RTU)
# lavapipe's software walk has no such bound, so every query dispatch runs on
# the device.
ifeq ($(NO_RTU),1)
ifeq ($(EXPECT_ATTRIB),launches=18/19_draws=0/0)
EXPECT_ATTRIB := launches=19/19_draws=0/0
endif
endif

include ../common.mk
