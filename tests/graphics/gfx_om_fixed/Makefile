ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := gfx_om_fixed

SRC_DIR := $(VORTEX_HOME)/tests/graphics/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

VX_CFLAGS += -I$(VORTEX_HOME)/sw/common -I$(THIRD_PARTY_DIR)

# The merges are the software output-merger's (gfx_sw.h), which has the
# divergence-bbs build contract; each format's checks are one function whose
# inlined merges run past libgfx_sw.mk's bound, so it is raised as the driver
# raises it for a fragment kernel.
include $(VORTEX_HOME)/sw/gfx/libgfx_sw.mk
VX_CFLAGS += $(LIBGFX_SW_VX_CFLAGS) -mllvm -vortex-divergence-max-bbs=65536

CXXFLAGS += -I$(VORTEX_HOME)/sw/common -I$(THIRD_PARTY_DIR)

KERNEL_LIB := vortex2

OPTS ?= -n 16

include ../common.mk
