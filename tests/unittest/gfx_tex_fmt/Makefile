ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := gfx_tex_fmt

SRC_DIR := $(VORTEX_HOME)/tests/unittest/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

# The golden model (gfx_frag_tex.h) pulls in cocogfx (third_party), the
# generated VX_types.h (build sw/) and vx_gfx_abi.h; the format definitions
# come from tests/vulkan/tex_fmt (tex_fmt_ref.h, Vulkan's format enums).
CXXFLAGS += -I$(THIRD_PARTY_DIR) -I$(ROOT_DIR)/sw -I$(VORTEX_HOME)/sw/kernel/include
CXXFLAGS += -I$(VORTEX_HOME)/tests/vulkan/tex_fmt

include ../common.mk
