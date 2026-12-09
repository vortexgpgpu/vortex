ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# The primitive-order merge orders rasterizer-launched fragment warps, so the
# test needs the RASTER unit; TEX and OM come along so it shares the gfx_draw3d
# build configuration.
CONFIGS := $(if $(findstring -DVX_CFG_EXT_RASTER_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_RASTER_ENABLE)

PROJECT := gfx_frag_order

SRC_DIR := $(VORTEX_HOME)/tests/graphics/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

VX_CFLAGS += -I$(VORTEX_HOME)/sw/common

CXXFLAGS += -I$(VORTEX_HOME)/sw/common

KERNEL_LIB := vortex2

OPTS ?=

include ../common.mk
