ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := gfx_depth_plane

SRC_DIR := $(VORTEX_HOME)/tests/unittest/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp
# The geometry unit's table reciprocal (setup_div_geom).
SRCS += $(SW_COMMON_DIR)/tfu.cpp

# gfx_setup.h pulls in vx_gfx_abi.h and the generated VX_types.h (build sw/).
CXXFLAGS += -I$(THIRD_PARTY_DIR) -I$(ROOT_DIR)/sw -I$(VORTEX_HOME)/sw/kernel/include

include ../common.mk
