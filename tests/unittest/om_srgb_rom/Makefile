ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := om_srgb_rom

SRC_DIR := $(VORTEX_HOME)/tests/unittest/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

# gfx_sw.h pulls in cocogfx (third_party) and the generated VX_types.h (build sw/).
CXXFLAGS += -I$(THIRD_PARTY_DIR) -I$(ROOT_DIR)/sw
CXXFLAGS += -DOM_SRGB_VH='"$(VORTEX_HOME)/hw/rtl/om/VX_om_srgb.vh"'

include ../common.mk
