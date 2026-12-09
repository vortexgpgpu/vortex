ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := serial_div

RTL_DIR := $(VORTEX_HOME)/hw/rtl

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

# The operand width; a build is one width: clean before changing it.
WIDTH ?= $(XLEN)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -DWIDTH=$(WIDTH)

SRCS := $(SRC_DIR)/main.cpp

RTL_PKGS :=

RTL_INCLUDE := -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(RTL_DIR)/libs

TOP := VX_serial_div

PARAMS := -GWIDTHN=$(WIDTH) -GWIDTHD=$(WIDTH) -GWIDTHQ=$(WIDTH) -GWIDTHR=$(WIDTH) -GLANES=1

include ../common.mk
