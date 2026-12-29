ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := dogfood

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

HDRS := $(SRC_DIR)/testcases.h $(SRC_DIR)/common.h
VX_HDRS := $(SRC_DIR)/common.h

# gbar needs a multi-core device; run it with -tgbar and --cores=2 or more
OPTS ?= -n64 -xgbar

KERNEL_LIB := vortex2

include ../common.mk