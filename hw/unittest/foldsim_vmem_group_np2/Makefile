ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# Two members of 3 instances (the layout's multiply), a 40-bit member with byte enables, a 32-line cache, read-first.
PROJECT := foldsim_vmem_group_np2

RTL_DIR := $(VORTEX_HOME)/hw/rtl
FOLDSIM_RTL_DIR := $(FOLDSIM_SHELL)/rtl

SRC_DIR := $(VORTEX_HOME)/hw/unittest/foldsim_vmem_group

# The setup (foldsim_vmem_group_tb.sv and main.cpp's table), to both sides.
CFG := 2

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -DVG_CFG=$(CFG) -I$(FOLDSIM_SHELL)/include

SRCS := $(SRC_DIR)/main.cpp

DBG_TRACE_FLAGS :=

RTL_INCLUDE := -I$(FOLDSIM_RTL_DIR) -I$(SRC_DIR) -I$(RTL_DIR)
CONFIGS += -DVG_CFG_$(CFG)

TOP := foldsim_vmem_group_tb

include ../common.mk
