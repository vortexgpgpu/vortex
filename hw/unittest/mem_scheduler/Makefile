ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := mem_scheduler

RTL_DIR := $(VORTEX_HOME)/hw/rtl
SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(VORTEX_HOME)/hw/unittest/common

SRCS := $(SRC_DIR)/main.cpp

RTL_INCLUDE := -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(RTL_DIR)/libs

# four lanes over two channels, whole responses: a request splits into two
# batches that the response must rejoin
PARAMS += -GCORE_REQS=4 -GMEM_CHANNELS=2 -GWORD_SIZE=4 -GTAG_WIDTH=8 -GRSP_PARTIAL=0

TOP := VX_mem_scheduler

include ../common.mk
