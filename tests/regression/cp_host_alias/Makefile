ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := cp_host_alias

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

# A position-dependent host keeps its heap in the low addresses device memory
# is allocated from, which is what the test needs; -rdynamic lets its
# aligned_alloc stand in for the runtime's.
CXXFLAGS += -fno-pie
LDFLAGS += -no-pie -rdynamic

KERNEL_LIB := vortex2

include ../common.mk
