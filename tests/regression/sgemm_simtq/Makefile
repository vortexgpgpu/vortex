ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := sgemm_simtq

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

OPTS ?= -m128 -n128 -k64

KERNEL_LIB := vortex2

# The port models 32-thread warps; its default 128x128 CTA is 8 warps with a 17 KB K-tile pair
CONFIGS := $(if $(findstring -DVX_CFG_NUM_THREADS=,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_NUM_THREADS=32)
CONFIGS := $(if $(findstring -DVX_CFG_NUM_WARPS=,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_NUM_WARPS=8)
CONFIGS := $(if $(findstring -DVX_CFG_LMEM_LOG_SIZE=,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_LMEM_LOG_SIZE=15)

# extra kernel compiler flags (codegen experiments)
VX_CFLAGS += $(KFLAGS)

# GEN: the main loop comes from gen_mainloop.py, generated for these CONFIGS
ifneq ($(findstring -DGEN,$(CONFIGS)),)
VX_HDRS := sgemm_simt_gen.h
VX_CFLAGS += -I.
endif

include ../common.mk

ifneq ($(findstring -DGEN,$(CONFIGS)),)
sgemm_simt_gen.h: $(SRC_DIR)/gen_mainloop.py $(CONFIG_STAMP)
	python3 $< $(CONFIGS) > $@
endif
