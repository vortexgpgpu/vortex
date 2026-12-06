ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# MSTAGE: the multistage main loop's copies need the cp.async extension
ifneq ($(findstring -DMSTAGE,$(CONFIGS)),)
CONFIGS := $(if $(findstring -DVX_CFG_EXT_CPA_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_CPA_ENABLE)
endif

PROJECT := sgemm_simt

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

OPTS ?= -m128 -n128 -k64

KERNEL_LIB := vortex2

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
