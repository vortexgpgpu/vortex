ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := tex_desc

RTL_DIR := $(VORTEX_HOME)/hw/rtl
SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(VORTEX_HOME)/sim/simx/tex

SRCS := $(SRC_DIR)/main.cpp

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/tex -I$(SRC_DIR)
# FMT=0: the unit without the format extension (4-byte tcache words: a fill
# reads 25 of them).
CONFIGS += -DVX_CFG_EXT_TEX_ENABLE
ifeq ($(FMT),0)
CONFIGS += -DVX_CFG_EXT_TEX_FMT_DISABLE
else
CONFIGS += -DVX_CFG_EXT_TEX_FMT_ENABLE
endif
# the packages' parameters the stage alone does not read (and VX_dp_ram's INIT_*
# outside synthesis under ASIC)
PARAMS += -Wno-UNUSEDPARAM

# ASIC=1: the slot row holds the mip offsets (the ASIC form); otherwise the
# FPGA form's per-lane banks. BAD=<n>: an RTL known-bad control (the testbench's
# reference model stays the good one), which must fail.
ifeq ($(ASIC),1)
VL_FLAGS += -DASIC
CXXFLAGS += -DTB_ASIC
endif
BAD ?= 0
ifneq ($(BAD),0)
VL_FLAGS += -DVX_DBG_TEX_DESC_BAD=$(BAD)
endif
SLOTS ?= 0
ifneq ($(SLOTS),0)
VL_FLAGS += -DVX_DBG_TEX_DESC_SLOTS=$(SLOTS)
CXXFLAGS += -DVX_DBG_TEX_DESC_SLOTS=$(SLOTS)
endif

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/tex/VX_tex_pkg.sv

TOP := VX_tex_desc_top

include ../common.mk
