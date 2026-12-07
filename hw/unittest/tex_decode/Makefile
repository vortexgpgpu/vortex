ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := tex_decode

RTL_DIR := $(VORTEX_HOME)/hw/rtl
SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(THIRD_PARTY_DIR)

SRCS := $(SRC_DIR)/main.cpp

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/tex -I$(SRC_DIR)
VL_FLAGS += -I$(ROOT_DIR)/hw
VL_FLAGS += -DVX_CFG_EXT_TEX_ENABLE -DVX_CFG_EXT_TEX_FMT_ENABLE -DVX_CFG_TEX_FMT_BPTC_ENABLE
# the deep instance's registers (TEX_DEC_DEEP=4..9 exercise each extra cut and the alignment)
TEX_DEC_DEEP ?= 8
VL_FLAGS += -DTEX_DEC_DEEP=$(TEX_DEC_DEEP)
CXXFLAGS += -DTEX_DEC_DEEP=$(TEX_DEC_DEEP)

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/tex/VX_tex_pkg.sv

TOP := VX_tex_decode_top

include ../common.mk
