ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := tex_wide

RTL_DIR := $(VORTEX_HOME)/hw/rtl
SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(THIRD_PARTY_DIR)

SRCS := $(SRC_DIR)/main.cpp

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/tex -I$(SRC_DIR)
VL_FLAGS += -I$(ROOT_DIR)/hw
VL_FLAGS += -DVX_CFG_EXT_TEX_ENABLE -DVX_CFG_EXT_TEX_FMT_ENABLE
# the four-channel form's registers (5..10)
TEX_WIDE4_STAGES ?= 10
VL_FLAGS += -DTEX_WIDE4_STAGES=$(TEX_WIDE4_STAGES)
CXXFLAGS += -DTEX_WIDE4_STAGES=$(TEX_WIDE4_STAGES)

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/tex/VX_tex_pkg.sv

TOP := VX_tex_wide_top

include ../common.mk
