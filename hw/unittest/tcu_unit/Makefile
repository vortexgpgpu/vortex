ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := tcu_unit

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

LDFLAGS += $(THIRD_PARTY_DIR)/softfloat/build/Linux-x86_64-GCC/softfloat.a

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -I$(THIRD_PARTY_DIR)/softfloat/source/include
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw

CONFIGS += -DSIMULATION -DSV_DPI -DVX_CFG_EXT_TCU_ENABLE

XCONFIGS := $(call vx_xconfigs,$(CONFIGS) -DVX_CFG_XLEN=$(XLEN))

SRCS += $(DPI_DIR)/dpi_util.cpp
SRCS += $(DPI_DIR)/dpi_float.cpp
SRCS += $(SW_COMMON_DIR)/softfloat_ext.cpp
SRCS += $(SW_COMMON_DIR)/rvfloats.cpp
SRCS += $(SRC_DIR)/main.cpp

DBG_TRACE_FLAGS := -DDBG_TRACE_TCU

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/tcu/VX_tcu_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/tcu -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/core -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(SRC_DIR)

ifneq (,$(filter -DVX_CFG_TCU_TYPE_DPI, $(XCONFIGS)))
RTL_INCLUDE += -I$(RTL_DIR)/tcu/dpi
TOP := VX_tcu_fedp_dpi
endif

ifneq (,$(filter -DVX_CFG_TCU_TYPE_DSP, $(XCONFIGS)))
RTL_INCLUDE += -I$(RTL_DIR)/tcu/dsp
TOP := VX_tcu_fedp_dsp
endif

ifneq (,$(filter -DVX_CFG_TCU_TYPE_BHF, $(XCONFIGS)))
RTL_PKGS += $(THIRD_PARTY_DIR)/hardfloat/source/fNToRecFN.v
RTL_PKGS += $(THIRD_PARTY_DIR)/hardfloat/source/addRecFN.v
RTL_PKGS += $(THIRD_PARTY_DIR)/hardfloat/source/bsg_hardfloat_pkg.sv
RTL_PKGS += $(THIRD_PARTY_DIR)/hardfloat/source/HardFloat_primitives.v
RTL_PKGS += $(THIRD_PARTY_DIR)/hardfloat/source/HardFloat_rawFN.v
RTL_PKGS += $(THIRD_PARTY_DIR)/hardfloat/source/isSigNaNRecFN.v
RTL_PKGS += $(THIRD_PARTY_DIR)/hardfloat/source/mulRecFN.v
RTL_PKGS += $(THIRD_PARTY_DIR)/hardfloat/source/recFNToFN.v
RTL_PKGS += $(THIRD_PARTY_DIR)/hardfloat/source/recFNToRecFN.v
RTL_INCLUDE += -I$(RTL_DIR)/tcu/bhf
RTL_INCLUDE += -I$(THIRD_PARTY_DIR)/hardfloat/source/RISCV
TOP := VX_tcu_fedp_bhf
endif

# the native TFR datapath is checked against tcu_fedp's windowed FEDP model
ifneq (,$(filter -DVX_CFG_TCU_TYPE_TFR, $(XCONFIGS)))
RTL_INCLUDE += -I$(RTL_DIR)/tcu/tfr
CXXFLAGS += -DUSE_FEDP
CXXFLAGS += $(filter -DVX_CFG_TCU_ROUND_MODE_% -DVX_CFG_TCU_ALIGN_BITS_%, $(XCONFIGS))
endif

# default test: fp16
OPTS ?= --fmt=2

TOP := VX_tcu_unit_top

include ../common.mk

.PHONY: protocol
clean: clean-protocol
.PHONY: clean-protocol
clean-protocol:
	rm -rf obj_protocol

protocol:
	MAKEFLAGS= $(VERILATOR_PATH)/bin/verilator --binary --assert -j $(THREADS) --top-module VX_tcu_protocol \
	    -DSIMULATION -DSV_DPI -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN) -DVX_CFG_NUM_THREADS=16 \
	    -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_TCU_TMEM_ENABLE \
	    -DVX_CFG_TCU_TYPE_DSP $(RTL_INCLUDE) -I$(RTL_DIR)/tcu/dsp \
	    $(RTL_PKGS) $(SRC_DIR)/VX_tcu_protocol.sv $(SRC_DIR)/protocol.cpp $(filter-out $(SRC_DIR)/main.cpp,$(SRCS)) \
	    -CFLAGS '$(CXXFLAGS)' -LDFLAGS '$(LDFLAGS)' --Mdir obj_protocol
	./obj_protocol/VVX_tcu_protocol +depth
	./obj_protocol/VVX_tcu_protocol +input
	./obj_protocol/VVX_tcu_protocol
