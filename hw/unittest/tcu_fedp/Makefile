ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

NUM_REGS ?= 2
# Map the TFR FEDP multipliers onto DSP48 (USE_DSP=1) vs LUT/Wallace (0). Only
# the native TFR datapath has this parameter. Other FEDP backends ignore it.
USE_DSP  ?= 0

PROJECT := tcu_fedp

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

LDFLAGS += $(THIRD_PARTY_DIR)/softfloat/build/Linux-x86_64-GCC/softfloat.a

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -I/$(THIRD_PARTY_DIR)/softfloat/source/include

CONFIGS += -DSIMULATION -DSV_DPI -DVX_CFG_EXT_TCU_ENABLE

XCONFIGS := $(call vx_xconfigs,$(CONFIGS) -DVX_CFG_XLEN=$(XLEN))

# Pipeline depth of the configured tensor-PE type, resolved from the
# configured VX_CFG_TCU_LATENCY.
LATENCY ?= $(patsubst -DVX_CFG_TCU_LATENCY=%,%,$(filter -DVX_CFG_TCU_LATENCY=%, $(XCONFIGS)))

# From 10 cycles on, a TFR PE keeps one of them for its fan-out copy of the
# operands (VX_tcu_pkg TCU_TFR_PE_FANOUT), so the unit alone is one shorter.
ifneq (,$(filter -DVX_CFG_TCU_FEDP_TYPE_TFR, $(XCONFIGS)))
FEDP_DEPTH := $(shell echo $$(( $(LATENCY) - ($(LATENCY) >= 10) )))
else
FEDP_DEPTH := $(LATENCY)
endif

# Block-scale slots of an MX datapath: the lanes split evenly across them.
SF ?= 1

# Fraction width of the LNSF4 antilog table, resolved the same way.
LNSF4_AL := $(patsubst -DVX_CFG_TCU_LNSF4_ANTILOG_BITS=%,%,$(filter -DVX_CFG_TCU_LNSF4_ANTILOG_BITS=%, $(XCONFIGS)))

CXXFLAGS += -DNUM_REGS=$(NUM_REGS) -DLATENCY=$(FEDP_DEPTH) -DSF=$(SF) -DLNSF4_AL=$(LNSF4_AL)
PARAMS := -GN=$(NUM_REGS) -GLATENCY=$(FEDP_DEPTH)
ifneq (,$(filter -DVX_CFG_TCU_MX_ENABLE, $(XCONFIGS)))
PARAMS += -GSF=$(SF)
endif

SRCS += $(DPI_DIR)/dpi_util.cpp
SRCS += $(DPI_DIR)/dpi_float.cpp
SRCS += $(SW_COMMON_DIR)/softfloat_ext.cpp
SRCS += $(SW_COMMON_DIR)/rvfloats.cpp
SRCS += $(SRC_DIR)/main.cpp

DBG_TRACE_FLAGS := -DDBG_TRACE_TCU -DFEDP_RTL_WATCH

RTL_PKGS += $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/tcu/VX_tcu_pkg.sv
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/tcu -I$(SRC_DIR)

ifneq (,$(filter -DVX_CFG_TCU_FEDP_TYPE_DPI, $(XCONFIGS)))
RTL_INCLUDE += -I$(RTL_DIR)/tcu/dpi
TOP := VX_tcu_fedp_dpi
CXXFLAGS += -DVX_CFG_TCU_FEDP_TYPE_DPI
endif

ifneq (,$(filter -DVX_CFG_TCU_FEDP_TYPE_DSP, $(XCONFIGS)))
RTL_INCLUDE += -I$(RTL_DIR)/tcu/dsp
TOP := VX_tcu_fedp_dsp
CXXFLAGS += -DVX_CFG_TCU_FEDP_TYPE_DSP
endif

ifneq (,$(filter -DVX_CFG_TCU_FEDP_TYPE_BHF, $(XCONFIGS)))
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
CXXFLAGS += -DVX_CFG_TCU_FEDP_TYPE_BHF
endif

ifneq (,$(filter -DVX_CFG_TCU_FEDP_TYPE_FPNEW, $(XCONFIGS)))
RTL_PKGS += $(THIRD_PARTY_DIR)/cvfpu/src/fpnew_pkg.sv
RTL_PKGS += $(THIRD_PARTY_DIR)/cvfpu/src/common_cells/src/cf_math_pkg.sv
RTL_INCLUDE += -I$(RTL_DIR)/tcu/fpnew
RTL_INCLUDE += -I$(THIRD_PARTY_DIR)/cvfpu/src/common_cells/include
RTL_INCLUDE += -I$(THIRD_PARTY_DIR)/cvfpu/src/common_cells/src
RTL_INCLUDE += -I$(THIRD_PARTY_DIR)/cvfpu/src
TOP := VX_tcu_fedp_fpnew
CXXFLAGS += -DVX_CFG_TCU_FEDP_TYPE_FPNEW
endif

ifneq (,$(filter -DVX_CFG_TCU_FEDP_TYPE_TFR, $(XCONFIGS)))
RTL_INCLUDE += -I$(RTL_DIR)/tcu/tfr
TOP := VX_tcu_fedp_tfr
PARAMS += -GLANE_MASK=1
PARAMS += -GUSE_DSP=$(USE_DSP)
CXXFLAGS += -DVX_CFG_TCU_FEDP_TYPE_TFR
# The reference model takes the datapath's rounding and window from the build.
CXXFLAGS += $(filter -DVX_CFG_TCU_ROUND_MODE_% -DVX_CFG_TCU_ALIGN_BITS_%, $(XCONFIGS))
endif

# test fp16
OPTS ?= --fmt=2

include ../common.mk
