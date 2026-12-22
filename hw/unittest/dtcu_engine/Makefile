ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# 0 = socket engine (two memory ports), 1 = cluster engine (one memory port)
ENGINE ?= 0

# engine parameters; the defaults are the paper machine's
LOOKAHEAD ?= 1
DONE_LOAD_GATE ?= 0

# reference FEDP cells in the test wrapper: twice the socket engine's PEs, as
# many as the cluster engine's, so the expected values take about as many
# cycles as the engine's own computation
ifeq ($(ENGINE),1)
REF_LANES ?= 16
else
REF_LANES ?= 8
endif

# FEDP=DPI builds the engine and the reference cells with the DPI FEDP
# (softfloat, needs a built third_party/softfloat; THIRD_PARTY_DIR may point to
# another tree): the bench then computes its SimX reference with the softfloat
# calls of sim/simx/tcu/tcu_fedp.h, so D is compared bit for bit with SimX's
# arithmetic. FEDP=CMP keeps the synthesizable FEDP and counts how far its
# results are from that arithmetic.
FEDP ?= TFR

PROJECT := dtcu_engine

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -DENGINE=$(ENGINE) -DLOOKAHEAD=$(LOOKAHEAD) -DDONE_LOAD_GATE=$(DONE_LOAD_GATE)

PARAMS := -GENGINE=$(ENGINE) -GLOOKAHEAD=$(LOOKAHEAD) -GDONE_LOAD_GATE=$(DONE_LOAD_GATE) -GREF_LANES=$(REF_LANES)

# The DTCU is built from the in-core TCU's FEDP at the paper machine's
# setting: 32 threads per warp gives a 4-word FEDP (TCU_TC_K = 4).
CONFIGS += -DSIMULATION -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_NUM_THREADS=32
ifeq ($(FEDP),DPI)
CONFIGS += -DVX_CFG_TCU_TYPE_DPI
CXXFLAGS += -DFEDP_SOFT
endif
ifeq ($(FEDP),CMP)
CXXFLAGS += -DFEDP_CMP -I$(THIRD_PARTY_DIR)/softfloat/source/include
LDFLAGS += $(THIRD_PARTY_DIR)/softfloat/build/Linux-x86_64-GCC/softfloat.a
SRCS += $(SW_COMMON_DIR)/softfloat_ext.cpp
SRCS += $(SW_COMMON_DIR)/rvfloats.cpp
endif

XCONFIGS := $(shell python3 $(ROOT_DIR)/ci/gen_config.py --config=$(VORTEX_HOME)/VX_config.toml --cflags='$(CONFIGS) -DVX_CFG_XLEN=$(XLEN)')

SRCS += $(SRC_DIR)/main.cpp

RTL_PKGS += $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/tcu/VX_tcu_pkg.sv $(RTL_DIR)/dtcu/VX_dtcu_pkg.sv
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
# MUT_DIR: a directory with a changed copy of an RTL file, searched before the
# tree (fault-injection runs)
ifdef MUT_DIR
RTL_INCLUDE += -I$(MUT_DIR)
endif
RTL_INCLUDE += -I$(RTL_DIR)/tcu -I$(RTL_DIR)/dtcu -I$(SRC_DIR)

ifneq (,$(filter -DVX_CFG_TCU_TYPE_DPI, $(XCONFIGS)))
RTL_INCLUDE += -I$(RTL_DIR)/tcu/dpi
CONFIGS += -DSV_DPI
LDFLAGS += $(THIRD_PARTY_DIR)/softfloat/build/Linux-x86_64-GCC/softfloat.a
CXXFLAGS += -I/$(THIRD_PARTY_DIR)/softfloat/source/include
SRCS += $(DPI_DIR)/dpi_util.cpp
SRCS += $(DPI_DIR)/dpi_float.cpp
SRCS += $(SW_COMMON_DIR)/softfloat_ext.cpp
SRCS += $(SW_COMMON_DIR)/rvfloats.cpp
else
RTL_INCLUDE += -I$(RTL_DIR)/tcu/tfr
endif

TOP := VX_dtcu_engine_top

OPTS ?=

include ../common.mk

# The default build has the lookahead and no load gate: it runs every case with
# the stricter checks (--exact) and the additional scenarios, then the directed
# cases again with all-zero and all-one initial values of the registers without
# reset. The two other parameter sets of the engine run the directed cases and a
# shorter random part (--quick), for the same ENGINE.
run-all:
	$(MAKE) clean
	$(MAKE) run LOOKAHEAD=1 DONE_LOAD_GATE=0 OPTS="--exact --extra=f3,ticket,popfull"
	DTCU_RAND_RESET=0 $(MAKE) run LOOKAHEAD=1 DONE_LOAD_GATE=0 OPTS="--exact --quick"
	DTCU_RAND_RESET=1 $(MAKE) run LOOKAHEAD=1 DONE_LOAD_GATE=0 OPTS="--exact --quick"
	$(MAKE) clean
	$(MAKE) run LOOKAHEAD=0 DONE_LOAD_GATE=0 OPTS="--exact --quick"
	$(MAKE) clean
	$(MAKE) run LOOKAHEAD=1 DONE_LOAD_GATE=1 OPTS="--exact --quick"
