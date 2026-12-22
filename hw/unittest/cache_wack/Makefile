ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# KIND=wt: write-through cache without sectors, as the socket dcache under an L2.
#   LATENCY sets its pipeline depth: 2, or 3 as in the paper machine's 32 KB dcache.
# KIND=wb: writeback last-level cache with two 64-byte sectors per line, as the L2.
KIND ?= wt
BANKS ?= 2
LATENCY ?= 2

PROJECT := cache_wack

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

# the cache's parameters are set in the wrapper from these macros
CONFIGS += -DWACK_BANKS=$(BANKS)
ifeq ($(KIND),wb)
CONFIGS += -DWACK_KIND_WB
NUM_REQS := 3
MEM_PORTS := $(BANKS)
else
CONFIGS += -DWACK_LATENCY=$(LATENCY)
NUM_REQS := 4
MEM_PORTS := 1
endif

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -DNUM_REQS=$(NUM_REQS) -DMEM_PORTS=$(MEM_PORTS) -DNUM_BANKS=$(BANKS) -DKIND_WB=$(if $(filter wb,$(KIND)),1,0) -DLATENCY=$(LATENCY)

# The wack attribute exists in builds with the DTCU; atomics as on the paper machine.
CONFIGS += -DSIMULATION -DVX_CFG_EXT_DTCU_ENABLE -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_A_ENABLE -DVX_CFG_L2_ENABLE -DVX_CFG_NUM_THREADS=32

SRCS += $(SRC_DIR)/main.cpp

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
# MUT_DIR: a directory with a changed copy of an RTL file, searched before the
# tree (fault-injection runs)
ifdef MUT_DIR
RTL_INCLUDE += -I$(MUT_DIR)
endif
RTL_INCLUDE += -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/mem -I$(RTL_DIR)/cache -I$(SRC_DIR)

TOP := VX_cache_wack_top

OPTS ?=

include ../common.mk

.PHONY: run-all
run-all:
	for cfg in "KIND=wt BANKS=1" "KIND=wt BANKS=2" "KIND=wt BANKS=2 LATENCY=3" "KIND=wb BANKS=1" "KIND=wb BANKS=2"; do \
	  $(MAKE) clean && $(MAKE) $$cfg || exit 1; \
	  ./$(PROJECT) $(OPTS) || exit 1; \
	  DTCU_RAND_RESET=0 ./$(PROJECT) $(OPTS) || exit 1; \
	  DTCU_RAND_RESET=1 ./$(PROJECT) $(OPTS) || exit 1; \
	done
