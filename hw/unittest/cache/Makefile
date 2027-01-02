ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := cache

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/cache

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw

SRCS += $(SRC_DIR)/main.cpp

DBG_TRACE_FLAGS := -DDBG_TRACE_CACHE

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/cache -I$(SRC_DIR)

TOP := VX_cache_top

ifeq ($(PROJECT),cache_plru)
TOP := VX_cache_repl
SRCS := $(SRC_DIR)/plru.cpp
PARAMS += --Mdir obj_plru -GNUM_WAYS=5 -GCACHE_SIZE=5120 -GREPL_POLICY=2
endif

ifeq ($(PROJECT),cache_lazy_fair)
SRCS := $(VORTEX_HOME)/tests/unittest/cache_lazy_fair/rtl.cpp
PARAMS += --Mdir obj_lazy_fair
CONFIGS += -DVX_CFG_CACHE_LAZY_FAIR=1
PARAMS += -GNUM_REQS=1 -GNUM_BANKS=1 -GNUM_WAYS=1 -GCACHE_SIZE=2048
PARAMS += -GLINE_SIZE=64 -GSECTOR_SIZE=64 -GWORD_SIZE=64 -GLATENCY=2 -GMSHR_SIZE=16
PARAMS += -GWRITEBACK=1 -GDIRTY_BYTES=1 -GLAZY_FETCH=1 -GAMO_ENABLE=0 -GREAD_MERGE=0
endif

ifeq ($(PROJECT),cache_port_replay)
# The fullgpu64 one-core L1 data cache.
SRCS := $(VORTEX_HOME)/tests/unittest/cache_port_replay/rtl.cpp
PARAMS += --Mdir obj_port_replay
PARAMS += -GNUM_REQS=32 -GNUM_BANKS=16 -GMEM_PORTS=16 -GNUM_WAYS=4 -GCACHE_SIZE=131072
PARAMS += -GLINE_SIZE=128 -GSECTOR_SIZE=32 -GWORD_SIZE=32 -GLATENCY=6 -GMSHR_SIZE=24 -GMRSQ_SIZE=4
PARAMS += -GWRITEBACK=0 -GDIRTY_BYTES=0 -GLAZY_FETCH=0 -GAMO_ENABLE=1 -GIS_LLC=0 -GREAD_MERGE=8
PARAMS += -GBANK_HASH=1 -GSET_HASH=1 -GNC_ENABLE=1
endif

ifneq (,$(filter cache_bound_2 cache_bound_8,$(PROJECT)))
CHANNELS := $(lastword $(subst _, ,$(PROJECT)))
SRCS := $(VORTEX_HOME)/tests/unittest/cache_bound/rtl.cpp
PARAMS += --Mdir obj_bound_$(CHANNELS)
PARAMS += -GNUM_REQS=2 -GNUM_BANKS=$(CHANNELS) -GMEM_PORTS=$(CHANNELS) -GNUM_WAYS=1 -GCACHE_SIZE=16384
PARAMS += -GLINE_SIZE=64 -GSECTOR_SIZE=64 -GWORD_SIZE=64 -GLATENCY=2 -GMSHR_SIZE=16 -GMRSQ_SIZE=4
PARAMS += -GWRITEBACK=1 -GDIRTY_BYTES=1 -GLAZY_FETCH=0 -GAMO_ENABLE=0 -GREAD_MERGE=0
PARAMS += -GNC_ENABLE=1 -GSLICE_BIND=1 -GSLICE_GRANULE=256 -GMEM_TAG_WIDTH=18
CXXFLAGS += -DCHANNELS=$(CHANNELS)
endif

include ../common.mk

ifeq ($(PROJECT),cache_port_replay)
$(DESTDIR)/$(PROJECT): $(VORTEX_HOME)/tests/unittest/cache_port_replay/stimulus.h
endif

ifeq ($(PROJECT),cache_lazy_fair)
$(DESTDIR)/$(PROJECT): $(VORTEX_HOME)/tests/unittest/cache_lazy_fair/stimulus.h $(VORTEX_HOME)/tests/unittest/cache_lazy_fair/stream.h
endif

# Keep the derived latency: a literal override hides its unsigned arithmetic.
.PHONY: check-small-wb
check-small-wb:
	$(VERILATOR_PATH)/bin/verilator --lint-only $(filter-out --exe --cc,$(VL_FLAGS)) \
		-DVX_CFG_DCACHE_NUM_BANKS=1 -GNUM_BANKS=1 -GMSHR_SIZE=4 -GWRITEBACK=1 \
		-GDIRTY_BYTES=1 -GLAZY_FETCH=1 -GLINE_SIZE=64 -GSECTOR_SIZE=64
