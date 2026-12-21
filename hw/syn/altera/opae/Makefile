ROOT_DIR := $(realpath ../../../..)
include $(ROOT_DIR)/config.mk

DEVICE_FAMILY ?= arria10

PREFIX ?= build$(XLEN)
TARGET ?= fpga

# Synthesis optimization level (standardized across hw/syn):
#   0 -- fastest compile, 3 -- default. NOT supported on this backend.
OPT_LEVEL ?= 3
ifneq ($(OPT_LEVEL),3)
$(error OPT_LEVEL=$(OPT_LEVEL) requested but not supported on the altera/opae backend)
endif

SRC_DIR := $(VORTEX_HOME)/hw/syn/altera/opae

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi
AFU_DIR := $(RTL_DIR)/afu/opae
SCRIPT_DIR := $(VORTEX_HOME)/hw/scripts

IP_CACHE_DIR := $(ROOT_DIR)/hw/syn/altera/ip_cache/$(DEVICE_FAMILY)

BUILD_DIR := $(PREFIX)_$(DEVICE_FAMILY)_$(TARGET)_$(NUM_CORES)c

ifeq ($(shell which qsub-synth),)
	RUN_SYNTH=$(OPAE_PLATFORM_ROOT)/bin/run.sh
else
	RUN_SYNTH=qsub-synth
endif

# control RTL debug tracing states
DBG_TRACE_FLAGS += -DDBG_TRACE_PIPELINE
DBG_TRACE_FLAGS += -DDBG_TRACE_MEM
DBG_TRACE_FLAGS += -DDBG_TRACE_CACHE
DBG_TRACE_FLAGS += -DDBG_TRACE_AFU
DBG_TRACE_FLAGS += -DDBG_TRACE_GBAR
DBG_TRACE_FLAGS += -DDBG_TRACE_TCU

# Control logic analyzer monitors
DBG_SCOPE_FLAGS += -DDBG_SCOPE_AFU
DBG_SCOPE_FLAGS += -DDBG_SCOPE_ISSUE
DBG_SCOPE_FLAGS += -DDBG_SCOPE_FETCH
DBG_SCOPE_FLAGS += -DDBG_SCOPE_LSU

ifeq ($(DEVICE_FAMILY), stratix10)
    CONFIGS += -DALTERA_S10
endif
ifeq ($(DEVICE_FAMILY), arria10)
    CONFIGS += -DALTERA_A10
endif

# The card's local-memory banks (the PAC's 2 on Arria 10, the D5005's 4 on
# Stratix 10): vortex_afu.sv requires the configuration's bank count to be the
# platform's, so a configuration that does not set it gets the card's.
OPAE_LMEM_BANKS_arria10   := 2
OPAE_LMEM_BANKS_stratix10 := 4
OPAE_LMEM_BANKS ?= $(OPAE_LMEM_BANKS_$(DEVICE_FAMILY))
ifeq ($(OPAE_LMEM_BANKS),)
$(error DEVICE_FAMILY=$(DEVICE_FAMILY): unknown local-memory bank count; set OPAE_LMEM_BANKS)
endif
ifeq ($(filter -DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=%,$(CONFIGS)),)
    CONFIGS += -DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=$(OPAE_LMEM_BANKS)
endif

ifdef NUM_CORES
# cluster configuration
CONFIGS_1c  := -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=1
CONFIGS_2c  := -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=2
CONFIGS_4c  := -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=4
CONFIGS_8c	:= -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=8
CONFIGS_16c	:= -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=16
CONFIGS_32c := -DVX_CFG_NUM_CLUSTERS=2 -DVX_CFG_NUM_CORES=16
CONFIGS_64c := -DVX_CFG_NUM_CLUSTERS=4 -DVX_CFG_NUM_CORES=16
CONFIGS += $(CONFIGS_$(NUM_CORES)c)
endif

CONFIGS += -DSYNTHESIS -DQUARTUS

ifneq ($(TARGET), fpga)
	CONFIGS += -DSIMULATION
endif

XCONFIGS := $(call vx_xconfigs,$(CONFIGS) -DVX_CFG_XLEN=$(XLEN))

# include sources
RTL_PKGS = $(AFU_DIR)/local_mem_cfg_pkg.sv $(AFU_DIR)/ccip/ccip_if_pkg.sv
RTL_PKGS += $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/fpu/VX_fpu_pkg.sv
FPU_INCLUDE = -I$(RTL_DIR)/fpu
ifneq (,$(filter -DVX_CFG_FPU_TYPE_FPNEW, $(XCONFIGS)))
	RTL_PKGS += $(THIRD_PARTY_DIR)/cvfpu/src/fpnew_pkg.sv $(THIRD_PARTY_DIR)/cvfpu/src/common_cells/src/cf_math_pkg.sv $(THIRD_PARTY_DIR)/cvfpu/src/fpu_div_sqrt_mvp/hdl/defs_div_sqrt_mvp.sv
	FPU_INCLUDE += -J$(THIRD_PARTY_DIR)/cvfpu/src/common_cells/include -J$(THIRD_PARTY_DIR)/cvfpu/src/common_cells/src -J$(THIRD_PARTY_DIR)/cvfpu/src/fpu_div_sqrt_mvp/hdl -J$(THIRD_PARTY_DIR)/cvfpu/src
endif
RTL_INCLUDE = -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/core -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/cache -I$(AFU_DIR) -I$(IP_CACHE_DIR)
RTL_INCLUDE += $(FPU_INCLUDE)

# Command Processor sources. RTL_PKGS holds packages only; the CP
# interface files are auto-discovered via the -I path below.
RTL_PKGS += $(RTL_DIR)/cp/VX_cp_pkg.sv
RTL_INCLUDE += -I$(RTL_DIR)/cp

# Vortex_gpu and its blocks, and the display engine.
RTL_INCLUDE += -I$(RTL_DIR)/afu/common -I$(RTL_DIR)/display

# Per-extension RTL sources (TCU/DXA/V/RTU/TEX/RASTER/OM) —
# single source of truth, appended based on the resolved XCONFIGS.
include $(VORTEX_HOME)/hw/syn/extensions.mk

# compilation flags
CFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN)
# raw CONFIGS carries only an enum *value* (e.g. VX_CFG_TCU_FEDP_TYPE=TFR); append the
# resolved type selectors so an enum override selects its RTL implementation.
CFLAGS += $(CONFIGS) $(filter -DVX_CFG_TCU_FEDP_TYPE_% -DVX_CFG_FPU_TYPE_%,$(XCONFIGS))
CFLAGS += $(RTL_INCLUDE)

# Debugging
ifdef DEBUG
	ifneq ($(TARGET), fpga)
		CFLAGS += -DVX_DBG_DEBUG_LEVEL=$(DEBUG) $(DBG_TRACE_FLAGS)
	else
		CFLAGS += -DNDEBUG
	endif
else
	CFLAGS += -DNDEBUG
endif

# Enable scope analyzer
ifdef SCOPE
	CFLAGS += -DSCOPE $(DBG_SCOPE_FLAGS)
	SCOPE_JSON += $(BUILD_DIR)/scope.json
endif

# Enable perf counters
ifdef PERF
	CFLAGS += -DPERF_ENABLE
endif

# ast dump flags
XML_CFLAGS = $(filter-out -DSYNTHESIS -DQUARTUS, $(CFLAGS)) $(RTL_PKGS) -I$(AFU_DIR)/ccip -I$(DPI_DIR) -DPLATFORM_PROVIDES_LOCAL_MEMORY -DNOPAE -DSV_DPI \
             -GNUM_LOCAL_MEM_BANKS=$(lastword $(patsubst -DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=%,%,$(filter -DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=%,$(CONFIGS))))

all: swconfig ip-gen setup build

# The vendor core latencies the RTL pads for, from the resolved config; altera_ip_gen.sh fails
# when a generated core differs. The cores regenerate when the script or the config changes.
acl_latency = $(patsubst -D$(1)=%,%,$(filter -D$(1)=%,$(XCONFIGS)))
ACL_IP_ENV = DEVICE_FAMILY=$(DEVICE_FAMILY) $(foreach v,VX_CFG_FMA_ACL_LATENCY VX_CFG_FDIV_ACL_LATENCY VX_CFG_FSQRT_ACL_LATENCY,$(v)=$(call acl_latency,$(v)))

ip-gen: $(IP_CACHE_DIR)/ip_gen.log
$(IP_CACHE_DIR)/ip_gen.log: $(SCRIPT_DIR)/altera_ip_gen.sh $(VORTEX_HOME)/VX_config.toml
	$(ACL_IP_ENV) $(SCRIPT_DIR)/altera_ip_gen.sh $(IP_CACHE_DIR)

swconfig: vortex_opae.h
vortex_opae.h: $(SRC_DIR)/vortex_afu.json
	afu_json_mgr json-info --afu-json=$^ --c-hdr=$@

$(BUILD_DIR)/setup.cfg:
	mkdir -p $(BUILD_DIR); cp $(SRC_DIR)/setup.cfg $(BUILD_DIR)/setup.cfg

$(BUILD_DIR)/vortex_afu.qsf:
	mkdir -p $(BUILD_DIR); cp $(SRC_DIR)/vortex_afu.qsf $(BUILD_DIR)/vortex_afu.qsf

$(BUILD_DIR)/vortex_afu.json:
	mkdir -p $(BUILD_DIR); cp $(SRC_DIR)/vortex_afu.json $(BUILD_DIR)/vortex_afu.json

# Quartus reads the preprocessed, RAM-folded sources, as every synthesis flow
# does (gen_sources.sh -P -F). Preprocessing inlines the AFU's includes, so its
# headers must exist first: the AFU's JSON header, which afu_synth_setup only
# generates later, and the OPAE platform's headers. Only the headers are copied:
# gen_sources.sh lists every source in an include directory, and the platform's
# modules are added by afu_synth_setup.
$(BUILD_DIR)/gen/afu_json_info.vh: $(SRC_DIR)/vortex_afu.json
	mkdir -p $(BUILD_DIR)/gen
	cp $(OPAE_PLATFORM_ROOT)/hw/lib/build/platform/*.vh $(BUILD_DIR)/gen/
	afu_json_mgr json-info --afu-json=$^ --verilog-hdr=$@

gen-sources: $(BUILD_DIR)/sources.txt
$(BUILD_DIR)/sources.txt: $(BUILD_DIR)/gen/afu_json_info.vh
	$(SCRIPT_DIR)/gen_sources.sh -P -F -Tvortex_afu $(CFLAGS) -I$(BUILD_DIR)/gen \
		-C$(BUILD_DIR)/src -O$(BUILD_DIR)/sources.txt

setup: $(BUILD_DIR)/synth
$(BUILD_DIR)/synth: $(BUILD_DIR)/sources.txt $(BUILD_DIR)/setup.cfg $(BUILD_DIR)/vortex_afu.qsf $(BUILD_DIR)/vortex_afu.json
ifeq ($(TARGET), asesim)
	afu_sim_setup -s $(BUILD_DIR)/setup.cfg $(BUILD_DIR)/synth
else
	afu_synth_setup -s $(BUILD_DIR)/setup.cfg $(BUILD_DIR)/synth
endif

build: ip-gen setup $(SCOPE_JSON)
ifeq ($(TARGET), asesim)
	make -C $(BUILD_DIR)/synth
else
	cd $(BUILD_DIR)/synth && $(RUN_SYNTH)
endif

gen-ast: $(BUILD_DIR)/vortex.json
$(BUILD_DIR)/vortex.json: setup
	$(VERILATOR_PATH)/bin/verilator --json-only -O0 -Wno-REDEFMACRO $(XML_CFLAGS) $(AFU_DIR)/vortex_afu.sv --json-only-output $(BUILD_DIR)/vortex.json

scope-json: $(BUILD_DIR)/scope.json
$(BUILD_DIR)/scope.json: $(BUILD_DIR)/vortex.json
	$(SCRIPT_DIR)/scope.py $(BUILD_DIR)/vortex.json -o $(BUILD_DIR)/scope.json

clean:
	rm -rf vortex_opae.h $(BUILD_DIR)
