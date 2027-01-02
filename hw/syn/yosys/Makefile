ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk
include $(ROOT_DIR)/hw/syn/common.mk    # CIRCT/YOSYS/STA paths + exported tools

DELAY_UNC 	?= 0.02
DELAY_IO  	?= 0.05
ABC_DRIVER_CELL ?=
ABC_LOAD        ?=
YOSYS_FLATTEN   ?= 1
YOSYS_SHARE     ?= 1
# Elaborate and synthesize each unique module once (run_synth.sh YOSYS_HIER).
YOSYS_HIER      ?= 0
SAIF_FILE 	?=
SAIF_INST 	?=
PDK         ?= asap7
ASAP7_VT    ?= rvt
CORNER      ?= tt
ifneq ($(CORNER),$(filter $(CORNER),tt ss ff))
$(error Unsupported CORNER=$(CORNER); expected tt, ss, or ff)
endif
ifneq ($(ASAP7_VT),$(filter $(ASAP7_VT),lvt rvt))
$(error Unsupported ASAP7_VT=$(ASAP7_VT); expected lvt or rvt)
endif

# Synthesis optimization level (standardized across hw/syn):
#   0 -- fastest compile, 3 -- default. NOT supported on this backend.
OPT_LEVEL ?= 3
ifneq ($(OPT_LEVEL),3)
$(error OPT_LEVEL=$(OPT_LEVEL) requested but not supported on the yosys backend)
endif

SRC_DIR := $(VORTEX_HOME)/hw/syn/yosys
LIB_DIR := $(VORTEX_HOME)/hw/syn/libs
ASAP7_DIR := $(ROOT_DIR)/hw/syn/libs/asap7
ASAP7_INSTALL := $(ASAP7_DIR)/install.sh
ASAP7_LIB := $(ASAP7_DIR)/lib/asap7_$(ASAP7_VT)_$(CORNER).lib
ASAP7_CELL_MODELS := $(ASAP7_DIR)/verilog/asap7_$(ASAP7_VT)_cells.v

ifeq ($(PDK),asap7)
DEFAULT_LIB := $(ASAP7_LIB)
DEFAULT_CLOCK_FREQ := 800
ifeq ($(strip $(ABC_DRIVER_CELL)),)
ABC_DRIVER_CELL := BUFx4_ASAP7_75t_R
endif
ifeq ($(strip $(ABC_LOAD)),)
ABC_LOAD := 5.0
endif
# ASAP7 ships a non-inverting flop only at x4 drive (DFFHQx4, 0.3645) against
# DFFHQNx1 (0.2916) with an inverted output. dfflibmap picks one cell per FF
# type: yosys 0.57 took the cheapest, 0.69 prefers non-inverting, which mapped
# every flop in the tex DUT to x4 for +25% sequential area and no Fmax gain.
# Withhold them so flop area does not ride on that preference.
ifeq ($(strip $(DFF_DONT_USE)),)
DFF_DONT_USE := *DFFHQx4* *DFFLQx4*
endif
else ifeq ($(PDK),nangate45)
DEFAULT_LIB := $(LIB_DIR)/NangateOpenCellLibrary_typical.lib
DEFAULT_CLOCK_FREQ := 800
else
$(error Unsupported PDK=$(PDK); expected asap7 or nangate45)
endif

# Target clock, defaulted per PDK above. It must bind for Fmax to mean anything:
# a design that closes with slack reports its target back, not its capability.
CLOCK_FREQ ?= $(DEFAULT_CLOCK_FREQ)

ifneq ($(strip $(LIB_TGT)),)
SYN_LIB_ENV := LIB_TGT=$(LIB_TGT)
else ifneq ($(strip $(LIB_ROOT)),)
SYN_LIB_ENV := LIB_ROOT=$(LIB_ROOT)
else
LIB_TGT := $(DEFAULT_LIB)
SYN_LIB_ENV := LIB_TGT=$(DEFAULT_LIB)
endif

TOP_LEVEL_ENTITY ?= Vortex
PREFIX ?= build
SDC_FILE ?= $(SRC_DIR)/project.sdc
# The design's clock ports besides clk, as <port>=<MHz> (project.sdc).
EXTRA_CLOCKS ?=
DUT_FILELIST ?=

ifneq ($(strip $(DUT_FILELIST)),)
BB_MODULES ?=
else
BB_MODULES ?= VX_dp_ram_asic,VX_sp_ram_asic
endif

# VX_clockgate_asic stays a black box through elaboration and is then mapped to
# the PDK's integrated clock-gating cell, so STA checks the gates.
ICG_MAP ?= $(LIB_DIR)/icg/$(PDK).v

SCRIPT_DIR := $(VORTEX_HOME)/hw/scripts
RTL_DIR := $(VORTEX_HOME)/hw/rtl

CP = cp -rf
RMDIR = rm -rf
ECHO = @echo

BUILD_DIR := $(PREFIX)_$(TOP_LEVEL_ENTITY)
BIN_DIR := $(BUILD_DIR)/bin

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

ifdef NUM_CORES
# cluster configuration
CONFIGS_1c  := -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=1
CONFIGS_2c  := -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=2
CONFIGS_4c  := -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=4  -DVX_CFG_L2_ENABLE
CONFIGS_8c	:= -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=8  -DVX_CFG_L2_ENABLE
CONFIGS_16c	:= -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=16 -DVX_CFG_L2_ENABLE
CONFIGS_32c := -DVX_CFG_NUM_CLUSTERS=2 -DVX_CFG_NUM_CORES=16 -DVX_CFG_L2_ENABLE
CONFIGS_64c := -DVX_CFG_NUM_CLUSTERS=4 -DVX_CFG_NUM_CORES=16 -DVX_CFG_L2_ENABLE
override CONFIGS += $(CONFIGS_$(NUM_CORES)c)
endif

# `override`, because these are facts about this flow, not preferences: without
# ASIC the RAM macros infer to flip-flops (a cache DUT lands at a million cells
# and zero SRAM area) and without SYNTHESIS the simulation-only constructs come
# along. A caller that sets CONFIGS on the MAKE COMMAND LINE would otherwise kill
# every `CONFIGS +=` in this file silently -- command-line variables win over
# `+=`, and nothing warns. Extra defines belong in EXTRA_CONFIGS below.
override CONFIGS += -DSYNTHESIS -DASIC -DYOSYS

# Caller-supplied extra design macros (e.g. enabling extensions on a stock top).
# Folded in before XCONFIGS so the conditional include blocks below pick them up.
override CONFIGS += $(EXTRA_CONFIGS)

XCONFIGS := $(call vx_xconfigs,$(CONFIGS) -DVX_CFG_XLEN=$(XLEN))

# With clock gating built, synthesis also turns every flip-flop load enable into
# the PDK's integrated clock-gating cell (run_synth.sh CLOCK_GATING).
ifneq (,$(filter -DVX_CFG_CLOCK_GATING_ENABLE, $(XCONFIGS)))
CLOCK_GATING := 1
else
CLOCK_GATING := 0
endif

# include paths
RTL_INCLUDE = -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/core -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/cache
ifneq (,$(filter -DVX_CFG_EXT_F_ENABLE, $(XCONFIGS)))
	RTL_INCLUDE += -I$(RTL_DIR)/fpu
	ifneq (,$(filter -DVX_CFG_FPU_TYPE_FPNEW, $(XCONFIGS)))
		RTL_INCLUDE += -I$(THIRD_PARTY_DIR)/cvfpu/src
		RTL_INCLUDE += -I$(THIRD_PARTY_DIR)/cvfpu/src/common_cells/include
		RTL_INCLUDE += -I$(THIRD_PARTY_DIR)/cvfpu/src/common_cells/src
		RTL_INCLUDE += -I$(THIRD_PARTY_DIR)/cvfpu/src/fpu_div_sqrt_mvp/hdl
	endif
endif

RTL_INCLUDE += -I$(LIB_DIR)/no_mem

# Per-extension RTL sources (TCU/DXA/V/RTU/TEX/RASTER/OM) —
# single source of truth, appended based on the resolved XCONFIGS.
include $(VORTEX_HOME)/hw/syn/extensions.mk

# Caller-supplied extra include paths (e.g. a unittest top + its deps).
RTL_INCLUDE += $(EXTRA_INCLUDE)

# Debugging
ifdef DEBUG
	CFLAGS += $(DBG_TRACE_FLAGS)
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

CFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN)
# raw CONFIGS carries only an enum *value* (e.g. VX_CFG_TCU_FEDP_TYPE=TFR); append the
# resolved type selectors so an enum override selects its RTL implementation.
CFLAGS += $(CONFIGS) $(filter -DVX_CFG_TCU_FEDP_TYPE_% -DVX_CFG_FPU_TYPE_%,$(XCONFIGS))
CFLAGS += $(RTL_INCLUDE)

# Build targets
all: timing

.PHONY: all estimate synthesis techmap timing beacon gate-pdk normalize-saif asap7 asap7-models clean force-gen-sources

asap7:
	$(ASAP7_INSTALL) --install-dir=$(ASAP7_DIR) --vt=$(ASAP7_VT)

asap7-models: asap7
	$(ASAP7_INSTALL) --install-dir=$(ASAP7_DIR) --vt=$(ASAP7_VT) --models

$(BUILD_DIR):
	mkdir -p $@

# Yosys reads the preprocessed, RAM-folded sources as written, like every
# synthesis tool, and elaborates them itself with its slang frontend
# (read_slang, run_synth.sh). The unique-module elaboration -- YOSYS_HIER and
# the estimate that chooses it -- reads copies that keep their modport
# qualifiers (-K), which lets slang keep an interface-ported module a module.
# Everything else reads them without; the beacon recipe must, because CIRCT
# does not lower some modport-qualified interface ports (gen_sources.sh).
# `estimate` runs alone, so its -K reaches no other goal's copies.
$(if $(and $(filter estimate,$(MAKECMDGOALS)),$(filter-out estimate,$(MAKECMDGOALS))),$(error estimate runs alone, not with $(filter-out estimate,$(MAKECMDGOALS))))
GEN_SOURCES_KEEP_MODPORTS := $(or $(filter 1,$(YOSYS_HIER)),$(filter estimate,$(MAKECMDGOALS)))
GEN_SOURCES_FLAGS := $(strip $(if $(GEN_SOURCES_KEEP_MODPORTS),-K) -P -F -T$(TOP_LEVEL_ENTITY))
gen-sources: $(BUILD_DIR)/sources.txt
# Rewritten only when -K changes (GEN_SOURCES_FLAGS, not CFLAGS), so a
# directory reused with another YOSYS_HIER or goal regenerates its copies.
$(BUILD_DIR)/gen_sources.stamp: force-gen-sources | $(BUILD_DIR)
	@if [ "$$(cat $@ 2>/dev/null)" != "$(GEN_SOURCES_FLAGS)" ]; then echo "$(GEN_SOURCES_FLAGS)" > $@; fi
force-gen-sources:
# gen_sources.sh adds to its copy directory without clearing it.
$(BUILD_DIR)/sources.txt: $(BUILD_DIR)/gen_sources.stamp | $(BUILD_DIR)
	rm -rf $(BUILD_DIR)/src
	$(SCRIPT_DIR)/gen_sources.sh $(GEN_SOURCES_FLAGS) $(CFLAGS) -C$(BUILD_DIR)/src -O$(BUILD_DIR)/sources.txt

ifneq ($(strip $(DUT_FILELIST)),)
SYN_SRC_FILE := $(abspath $(DUT_FILELIST))
SYN_SRC_DEPS := $(DUT_FILELIST)
else
SYN_SRC_FILE := sources.txt
SYN_SRC_DEPS := $(BUILD_DIR)/sources.txt
endif

ifeq ($(PDK),asap7)
SYN_LIB_DEPS := asap7
endif

# Elaborate only, and write whether the design fits flat (reports/flow.rpt,
# keep_plan.py --size); ci/synth_gate.py runs it to choose YOSYS_HIER.
estimate: $(SYN_SRC_DEPS) $(SYN_LIB_DEPS) | $(BUILD_DIR)
	cd $(BUILD_DIR); TOP=$(TOP_LEVEL_ENTITY) \
	SRC_FILE=$(SYN_SRC_FILE) \
	BB_MODULES="$(BB_MODULES)" \
	ICG_MAP="$(ICG_MAP)" \
	PDK=$(PDK) \
	$(SYN_LIB_ENV) \
	TOOL_DIR=$(SCRIPT_DIR) \
	RUN_SYNTH=0 RUN_MAP=0 RUN_ESTIMATE=1 \
	$(SRC_DIR)/run_synth.sh

synthesis: $(SYN_SRC_DEPS) $(SYN_LIB_DEPS) | $(BUILD_DIR)
	cd $(BUILD_DIR); TOP=$(TOP_LEVEL_ENTITY) \
	SRC_FILE=$(SYN_SRC_FILE) \
	SDC_FILE=$(SDC_FILE) \
	EXTRA_CLOCKS="$(EXTRA_CLOCKS)" \
	BB_MODULES="$(BB_MODULES)" \
	ICG_MAP="$(ICG_MAP)" \
	CLOCK_GATING=$(CLOCK_GATING) \
	YOSYS_HIER=$(YOSYS_HIER) \
	PDK=$(PDK) \
	$(SYN_LIB_ENV) \
	TOOL_DIR=$(SCRIPT_DIR) \
	RUN_SYNTH=1 \
	$(SRC_DIR)/run_synth.sh

techmap: $(SYN_SRC_DEPS) $(SYN_LIB_DEPS) | $(BUILD_DIR)
	cd $(BUILD_DIR); TOP=$(TOP_LEVEL_ENTITY) \
	SRC_FILE=$(SYN_SRC_FILE) \
	SDC_FILE=$(SDC_FILE) \
	EXTRA_CLOCKS="$(EXTRA_CLOCKS)" \
	BB_MODULES="$(BB_MODULES)" \
	ICG_MAP="$(ICG_MAP)" \
	CLOCK_GATING=$(CLOCK_GATING) \
	CLOCK_FREQ=$(CLOCK_FREQ) \
	DFF_DONT_USE="$(DFF_DONT_USE)" \
	ABC_DRIVER_CELL=$(ABC_DRIVER_CELL) \
	ABC_LOAD=$(ABC_LOAD) \
	YOSYS_FLATTEN=$(YOSYS_FLATTEN) \
	YOSYS_SHARE=$(YOSYS_SHARE) \
	YOSYS_HIER=$(YOSYS_HIER) \
	PDK=$(PDK) \
	$(SYN_LIB_ENV) \
	TOOL_DIR=$(SCRIPT_DIR) \
	RUN_MAP=1 \
	$(SRC_DIR)/run_synth.sh

timing: $(SYN_SRC_DEPS) $(SYN_LIB_DEPS) | $(BUILD_DIR)
	cd $(BUILD_DIR); TOP=$(TOP_LEVEL_ENTITY) \
	SRC_FILE=$(SYN_SRC_FILE) \
	SDC_FILE=$(SDC_FILE) \
	EXTRA_CLOCKS="$(EXTRA_CLOCKS)" \
	BB_MODULES="$(BB_MODULES)" \
	ICG_MAP="$(ICG_MAP)" \
	CLOCK_GATING=$(CLOCK_GATING) \
	CLOCK_FREQ=$(CLOCK_FREQ) \
	DELAY_UNC=$(DELAY_UNC) \
	DELAY_IO=$(DELAY_IO) \
	DFF_DONT_USE="$(DFF_DONT_USE)" \
	ABC_DRIVER_CELL=$(ABC_DRIVER_CELL) \
	ABC_LOAD=$(ABC_LOAD) \
	YOSYS_FLATTEN=$(YOSYS_FLATTEN) \
	YOSYS_SHARE=$(YOSYS_SHARE) \
	SAIF_FILE="$(SAIF_FILE)" \
	SAIF_INST="$(SAIF_INST)" \
	YOSYS_HIER=$(YOSYS_HIER) \
	PDK=$(PDK) \
	$(SYN_LIB_ENV) \
	TOOL_DIR=$(SCRIPT_DIR) \
	RUN_STA=1 \
	$(SRC_DIR)/run_synth.sh
	@$(SRC_DIR)/synth_summary.py --reports $(BUILD_DIR)/reports \
	  --top $(TOP_LEVEL_ENTITY) --clock-mhz $(CLOCK_FREQ)

# Beacon (orcaslab/beacon, $(BEACON), target=$(PDK)): the gate stages of every
# register-to-register path and the cells, flip-flops and SRAM macros of the
# design, with the same sources and SRAM black boxes as synthesis, in seconds
# and without Yosys; report.txt converts the deepest path to a period with the
# library's delays, and sram_area.rpt prices the SRAM macros, which Beacon only
# counts, as synthesis does. https://github.com/orcaslab/beacon (docs/beacon.md).
beacon: $(BUILD_DIR)/sources.txt
	mkdir -p $(BUILD_DIR)/beacon
	$(SCRIPT_DIR)/circt_elaborate.sh -t$(TOP_LEVEL_ENTITY) -I$(BUILD_DIR)/src -b'$(BB_MODULES),VX_clockgate_asic' \
		-o$(BUILD_DIR)/beacon/netlist.mlir
	$(BEACON) run --no-paths $(BUILD_DIR)/beacon/netlist.mlir $(BUILD_DIR)/beacon top=$(TOP_LEVEL_ENTITY) target=$(PDK)
	$(if $(BB_MODULES),python3 $(SRC_DIR)/sram_cost.py $(BUILD_DIR)/beacon/netlist.mlir --top $(TOP_LEVEL_ENTITY) \
		--modules $(BB_MODULES) > $(BUILD_DIR)/beacon/sram_area.rpt)
	@grep "^deepest path" $(BUILD_DIR)/beacon/report.txt
	@head -1 $(BUILD_DIR)/beacon/area.txt
	$(if $(BB_MODULES),@grep "^TOTAL SRAM ESTIMATED" $(BUILD_DIR)/beacon/sram_area.rpt)

# Gate-level SAIF (hw/syn/gate_saif.mk) of the mapped netlist, with the ASAP7
# functional cell models.
GATE_DIR          = $(BUILD_DIR)
GATE_NETLIST      = $(BUILD_DIR)/out/$(TOP_LEVEL_ENTITY)_mapped.v
GATE_VL_FLAGS     = $(ASAP7_CELL_MODELS)
GATE_FILTER_FLAGS = --ranges $(GATE_NETLIST)
include $(VORTEX_HOME)/hw/syn/gate_saif.mk

gate-sim: techmap asap7-models gate-pdk
gate-pdk:
	@if [ "$(PDK)" != "asap7" ]; then echo "ERROR: gate-sim requires PDK=asap7 functional models" >&2; exit 1; fi

# The SAIF is written for this build's mapped netlist: its top ports get their
# declared bit indices back (Verilator writes every vector from bit 0).
normalize-saif: techmap
	@if [ -z "$(SAIF_RAW)" ] || [ -z "$(SAIF_INSTANCE)" ] || [ -z "$(SAIF_FILE)" ]; then \
		echo "ERROR: SAIF_RAW, SAIF_INSTANCE, and SAIF_FILE are required" >&2; exit 1; fi
	$(SCRIPT_DIR)/saif_filter.py --instance $(SAIF_INSTANCE) \
		--top $(TOP_LEVEL_ENTITY) --rename-root --ranges $(GATE_NETLIST) -o $(SAIF_FILE) $(SAIF_RAW)

clean:
	$(RMDIR) $(BUILD_DIR)
