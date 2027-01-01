ROOT_DIR := $(realpath ../../../../..)
include $(ROOT_DIR)/config.mk

# Without a profile config.mk merges nothing: merge the flags as it would, so a
# later flag for a knob replaces an earlier one (a build's X_DISABLE after the
# catalog's X_ENABLE) instead of both reaching the preprocessor.
ifeq ($(strip $(PROFILE)),)
override CONFIGS := $(shell python3 $(VORTEX_HOME)/ci/gen_config.py --config=$(VORTEX_HOME)/VX_config.toml --merge-configs --cflags='$(CONFIGS)')$(if $(filter 0,$(.SHELLSTATUS)),,$(error gen_config.py rejected CONFIGS))
endif
# Exports CIRCT_VERILOG as an absolute path. gen_sources.sh resolves its
# preprocessor from the environment, so without this the flow silently depends
# on circt-verilog being on PATH.
include $(VORTEX_HOME)/hw/syn/common.mk

DEVICE ?= xcu55c-fsvh2892-2L-e

MAX_JOBS ?= 8

# Synthesis optimization level (standardized across hw/syn):
#   0    -- fastest compile, minimal optimization (Flow_RuntimeOptimized)
#   1, 2 -- Vivado defaults
#   3    -- default: aggressive performance strategy
# project.tcl reads this through the OPT_LEVEL env var.
OPT_LEVEL ?= 3

VIVADO := $(XILINX_VIVADO)/bin/vivado

SRC_DIR := $(VORTEX_HOME)/hw/syn/xilinx/dut

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi
AFU_DIR := $(RTL_DIR)/afu/xrt
AFU_COMMON_DIR := $(RTL_DIR)/afu/common
SCRIPT_DIR := $(VORTEX_HOME)/hw/scripts
UNITTEST_DIR := $(VORTEX_HOME)/hw/unittest

NCPUS := $(shell lscpu | grep "^Core(s) per socket:" | awk '{print $$4}')
JOBS ?= $(shell echo $$(( $(NCPUS) > $(MAX_JOBS) ? $(MAX_JOBS) : $(NCPUS) )))

# `override`: these are facts about this flow, not preferences. A caller that
# sets CONFIGS on the MAKE COMMAND LINE would otherwise kill every `CONFIGS +=`
# here and in build.mk silently -- command-line variables win over `+=`, and
# nothing warns. With `override`, a command-line CONFIGS is extra defines on
# top, which is what it reads as.
override CONFIGS += -DSYNTHESIS -DVIVADO -DNDEBUG

XCONFIGS := $(call vx_xconfigs,$(CONFIGS) -DVX_CFG_XLEN=$(XLEN))

CFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN)
# raw CONFIGS carries only an enum *value* (e.g. VX_CFG_TCU_FEDP_TYPE=TFR); append the
# resolved type selectors so an enum override selects its RTL implementation.
CFLAGS += $(CONFIGS) $(filter -DVX_CFG_TCU_FEDP_TYPE_% -DVX_CFG_FPU_TYPE_%,$(XCONFIGS))
CFLAGS += $(RTL_INCLUDE)

# Power analysis via SAIF switching-activity annotation.
# SAIF_FILE : path to the SAIF produced by rtlsim with SAIF=1 (required for 'power' target)
# SAIF_INST : instance path of the DUT inside the simulation hierarchy, used to
#             strip the testbench prefix from SAIF signal names so they align with
#             the synthesized netlist (e.g. "TOP.rtlsim_shim.vortex").
#             Leave empty when the SAIF root scope already matches the top module.
SAIF_FILE ?=
SAIF_INST ?=

# The port recording rtlsim writes next to its SAIF for the instance SAIF_INST
# (hw/scripts/saif_ports.py). When it exists, `power` replays it into the
# post-route netlist and annotates the netlist's own activity.
SAIF_PORTS = $(if $(and $(SAIF_FILE),$(SAIF_INST)),$(basename $(SAIF_FILE)).$(subst /,.,$(SAIF_INST)).ports)

# Replicated modules (opt-in: OOC=1 takes the catalog's <dut>_OOC, or
# OOC_UNITS names them), each synthesized once out of context and read into
# every instance: ooc_wrap.py gives each a plain-port wrapper, which the DUT's
# synthesis keeps as a black box (SYNTH_VCS); the modules synthesize in the
# background, beside the DUT's own synthesis, which reads them in when it ends
# (post_synth_hook.tcl, OOC_DIR). A module with fewer than OOC_MIN_INSTANCES
# instances stays whole. A module's netlist is kept in OOC_CACHE_DIR under the
# hash of its sources, and is synthesized with the options synth_1 takes at
# OPT_LEVEL (project.tcl); OPT_LEVEL 0 builds flat. Without them the DUT
# synthesizes whole, with the flat flow's commands.
ifeq ($(OPT_LEVEL),0)
override OOC_UNITS :=
endif
override OOC_UNITS := $(strip $(OOC_UNITS))
OOC_MIN_INSTANCES ?= 2
OOC_CACHE_DIR ?= $(HOME)/.cache/vortex/ooc/$(DEVICE)
OOC_DIR := $(abspath project_1/ooc)
ifneq ($(OOC_UNITS),)
OOC_SYNTH_ARGS_3 := -directive PerformanceOptimized -global_retiming on -fsm_extraction one_hot \
	-keep_equivalent_registers -resource_sharing off -no_lc -shreg_min_size 5
export OOC_SYNTH_ARGS := $(OOC_SYNTH_ARGS_$(OPT_LEVEL))
export OOC_DIR
export SYNTH_VCS := $(OOC_DIR)/sources_bb.txt
endif

# The mode the sources were generated in: a change regenerates them.
OOC_STAMP := ooc_mode.stamp
$(shell echo '$(OOC_UNITS) $(OOC_MIN_INSTANCES)' | cmp -s - $(OOC_STAMP) || echo '$(OOC_UNITS) $(OOC_MIN_INSTANCES)' > $(OOC_STAMP))

# Build targets
all: $(PROJECT).xpr

gen-sources: project_1/sources.txt
project_1/sources.txt: $(OOC_STAMP)
	mkdir -p project_1
	$(SCRIPT_DIR)/gen_sources.sh $(CFLAGS) -T$(TOP_LEVEL_ENTITY) -P -F -Cproject_1/src -Oproject_1/sources.txt $(RTL_PKGS)
	$(if $(strip $(BLACKBOX)),python3 $(SCRIPT_DIR)/black_box_modules.py project_1/src $(BLACKBOX))
ifneq ($(OOC_UNITS),)
	rm -rf $(OOC_DIR) && python3 $(SCRIPT_DIR)/ooc_wrap.py --top $(TOP_LEVEL_ENTITY) --rtl $(RTL_DIR) \
		--min-instances $(OOC_MIN_INSTANCES) project_1/sources.txt $(OOC_DIR) $(OOC_UNITS)
endif

build: $(PROJECT).xpr
$(PROJECT).xpr: project_1/sources.txt
ifneq ($(OOC_UNITS),)
	[ -f post_synth.dcp ] || [ -f post_impl.dcp ] || \
		$(SCRIPT_DIR)/xilinx_ooc_build.sh --background $(OOC_DIR) $(DEVICE) "$(OOC_CACHE_DIR)"
endif
ifdef FPU_IP
	MAX_JOBS=$(JOBS) OPT_LEVEL=$(OPT_LEVEL) FPU_IP=project_1/ip TOOL_DIR=$(SCRIPT_DIR) $(VIVADO) -mode batch -source $(SRC_DIR)/project.tcl -tclargs $(TOP_LEVEL_ENTITY) $(DEVICE) project_1/sources.txt $(SRC_DIR)/project.xdc
else
	MAX_JOBS=$(JOBS) OPT_LEVEL=$(OPT_LEVEL) TOOL_DIR=$(SCRIPT_DIR) $(VIVADO) -mode batch -source $(SRC_DIR)/project.tcl -tclargs $(TOP_LEVEL_ENTITY) $(DEVICE) project_1/sources.txt $(SRC_DIR)/project.xdc
endif

# The module-interface registration gate alone (project.tcl, full-system tops
# only): the FPU IP, the -rtl elaboration and the check, no synthesis.
ifcheck: project_1/sources.txt
	ELAB_CHECK_ONLY=1 MAX_JOBS=$(JOBS) FPU_IP=project_1/ip TOOL_DIR=$(SCRIPT_DIR) $(VIVADO) -mode batch -source $(SRC_DIR)/project.tcl -tclargs $(TOP_LEVEL_ENTITY) $(DEVICE) project_1/sources.txt $(SRC_DIR)/project.xdc

# Re-run power analysis on an existing post-implementation checkpoint.
# Requires SAIF_FILE=<path>.  Does not rebuild the design.
# Example: make power SAIF_FILE=/path/to/trace.saif SAIF_INST=TOP.rtlsim_shim.vortex
# With a port recording of SAIF_INST (SAIF_PORTS), the netlist is simulated with
# the recorded workload and its SAIF annotated, which must match at least 90% of
# the design nets; otherwise the given SAIF is annotated as it is.
power:
	@if [ ! -f post_impl.dcp ]; then \
	  echo "ERROR: post_impl.dcp not found. Run 'make build' first."; exit 1; \
	fi
	@if [ -z "$(SAIF_FILE)" ]; then \
	  echo "ERROR: SAIF_FILE not specified. Usage: make power SAIF_FILE=<path/to/trace.saif>"; exit 1; \
	fi
ifneq ($(wildcard $(SAIF_PORTS)),)
	@echo "INFO: replaying $(SAIF_PORTS) into the post-route netlist"
	rm -f gate_replay.f
	$(MAKE) gate_replay.f SAIF_PORTS=$(abspath $(SAIF_PORTS))
	$(MAKE) gate-saif TB_FILELIST=gate_replay.f TB_TOP=vx_saif_replay GATE_DUT_INSTANCE=dut \
	  SIM_ARGS=+PORTS=$(abspath $(SAIF_PORTS))
	TOOL_DIR=$(SCRIPT_DIR) SAIF_FILE=$(GATE_SAIF) SAIF_INST=$(TOP_LEVEL_ENTITY) SAIF_MIN_MATCH=90 \
	  $(VIVADO) -mode batch -source $(SCRIPT_DIR)/xilinx_power_analysis.tcl
else
ifneq ($(SAIF_INST),)
	@echo "NOTE: no port recording $(SAIF_PORTS). Driving the post-route netlist with the workload"
	@echo "      needs a DUT whose top module is instantiated in the rtlsim run, which then records"
	@echo "      its ports next to the SAIF (rtlsim records Vortex, the 'vortex' DUT). $(TOP_LEVEL_ENTITY)"
	@echo "      has none, so the RTL SAIF is annotated: it matches only the nets that keep their RTL"
	@echo "      names, and report_power uses vectorless activity for the rest."
endif
	TOOL_DIR=$(SCRIPT_DIR) SAIF_FILE=$(SAIF_FILE) SAIF_INST=$(SAIF_INST) \
	  $(VIVADO) -mode batch -source $(SCRIPT_DIR)/xilinx_power_analysis.tcl
endif

# Gate-level SAIF of the post-route netlist (hw/syn/gate_saif.mk), simulated
# with the Verilator models of hw/scripts/verilator_unisims. The testbench also
# instantiates the netlist's `glbl` (glbl glbl ();), whose GSR the models use.
netlist_funcsim.v: post_impl.dcp
	$(VIVADO) -mode batch -source $(SCRIPT_DIR)/xilinx_funcsim.tcl

gate_netlist.v: netlist_funcsim.v
	python3 $(SCRIPT_DIR)/saif_netlist.py shorten $< $(TOP_LEVEL_ENTITY) $@ gate_idmap.json

gate_replay.f: gate_netlist.v $(SAIF_PORTS)
	python3 $(SCRIPT_DIR)/saif_ports.py replay $(SAIF_PORTS) gate_netlist.v $(TOP_LEVEL_ENTITY) \
	  --period-ps $$(cat netlist_clock.txt) -o gate_replay.sv
	echo $(abspath gate_replay.sv) > $@

GATE_DIR          = .
GATE_NETLIST      = gate_netlist.v
GATE_VL_FLAGS     = -y $(SCRIPT_DIR)/verilator_unisims +libext+.v -Wno-lint -Wno-style -O2 -j $(JOBS)
GATE_FILTER_FLAGS = --netlist netlist_funcsim.v --idmap gate_idmap.json
include $(VORTEX_HOME)/hw/syn/gate_saif.mk

gate-sim: gate_netlist.v

# Beacon (orcaslab/beacon, $(BEACON)): the logic levels of every
# register-to-register path of the design, counted as Vivado counts them on
# DEVICE's family (hw/syn/xilinx/platforms), by RTL unit, and its LUTs,
# flip-flops, distributed and block RAM and DSPs, in seconds and without
# Vivado. It elaborates the same sources and defines as gen-sources into a
# CIRCT netlist of its own, with the Xilinx floating-point cores as black
# boxes; `beacon run` maps it once for depth and once for area, and `beacon
# summary` writes what ci/logic_gate.py gates: beacon_summary.csv and
# beacon_units.json; beacon_paths.txt has every path of at least
# BEACON_PATH_LEVELS (the summary's watch threshold), op by op, by unit, and
# beacon_area.txt the area by unit and where each memory goes.
BEACON_PATH_LEVELS ?= 8
# Memories without a block-RAM hint: off (left alone), auto; none converts no
# memory at all (circt_elaborate.sh -m).
BEACON_MEM_MODE ?= off
# Modules Beacon's elaboration leaves as black boxes (space separated,
# circt_elaborate.sh -b): uncounted, their ports kept. Their sources keep
# their modports (gen_sources.sh -B): CIRCT takes a black box's interface port
# directions from them, and without them it leaves each interface signal a
# reference (llhd) that does not lower.
BEACON_BLACKBOX ?=
beacon_blackbox = $(subst $(beacon_space),$(beacon_comma),$(strip $(BEACON_BLACKBOX)))
# The Beacon target: the family of the device, as hw/syn/xilinx/platforms names it.
BEACON_TARGET = $(shell python3 $(SCRIPT_DIR)/gen_platform.py --device=$(DEVICE) --emit=family)
# Beacon's profile of DEVICE, where it has one (its calibrations/devices.json
# names the part): the run then also writes beacon/timing.txt, every end point
# estimated in ns with the device's routing terms against its clock period.
BEACON_DEVICE = $(shell python3 $(BEACON_PATH)/bin/beacon_devices.py show $(DEVICE) >/dev/null 2>&1 && echo --device $(DEVICE))
# Modules whose interfaces must be registered (space separated): their
# instances keep their ports through mapping, and beacon/ports.csv counts, per
# output port, the bits a combinational path from outside the instance
# reaches (`through`). The summary records them for logic_gate.
BEACON_INTERFACES ?=
beacon_comma := ,
beacon_empty :=
beacon_space := $(beacon_empty) $(beacon_empty)
beacon_keep   = $(subst $(beacon_space),$(beacon_comma),$(strip $(BEACON_INTERFACES)))
BEACON_KEEP   = $(foreach m,$(BEACON_INTERFACES),--keep $(m))
BEACON_PORTS  = $(if $(beacon_keep),port-modules=$(beacon_keep))
beacon:
	mkdir -p beacon
	$(SCRIPT_DIR)/gen_sources.sh $(CFLAGS) -T$(TOP_LEVEL_ENTITY) -P -F $(if $(beacon_blackbox),-B$(beacon_blackbox)) -Cbeacon/src -Obeacon/sources.f $(RTL_PKGS)
	$(SCRIPT_DIR)/circt_elaborate.sh -t $(TOP_LEVEL_ENTITY) -l beacon/sources.f -m $(BEACON_MEM_MODE) \
		$(if $(beacon_blackbox),-b $(beacon_blackbox)) \
		-x $(SCRIPT_DIR)/xilinx_ip_stubs.sv -r beacon/memories.rpt -o beacon/netlist.mlir
	$(BEACON) run $(BEACON_KEEP) $(BEACON_DEVICE) beacon/netlist.mlir beacon top=$(TOP_LEVEL_ENTITY) \
		target=$(BEACON_TARGET) path-levels=$(BEACON_PATH_LEVELS) $(BEACON_PORTS)
	$(BEACON) summary beacon --top $(TOP_LEVEL_ENTITY)

clean:
ifndef RESUME
	rm -rf project_1 netlist_funcsim.v netlist_clock.txt gate_netlist.v gate_idmap.json gate_replay.sv gate_replay.f gate_obj gate_raw.saif gate.saif beacon beacon_summary.csv beacon_units.json beacon_paths.txt beacon_area.txt
	rm -rf .Xil
	rm -f *.rpt
	rm -f *.log
	rm -f *.jou
	rm -f *.dcp
else
	@echo "RESUME is defined, skipping clean."
endif

.PHONY: all gen-sources build ifcheck beacon clean power
