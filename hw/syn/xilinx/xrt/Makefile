ROOT_DIR := $(realpath ../../../..)
include $(ROOT_DIR)/config.mk
# Exports CIRCT_VERILOG as an absolute path. gen_sources.sh resolves its
# preprocessor from the environment, so without this the flow silently depends
# on circt-verilog being on PATH.
include $(VORTEX_HOME)/hw/syn/common.mk

ifneq ($(findstring Makefile, $(MAKEFILE_LIST)), Makefile)
help:
	$(ECHO) "Makefile Usage:"
	$(ECHO) "  make all TARGET=<hw/hw_emu> PLATFORM=<FPGA platform>"
	$(ECHO) "      Command to generate the design for specified Target and Device."
	$(ECHO) ""
	$(ECHO) "  make clean"
	$(ECHO) "      Command to remove the generated non-hardware files."
	$(ECHO) ""
endif

TARGET ?= hw
PLATFORM ?=

PREFIX ?= build$(XLEN)

SAIF_FILE ?=
SAIF_INST ?=

# Synthesis optimization level (standardized across hw/syn):
#   0 -- fastest compile, no optimization (Vitis --optimize 0)
#   3 -- default
# Flows through to v++ via --optimize. DEBUG builds force level 0.
OPT_LEVEL ?= 3

SRC_DIR := $(VORTEX_HOME)/hw/syn/xilinx/xrt
AFU_DIR := $(VORTEX_HOME)/hw/rtl/afu/xrt

VPP := $(XILINX_VITIS)/bin/v++

PLATFORM_TO_XSA = $(strip $(patsubst %.xpfm, % , $(shell basename $(PLATFORM))))
XSA := $(call PLATFORM_TO_XSA, $(PLATFORM))

DEV_ARCH := $(shell platforminfo -p $(PLATFORM) | grep 'FPGA Family' | sed 's/.*://' | sed '/ai_engine/d' | sed 's/^[[:space:]]*//')

BUILD_DIR := $(PREFIX)_$(XSA)_$(TARGET)
BIN_DIR := $(BUILD_DIR)/bin

XO_CONTAINER := $(BIN_DIR)/vortex_afu.xo
XCLBIN_CONTAINER := $(BIN_DIR)/vortex_afu.xclbin

ifeq ($(TARGET), hw_emu)
	override CONFIGS += -DSIMULATION
endif

.DEFAULT_GOAL := all
include $(VORTEX_HOME)/hw/syn/xilinx/common.mk

# Kernel clock target frequency (MHz). The card descriptor supplies the
# default; override on the command line (e.g. KERNEL_FREQ=250) for extra
# timing-closure margin.

# Timing-miss policy. Default (1): a design that misses KERNEL_FREQ is
# auto-scaled down to the achieved frequency and the build succeeds with
# truthful metadata (the stock Alveo behavior). FREQ_SCALING=0 makes a
# scaled result unacceptable: any miss fails the build — for sign-off
# builds where the target is the contract. Either way the post-build gate
# verifies the implementation was actually timed at KERNEL_FREQ and that a
# scaled bitstream reports its real clock.
FREQ_SCALING ?= 1

# Synthesized platform IP, shared by every build for the card: a build
# synthesizes only the IP no earlier build left here. Empty: no cache.
IP_CACHE_DIR ?= $(HOME)/.cache/vortex/xrt_ip_cache/$(XSA)

# Kernel compiler global settings
VPP_FLAGS += --link --target $(TARGET) --platform $(PLATFORM) --save-temps
VPP_FLAGS += $(if $(IP_CACHE_DIR),--remote_ip_cache $(IP_CACHE_DIR),--no_ip_cache)
VPP_FLAGS += --vivado.synth.jobs $(JOBS) --vivado.impl.jobs $(JOBS)
VPP_FLAGS += --kernel_frequency $(KERNEL_FREQ)

# register compilation hooks (the kernel's synthesis run is named after its
# instance, vortex_afu_1)
KERNEL_SYNTH_RUN := ulp_vortex_afu_1_0_synth_1
VPP_FLAGS += --xp "vivado_prop:run.$(KERNEL_SYNTH_RUN).STEPS.SYNTH_DESIGN.TCL.PRE=${SRC_DIR}/pre_synth_hook.tcl"
VPP_FLAGS += --xp "vivado_prop:run.impl_1.STEPS.OPT_DESIGN.TCL.PRE=${SRC_DIR}/pre_opt_hook.tcl"

# Replicated modules, each synthesized once out of context and read into every
# instance (outermost first; a later module is an inner module of an earlier
# one). ooc_wrap.py gives each a plain-port wrapper, which the kernel's
# synthesis keeps as a black box; the modules synthesize in the background,
# beside the kernel's packaging and synthesis, and the kernel's synthesis run
# reads them in when it ends (post_synth_hook.tcl), so its checkpoint is whole.
# A module's netlist is kept in OOC_CACHE_DIR under the hash of its
# sources, so a build whose change misses the module reuses it. A module with
# fewer than OOC_MIN_INSTANCES instances stays whole. Opt-in: OOC=1 takes
# VX_core, or OOC_UNITS names the modules; the default builds the kernel whole,
# with the flat flow's commands, and hw_emu always does, as it simulates the RTL.
OOC ?= 0
OOC_UNITS ?= $(if $(filter 1,$(OOC)),VX_core)
ifneq ($(TARGET), hw)
override OOC_UNITS :=
endif
override OOC_UNITS := $(strip $(OOC_UNITS))
OOC_MIN_INSTANCES ?= 2
OOC_CACHE_DIR ?= $(HOME)/.cache/vortex/ooc/$(PLATFORM_PART)
ifneq ($(OOC_UNITS),)
export OOC_DIR := $(abspath $(BUILD_DIR))/ooc
VPP_FLAGS += --xp "vivado_prop:run.$(KERNEL_SYNTH_RUN).STEPS.SYNTH_DESIGN.TCL.POST=${SRC_DIR}/post_synth_hook.tcl"
endif

# The mode the XO was built in: a change rebuilds it.
OOC_STAMP := $(BUILD_DIR)/ooc_mode.stamp
$(shell mkdir -p $(BUILD_DIR) && echo '$(OOC_UNITS) $(OOC_MIN_INSTANCES)' | cmp -s - $(OOC_STAMP) || echo '$(OOC_UNITS) $(OOC_MIN_INSTANCES)' > $(OOC_STAMP))

# Implementation strategy. Unset by default: vpl picks the platform's own.
# Name a Vivado impl strategy (e.g. Performance_ExplorePostRoutePhysOpt) to
# trade build time for timing closure on a design that is routing-bound.
ifdef IMPL_STRATEGY
VPP_FLAGS += --xp "vivado_prop:run.impl_1.STRATEGY=$(IMPL_STRATEGY)"
endif

# Placer directive override (e.g. SSI_BalanceSLLs). Applied after the strategy,
# since setting STRATEGY resets every step's directive.
ifdef IMPL_PLACE_DIRECTIVE
VPP_FLAGS += --xp "vivado_prop:run.impl_1.STEPS.PLACE_DESIGN.ARGS.DIRECTIVE=$(IMPL_PLACE_DIRECTIVE)"
endif

# Card settings, resolved from the platform's XSA and FPGA family.
ifneq ($(PLATFORM),)
PLATFORM_GEN_ARGS := --flow=xrt --xsa=$(XSA) --family='$(DEV_ARCH)'
include $(VORTEX_HOME)/hw/syn/xilinx/platform.mk
endif

# v++ reports: 1 writes the routed timing and utilization the gate reads; 2
# adds a report set at every implementation step, which the run writes before
# that step's checkpoint, so a crash in one (Vivado 2024.2 faults writing the
# placed timing summary) loses the step.
VPP_REPORT_LEVEL ?= 1
VPP_FLAGS += --report_level $(VPP_REPORT_LEVEL)
VPP_FLAGS += --config $(SRC_DIR)/vitis.ini

# Generates profile summary report. Not PROFILE: that is the hardware profile
# a configured tree carries (config.mk), which would turn this on.
ifdef PROFILE_KERNEL
	VPP_FLAGS += --profile_kernel data:all:all:all
	VPP_FLAGS += --profile_kernel stall:all:all:all
endif

# Debugging
ifdef DEBUG
	VPP_FLAGS += -g --optimize 0 --debug.protocol all
	ifeq ($(TARGET), hw)
		VPP_FLAGS += --debug.chipscope vortex_afu_1
		CFLAGS += -DNDEBUG -DCHIPSCOPE $(DBG_SCOPE_FLAGS)
	else
		VPP_FLAGS += --vivado.prop fileset.sim_1.xsim.elaborate.debug_level=all
		CFLAGS += -DVX_DBG_DEBUG_LEVEL=$(DEBUG) $(DBG_TRACE_FLAGS)
	endif
else
	VPP_FLAGS += --optimize $(OPT_LEVEL)
	CFLAGS += -DNDEBUG
endif

CFLAGS += $(COMPILE_CFLAGS)

# One AXI memory master per GPU memory port. The kernel top must declare its
# ports literally, so resolve the count from the elaborated configuration.
AFU_MEM_PORTS := $(shell $(SCRIPT_DIR)/afu_mem_ports.sh -c $(BUILD_DIR)/.afu_mem_ports $(VERILATOR_PATH)/bin/verilator $(filter-out -J%,$(XML_CFLAGS)))
ifeq ($(AFU_MEM_PORTS),)
$(error cannot resolve the AFU memory port count for this configuration)
endif
CFLAGS += -DAFU_MEM_PORTS=$(AFU_MEM_PORTS)

# Port i owns the i-th contiguous 1/N of device memory (Vortex_gpu). Bind it
# to the matching contiguous group of the platform's memory channels, so each
# port reaches only its own channels and no two ports share one.
ifdef PLATFORM_MEMORY_TAG
VPP_FLAGS += $(shell n=$(AFU_MEM_PORTS); g=$$(($(PLATFORM_MEMORY_CHANNELS) / n)); \
	for i in $$(seq 0 $$((n - 1))); do \
		lo=$$((i * g)); hi=$$((lo + g - 1)); \
		if [ $$g -eq 1 ]; then r=$$lo; else r=$$lo:$$hi; fi; \
		echo "--connectivity.sp vortex_afu_1.m_axi_mem_$$i:$(PLATFORM_MEMORY_TAG)[$$r]"; \
	done)
endif

# RTL Kernel only supports Hardware and Hardware Emulation.
ifneq ($(TARGET),$(findstring $(TARGET), hw hw_emu))
	$(warning WARNING:Application supports only hw hw_emu TARGET. Please use the target for running the application)
endif

.PHONY: all clean emconfig check-devices power

all: check-devices check-axil-blocks emconfig $(XCLBIN_CONTAINER) report

# The out-of-context modules synthesize in the background, beside the
# kernel's packaging and synthesis; the kernel's synthesis run waits for them
# before it reads them in (xilinx_ooc_link.tcl).
gen-xo: $(XO_CONTAINER)
$(XO_CONTAINER): $(BUILD_DIR)/sources.txt $(OOC_STAMP)
ifneq ($(OOC_UNITS),)
	cd $(BUILD_DIR) && rm -rf ooc && python3 $(SCRIPT_DIR)/ooc_wrap.py --top vortex_afu --rtl $(RTL_DIR) \
	  --min-instances $(OOC_MIN_INSTANCES) sources.txt ooc $(OOC_UNITS) && \
	  $(SCRIPT_DIR)/xilinx_ooc_build.sh --background ooc $(PLATFORM_PART) "$(OOC_CACHE_DIR)"
	mkdir -p $(BUILD_DIR); cd $(BUILD_DIR);	TOOL_DIR=$(SCRIPT_DIR) $(VIVADO) -mode batch -source $(SRC_DIR)/gen_xo.tcl -tclargs ../$(XO_CONTAINER) vortex_afu ooc/sources_bb.txt ../$(BUILD_DIR)
else
	mkdir -p $(BUILD_DIR); cd $(BUILD_DIR);	TOOL_DIR=$(SCRIPT_DIR) $(VIVADO) -mode batch -source $(SRC_DIR)/gen_xo.tcl -tclargs ../$(XO_CONTAINER) vortex_afu sources.txt ../$(BUILD_DIR)
endif

# The module interface check (interface_check.tcl, a few minutes) runs beside
# v++ and fails the link: run_gated.sh stops v++ when the check fails, and a
# link that ends first waits for the check. Its log is interface_check.log.
gen-bin: $(XCLBIN_CONTAINER)
$(XCLBIN_CONTAINER): $(XO_CONTAINER) $(SCOPE_JSON)
	mkdir -p $(BIN_DIR); cd $(BUILD_DIR); rm -f interface_check.rc; \
	{ TOOL_DIR=$(SCRIPT_DIR) $(VIVADO) -mode batch -nojournal -log interface_check.log -source $(SRC_DIR)/interface_check.tcl \
	    -tclargs vortex_afu sources.txt ../$(BUILD_DIR) > /dev/null 2>&1; rc=$$?; \
	  [ $$rc = 0 ] || grep "MODULE-IFCHECK" interface_check.log >&2; \
	  echo $$rc > interface_check.rc.tmp; mv interface_check.rc.tmp interface_check.rc; } & \
	TOOL_DIR=$(SCRIPT_DIR) KERNEL_FREQ=$(KERNEL_FREQ) $(if $(IMPL_MAX_THREADS),IMPL_MAX_THREADS=$(IMPL_MAX_THREADS)) $(if $(VORTEX_SLR),VORTEX_SLR=$(VORTEX_SLR)) \
	  $(SCRIPT_DIR)/run_gated.sh interface_check.rc $(VPP) $(VPP_FLAGS) -o ../$(XCLBIN_CONTAINER) ../$(XO_CONTAINER)

emconfig: $(BIN_DIR)/emconfig.json
$(BIN_DIR)/emconfig.json:
	mkdir -p $(BIN_DIR); cd $(BUILD_DIR); emconfigutil --platform $(PLATFORM) --od ../$(BIN_DIR)

report: $(XCLBIN_CONTAINER)
ifeq ($(TARGET), hw)
	cp $(BUILD_DIR)/_x/logs/link/vivado.log $(BUILD_DIR)/bin
	cp $(BUILD_DIR)/_x/logs/link/syn/ulp_vortex_afu_1_0_synth_1_runme.log $(BUILD_DIR)/bin
	@# the synthesis and placed utilization reports exist at VPP_REPORT_LEVEL 2 only
	for f in $(BUILD_DIR)/_x/reports/link/syn/ulp_vortex_afu_1_0_synth_1_ulp_vortex_afu_1_0_utilization_synth.rpt \
	         $(BUILD_DIR)/_x/reports/link/imp/impl_1_hw_bb_locked_utilization_placed.rpt; do \
		if [ -f $$f ]; then cp $$f $(BUILD_DIR)/bin; fi; done
	cp $(BUILD_DIR)/_x/reports/link/imp/impl_1_hw_bb_locked_timing_summary_routed.rpt $(BUILD_DIR)/bin
	cp $(BUILD_DIR)/_x/link/vivado/vpl/prj/prj.runs/impl_1/hier_utilization.rpt $(BUILD_DIR)/bin
	python3 $(SCRIPT_DIR)/xilinx_check_kernel_clock.py --freq $(KERNEL_FREQ) \
		--report $(BUILD_DIR)/bin/impl_1_hw_bb_locked_timing_summary_routed.rpt \
		--new-clk-freq $(BUILD_DIR)/_x/link/int/_new_clk_freq \
		$(if $(filter 0,$(FREQ_SCALING)),--no-scaling)
endif

chipscope:
	debug_hw --vivado --host localhost --ltx_file $(BUILD_DIR)/bin/vortex_afu.ltx &

# Re-run power analysis on an existing build without rebuilding the design.
# The Vitis flow writes the routed checkpoint under _x/link/vivado/vpl/prj/prj.runs/impl_1/.
# Usage: make power SAIF_FILE=<saif-path> [SAIF_INST=<instance-path>] [BUILD_DIR=<path>]
power:
	@if [ -z "$(SAIF_FILE)" ]; then \
	  echo "ERROR: SAIF_FILE not specified. Usage: make power SAIF_FILE=<path/to/trace.saif>"; exit 1; \
	fi
	TOOL_DIR=$(SCRIPT_DIR) SAIF_FILE=$(SAIF_FILE) SAIF_INST=$(SAIF_INST) \
	  BUILD_DIR=$(BUILD_DIR) $(VIVADO) -mode batch -source $(SCRIPT_DIR)/xilinx_power_analysis.tcl

clean:
	$(RMDIR) $(BUILD_DIR)

# Check the devices avaiable
check-devices:
ifndef PLATFORM
	$(error PLATFORM not set. Please set the PLATFORM properly and rerun. Run "make help" for more details.)
endif
ifndef XILINX_VITIS
	$(error XILINX_VITIS variable is not set, please set correctly and rerun)
endif
