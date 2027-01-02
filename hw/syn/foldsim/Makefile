# foldsim image build, driven as the native flows (hw/syn/xilinx/{aved,xrt}):
#
#   make [PLATFORM=<card>] [DEVICE=<part>] [PREFIX=...] [CONFIGS="-DVX_CFG_..."] [PERF=1]
#        [FOLDSIM_FLAGS="..."] [CIRCT_BIN=<dir>] [FOLDSIM=<driver>]
#
# PLATFORM names the card (hw/syn/xilinx/platforms/<card>.toml): v80, the
# default, links the kernel into the SLASH compute shell (foldsim.vbin); an XRT
# card (u55c, ...) packages it as a Vitis RTL kernel (Foldsim's
# flow/xrt/package_xo.tcl) and links it with v++ into foldsim.xclbin, the
# connectivity from Foldsim's gen_platform.py --emit xrt-link and the placement
# and implementation options from foldsim_flow.py xrt-cfg (Foldsim's
# docs/cards.md); a Kria SoM (kv260) takes the kernel as the AFU of the Kria
# platform's block design (hw/syn/xilinx/kria) and packages a Kria app
# (foldsim_afu.bit.bin, .dtbo, shell.json). The image lands in
# $(BUILD_DIR)/bin beside foldsim.card, the card it is for, which the runtime
# reads.
#
# foldsim compiles Vortex into a simulator, on CIRCT: the classes and the
# units to lift found in the design itself (foldsim --discover: no module list
# here, so the flow follows the RTL as modules come and go), each class threaded
# through one physical copy (FAME-5), the rest of the target a model of its
# own, and every channel between them in one token fabric. Foldsim's shell
# (FOLDSIM_SHELL, part of the Foldsim installation) adds the memory and
# control endpoints around it; Vortex supplies its target, the XRT platform
# top (hw/rtl/afu/xrt/vortex_afu.v: Vortex_gpu with flat AXI ports, the
# Command Processor and its AXI4-Lite control port and host-memory master
# included), and this flow. The image lands in
# $(BUILD_DIR)/bin/foldsim.vbin; run it with
#   FPGA_BIN_DIR=<that bin> ./ci/blackbox.sh --driver=foldsim --target=hw ...
# The runtime's avedsim target simulates the same generated design in-process.

ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk
include $(VORTEX_HOME)/hw/syn/common.mk

SRC_DIR := $(VORTEX_HOME)/hw/syn/foldsim
RTL_DIR := $(VORTEX_HOME)/hw/rtl
SCRIPT_DIR := $(VORTEX_HOME)/hw/scripts
# The shell's RTL, and the target's top: the XRT platform top, flat ports
# around Vortex_gpu (the shell channelizes flat ports).
FOLDSIM_RTL_DIR := $(FOLDSIM_SHELL)/rtl
FOLDSIM_TARGET_DIR := $(RTL_DIR)/afu/xrt
VIVADO := $(XILINX_VIVADO)/bin/vivado
SLASHKIT ?= slashkit
# Parallel link runs; each Vivado of a large simulator needs tens of GB.
SLASHKIT_JOBS ?=

XLEN ?= 32
PREFIX ?= build$(XLEN)
TARGET ?= hw
# v++ reports, as in the native XRT flow (hw/syn/xilinx/xrt/Makefile)
VPP_REPORT_LEVEL ?= 1
# The card (hw/syn/xilinx/platforms/<card>.toml) and what the flow takes of it:
# its flow (aved: the SLASH linker; xrt: v++), its part and, for an XRT card,
# its Vitis platform (the [firesim] device the card names; XSA overrides it),
# and its memory: the banks and the byte-address width across them.
PLATFORM ?= v80
CARD_FACTS := $(shell python3 -c "import sys; sys.path.insert(0, '$(VORTEX_HOME)/hw/scripts'); import gen_platform as g; \
	c = g.resolve(g.load_all(g.PLATFORM_DIR), '', '', '', '', '$(PLATFORM)'); \
	print(c.flow, c.part, c.firesim.get('device', '-'), c.banks, c.addr_width)" 2>&1)
ifneq ($(words $(CARD_FACTS)),5)
$(error PLATFORM=$(PLATFORM): $(CARD_FACTS))
endif
CARD_FLOW := $(word 1,$(CARD_FACTS))
ifeq ($(filter aved xrt kria,$(CARD_FLOW)),)
$(error PLATFORM=$(PLATFORM) is a $(CARD_FLOW) card: the foldsim image flow builds for aved (v80), xrt and kria cards)
endif
DEVICE ?= $(word 2,$(CARD_FACTS))
XSA ?= $(filter-out -,$(word 3,$(CARD_FACTS)))
CARD_BANKS := $(word 4,$(CARD_FACTS))
CARD_BANK_BYTES := $(shell python3 -c 'print((1 << $(word 5,$(CARD_FACTS))) // $(CARD_BANKS))')
ifeq ($(CARD_FLOW)$(XSA),xrt)
$(error PLATFORM=$(PLATFORM): the card names no Vitis platform; set XSA=<platform>)
endif

# hw: the V80 image (the runtime's avedsim target simulates the same design).
ifneq ($(TARGET),hw)
$(error TARGET must be hw)
endif

BUILD_DIR := $(abspath $(PREFIX)_foldsim$(if $(filter-out v80,$(PLATFORM)),_$(PLATFORM))_$(TARGET))
# The runtime's in-process simulator generates the design in a directory of
# its own.
ifneq ($(FOLDSIM_WORK_DIR),)
BUILD_DIR := $(abspath $(FOLDSIM_WORK_DIR))
endif
BIN_DIR := $(BUILD_DIR)/bin
GEN_DIR := $(BUILD_DIR)/gen

# The classes threaded by FAME-5 and the units given plain-port boundaries so
# they can be classes are Foldsim's to find (foldsim --discover runs
# foldsim-lift --discover on the sources: replicated units with their label
# parameters dropped; $(BUILD_DIR)/gen/lift/discovery.json says why each group
# is or is not a class). Nothing here names a module.
# foldsim-lift elaborates with pyslang: LIFT_PYTHON is a Python that has it.
# Where circt-verilog, circt-opt and firtool are (hw/syn/common.mk's CIRCT);
# the foldsim driver is hw/syn/common.mk's FOLDSIM.
CIRCT_BIN ?= $(CIRCT_PATH)/bin
LIFT_PYTHON ?= python3
# slang's generate-loop step limit for the lift and the import (empty: slang's
# default, 131072); configurations of 64 or more cores need more (their L2
# response network's VX_popcount trees).
FOLDSIM_MAX_GENERATE_STEPS ?=
# The kernel clock (MHz): the image is timed at it and the shell programs it.
# A Kria SoM's is its card's (the block design's MMCM makes it).
ifeq ($(CARD_FLOW),kria)
FOLDSIM_FREQ ?= $(shell python3 -c "import sys; sys.path.insert(0, '$(VORTEX_HOME)/hw/scripts'); import gen_platform as g; \
	print(g.resolve(g.load_all(g.PLATFORM_DIR), '', '', '', '', '$(PLATFORM)').kernel_mhz)")
endif
FOLDSIM_FREQ ?= 250
# Options of the foldsim driver: by default the set that times s2w4i2 at
# 250 MHz (regions of 2048 loads with their own control, registered state
# committed by select over two host cycles, pipelined multipliers, staged
# memory writes and tokens, folded fixed-latency pipelines); docs/designs/
# foldsim.md lists each. Large images add --compact-staging; multi-SLR ones
# --domains and --relay.
FOLDSIM_FLAGS ?= --region-loads 2048 --registered-state --commit-select --state-stages 2 \
                 --pipeline-multipliers --staged-ram-writes --staged-tokens --fold-pipelines

# The region the driver checks the simulator against (its SLR check, and the
# copies' and state's policies): Foldsim's region of the card (--region
# v80|u55c|kv260); the V80's is the driver's default. Empty for a card Foldsim
# describes no region of.
FOLDSIM_REGION ?= $(filter u55c kv260,$(PLATFORM))
# Its stamp: a change of card regenerates the simulator.
FOLDSIM_FLAGS_STAMPED = $(FOLDSIM_FLAGS)$(if $(FOLDSIM_REGION), | region $(FOLDSIM_REGION))

# The target: Vortex_gpu in the XRT top. The shell binds its ports by name:
# ap_rst_n (the control endpoint's reset), s_axi_ctrl (the target's AXI4-Lite
# control port, at the kernel's 0x8000 window), m_axi_mem_<i> (the memory
# endpoints), m_axi_host (the host-memory endpoint) and interrupt (a sink).
TARGET_TOP := vortex_afu

# The same tree the native synthesis flows elaborate.
CONFIGS ?=
# The AXI id width is the flow's (below): a caller's, such as the one an
# rtlsim comparison passes to its own leg, would not fit the top.
override CONFIGS := $(filter-out -DPLATFORM_MEMORY_ID_WIDTH=%,$(CONFIGS))
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(RTL_DIR)/libs \
               -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/core -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm \
               -I$(RTL_DIR)/cache -I$(RTL_DIR)/fpu -I$(RTL_DIR)/cp -I$(RTL_DIR)/afu/common -I$(FOLDSIM_TARGET_DIR)
SYNTH_DEFINES := -DSYNTHESIS -DVIVADO -DNDEBUG
ifdef PERF
PLATFORM_DEFINES := -DPERF_ENABLE
endif
# Every default is the configuration's (VX_config.toml with CONFIGS). The FPU
# type is chosen as in the native Vivado flows: DSP selects the Xilinx
# floating-point cores, which the simulator keeps as instances: their netlists
# are encrypted, so their state cannot be threaded, and each is simulated by
# one unthreaded copy of itself and a per-thread store of its results (foldsim
# --fold-pipelines, by the pipeline contract xilinx_ip_stubs.sv declares).
XCONFIGS := $(call vx_xconfigs,$(CONFIGS) -DVX_CFG_XLEN=$(XLEN) $(SYNTH_DEFINES) $(PLATFORM_DEFINES))
TYPE_DEFINES := $(filter -DVX_CFG_TCU_FEDP_TYPE_% -DVX_CFG_FPU_TYPE_%,$(XCONFIGS))
cfg_value = $(lastword $(patsubst -D$(1)=%,%,$(filter -D$(1)=%,$(XCONFIGS))))
# The extensions' packages and include paths, as every synthesis flow finds
# them.
include $(VORTEX_HOME)/hw/syn/extensions.mk
# The Command Processor's package, as the native Xilinx flows list it.
RTL_PKGS += $(RTL_DIR)/cp/VX_cp_pkg.sv
# The memory ports: the top's AXI4 masters, one per GPU memory port, rounded
# up to a power of two and at most one per bank (AFU_MEM_PORTS_OF), which the
# top spells out literally, so the elaborated package decides them, as in the
# XRT flow (hw/scripts/afu_mem_ports.sh). Each is its own memory endpoint and
# DRAM channel. The shell holds up to 32: its register map, its device-memory
# masters and its in-process host's AXI binding.
FOLDSIM_MAX_MEM_PORTS := 32
MEM_BANKS := $(call cfg_value,VX_CFG_PLATFORM_MEMORY_NUM_BANKS)
ifneq ($(shell python3 -c 'p = int("0$(MEM_BANKS)"); print(int(0 < p <= $(FOLDSIM_MAX_MEM_PORTS) and p & (p - 1) == 0))'),1)
$(error the foldsim kernel has a power of two up to $(FOLDSIM_MAX_MEM_PORTS) memory ports (VX_CFG_PLATFORM_MEMORY_NUM_BANKS=$(MEM_BANKS)))
endif
MEM_PORTS := $(shell $(SCRIPT_DIR)/afu_mem_ports.sh -c $(BUILD_DIR)/.afu_mem_ports $(VERILATOR_PATH)/bin/verilator \
	$(filter-out -DSYNTHESIS -DVIVADO,-DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN) $(CONFIGS) $(TYPE_DEFINES) $(PLATFORM_DEFINES) \
	$(SYNTH_DEFINES) $(filter-out -J%,$(RTL_INCLUDE))) $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/fpu/VX_fpu_pkg.sv $(RTL_PKGS))
ifeq ($(MEM_PORTS),)
$(error cannot resolve the top's memory ports (hw/scripts/afu_mem_ports.sh))
endif
# AXI ids are what Vortex drives with its tag buffer engaged: the buffer's 4
# index bits, and above them the index of the GPU's memory port the read came
# from, of which there are at most as many as banks. On a single port
# Vortex_gpu's arbiter shares the port with the CP's device master (its ids
# VX_CP_AXI_TID_WIDTH wide) and takes one bit more to tell them apart; on
# several, the bank adapter's ids hold the tag buffer's index and the port of
# the fabric: one per GPU memory port (VX_MEM_PORTS, which can exceed the AXI
# ports) and the CP's, so clog2(VX_MEM_PORTS + 1) bits.
CP_TID_W := $(shell sed -n 's/^`define VX_CP_AXI_TID_WIDTH \([0-9]*\).*/\1/p' $(RTL_DIR)/VX_define.vh)
GPU_MEM_PORTS := $(shell $(SCRIPT_DIR)/afu_mem_ports.sh -c $(BUILD_DIR)/.afu_mem_ports -g $(VERILATOR_PATH)/bin/verilator \
	$(filter-out -DSYNTHESIS -DVIVADO,-DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN) $(CONFIGS) $(TYPE_DEFINES) $(PLATFORM_DEFINES) \
	$(SYNTH_DEFINES) $(filter-out -J%,$(RTL_INCLUDE))) $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/fpu/VX_fpu_pkg.sv $(RTL_PKGS))
ifeq ($(GPU_MEM_PORTS),)
$(error cannot resolve the GPU's memory ports (hw/scripts/afu_mem_ports.sh -g))
endif
MEM_ID_W := $(shell python3 -c 'b = 4 + ($(MEM_BANKS) - 1).bit_length(); p = $(MEM_PORTS); \
	print(max(b, $(CP_TID_W)) + 1 if p == 1 else max(b, 4 + ($(GPU_MEM_PORTS)).bit_length()))')
PLATFORM_DEFINES += -DAFU_MEM_PORTS=$(MEM_PORTS) -DPLATFORM_MEMORY_ID_WIDTH=$(MEM_ID_W)
# The shift that takes an address to its memory port's channel: the ports
# interleave by block, or (INTERLEAVE=0) split the space, where every port's
# channel holds the address as it is.
MEM_CH_SHIFT := $(strip $(if $(filter 1,$(call cfg_value,VX_CFG_PLATFORM_MEMORY_INTERLEAVE)), \
                $(shell python3 -c 'print(($(MEM_PORTS) - 1).bit_length())'),0))
GEN_CFLAGS := -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN) $(CONFIGS) $(TYPE_DEFINES) $(PLATFORM_DEFINES) \
              $(SYNTH_DEFINES) $(RTL_INCLUDE)

# Rewritten only when a setting changes, so an unchanged build stays current.
define stamp
$(shell mkdir -p $(BUILD_DIR) && echo '$(2)' > $(1).tmp && \
        (cmp -s $(1).tmp $(1) && rm -f $(1).tmp || mv -f $(1).tmp $(1)))
endef
CONFIG_STAMP := $(BUILD_DIR)/cflags.stamp
CLASSES_STAMP := $(BUILD_DIR)/classes.stamp
$(call stamp,$(CONFIG_STAMP),$(GEN_CFLAGS))
$(call stamp,$(CLASSES_STAMP),discover$(if $(FOLDSIM_FLAGS_STAMPED), | $(FOLDSIM_FLAGS_STAMPED))$(if $(FOLDSIM_MAX_GENERATE_STEPS), | steps $(FOLDSIM_MAX_GENERATE_STEPS)))

SRCS_NAME := vortex_srcs
SRCS_DIR := $(BUILD_DIR)/$(SRCS_NAME)
SRCS_LIST := $(BUILD_DIR)/$(SRCS_NAME).f
TARGET_SRCS := $(SRCS_LIST)
GEN_SV := $(GEN_DIR)/foldsim_sim.sv
KERNEL_VH := $(GEN_DIR)/foldsim_kernel.vh
KERNEL_SRCS := $(BUILD_DIR)/kernel_srcs.f
IP_DIR := $(BUILD_DIR)/foldsim_afu_ip
CFG := $(BUILD_DIR)/config.cfg
VBIN := $(BIN_DIR)/foldsim.vbin
XCLBIN := $(BIN_DIR)/foldsim.xclbin
# The image of the card's flow, and beside it the card it is for (the runtime's card.mk reads it).
KRIA_APP := $(BIN_DIR)/.packaged
IMAGE := $(if $(filter xrt,$(CARD_FLOW)),$(XCLBIN),$(if $(filter kria,$(CARD_FLOW)),$(KRIA_APP),$(VBIN)))
CARD_FILE := $(BIN_DIR)/foldsim.card

RTL_SRCS := $(shell find $(RTL_DIR) -name '*.sv' -o -name '*.v' -o -name '*.vh') \
            $(wildcard $(ROOT_DIR)/hw/VX_config.vh) $(wildcard $(ROOT_DIR)/hw/VX_types.vh) \
            $(firstword $(MAKEFILE_LIST)) $(CONFIG_STAMP)

.PHONY: all sources generate kernel-srcs package-ip package-xo ooc clean FORCE
kernel-srcs: $(KERNEL_SRCS)

all: $(IMAGE) $(CARD_FILE)

$(CARD_FILE): FORCE
	@mkdir -p $(@D)
	@echo $(PLATFORM) > $@.tmp
	@cmp -s $@.tmp $@ && rm -f $@.tmp || mv -f $@.tmp $@

# The Xilinx floating-point cores, declared as black boxes with their pipeline
# contracts; their contracts agree with the cores' generation and the RTL.
IP_STUBS := $(SCRIPT_DIR)/xilinx_ip_stubs.sv
# The list is written to a temporary and moved into place last, so a failing
# step leaves no list that looks current.
sources: $(SRCS_LIST)
$(SRCS_LIST): $(RTL_SRCS) $(IP_STUBS) $(SCRIPT_DIR)/xilinx_ip_gen.tcl
	rm -rf $(SRCS_DIR) $@ $@.tmp
	python3 $(SCRIPT_DIR)/check_ip_contracts.py --cflags '$(GEN_CFLAGS)'
	cd $(BUILD_DIR) && $(SCRIPT_DIR)/gen_sources.sh -P $(GEN_CFLAGS) -T$(TARGET_TOP) -C$(SRCS_NAME) \
		-O$(SRCS_NAME).f.tmp $(RTL_PKGS)
	cp $(IP_STUBS) $(SRCS_DIR)/ && echo "$(SRCS_DIR)/$(notdir $(IP_STUBS))" >> $@.tmp
	@# the RAM fold runs here, not in gen_sources.sh (-F), so it patches the sources as read
	@# (block RAM reads synchronously)
	$(RAM_FOLD_PYTHON) $(SCRIPT_DIR)/ram_fold.py --top $(TARGET_TOP) --report $(SRCS_DIR)/ram_fold.rpt \
		--diff $(SRCS_DIR)/ram_fold.diff $$(grep -E '\.s?v$$' $@.tmp)
	@if grep -qE 'localparam +VX_MEM_PORTS *= *0 *;' $(SRCS_DIR)/VX_gpu_pkg.sv; then \
		echo "ERROR: generated sources resolve VX_MEM_PORTS to 0 (no memory interface)"; exit 1; \
	fi
	mv $@.tmp $@

generate: $(GEN_SV) $(KERNEL_VH)

# The compiler is the driver and the tools it runs: foldsim-opt beside it and
# CIRCT's, so a rebuilt tool regenerates the simulator.
FOLDSIM_TOOLS := $(FOLDSIM) $(wildcard $(dir $(FOLDSIM))foldsim-opt \
                 $(addprefix $(CIRCT_BIN)/,circt-verilog circt-opt firtool))
$(GEN_SV): $(TARGET_SRCS) $(FOLDSIM_TOOLS) $(CLASSES_STAMP)
	$(FOLDSIM) --discover --lift-python $(LIFT_PYTHON) \
		$(if $(FOLDSIM_REGION),--region $(FOLDSIM_REGION) --slr-region $(FOLDSIM_REGION)) \
		--srcs $(TARGET_SRCS) --top $(TARGET_TOP) --out $(GEN_DIR) \
		$(if $(CIRCT_BIN),--circt-bin $(CIRCT_BIN)) \
		$(if $(FOLDSIM_MAX_GENERATE_STEPS),--max-generate-steps $(FOLDSIM_MAX_GENERATE_STEPS)) $(FOLDSIM_FLAGS)

# The kernel around the simulator comes from Foldsim's design-independent
# flow (foldsim_flow.py, in the Foldsim installation): the
# kernel header (memory ports, their masters, the virtual memories' masters:
# FOLDSIM_VMEM_MASTERS fewer, shared; FOLDSIM_VMEM_CACHE_ROWS the rows of each
# controller's host cache), the kernel's top (the target's ports bound by
# name: !ap_rst_n the control endpoint's reset, s_axi_ctrl the target-control
# endpoint, m_axi_host the host-memory endpoint, interrupt a sink), its source
# list (the shell, FOLDSIM_RTL_DIR; the threaded endpoint of folded memory
# ports from FOLDSIM_THREADED, a snapshot of the flow's
# flow/v80/portfold_gen.sh) and the linker config. Vortex keeps its sources
# and its target, the XRT top.
# The memory ports' count, AXI id width and channel shift are this build's
# (its CONFIGS).
# --axi-spec in FOLDSIM_FLAGS sets the endpoint's AXI4 speculation depth.
AXI_SPEC := $(if $(findstring --axi-spec,$(FOLDSIM_FLAGS)),$(if $(findstring --axi-spec=2,$(FOLDSIM_FLAGS)),2,1))
FOLDSIM_FLOW = python3 $(FOLDSIM_PATH)/bin/foldsim_flow.py \
               --var FOLDSIM_WORK_DIR=$(BUILD_DIR) --rtl-dir $(FOLDSIM_RTL_DIR) \
               --set platform.mem_ports=$(MEM_PORTS) --set platform.mem_id_width=$(MEM_ID_W) \
               --set platform.mem_channel_shift=$(MEM_CH_SHIFT) $(if $(AXI_SPEC),--set platform.axi_spec=$(AXI_SPEC)) \
               $(KRIA_AXI_ATTRS)
# A Kria SoM's PS ports take each master's AxCACHE and AxPROT: the kernel's
# masters mark device memory normal non-cacheable (no AFU port snoops the CPU
# caches) and non-secure, as the Vortex AFU does (hw/rtl/afu/kria/vortex_afu.v).
KRIA_AXI_ATTRS := $(if $(filter kria,$(CARD_FLOW)),--set platform.axi_cache=3 --set platform.axi_prot=2)
$(KERNEL_VH): $(GEN_SV) FORCE
	@mkdir -p $(@D)
	@$(FOLDSIM_FLOW) kernel-vh --gen $(GEN_DIR) $(if $(FOLDSIM_VMEM_CACHE_ROWS),--cache-rows $(FOLDSIM_VMEM_CACHE_ROWS)) \
		$(if $(FOLDSIM_VMEM_MASTERS),--vmem-masters $(FOLDSIM_VMEM_MASTERS)) -o $@.tmp
	@cmp -s $@.tmp $@ && rm -f $@.tmp || mv -f $@.tmp $@

$(KERNEL_SRCS): $(GEN_SV) $(KERNEL_VH)
	@$(FOLDSIM_FLOW) afu --gen $(GEN_DIR) -o $(GEN_DIR)/foldsim_afu.sv
	@$(FOLDSIM_FLOW) kernel-srcs --gen $(GEN_DIR) $(if $(FOLDSIM_THREADED),--threaded $(FOLDSIM_THREADED)) -o $@

# The kernel's clock at FOLDSIM_FREQ, for its out-of-context synthesis.
OOC_XDC := $(BUILD_DIR)/foldsim_afu_ooc.xdc
$(OOC_XDC): FORCE
	@mkdir -p $(@D)
	@printf 'create_clock -name ap_clk -period %s [get_ports ap_clk]\n' \
		$$(python3 -c 'print(round(1000 / $(FOLDSIM_FREQ), 3))') > $@.tmp
	@cmp -s $@.tmp $@ && rm -f $@.tmp || mv -f $@.tmp $@

package-ip: $(IP_DIR)/component.xml
# The kernel is packaged with the floating-point cores the simulator
# instantiates, generated as the aved flow generates them.
$(IP_DIR)/component.xml: $(KERNEL_SRCS) $(KERNEL_VH) $(OOC_XDC) $(wildcard $(FOLDSIM_RTL_DIR)/*) $(SCRIPT_DIR)/xilinx_ip_gen.tcl
	cd $(BUILD_DIR) && TOOL_DIR=$(SCRIPT_DIR) $(VIVADO) -mode batch -nojournal -nolog \
		-source $(VORTEX_HOME)/hw/syn/xilinx/aved/package_ip.tcl \
		-tclargs foldsim_afu $(KERNEL_SRCS) . $(DEVICE) ooc-xdc=$(OOC_XDC) \
		$$(grep -qE '^ *xil_f(ma|div|sqrt|mul|add)(64)? ' $(GEN_SV) || echo no-vendor-ip)

# foldsim --slr-groups writes a floorplan that keeps each threaded copy whole
# in one SLR; the implementation applies it before opt_design (floorplan.tcl).
# The generated floorplan says the option was given.
FLOORPLAN_ENV = $(if $(or $(findstring --slr-groups,$(FOLDSIM_FLAGS)),$(wildcard $(GEN_DIR)/foldsim_floorplan.tcl)),FOLDSIM_FLOORPLAN=$(GEN_DIR)/foldsim_floorplan.tcl)

# The kernel alone, out of context at FOLDSIM_FREQ: synthesis with global
# retiming, placement and routing, without the shell, its reports in
# $(BUILD_DIR)/ooc. It answers what a change does to the kernel's Fmax in
# about half an image build's time.
OOC_DIR := $(BUILD_DIR)/ooc
ooc: $(KERNEL_SRCS)
	rm -rf $(OOC_DIR) && mkdir -p $(OOC_DIR)
	cd $(OOC_DIR) && TOOL_DIR=$(SCRIPT_DIR) $(FLOORPLAN_ENV) $(VIVADO) -mode batch -nojournal -log vivado.log \
		-source $(SRC_DIR)/ooc.tcl -tclargs $(KERNEL_SRCS) $(DEVICE) \
		$$(python3 -c 'print(round(1000 / $(FOLDSIM_FREQ), 3))') \
		$$(grep -qE '^ *xil_f(ma|div|sqrt|mul|add)(64)? ' $(GEN_SV) || echo no-vendor-ip)
	@grep -A2 'WNS(ns)' $(OOC_DIR)/routed_timing_summary.rpt | tail -1

$(CFG): $(GEN_SV) FORCE
	@$(FOLDSIM_FLOW) cfg --gen $(GEN_DIR) --freq $(FOLDSIM_FREQ) $(if $(FOLDSIM_VMEM_MASTERS),--vmem-masters $(FOLDSIM_VMEM_MASTERS)) -o $@.tmp
	@cmp -s $@.tmp $@ && rm -f $@.tmp || mv -f $@.tmp $@

FORCE:

$(VBIN): $(IP_DIR)/component.xml $(CFG)
	mkdir -p $(BIN_DIR)
	TOOL_DIR=$(SCRIPT_DIR) $(FLOORPLAN_ENV) $(SLASHKIT) link -c $(CFG) -p hw -o $@ -k $(IP_DIR)/component.xml \
		--vivado $(VIVADO) $(if $(SLASHKIT_JOBS),--jobs $(SLASHKIT_JOBS)) \
		--pre-synth-tcls $(SRC_DIR)/pre_synth_hook.tcl
	@echo "image: $@"

# An XRT card (CARD_FLOW xrt): the kernel as a user-managed Vitis RTL kernel
# (Foldsim's flow/xrt/package_xo.tcl), with the floating-point cores the
# simulator instantiates generated for the card's part and listed after the
# kernel's sources; then v++ links it into the card's platform. The memory
# ports' masters span the HBM banks that hold the target's memory
# (gen_platform.py --target-bytes): its 2^XLEN bytes, at most the card's banks
# the region masters and lanes leave, so a 64-bit target gets the card's
# memory; each virtual-memory region master gets a pseudo-channel of its own,
# whose copy of the region the runtime places by the master's window
# (FOLDSIM_REG_MWIN).
XO_DIR := $(BUILD_DIR)/xo
XO := $(XO_DIR)/foldsim_afu.xo
XO_SRCS := $(XO_DIR)/kernel_srcs.f
VPP := $(XILINX_VITIS)/bin/v++
LINK_CFG := $(BUILD_DIR)/link.cfg
PLACE_CFG := $(BUILD_DIR)/place.cfg
VPP_JOBS ?= 8
package-xo: $(XO)
$(XO_SRCS): $(KERNEL_SRCS) $(SCRIPT_DIR)/xilinx_ip_gen.tcl
	@mkdir -p $(@D)
	if grep -qE '^ *xil_f(ma|div|sqrt|mul|add)(64)? ' $(GEN_SV); then \
		rm -rf $(XO_DIR)/ip && cd $(XO_DIR) && TOOL_DIR=$(SCRIPT_DIR) $(VIVADO) -mode batch -nojournal -log ip_gen.log \
			-source $(SCRIPT_DIR)/xilinx_ip_gen.tcl -tclargs ip $(DEVICE) && \
		{ cat $(KERNEL_SRCS); for ip in xil_fdiv xil_fma xil_fsqrt xil_fdiv64 xil_fma64 xil_fsqrt64 xil_fmul xil_fadd; do \
			grep -qE "^ *$$ip " $(GEN_SV) && echo $(XO_DIR)/ip/$$ip/$$ip.xci; done; true; } > $@.tmp; \
	else cp $(KERNEL_SRCS) $@.tmp; fi
	mv -f $@.tmp $@
$(XO): $(XO_SRCS) $(KERNEL_VH) $(wildcard $(FOLDSIM_RTL_DIR)/*) $(FOLDSIM_PATH)/bin/flow/xrt/package_xo.tcl
	cd $(XO_DIR) && $(VIVADO) -mode batch -nojournal -log package_xo.log \
		-source $(FOLDSIM_PATH)/bin/flow/xrt/package_xo.tcl -tclargs $(XO_SRCS) $(XO_DIR) $(DEVICE)

# The connectivity: every m_axi_mem master the kernel has (foldsim_flow.py cfg
# counts them), the memory ports' first (FOLDSIM_MEM_MASTERS), the virtual
# memories' region masters after them; a profile ring's master, last, shares
# the target's banks; the host-memory master m_axi_host (FOLDSIM_HOST_PORT) on
# the card's host bridge.
$(LINK_CFG): $(KERNEL_VH) $(CFG)
	N=$$(grep -c '\.m_axi_mem_' $(CFG)); P=$$(sed -n 's/^`define FOLDSIM_MEM_MASTERS \([0-9]*\)/\1/p' $(KERNEL_VH)); \
	HM=$$(sed -n 's/^`define FOLDSIM_HBM_MASTERS \([0-9]*\)/\1/p' $(KERNEL_VH)); \
	PR=$$(grep -q '^`define FOLDSIM_PROF_RING_PORT' $(KERNEL_VH) && echo 1 || echo 0); \
	TARGET_BYTES=$$(python3 -c "print(min(1 << $(XLEN), max(1, $(CARD_BANKS) - $$((N - P - PR)) - $${HM:-0}) * $(CARD_BANK_BYTES)))"); \
	python3 $(FOLDSIM_PATH)/bin/flow/platform/gen_platform.py --card $(PLATFORM) --emit xrt-link --kernel foldsim_afu \
		--mem-ports $$N --port-masters $$P --region-masters $$((N - P - PR)) --hbm-masters $${HM:-0} \
		--target-bytes $$TARGET_BYTES $$(grep -q '^`define FOLDSIM_HOST_PORT$$' $(KERNEL_VH) && echo --host) -o $@
$(PLACE_CFG): FORCE
	@$(FOLDSIM_FLOW) xrt-cfg -o $@.tmp
	@cmp -s $@.tmp $@ && rm -f $@.tmp || mv -f $@.tmp $@

# v++ times the kernel at FOLDSIM_FREQ and lowers the clock if the routed
# design misses it: the xclbin carries the clock met (xclbinutil --info).
# VPP_FLAGS reaches the link, as in the native XRT flow: an interrupted link
# resumes with VPP_FLAGS="--from_step vpl.impl.<step>".
$(XCLBIN): $(XO) $(LINK_CFG) $(PLACE_CFG)
	mkdir -p $(BIN_DIR) $(BUILD_DIR)/link
	cd $(BUILD_DIR)/link && $(FLOORPLAN_ENV) $(VPP) -l -t hw --platform $(XSA) --kernel_frequency $(FOLDSIM_FREQ) \
		--config $(LINK_CFG) --config $(PLACE_CFG) --vivado.synth.jobs $(VPP_JOBS) --vivado.impl.jobs $(VPP_JOBS) \
		--save-temps --report_level $(VPP_REPORT_LEVEL) $(VPP_FLAGS) -o $@ $(XO)
	$(XILINX_XRT)/bin/xclbinutil --info -i $@ > $(BIN_DIR)/foldsim.xclbin.info
	@grep -iE 'frequency|clock' $(BIN_DIR)/foldsim.xclbin.info | head -4
	@echo "image: $@"

# A Kria SoM (CARD_FLOW kria): the kernel is the AFU of the Kria platform's
# block design (hw/syn/xilinx/kria/kria_platform.tcl), at the card's part and
# board: its control port on HPM0 at 0xA000_0000, its masters (every m_axi_mem
# the kernel has, foldsim_flow.py cfg counts them) one per PS port in
# KRIA_PORTS' order, no interrupt and no video. HP0/HP1 come first, the ports the
# Vortex AFU's device memory uses; the host-memory master m_axi_host takes
# HPC0, the coherent port, as in the Vortex AFU; the masters' addresses are IOVAs the SMMU
# translates (sw/driver/kria). The block design's module reference is
# foldsim_afu_bd, a Verilog-2001 top verilog_top.py writes over the
# SystemVerilog foldsim_afu (Vivado takes a reference's top file only as
# Verilog). The bitstream is packaged as a Kria app with the overlay KRIA_DTSI,
# which binds vortex-kria.ko to the kernel.
KRIA_DIR := $(VORTEX_HOME)/hw/syn/xilinx/kria
KRIA_WORK := $(BUILD_DIR)/kria
KRIA_XSA := $(KRIA_WORK)/foldsim_afu.xsa
KRIA_PORTS := HP0 HP1 HP2 HP3 HPC1 HPC0
KRIA_TOP := $(KRIA_WORK)/foldsim_afu_bd.v
KRIA_SRCS := $(KRIA_WORK)/kria_srcs.f
KRIA_DTSI ?= $(SRC_DIR)/foldsim_kria.dtsi
KRIA_JOBS ?= 8
# Flow settings for a design near the part's capacity (kria_platform.tcl):
# SYNTH_ARGS (synth_design), OPT_ARGS (opt_design), PLACE_DIRECTIVE.
KRIA_FLOW_ENV = $(if $(SYNTH_ARGS),SYNTH_ARGS="$(SYNTH_ARGS)") $(if $(OPT_ARGS),OPT_ARGS="$(OPT_ARGS)") \
	$(if $(PLACE_DIRECTIVE),PLACE_DIRECTIVE=$(PLACE_DIRECTIVE))
KRIA_BOARD_FACT = $(shell python3 -c "import sys; sys.path.insert(0, '$(VORTEX_HOME)/hw/scripts'); import gen_platform as g; \
	print(g.resolve(g.load_all(g.PLATFORM_DIR), '', '', '', '', '$(PLATFORM)').$(1))")
$(KRIA_WORK)/ip/.done: $(SCRIPT_DIR)/xilinx_ip_gen.tcl
	rm -rf $(KRIA_WORK)/ip && mkdir -p $(KRIA_WORK)
	cd $(KRIA_WORK) && TOOL_DIR=$(SCRIPT_DIR) $(VIVADO) -mode batch -nojournal -log ip_gen.log \
		-source $(SCRIPT_DIR)/xilinx_ip_gen.tcl -tclargs ip $(DEVICE)
	touch $@
$(KRIA_SRCS): $(KERNEL_SRCS) $(KERNEL_VH) $(KRIA_DIR)/verilog_top.py
	mkdir -p $(KRIA_WORK)
	python3 $(KRIA_DIR)/verilog_top.py --verilator $(VERILATOR_PATH)/bin/verilator --top foldsim_afu \
		--name foldsim_afu_bd -f $(KERNEL_SRCS) -o $(KRIA_TOP)
	{ cat $(KERNEL_SRCS); echo $(KRIA_TOP); } > $@
$(KRIA_XSA): $(KRIA_SRCS) $(CFG) $(KERNEL_VH) $(KRIA_WORK)/ip/.done $(KRIA_DIR)/kria_platform.tcl
	N=$$(grep -c '\.m_axi_mem_' $(CFG)); set -- $(KRIA_PORTS); M=""; \
	if grep -q '^`define FOLDSIM_HOST_PORT$$' $(KERNEL_VH); then M="m_axi_host:HPC0"; set -- $(filter-out HPC0,$(KRIA_PORTS)); fi; \
	if [ $$N -gt $$# ]; then echo "the kernel has $$N device-memory masters, the Kria platform $$# ports left ($$*)" >&2; exit 1; fi; \
	i=0; while [ $$i -lt $$N ]; do M="$$M m_axi_mem_$$i:$$1"; shift; i=$$((i + 1)); done; \
	cd $(KRIA_WORK) && TOOL_DIR=$(SCRIPT_DIR) KRIA_PART=$(DEVICE) KRIA_BOARD="$(call KRIA_BOARD_FACT,board)" \
		KRIA_BOARD_CONNECTIONS="$(call KRIA_BOARD_FACT,board_connections)" KERNEL_FREQ=$(FOLDSIM_FREQ) \
		AFU_MODULE=foldsim_afu_bd AFU_CTRL=s_axi_control AFU_MASTERS="$$M" AFU_IRQS= AFU_VIDEO=0 \
		APP_NAME=foldsim_afu JOBS=$(KRIA_JOBS) $(if $(IMPL_MAX_THREADS),IMPL_MAX_THREADS=$(IMPL_MAX_THREADS)) \
		$(if $(IMPL_STRATEGY),IMPL_STRATEGY="$(IMPL_STRATEGY)") $(KRIA_FLOW_ENV) \
		$(VIVADO) -mode batch -nojournal -log vivado.log -source $(KRIA_DIR)/kria_platform.tcl \
		-tclargs impl $(KRIA_SRCS) ip
$(KRIA_APP): $(KRIA_XSA) $(KRIA_DTSI)
	mkdir -p $(BIN_DIR)
	$(KRIA_DIR)/package_app.sh --xsa $(KRIA_XSA) --app foldsim_afu --out $(BIN_DIR) \
		--afu-dtsi $(KRIA_DTSI) --shell-type XRT_FLAT --work $(KRIA_WORK)/package \
		--afu-module foldsim_afu_bd --afu-irqs ""
	cp $(KRIA_WORK)/reports/*.rpt $(KRIA_WORK)/reports/address_map.txt $(BIN_DIR)
	touch $@
	@echo "image: $(BIN_DIR)"

clean:
	rm -rf $(BUILD_DIR)
