include ../common.mk

DESTDIR ?= $(CURDIR)

CONFIG_FILE = $(DESTDIR)/rtlsim_config.stamp
SRC_DIR = $(VORTEX_HOME)/sim/rtlsim

CXXFLAGS += -std=c++17 -Wall -Wextra -Wfatal-errors -Werror
CXXFLAGS += -fPIC
# GCC 13 turns the generated per-word copy of a wide signal into a memcpy and
# inlines it with aligned 16-byte stores, faulting on a destination that is only
# 8-byte aligned in the root class (NUM_THREADS=16 + RTU crashes in reset).
CXXFLAGS += -fno-tree-loop-distribute-patterns
# WORKAROUND: GCC 13.3 crashes (ICE in backward_pass, tree-vect-slp.cc:5201) in
# the SLP vectorizer on the generated sequential blocks of a large model;
# basic-block vectorization buys the generated code next to nothing.
# Proper fix: limit this to the GCC releases that crash once a fixed one ships.
CXXFLAGS += -fno-tree-slp-vectorize
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(SIM_COMMON_DIR) -I$(SW_COMMON_DIR)
CXXFLAGS += -I$(THIRD_PARTY_DIR)/softfloat/source/include
CXXFLAGS += -I$(THIRD_PARTY_DIR)/ramulator/ext/spdlog/include
CXXFLAGS += -I$(THIRD_PARTY_DIR)/ramulator/ext/yaml-cpp/include
CXXFLAGS += -I$(THIRD_PARTY_DIR)/ramulator/src
CXXFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN)
CXXFLAGS += $(CONFIGS)

LDFLAGS += $(THIRD_PARTY_DIR)/softfloat/build/Linux-x86_64-GCC/softfloat.a
LDFLAGS += -Wl,-rpath,$(THIRD_PARTY_DIR)/ramulator  -L$(THIRD_PARTY_DIR)/ramulator -lramulator -Wl,-rpath,$(THIRD_PARTY_DIR)/ramulator_ext -L$(THIRD_PARTY_DIR)/ramulator_ext -Wl,--push-state,--no-as-needed -lramulator-vortex -Wl,--pop-state

# control RTL debug tracing states
DBG_TRACE_FLAGS += -DDBG_TRACE_PIPELINE
DBG_TRACE_FLAGS += -DDBG_TRACE_MEM
DBG_TRACE_FLAGS += -DDBG_TRACE_CACHE
DBG_TRACE_FLAGS += -DDBG_TRACE_AFU
DBG_TRACE_FLAGS += -DDBG_TRACE_SCOPE
DBG_TRACE_FLAGS += -DDBG_TRACE_GBAR
DBG_TRACE_FLAGS += -DDBG_TRACE_TCU
DBG_TRACE_FLAGS += -DDBG_TRACE_RTU

# `override` so a command-line `make CONFIGS=...` cannot drop these mandatory flags.
override CONFIGS += -DSIMULATION -DSV_DPI

XCONFIGS := $(call vx_xconfigs,$(CONFIGS) -DVX_CFG_XLEN=$(XLEN))

DBG_FLAGS += -DVX_DBG_DEBUG_LEVEL=$(DEBUG) $(DBG_TRACE_FLAGS)
RTL_PKGS = $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/fpu/VX_fpu_pkg.sv

FPU_INCLUDE = -I$(RTL_DIR)/fpu
ifneq (,$(filter -DVX_CFG_FPU_TYPE_FPNEW -DVX_CFG_TCU_FEDP_TYPE_FPNEW, $(XCONFIGS)))
	# fpu_div_sqrt_mvp/hdl/*.sv must be passed explicitly (not auto-
	# discovered via -I/-y) so the file-scope `import defs_div_sqrt_mvp::*;`
	# in control_mvp.sv resolves. Verilator parses auto-discovered files
	# in a separate scope where the file-scope import cannot see the
	# explicitly-listed defs_div_sqrt_mvp package.
	RTL_PKGS += $(THIRD_PARTY_DIR)/cvfpu/src/fpnew_pkg.sv \
	            $(THIRD_PARTY_DIR)/cvfpu/src/common_cells/src/cf_math_pkg.sv \
	            $(THIRD_PARTY_DIR)/cvfpu/src/fpu_div_sqrt_mvp/hdl/defs_div_sqrt_mvp.sv \
	            $(THIRD_PARTY_DIR)/cvfpu/src/fpu_div_sqrt_mvp/hdl/control_mvp.sv \
	            $(THIRD_PARTY_DIR)/cvfpu/src/fpu_div_sqrt_mvp/hdl/iteration_div_sqrt_mvp.sv \
	            $(THIRD_PARTY_DIR)/cvfpu/src/fpu_div_sqrt_mvp/hdl/norm_div_sqrt_mvp.sv \
	            $(THIRD_PARTY_DIR)/cvfpu/src/fpu_div_sqrt_mvp/hdl/nrbd_nrsc_mvp.sv \
	            $(THIRD_PARTY_DIR)/cvfpu/src/fpu_div_sqrt_mvp/hdl/preprocess_mvp.sv \
	            $(THIRD_PARTY_DIR)/cvfpu/src/fpu_div_sqrt_mvp/hdl/div_sqrt_top_mvp.sv \
	            $(THIRD_PARTY_DIR)/cvfpu/src/fpu_div_sqrt_mvp/hdl/div_sqrt_mvp_wrapper.sv
	FPU_INCLUDE += -I$(THIRD_PARTY_DIR)/cvfpu/src/common_cells/include -I$(THIRD_PARTY_DIR)/cvfpu/src/common_cells/src -I$(THIRD_PARTY_DIR)/cvfpu/src
endif
RTL_INCLUDE = -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(SRC_DIR) -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/core -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/cache $(FPU_INCLUDE)

# CONFIGS=-DASIC simulates the ASIC flow's RTL: its cell models (the clock gate,
# the SRAM macros) come from the synthesis library.
ifneq (,$(filter -DASIC, $(CONFIGS)))
	RTL_INCLUDE += -I$(HW_DIR)/syn/libs/no_mem
endif

# Add TCU extension sources
ifneq (,$(filter -DVX_CFG_EXT_TCU_ENABLE, $(XCONFIGS)))
	RTL_PKGS += $(RTL_DIR)/tcu/VX_tcu_pkg.sv
	RTL_INCLUDE += -I$(RTL_DIR)/tcu
	ifneq (,$(filter -DVX_CFG_TCU_FEDP_TYPE_DPI, $(XCONFIGS)))
		RTL_INCLUDE += -I$(RTL_DIR)/tcu/dpi
	else ifneq (,$(filter -DVX_CFG_TCU_FEDP_TYPE_DSP, $(XCONFIGS)))
		RTL_INCLUDE += -I$(RTL_DIR)/tcu/dsp
	else ifneq (,$(filter -DVX_CFG_TCU_FEDP_TYPE_BHF, $(XCONFIGS)))
		RTL_INCLUDE += -I$(RTL_DIR)/tcu/bhf
		RTL_PRE_SRCS += $(THIRD_PARTY_DIR)/hardfloat/source/fNToRecFN.v
		RTL_PRE_SRCS += $(THIRD_PARTY_DIR)/hardfloat/source/addRecFN.v
		RTL_PRE_SRCS += $(THIRD_PARTY_DIR)/hardfloat/source/bsg_hardfloat_pkg.sv
		RTL_PRE_SRCS += $(THIRD_PARTY_DIR)/hardfloat/source/HardFloat_primitives.v
		RTL_PRE_SRCS += $(THIRD_PARTY_DIR)/hardfloat/source/HardFloat_rawFN.v
		RTL_PRE_SRCS += $(THIRD_PARTY_DIR)/hardfloat/source/isSigNaNRecFN.v
		RTL_PRE_SRCS += $(THIRD_PARTY_DIR)/hardfloat/source/mulRecFN.v
		RTL_PRE_SRCS += $(THIRD_PARTY_DIR)/hardfloat/source/recFNToFN.v
		RTL_PRE_SRCS += $(THIRD_PARTY_DIR)/hardfloat/source/recFNToRecFN.v
		RTL_INCLUDE += -I$(THIRD_PARTY_DIR)/hardfloat/source/RISCV
		RTL_INCLUDE += -I$(THIRD_PARTY_DIR)/hardfloat/source
	else ifneq (,$(filter -DVX_CFG_TCU_FEDP_TYPE_FPNEW, $(XCONFIGS)))
		RTL_INCLUDE += -I$(RTL_DIR)/tcu/fpnew
		RTL_INCLUDE += -I$(THIRD_PARTY_DIR)/cvfpu/src/common_cells/include
		RTL_INCLUDE += -I$(THIRD_PARTY_DIR)/cvfpu/src/common_cells/src
		RTL_INCLUDE += -I$(THIRD_PARTY_DIR)/cvfpu/src
	else ifneq (,$(filter -DVX_CFG_TCU_FEDP_TYPE_TFR, $(XCONFIGS)))
		RTL_INCLUDE += -I$(RTL_DIR)/tcu/tfr
	endif
endif

# Add DXA extension sources
ifneq (,$(filter -DVX_CFG_EXT_DXA_ENABLE, $(XCONFIGS)))
	RTL_PKGS += $(RTL_DIR)/dxa/VX_dxa_pkg.sv
	RTL_INCLUDE += -I$(RTL_DIR)/dxa
endif

# Add TEX extension sources
ifneq (,$(filter -DVX_CFG_EXT_TEX_ENABLE, $(XCONFIGS)))
	RTL_PKGS += $(RTL_DIR)/tex/VX_tex_pkg.sv
	RTL_INCLUDE += -I$(RTL_DIR)/tex
endif

# Add RASTER extension sources
ifneq (,$(filter -DVX_CFG_EXT_RASTER_ENABLE, $(XCONFIGS)))
	RTL_PKGS += $(RTL_DIR)/raster/VX_raster_pkg.sv
	RTL_INCLUDE += -I$(RTL_DIR)/raster -I$(RTL_DIR)/geom -I$(ROOT_DIR)/hw/geom
endif

# Add OM extension sources
ifneq (,$(filter -DVX_CFG_EXT_OM_ENABLE, $(XCONFIGS)))
	RTL_PKGS += $(RTL_DIR)/om/VX_om_pkg.sv
	RTL_INCLUDE += -I$(RTL_DIR)/om
endif

# Add RTU extension sources
ifneq (,$(filter -DVX_CFG_EXT_RTU_ENABLE, $(XCONFIGS)))
	RTL_PKGS += $(RTL_DIR)/rtu/VX_rtu_pkg.sv
	RTL_INCLUDE += -I$(RTL_DIR)/rtu
endif

# Add TFU extension sources
ifneq (,$(filter -DVX_CFG_EXT_TFU_ENABLE, $(XCONFIGS)))
	RTL_INCLUDE += -I$(RTL_DIR)/tfu
endif

RTL_PKGS += $(RTL_DIR)/VX_trace_pkg.sv

SRCS = $(SW_COMMON_DIR)/util.cpp $(SIM_COMMON_DIR)/mem.cpp $(SW_COMMON_DIR)/softfloat_ext.cpp $(SW_COMMON_DIR)/rvfloats.cpp $(SIM_COMMON_DIR)/dram_sim.cpp $(SIM_COMMON_DIR)/elf_loader.cpp $(SIM_COMMON_DIR)/host_monitor.cpp $(SIM_COMMON_DIR)/cout_drainer.cpp
SRCS += $(DPI_DIR)/dpi_util.cpp $(DPI_DIR)/dpi_float.cpp
SRCS += $(SRC_DIR)/processor.cpp

# AXI_BUS=1 simulates Vortex behind its AXI4 adapter, as the FPGA platforms
# instantiate it, against a latency-bandwidth-pipe memory model, or with
# AXI_MEM_MODEL=bank the DRAM bank model (sim/common/dram_bank_model.h).
ifdef AXI_BUS
TOP = rtlsim_axi_shim
CXXFLAGS += -DAXI_BUS
ifeq ($(AXI_MEM_MODEL), bank)
CXXFLAGS += -DAXI_MEM_BANK
else ifneq ($(filter-out pipe,$(AXI_MEM_MODEL)),)
$(error AXI_MEM_MODEL must be pipe or bank (got '$(AXI_MEM_MODEL)'))
endif
else
TOP = rtlsim_shim
endif

VL_FLAGS = --exe
VL_FLAGS += --language 1800-2012 --assert -Wall -Wpedantic
VL_FLAGS += -Wno-DECLFILENAME -Wno-REDEFMACRO
# Verilator counts a zero fill of a warp-wide datapath as a replication, and a
# 64-thread warp at XLEN 64 passes its default limit of 8192 bits.
VL_FLAGS += --replication-limit 65536
VL_FLAGS += --x-initial unique --x-assign unique
VL_FLAGS += verilator.vlt
VL_FLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN)
# Scalar config values come from the included VX_config.vh; passing the full
# resolved XCONFIGS here would fight the header and break parameter constancy.
# Raw $(CONFIGS) carries only the enum *value* (e.g. VX_CFG_TCU_FEDP_TYPE=DPI), which
# leaves the RTL `ifdef selectors (which key off the *companion*
# VX_CFG_TCU_FEDP_TYPE_DPI) unmatched. Add just the enum companions gen_config
# resolves, so a CONFIGS enum override actually selects its RTL implementation.
VL_FLAGS += $(CONFIGS) $(filter -DVX_CFG_TCU_FEDP_TYPE_% -DVX_CFG_FPU_TYPE_%,$(XCONFIGS))
VL_FLAGS += $(RTL_INCLUDE)
VL_FLAGS += $(RTL_PKGS)
VL_FLAGS += $(RTL_PRE_SRCS)
VL_FLAGS += --cc $(TOP) --top-module $(TOP)

# Extract RTL directories from include directories
RTL_DIRS := $(patsubst -I%,%,$(filter -I%,$(RTL_INCLUDE)))

# Discover RTL source files from source directories. Prune synthesis/bitstream
# output trees (hw/syn/...): those are not rtlsim RTL sources, and their churning
# Vivado scratch files (.Xil) otherwise race the build with dangling prerequisites.
RTL_SRCS := $(shell find $(RTL_DIRS) -type d -name syn -prune -o -type f \( -name '*.v' -o -name '*.vh' -o -name '*.sv' -o -name '*.vi' \) -print)

# Enable Verilator multithreaded simulation
# The build's jobs: the CPUs this process may run on (nproc follows the
# affinity mask, as a taskset or a cgroup cpuset gives it; the machine's CPU
# count oversubscribes them). Kept out of VL_FLAGS, which the config stamp
# records: how many jobs build the model does not change the model, so a build
# with other CPUs (a run pinned to fewer than the build had) does not rebuild it.
THREADS ?= $(shell nproc)
VL_JOBS := -j $(THREADS)
#VL_FLAGS += --threads $(THREADS)

# Debugging
ifdef DEBUG
	VL_FLAGS += $(DBG_FLAGS)
	CXXFLAGS += -g -O0 $(DBG_FLAGS)
else
	VL_FLAGS += -DNDEBUG
	CXXFLAGS += -DNDEBUG
	# The level goes through Verilator's per-class knobs, not CXXFLAGS: a level
	# in CXXFLAGS lands after them and so also optimizes the slow-path files
	# (constructors, reset, initialization), which run once and are most of the
	# compile time of a large model.
	VL_FLAGS += -MAKEFLAGS OPT_FAST=-O2 -MAKEFLAGS OPT_GLOBAL=-O2
endif

# Enable perf counters
ifdef PERF
	VL_FLAGS += -DPERF_ENABLE
	CXXFLAGS += -DPERF_ENABLE
endif

# Enable VCD waveform
ifdef VCD
	VL_FLAGS += --trace --trace-structs
	CXXFLAGS += -DVCD_OUTPUT
endif

# Enable SAIF tracing. The run also records the ports of every instance of
# SAIF_PORT_MODULES cycle by cycle (hw/scripts/saif_ports.py), next to the SAIF,
# so the Xilinx DUT flow's `power` can replay the workload into that module's
# post-route netlist. Vortex is the one Xilinx catalog DUT top (hw/syn/xilinx/dut)
# that rtlsim instantiates; the others are hw/unittest wrappers or Vivado-only
# FPU configurations. SAIF_TRACE builds the synthesized datapaths in place of
# their DPI models (VX_define.vh), so the activity, and the recorded timing the
# netlist replay compares against, are the synthesized core's.
SAIF_PORT_MODULES := Vortex
SAIF_PORTS_SV := $(DESTDIR)/saif_ports.sv
ifdef SAIF
	VL_FLAGS += --trace-saif -DSAIF_TRACE
	CXXFLAGS += -DSAIF_OUTPUT
	VL_FLAGS += $(SAIF_PORTS_SV)
endif

PROJECT := rtlsim

.PHONY: all lint force clean clean-lib clean-exe

all: $(DESTDIR)/$(PROJECT)

lint:
	$(VL_LINT)

# SIM_TOOL=fsim: the same top and harness on Foldsim's engine (sim/engine.mk);
# processor.cpp includes the model's header in place of Verilator's.
ifneq ($(SIM_TOOL),verilator)
SIM_TOOLS := fsim
MODEL_SRCS := $(SRCS) $(SRC_DIR)/main.cpp
MODEL_HEADER_SRCS := $(SRC_DIR)/processor.cpp
MODEL_TARGETS := $(DESTDIR)/$(PROJECT) $(DESTDIR)/lib$(PROJECT).so
include $(VORTEX_HOME)/sim/engine.mk

ifdef MODEL_INNER
MODEL_LIB_OBJS := $(foreach s,$(SRCS),$(call model_obj,$(s)))

$(DESTDIR)/$(PROJECT): $(MODEL_OBJS) $(MODEL_LIB)
	$(CXX) $(MODEL_CXXFLAGS) $(MODEL_OBJS) $(MODEL_LIB) $(LDFLAGS) -pthread -o $@

$(DESTDIR)/lib$(PROJECT).so: $(MODEL_LIB_OBJS) $(MODEL_LIB)
	$(CXX) $(MODEL_CXXFLAGS) $(MODEL_LIB_OBJS) $(MODEL_LIB) -shared $(LDFLAGS) -pthread -o $@
endif

else

# verilator --build runs its own make (parallelized by VL_JOBS) that
# cannot reach this make's jobserver, so it gets a clean MAKEFLAGS.
$(DESTDIR)/$(PROJECT): $(SRCS) $(SRC_DIR)/main.cpp $(CONFIG_FILE) $(RTL_SRCS) $(if $(SAIF),$(SAIF_PORTS_SV))
	MAKEFLAGS= $(VERILATOR_PATH)/bin/verilator --build $(VL_JOBS) $(VL_FLAGS) $(SRCS) $(SRC_DIR)/main.cpp -CFLAGS '$(CXXFLAGS)' -LDFLAGS '$(LDFLAGS)' --MMD --Mdir $@.obj_dir -o $@

$(DESTDIR)/lib$(PROJECT).so: $(SRCS) $(CONFIG_FILE) $(RTL_SRCS) $(if $(SAIF),$(SAIF_PORTS_SV))
	MAKEFLAGS= $(VERILATOR_PATH)/bin/verilator --build $(VL_JOBS) $(VL_FLAGS) $(SRCS) -CFLAGS '$(CXXFLAGS)' -LDFLAGS '-shared $(LDFLAGS)' --MMD --Mdir $@.obj_dir -o $@

endif

# The port recorders, generated from each module's preprocessed header.
saif_port_src = $(firstword $(foreach d,$(RTL_DIRS),$(wildcard $(d)/$(1).sv)))
$(SAIF_PORTS_SV): $(CONFIG_FILE) $(SCRIPT_DIR)/saif_ports.py $(RTL_SRCS)
	@mkdir -p $(@D)
	$(foreach m,$(SAIF_PORT_MODULES),$(VERILATOR_PATH)/bin/verilator -E -P $(filter -D% -I%,$(VL_FLAGS)) $(call saif_port_src,$(m)) > $@.$(m).e.sv && \
	  python3 $(SCRIPT_DIR)/saif_ports.py recorder $(m) $@.$(m).e.sv -o $@.$(m) && rm $@.$(m).e.sv &&) true
	cat $(foreach m,$(SAIF_PORT_MODULES),$@.$(m)) > $@
	rm -f $(foreach m,$(SAIF_PORT_MODULES),$@.$(m))

# updates the timestamp when flags changed.
$(CONFIG_FILE): force
	@mkdir -p $(@D)
	@printf '%s\n' "SIM_TOOL=$(SIM_TOOL)" "$(VL_FLAGS)" "$(CXXFLAGS)" $(MODEL_STAMP) > $@.tmp
	@if ! cmp -s $@.tmp $@; then \
	  mv $@.tmp $@; \
	  rm -rf $(DESTDIR)/$(PROJECT).obj_dir $(DESTDIR)/lib$(PROJECT).so.obj_dir; \
	else \
	  rm $@.tmp; \
	fi

clean-lib:
	rm -rf $(DESTDIR)/lib$(PROJECT).so.obj_dir $(DESTDIR)/$(PROJECT)_fsim $(DESTDIR)/$(PROJECT)_fsim_obj
	rm -f $(DESTDIR)/lib$(PROJECT).so

clean-exe:
	rm -rf $(DESTDIR)/$(PROJECT).obj_dir $(DESTDIR)/$(PROJECT)_fsim $(DESTDIR)/$(PROJECT)_fsim_obj
	rm -f $(DESTDIR)/$(PROJECT)

clean: clean-lib clean-exe
	rm -f $(SAIF_PORTS_SV)
