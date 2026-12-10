include ../common.mk

DESTDIR ?= $(CURDIR)
USE_SST ?= 0
USE_GEM5 ?= 0
#SST_PKG ?= SST-14.1 # default SST package name

# USE_SST and USE_GEM5 are mutually exclusive — different external
# simulator wrappers with different LDFLAGS; building both into one
# binary makes no sense.
ifeq ($(USE_SST)$(USE_GEM5),11)
$(error USE_SST=1 and USE_GEM5=1 are mutually exclusive)
endif

OBJ_DIR = $(DESTDIR)/obj
CONFIG_FILE = $(DESTDIR)/simx_config.stamp
SRC_DIR = $(VORTEX_HOME)/sim/simx

CXXFLAGS += -std=c++17 -Wall -Wextra -Wfatal-errors -Werror
CXXFLAGS += -fPIC -Wno-maybe-uninitialized
CXXFLAGS += -I$(SRC_DIR) -I$(SRC_DIR)/dxa -I$(SRC_DIR)/tex -I$(SRC_DIR)/om -I$(SRC_DIR)/raster -I$(SRC_DIR)/rtu -I$(SRC_DIR)/kmu -I$(SRC_DIR)/mem -I$(SRC_DIR)/dtm -I$(SW_COMMON_DIR) -I$(SIM_COMMON_DIR) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(THIRD_PARTY_DIR)
CXXFLAGS += -I$(THIRD_PARTY_DIR)/softfloat/source/include
CXXFLAGS += -I$(THIRD_PARTY_DIR)/ramulator/ext/spdlog/include
CXXFLAGS += -I$(THIRD_PARTY_DIR)/ramulator/ext/yaml-cpp/include
CXXFLAGS += -I$(THIRD_PARTY_DIR)/ramulator/src
CXXFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN)
CXXFLAGS += $(CONFIGS)

LDFLAGS += $(THIRD_PARTY_DIR)/softfloat/build/Linux-x86_64-GCC/softfloat.a
LDFLAGS += -Wl,-rpath,$(THIRD_PARTY_DIR)/ramulator -L$(THIRD_PARTY_DIR)/ramulator -lramulator

XCONFIGS := $(shell python3 $(ROOT_DIR)/ci/gen_config.py --config=$(VORTEX_HOME)/VX_config.toml --cflags='$(CONFIGS) -DVX_CFG_XLEN=$(XLEN)')

# Source files definition
SRCS = $(SW_COMMON_DIR)/util.cpp $(SIM_COMMON_DIR)/mem.cpp $(SW_COMMON_DIR)/softfloat_ext.cpp $(SW_COMMON_DIR)/rvfloats.cpp $(SIM_COMMON_DIR)/dram_sim.cpp $(SIM_COMMON_DIR)/cmd_processor.cpp $(SIM_COMMON_DIR)/elf_loader.cpp $(SIM_COMMON_DIR)/host_monitor.cpp $(SIM_COMMON_DIR)/cout_drainer.cpp
SRCS += $(SRC_DIR)/processor.cpp $(SRC_DIR)/cluster.cpp $(SRC_DIR)/socket.cpp $(SRC_DIR)/core.cpp $(SRC_DIR)/scheduler.cpp $(SRC_DIR)/cta_dispatcher.cpp $(SRC_DIR)/barrier_unit.cpp
SRCS += $(SRC_DIR)/kmu/kmu.cpp
SRCS += $(SRC_DIR)/decode.cpp $(SRC_DIR)/decompressor.cpp $(SRC_DIR)/scoreboard.cpp $(SRC_DIR)/sequencer.cpp $(SRC_DIR)/opc_unit.cpp $(SRC_DIR)/dispatcher.cpp
SRCS += $(SRC_DIR)/alu_unit.cpp $(SRC_DIR)/fpu_unit.cpp $(SRC_DIR)/lsu_unit.cpp $(SRC_DIR)/sfu_unit.cpp $(SRC_DIR)/wctl_unit.cpp $(SRC_DIR)/csr_unit.cpp
SRCS += $(SRC_DIR)/mem/cache.cpp $(SRC_DIR)/mem/cache_cluster.cpp $(SRC_DIR)/mem/memory.cpp $(SRC_DIR)/mem/local_mem.cpp $(SRC_DIR)/mem/mem_coalescer.cpp
SRCS += $(SRC_DIR)/mem/local_mem_switch.cpp $(SRC_DIR)/mem/lsu_mem_adapter.cpp
SRCS += $(SRC_DIR)/dtm/debug_module.cpp $(SRC_DIR)/dtm/jtag_dtm.cpp $(SRC_DIR)/dtm/remote_bitbang.cpp

# Add A extension sources
ifneq ($(filter -DVX_CFG_EXT_A_ENABLE, $(XCONFIGS)),)
	CXXFLAGS += -I$(SRC_DIR)/amo
	SRCS += $(SRC_DIR)/amo/amo_unit.cpp
endif

SRCS += $(SRC_DIR)/operands.cpp
# Add TCU extension sources
ifneq ($(filter -DVX_CFG_EXT_TCU_ENABLE, $(XCONFIGS)),)
	CXXFLAGS += -I$(SRC_DIR)/tcu
	SRCS += $(SRC_DIR)/tcu/tcu_unit.cpp
	SRCS += $(SRC_DIR)/tcu/tcu_tbuf.cpp
endif

# Add VM sources
ifneq ($(filter -DVX_CFG_VM_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/mem/mmu.cpp
	SRCS += $(SRC_DIR)/mem/mmu_tlb.cpp
endif

# Add DXA extension sources
ifneq ($(filter -DVX_CFG_EXT_DXA_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/dxa/dxa_core.cpp
	SRCS += $(SRC_DIR)/dxa/dxa_unit.cpp
endif

# Add DTCU extension sources (disaggregated tensor core: own TMA engine -> L2)
ifneq ($(filter -DVX_CFG_EXT_DTCU_ENABLE, $(XCONFIGS)),)
	CXXFLAGS += -I$(SRC_DIR)/dtcu
	SRCS += $(SRC_DIR)/dtcu/dtcu.cpp
	SRCS += $(SRC_DIR)/dtcu/dtcu_tma.cpp
endif

# Graphics SW helpers (TextureSampler / DepthTencil / Blender / Rasterizer).
# Added once if any of TEX/OM/RASTER is enabled.
ifneq ($(or $(filter -DVX_CFG_EXT_TEX_ENABLE, $(XCONFIGS)),$(filter -DVX_CFG_EXT_OM_ENABLE, $(XCONFIGS)),$(filter -DVX_CFG_EXT_RASTER_ENABLE, $(XCONFIGS))),)
	SRCS += $(SW_COMMON_DIR)/gfx_ff_model.cpp
endif

# Add TEX extension sources (functional cluster-shared TexCore + per-core TexUnit)
ifneq ($(filter -DVX_CFG_EXT_TEX_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/tex/tex_core.cpp
	SRCS += $(SRC_DIR)/tex/tex_unit.cpp
endif

# Add OM extension sources
ifneq ($(filter -DVX_CFG_EXT_OM_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/om/om_core.cpp
	SRCS += $(SRC_DIR)/om/om_unit.cpp
endif

# Add RASTER extension sources
ifneq ($(filter -DVX_CFG_EXT_RASTER_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/raster/raster_core.cpp
endif

# Add RTU extension sources (PRISM Phase 1)
ifneq ($(filter -DVX_CFG_EXT_RTU_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/rtu/rtu_core.cpp
	SRCS += $(SRC_DIR)/rtu/rtu_unit.cpp
	SRCS += $(SRC_DIR)/rtu/rtu_isect.cpp
	SRCS += $(SRC_DIR)/rtu/rtu_classifier.cpp
	SRCS += $(SRC_DIR)/rtu/rtu_walker.cpp
	SRCS += $(SRC_DIR)/rtu/rtu_memory.cpp
endif

# SST integration: build libvortex.so as the SST element library and
# include the SST::Component wrapper. Requires SST 15.x in PATH.
# -Wno-deprecated-declarations: SST 15.1 deprecated Handler<> in favor
# of Handler2<>; the upstream-shaped Component code uses Handler<>.
# Suppress until vortex_gpgpu.cpp is migrated to Handler2.
ifeq ($(USE_SST),1)
	CXXFLAGS += $(shell sst-config --ELEMENT_CXXFLAGS) -Wno-deprecated-declarations
	LDFLAGS  += $(shell sst-config --ELEMENT_LDFLAGS)
	SRCS     += $(SRC_DIR)/sst/vortex_simulator.cpp $(SRC_DIR)/sst/vortex_gpgpu.cpp
endif

# gem5 integration: build libvortex-gem5.so (the C ABI library loaded
# by the gem5 VortexGPGPU SimObject). The gem5 wrapper source is kept
# out of the default SRCS list and pulled into VORTEX_GEM5_SRCS so the
# default simx binary does not carry it.
VORTEX_GEM5_SRCS := $(SRC_DIR)/gem5/vortex_gpgpu.cpp $(SRC_DIR)/gem5/dev_mem.cpp

# Debugging
ifdef DEBUG
	CXXFLAGS += -g -O0 -DVX_DBG_DEBUG_LEVEL=$(DEBUG)
else
	CXXFLAGS += -O2 -DNDEBUG
endif

# Enable perf counters
ifdef PERF
	CXXFLAGS += -DPERF_ENABLE
endif

# To-Do 10.4 (2026-12-05): the vx-l1fix DRAM model behind VX_CFG_DRAM_V2
# (RFC vortex_dse/docs/261205_dram_v2_RFC.md). Absent or 0: the sources above,
# untouched. 1: memory_v2.cpp and dram_sim_v2.cpp replace memory.cpp and
# dram_sim.cpp. Read from the raw CONFIGS, because XCONFIGS drops names that
# VX_config.toml does not declare; the knob has no toml line (D27, D30).
ifneq ($(filter -DVX_CFG_DRAM_V2,$(CONFIGS)),)
$(error VX_CFG_DRAM_V2: pass -DVX_CFG_DRAM_V2=1; a bare -D would compile the old model)
endif
VX_DRAM_V2_SEL := $(patsubst -DVX_CFG_DRAM_V2=%,%,$(filter -DVX_CFG_DRAM_V2=%,$(CONFIGS)))
ifneq ($(filter-out 0 1,$(VX_DRAM_V2_SEL)),)
$(error VX_CFG_DRAM_V2 must be 0 or 1, got $(VX_DRAM_V2_SEL))
endif
ifeq ($(lastword $(VX_DRAM_V2_SEL)),1)
SRCS := $(patsubst $(SIM_COMMON_DIR)/dram_sim.cpp,$(SIM_COMMON_DIR)/dram_sim_v2.cpp,$(SRCS))
SRCS := $(patsubst $(SRC_DIR)/mem/memory.cpp,$(SRC_DIR)/mem/memory_v2.cpp,$(SRCS))
endif
# Settings read only by the new DRAM model (dram_sim_v2.cpp, memory_v2.cpp); without the knob the old model
# would ignore them while the machine record names them (review finding 4, PROTOCOL addendum 2026-12-07 00:50).
# VX_CFG_PLATFORM_MEMORY_INTERLEAVE is not listed: VX_config.toml defines it for every machine and other drivers use it.
VX_DRAM_V2_ONLY := VX_CFG_DRAM_ADDR_TRACE VX_CFG_DRAM_V2_RSP_DELAY VX_CFG_L2_SLICE_BIND VX_CFG_L2_SLICE_GRANULE \
	VX_CFG_PLATFORM_MEMORY_BANK_GROUPS VX_CFG_PLATFORM_MEMORY_DATA_RATE VX_CFG_PLATFORM_MEMORY_INTERLEAVE_SIZE \
	VX_CFG_PLATFORM_MEMORY_LATENCY VX_CFG_PLATFORM_MEMORY_QUEUE_SIZE VX_CFG_PLATFORM_MEMORY_SCHED_WINDOW \
	VX_CFG_PLATFORM_MEMORY_TYPE VX_CFG_PLATFORM_MEMORY_TYPE_GDDR6 VX_CFG_PLATFORM_MEMORY_TYPE_HBM2 \
	VX_CFG_PLATFORM_MEMORY_TYPE_HBM3 VX_CFG_PLATFORM_MEMORY_TYPE_HBM3E
ifneq ($(filter -DVX_CFG_DRAM_V2=,$(CONFIGS)),)
$(error VX_CFG_DRAM_V2: empty value; pass -DVX_CFG_DRAM_V2=1)
endif
ifneq ($(lastword $(VX_DRAM_V2_SEL)),1)
VX_DRAM_V2_STRAY := $(strip $(foreach m,$(VX_DRAM_V2_ONLY),$(filter -D$(m) -D$(m)=%,$(CONFIGS))))
ifneq ($(VX_DRAM_V2_STRAY),)
$(error $(VX_DRAM_V2_STRAY): only the new DRAM model reads these; add -DVX_CFG_DRAM_V2=1 or drop them)
endif
endif

# Convert sources to object files (in build directory)
COMMON_SRCS     := $(filter $(SW_COMMON_DIR)/%.cpp,$(SRCS))
SIM_COMMON_SRCS := $(filter $(SIM_COMMON_DIR)/%.cpp,$(SRCS))
SRC_SRCS        := $(filter $(SRC_DIR)/%.cpp,$(SRCS))
COMMON_OBJS     := $(patsubst $(SW_COMMON_DIR)/%.cpp,$(OBJ_DIR)/common/%.o,$(COMMON_SRCS))
SIM_COMMON_OBJS := $(patsubst $(SIM_COMMON_DIR)/%.cpp,$(OBJ_DIR)/sim_common/%.o,$(SIM_COMMON_SRCS))
SRC_OBJS        := $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/%.o,$(SRC_SRCS))
OBJS            := $(COMMON_OBJS) $(SIM_COMMON_OBJS) $(SRC_OBJS)
MAIN_OBJ    := $(OBJ_DIR)/main.o

DEPS := $(OBJS:.o=.d) $(MAIN_OBJ:.o=.d)

# generate .d files alongside .o files
CXXFLAGS += -MMD -MP -MF $(@:.o=.d)

ifeq ($(USE_SST), 1)
VORTEX_SST_OBJS := $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/%.o,$(VORTEX_SST_SRCS))
DEPS += $(VORTEX_SST_OBJS:.o=.d)
endif

ifeq ($(USE_GEM5), 1)
VORTEX_GEM5_OBJS := $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/%.o,$(VORTEX_GEM5_SRCS))
DEPS             += $(VORTEX_GEM5_OBJS:.o=.d)
endif


# optional: pipe through ccache if you have it
CXX := $(if $(shell which ccache),ccache $(CXX),$(CXX))

PROJECT := simx
VORTEX_LIB := libvortex.so
VORTEX_GEM5_LIB := libvortex-gem5.so

.PHONY: all force clean clean-lib clean-exe clean-obj libvortex clean-libvortex libvortex-gem5 clean-libvortex-gem5

ifeq ($(USE_SST), 1)
all: $(DESTDIR)/$(PROJECT) $(DESTDIR)/$(VORTEX_LIB)
else ifeq ($(USE_GEM5), 1)
all: $(DESTDIR)/$(PROJECT) $(DESTDIR)/$(VORTEX_GEM5_LIB)
else
all: $(DESTDIR)/$(PROJECT)
endif

# build common object files
$(OBJ_DIR)/common/%.o: $(SW_COMMON_DIR)/%.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# build sim-only common object files
$(OBJ_DIR)/sim_common/%.o: $(SIM_COMMON_DIR)/%.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# build source object files
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# build SST-specific source object files
$(VORTEX_SST_OBJS): $(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(SST_CFLAGS) -c $< -o $@

# build main object file
$(MAIN_OBJ): $(SRC_DIR)/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Main executable
$(DESTDIR)/$(PROJECT): $(OBJS) $(MAIN_OBJ)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

# Shared library
$(DESTDIR)/lib$(PROJECT).so: $(OBJS)
	$(CXX) $(CXXFLAGS) $^ -shared $(LDFLAGS) -o $@

# Vortex SST simulator component shared library
libvortex: $(DESTDIR)/$(VORTEX_LIB)

$(DESTDIR)/$(VORTEX_LIB): $(OBJS) $(VORTEX_SST_OBJS)
	$(CXX) $(CXXFLAGS) $(SST_CFLAGS) \
	-I./sim/simx \
	$(OBJS) $(VORTEX_SST_SRCS) \
	-shared -o $@ \
	$(LDFLAGS) $(SST_LFLAGS)

# Vortex gem5 device shared library — the gem5 SimObject dlopens this
# and calls the C ABI declared in sim/simx/gem5/vortex_gpgpu.h.
libvortex-gem5: $(DESTDIR)/$(VORTEX_GEM5_LIB)

$(DESTDIR)/$(VORTEX_GEM5_LIB): $(OBJS) $(VORTEX_GEM5_OBJS)
	$(CXX) $(CXXFLAGS) $^ -shared $(LDFLAGS) -Wl,-soname,$(VORTEX_GEM5_LIB) -o $@

# updates the timestamp when flags changed.
$(CONFIG_FILE): force
	@mkdir -p $(@D)
	@printf '%s\n' "$(CXXFLAGS)" > $@.tmp
	@if ! cmp -s $@.tmp $@; then \
	  mv $@.tmp $@; \
	else \
	  rm $@.tmp; \
	fi

# include the auto-generated header deps; silences warnings if missing
-include $(DEPS)

clean-lib:
	rm -f $(DESTDIR)/lib$(PROJECT).so

clean-libvortex:
	rm -f $(DESTDIR)/libvortex.so

clean-libvortex-gem5:
	rm -f $(DESTDIR)/$(VORTEX_GEM5_LIB)

clean-exe:
	rm -f $(DESTDIR)/$(PROJECT)

clean-obj:
	rm -rf $(OBJ_DIR)

clean: clean-lib clean-libvortex clean-libvortex-gem5 clean-exe clean-obj
