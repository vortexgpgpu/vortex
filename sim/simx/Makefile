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
CXXFLAGS += -fPIC
CXXFLAGS += -I$(SRC_DIR) -I$(SRC_DIR)/dxa -I$(SRC_DIR)/tex -I$(SRC_DIR)/om -I$(SRC_DIR)/raster -I$(SRC_DIR)/geom -I$(SRC_DIR)/rtu -I$(SRC_DIR)/kmu -I$(SRC_DIR)/mem -I$(SRC_DIR)/dtm -I$(SW_COMMON_DIR) -I$(SIM_COMMON_DIR) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(THIRD_PARTY_DIR)
CXXFLAGS += -I$(THIRD_PARTY_DIR)/softfloat/source/include
CXXFLAGS += -I$(THIRD_PARTY_DIR)/ramulator/ext/spdlog/include
CXXFLAGS += -I$(THIRD_PARTY_DIR)/ramulator/ext/yaml-cpp/include
CXXFLAGS += -I$(THIRD_PARTY_DIR)/ramulator/src
CXXFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN)
CXXFLAGS += $(CONFIGS)

LDFLAGS += $(THIRD_PARTY_DIR)/softfloat/build/Linux-x86_64-GCC/softfloat.a
LDFLAGS += -Wl,-rpath,$(THIRD_PARTY_DIR)/ramulator -L$(THIRD_PARTY_DIR)/ramulator -lramulator -Wl,-rpath,$(THIRD_PARTY_DIR)/ramulator_ext -L$(THIRD_PARTY_DIR)/ramulator_ext -Wl,--push-state,--no-as-needed -lramulator-vortex -Wl,--pop-state

XCONFIGS := $(call vx_xconfigs,$(CONFIGS) -DVX_CFG_XLEN=$(XLEN))

# Source files definition
SRCS = $(SW_COMMON_DIR)/util.cpp $(SIM_COMMON_DIR)/mem.cpp $(SW_COMMON_DIR)/softfloat_ext.cpp $(SW_COMMON_DIR)/rvfloats.cpp $(SIM_COMMON_DIR)/dram_sim.cpp $(SIM_COMMON_DIR)/cmd_processor.cpp $(SIM_COMMON_DIR)/elf_loader.cpp $(SIM_COMMON_DIR)/host_monitor.cpp $(SIM_COMMON_DIR)/cout_drainer.cpp
SRCS += $(SRC_DIR)/processor.cpp $(SRC_DIR)/cluster.cpp $(SRC_DIR)/socket.cpp $(SRC_DIR)/core.cpp $(SRC_DIR)/scheduler.cpp $(SRC_DIR)/cta_dispatcher.cpp $(SRC_DIR)/barrier_unit.cpp $(SRC_DIR)/gbar_unit.cpp
SRCS += $(SRC_DIR)/kmu/kmu.cpp
SRCS += $(SRC_DIR)/decode.cpp $(SRC_DIR)/decompressor.cpp $(SRC_DIR)/scoreboard.cpp $(SRC_DIR)/sequencer.cpp $(SRC_DIR)/opc_unit.cpp $(SRC_DIR)/dispatcher.cpp
SRCS += $(SRC_DIR)/alu_unit.cpp $(SRC_DIR)/fpu_unit.cpp $(SRC_DIR)/lsu_unit.cpp $(SRC_DIR)/sfu_unit.cpp $(SRC_DIR)/wctl_unit.cpp $(SRC_DIR)/csr_unit.cpp
SRCS += $(SRC_DIR)/mem/cache.cpp $(SRC_DIR)/mem/cache_cluster.cpp $(SRC_DIR)/mem/memory.cpp $(SRC_DIR)/mem/local_mem.cpp $(SRC_DIR)/mem/mem_coalescer.cpp
SRCS += $(SRC_DIR)/mem/local_mem_switch.cpp $(SRC_DIR)/mem/lsu_mem_adapter.cpp
SRCS += $(SRC_DIR)/icache_l0.cpp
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

# Add TFU extension sources
ifneq ($(filter -DVX_CFG_EXT_TFU_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/tfu_unit.cpp
endif

# The table-interpolated functions' golden model: the TFU's, and the reciprocal
# the RTU and the geometry front end's setup engine share with it.
ifneq ($(or $(filter -DVX_CFG_EXT_TFU_ENABLE, $(XCONFIGS)),$(filter -DVX_CFG_EXT_RTU_ENABLE, $(XCONFIGS)),$(filter -DVX_CFG_EXT_GEOM_ENABLE, $(XCONFIGS))),)
	SRCS += $(SW_COMMON_DIR)/tfu.cpp
endif

# Add VM sources
ifneq ($(filter -DVX_CFG_VM_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/mem/mmu.cpp
	SRCS += $(SRC_DIR)/mem/mmu_tlb.cpp
	SRCS += $(SRC_DIR)/mem/tlb_l2.cpp
	SRCS += $(SRC_DIR)/mem/ptw.cpp
endif

# Add DXA extension sources
ifneq ($(filter -DVX_CFG_EXT_DXA_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/dxa/dxa_core.cpp
	SRCS += $(SRC_DIR)/dxa/dxa_unit.cpp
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
	SRCS += $(SRC_DIR)/om/om_steer.cpp
endif

# Add RASTER extension sources
ifneq ($(filter -DVX_CFG_EXT_RASTER_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/raster/raster_core.cpp
	SRCS += $(SRC_DIR)/raster/frag_order.cpp
endif

# Add the geometry front end (one per cluster, beside the RASTER engine). Its
# setup math must round as the device's does: IEEE binary32, no contraction.
ifneq ($(filter -DVX_CFG_EXT_GEOM_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/geom/geom_core.cpp
	SRCS += $(SRC_DIR)/geom/geom_frontend.cpp
endif
$(OBJ_DIR)/geom/geom_frontend.o: CXXFLAGS += -ffp-contract=off
# the generated geometry engines' timing: setup's beside its checked-in RTL,
# prep's beside the RTL configure generates
$(OBJ_DIR)/geom/geom_frontend.o: CXXFLAGS += -I$(VORTEX_HOME)/hw/rtl/geom -I$(ROOT_DIR)/hw/geom

# Add RTU extension sources
ifneq ($(filter -DVX_CFG_EXT_RTU_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/rtu/rtu_core.cpp
	SRCS += $(SRC_DIR)/rtu/rtu_unit.cpp
	SRCS += $(SRC_DIR)/rtu/rtu_isect.cpp
	SRCS += $(SRC_DIR)/rtu/rtu_classifier.cpp
	SRCS += $(SRC_DIR)/rtu/rtu_walker.cpp
	SRCS += $(SRC_DIR)/rtu/rtu_memory.cpp
	SRCS += $(SRC_DIR)/rtu/rtu_raylog.cpp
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

# Optimization of a release build. libsimx is a shared library: without
# -fno-semantic-interposition the compiler may not inline a call to any of its
# own exported functions, and -fno-plt calls them without a PLT stub.
SIMX_OPT ?= -O3 -fno-semantic-interposition -fno-plt

# Debugging
ifdef DEBUG
	CXXFLAGS += -g -O0 -DVX_DBG_DEBUG_LEVEL=$(DEBUG)
else
	CXXFLAGS += $(SIMX_OPT) -DNDEBUG
endif

# Enable perf counters
ifdef PERF
	CXXFLAGS += -DPERF_ENABLE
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
DXA_OOO_TEST_OBJ  := $(OBJ_DIR)/tests/dxa_ooo_test.o
DXA_OOO_TEST      := $(DESTDIR)/dxa_ooo_test
RVC_TEST_OBJ      := $(OBJ_DIR)/tests/rvc_decompress_test.o
RVC_TEST          := $(DESTDIR)/rvc_decompress_test
WGMMA_DECODE_TEST_OBJ := $(OBJ_DIR)/tests/wgmma_decode_test.o
WGMMA_DECODE_TEST     := $(DESTDIR)/wgmma_decode_test
WMMA_DECODE_TEST_OBJ := $(OBJ_DIR)/tests/wmma_decode_test.o
WMMA_DECODE_TEST     := $(DESTDIR)/wmma_decode_test
TLB_ORDER_TEST_OBJ := $(OBJ_DIR)/tests/tlb_issue_order_test.o
TLB_ORDER_TEST     := $(DESTDIR)/tlb_issue_order_test
KMU_RESET_TEST_OBJ := $(OBJ_DIR)/tests/kmu_reset_test.o
KMU_RESET_TEST     := $(DESTDIR)/kmu_reset_test
CACHE_FLUSH_TEST_OBJ := $(OBJ_DIR)/tests/cache_flush_test.o
CACHE_FLUSH_TEST     := $(DESTDIR)/cache_flush_test
CACHE_REPLAY_EVICT_TEST_OBJ := $(OBJ_DIR)/tests/cache_replay_evict_test.o
CACHE_REPLAY_EVICT_TEST     := $(DESTDIR)/cache_replay_evict_test
CACHE_SECTOR_FILL_TEST_OBJ := $(OBJ_DIR)/tests/cache_sector_fill_hold_test.o
CACHE_SECTOR_FILL_TEST     := $(DESTDIR)/cache_sector_fill_hold_test

DEPS := $(OBJS:.o=.d) $(MAIN_OBJ:.o=.d) $(DXA_OOO_TEST_OBJ:.o=.d) $(RVC_TEST_OBJ:.o=.d) $(TLB_ORDER_TEST_OBJ:.o=.d) $(KMU_RESET_TEST_OBJ:.o=.d) $(CACHE_FLUSH_TEST_OBJ:.o=.d) $(CACHE_REPLAY_EVICT_TEST_OBJ:.o=.d) $(CACHE_SECTOR_FILL_TEST_OBJ:.o=.d)

# generate .d files alongside .o files
CXXFLAGS += -MMD -MP -MF $(@:.o=.d)

ifeq ($(USE_SST), 1)
VORTEX_SST_OBJS := $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/%.o,$(VORTEX_SST_SRCS))
DEPS += $(VORTEX_SST_OBJS:.o=.d)
endif

ifeq ($(USE_GEM5), 1)
VORTEX_GEM5_OBJS := $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/%.o,$(VORTEX_GEM5_SRCS)) \
                    $(OBJ_DIR)/sim_common/display_engine.o
DEPS             += $(VORTEX_GEM5_OBJS:.o=.d)
endif


# optional: pipe through ccache if you have it
CXX := $(if $(shell which ccache),ccache $(CXX),$(CXX))

PROJECT := simx
VORTEX_LIB := libvortex.so
VORTEX_GEM5_LIB := libvortex-gem5.so

.PHONY: all force test-dxa-ooo test-rvc-decompress test-wgmma-decode test-wmma-decode test-tlb-issue-order test-kmu-reset test-cache-flush test-cache-replay-evict test-cache-sector-fill-hold clean clean-lib clean-exe clean-obj libvortex clean-libvortex libvortex-gem5 clean-libvortex-gem5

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

# dram_sim.cpp includes Ramulator's spdlog, which the third_party build fetches.
# Compiled before it, the object binds the host's spdlog, and no depfile can
# record a header that later appears earlier in the search path.
$(OBJ_DIR)/sim_common/dram_sim.o: | $(THIRD_PARTY_DIR)/ramulator/libramulator.so
$(THIRD_PARTY_DIR)/ramulator/libramulator.so:
	$(error $@ is missing: build third_party first)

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

$(DXA_OOO_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/dxa_ooo/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(RVC_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/rvc_decompress/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(WGMMA_DECODE_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/wgmma_decode/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(WMMA_DECODE_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/wmma_decode/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TLB_ORDER_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/tlb_issue_order/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(KMU_RESET_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/kmu_reset/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(CACHE_FLUSH_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/cache_flush/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(CACHE_REPLAY_EVICT_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/cache_replay_evict/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(CACHE_SECTOR_FILL_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/cache_sector_fill_hold/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Main executable
$(DESTDIR)/$(PROJECT): $(OBJS) $(MAIN_OBJ)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

test-dxa-ooo: $(DXA_OOO_TEST)
	$(DXA_OOO_TEST)

$(DXA_OOO_TEST): $(OBJS) $(DXA_OOO_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

test-rvc-decompress: $(RVC_TEST)
	$(RVC_TEST)

$(RVC_TEST): $(OBJS) $(RVC_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

test-wgmma-decode: $(WGMMA_DECODE_TEST)
	$(WGMMA_DECODE_TEST)

$(WGMMA_DECODE_TEST): $(OBJS) $(WGMMA_DECODE_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

test-wmma-decode: $(WMMA_DECODE_TEST)
	$(WMMA_DECODE_TEST)

$(WMMA_DECODE_TEST): $(OBJS) $(WMMA_DECODE_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

test-tlb-issue-order: $(TLB_ORDER_TEST)
	$(TLB_ORDER_TEST)

$(TLB_ORDER_TEST): $(OBJS) $(TLB_ORDER_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

test-kmu-reset: $(KMU_RESET_TEST)
	$(KMU_RESET_TEST)

$(KMU_RESET_TEST): $(OBJS) $(KMU_RESET_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

test-cache-flush: $(CACHE_FLUSH_TEST)
	$(CACHE_FLUSH_TEST)

$(CACHE_FLUSH_TEST): $(OBJS) $(CACHE_FLUSH_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

test-cache-replay-evict: $(CACHE_REPLAY_EVICT_TEST)
	$(CACHE_REPLAY_EVICT_TEST)

$(CACHE_REPLAY_EVICT_TEST): $(OBJS) $(CACHE_REPLAY_EVICT_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

test-cache-sector-fill-hold: $(CACHE_SECTOR_FILL_TEST)
	$(CACHE_SECTOR_FILL_TEST)

$(CACHE_SECTOR_FILL_TEST): $(OBJS) $(CACHE_SECTOR_FILL_TEST_OBJ)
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
	rm -f $(DESTDIR)/$(PROJECT) $(DESTDIR)/umma_contract $(DXA_OOO_TEST) $(WGMMA_DECODE_TEST) $(WMMA_DECODE_TEST) $(TLB_ORDER_TEST) $(KMU_RESET_TEST) $(CACHE_FLUSH_TEST) $(CACHE_REPLAY_EVICT_TEST) $(CACHE_SECTOR_FILL_TEST)

clean-obj:
	rm -rf $(OBJ_DIR)

clean: clean-lib clean-libvortex clean-libvortex-gem5 clean-exe clean-obj

UMMA_TEST_OBJ := $(OBJ_DIR)/tests/umma_contract.o
-include $(UMMA_TEST_OBJ:.o=.d)
$(UMMA_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/umma_contract/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -fno-access-control -c $< -o $@

$(DESTDIR)/umma_contract: $(filter-out $(OBJ_DIR)/tcu/tcu_unit.o,$(OBJS)) $(UMMA_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@
