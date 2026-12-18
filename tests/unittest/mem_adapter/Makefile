ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

SRC_DIR := $(VORTEX_HOME)/tests/unittest/mem_adapter
RAMULATOR_DIR := $(THIRD_PARTY_DIR)/ramulator
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -Werror -MMD -MP $(CONFIGS)
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(SW_COMMON_DIR) -I$(SIM_COMMON_DIR)
CXXFLAGS += -I$(VORTEX_HOME)/sim/rtlsim
CXXFLAGS += -isystem $(RAMULATOR_DIR)/src -isystem $(RAMULATOR_DIR)/ext/spdlog/include -isystem $(RAMULATOR_DIR)/ext/yaml-cpp/include
LDFLAGS += -Wl,-rpath,$(RAMULATOR_DIR) -L$(RAMULATOR_DIR) -lramulator
LDFLAGS += -Wl,-rpath,$(THIRD_PARTY_DIR)/ramulator_ext -L$(THIRD_PARTY_DIR)/ramulator_ext -Wl,--push-state,--no-as-needed -lramulator-vortex -Wl,--pop-state

.PHONY: all run clean
all: interleaved contiguous simx_ports reset

dram_sim.o: CXXFLAGS += -DNDEBUG
dram_sim.o: $(SIM_COMMON_DIR)/dram_sim.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

interleaved.o: CXXFLAGS += -DVX_CFG_PLATFORM_MEMORY_INTERLEAVE=1
contiguous.o: CXXFLAGS += -DVX_CFG_PLATFORM_MEMORY_INTERLEAVE=0
interleaved.o contiguous.o: $(SRC_DIR)/main.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

split.o: $(SRC_DIR)/split.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

interleaved contiguous: %: %.o dram_sim.o split.o
	$(CXX) $^ $(LDFLAGS) -o $@

SIMX_DIR := $(VORTEX_HOME)/sim/simx
VPATH := $(SRC_DIR):$(SIMX_DIR)/mem:$(SIM_COMMON_DIR):$(SW_COMMON_DIR)
simx_ports.o memory.o: CXXFLAGS += -DVX_CFG_PLATFORM_MEMORY_INTERLEAVE_SIZE=1024
simx_ports.o memory.o reset.o memory_direct.o mem.o util.o: CXXFLAGS += -DNDEBUG -pthread -I$(ROOT_DIR)/hw -I$(SIMX_DIR) -I$(SIMX_DIR)/mem -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN) -DVX_CFG_PLATFORM_MEMORY_INTERLEAVE=1
simx_ports: simx_ports.o memory.o mem.o util.o dram_sim.o
	$(CXX) $^ $(LDFLAGS) -pthread -o $@

memory_direct.o: $(SIMX_DIR)/mem/memory.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@
reset: reset.o memory_direct.o mem.o util.o dram_sim.o
	$(CXX) $^ $(LDFLAGS) -pthread -o $@

run: all
	VORTEX_DRAM_MODEL=ramulator ./reset
	./interleaved
	./contiguous
	VORTEX_DRAM_MODEL=bank ./simx_ports

clean:
	rm -f interleaved contiguous simx_ports reset *.o *.d

-include interleaved.d contiguous.d dram_sim.d split.d simx_ports.d memory.d memory_direct.d reset.d mem.d util.d
