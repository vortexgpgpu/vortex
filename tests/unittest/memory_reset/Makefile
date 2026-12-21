ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

SRC_DIR := $(VORTEX_HOME)/tests/unittest/memory_reset
SIMX_DIR := $(VORTEX_HOME)/sim/simx
RAMULATOR_DIR := $(THIRD_PARTY_DIR)/ramulator
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -Werror -MMD -MP $(CONFIGS)
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(SW_COMMON_DIR) -I$(SIM_COMMON_DIR)
CXXFLAGS += -isystem $(RAMULATOR_DIR)/src -isystem $(RAMULATOR_DIR)/ext/spdlog/include -isystem $(RAMULATOR_DIR)/ext/yaml-cpp/include
CXXFLAGS += -DNDEBUG -pthread -I$(ROOT_DIR)/hw -I$(SIMX_DIR) -I$(SIMX_DIR)/mem -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN)
LDFLAGS += -Wl,-rpath,$(RAMULATOR_DIR) -L$(RAMULATOR_DIR) -lramulator
LDFLAGS += -Wl,-rpath,$(THIRD_PARTY_DIR)/ramulator_ext -L$(THIRD_PARTY_DIR)/ramulator_ext -Wl,--push-state,--no-as-needed -lramulator-vortex -Wl,--pop-state

VPATH := $(SRC_DIR):$(SIMX_DIR)/mem:$(SIM_COMMON_DIR):$(SW_COMMON_DIR)

.PHONY: all run clean
all: reset

reset: reset.o memory.o mem.o util.o dram_sim.o
	$(CXX) $^ $(LDFLAGS) -pthread -o $@

run: all
	VORTEX_DRAM_MODEL=ramulator ./reset

clean:
	rm -f reset *.o *.d

-include reset.d memory.d mem.d util.d dram_sim.d
