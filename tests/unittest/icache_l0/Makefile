ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := icache_l0
SIMX_DIR := $(VORTEX_HOME)/sim/simx
SRCS := $(VORTEX_HOME)/tests/unittest/$(PROJECT)/main.cpp $(SIMX_DIR)/icache_l0.cpp $(SW_COMMON_DIR)/util.cpp
CXXFLAGS += -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(SW_COMMON_DIR) -I$(SIM_COMMON_DIR) -I$(SIMX_DIR)
CXXFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN) $(CONFIGS)

$(PROJECT): $(SRCS)
	$(CXX) $(CXXFLAGS) -MM -MP -MT $@ $(SRCS) > $@.d
	$(CXX) $(CXXFLAGS) $(SRCS) -o $@

.PHONY: run clean
run: $(PROJECT)
	./$(PROJECT)

clean:
	rm -f $(PROJECT) $(PROJECT).d

-include $(PROJECT).d
