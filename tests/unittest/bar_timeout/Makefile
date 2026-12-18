ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

SIMX_DIR := $(VORTEX_HOME)/sim/simx
VPATH := $(VORTEX_HOME)/tests/unittest/bar_timeout:$(SIMX_DIR):$(SW_COMMON_DIR)
OBJS := main.o scheduler.o barrier_unit.o cta_dispatcher.o util.o

CXXFLAGS += -std=c++17 -O1 -DNDEBUG -Wall -Wextra -Werror -pthread -MMD -MP -ffunction-sections
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(SW_COMMON_DIR) -I$(SIM_COMMON_DIR)
CXXFLAGS += -I$(SIMX_DIR) -I$(SIMX_DIR)/mem -I$(SIMX_DIR)/kmu -I$(SIMX_DIR)/dxa
CXXFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN) -DEXT_SCHED_STALL_TIMEOUT=12

bar_timeout: $(OBJS)
	$(CXX) $^ -Wl,--gc-sections -pthread -o $@

.PHONY: run clean
run: bar_timeout
	./bar_timeout
	./bar_timeout dxa
	@ulimit -c 0; ./bar_timeout idle 2>idle.log; test $$? -eq 134 && grep -q "scheduler timeout: cycles=12" idle.log

clean:
	rm -f bar_timeout idle.log $(OBJS) $(OBJS:.o=.d)

-include $(OBJS:.o=.d)
