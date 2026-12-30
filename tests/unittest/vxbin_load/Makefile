ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# The simulators' .vxbin loader (sim/common/mem.cpp) against the FP register
# model of two devices: the build's (Zfinx, with F) and one without F.
SRC_DIR := $(VORTEX_HOME)/tests/unittest/vxbin_load
# Each device states its own F and D, whatever the build's CONFIGS set.
FP_CONFIGS := $(filter-out -DVX_CFG_EXT_F_% -DVX_CFG_EXT_D_%,$(CONFIGS))
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -Werror -MMD -MP
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(SW_COMMON_DIR) -I$(SIM_COMMON_DIR)
CXXFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN)

VPATH := $(SRC_DIR):$(SIM_COMMON_DIR):$(SW_COMMON_DIR)

.PHONY: all run clean
all: zfinx nofp

mem_zfinx.o: mem.cpp
	$(CXX) $(CXXFLAGS) $(FP_CONFIGS) -DVX_CFG_EXT_F_ENABLE -c $< -o $@
mem_nofp.o: mem.cpp
	$(CXX) $(CXXFLAGS) $(FP_CONFIGS) -DVX_CFG_EXT_F_DISABLE -DVX_CFG_EXT_D_DISABLE -c $< -o $@
main_zfinx.o: main.cpp
	$(CXX) $(CXXFLAGS) $(FP_CONFIGS) -DVX_CFG_EXT_F_ENABLE -DDEVICE_FP=X -c $< -o $@
main_nofp.o: main.cpp
	$(CXX) $(CXXFLAGS) $(FP_CONFIGS) -DVX_CFG_EXT_F_DISABLE -DVX_CFG_EXT_D_DISABLE -DDEVICE_FP=None -c $< -o $@
util.o: util.cpp
	$(CXX) $(CXXFLAGS) $(CONFIGS) -c $< -o $@

zfinx nofp: %: main_%.o mem_%.o util.o
	$(CXX) $^ $(LDFLAGS) -o $@

run: all
	./zfinx
	./nofp

clean:
	rm -f zfinx nofp *.o *.d *.vxbin

-include main_zfinx.d main_nofp.d mem_zfinx.d mem_nofp.d util.d
