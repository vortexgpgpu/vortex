ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# The runtime compiles, and keys its config stamp on, the flags it can read
# (vx_sim_configs, config.mk), as the simulator it loads does (sim/common.mk).
ifneq ($(filter command line override,$(origin CONFIGS)),)
override CONFIGS := $(call vx_sim_configs,$(CONFIGS))
else
CONFIGS := $(call vx_sim_configs,$(CONFIGS))
endif

SIM_DIR := $(VORTEX_HOME)/sim
HW_DIR := $(VORTEX_HOME)/hw

INC_DIR := $(VORTEX_HOME)/sw/runtime/include
RT_COMMON_DIR := $(VORTEX_HOME)/sw/runtime/common

# Resolve the toml + CONFIGS overrides into the canonical -D... list, the
# same way sim/simx/Makefile does. Project the resolved hardware config
# as -DVX_CFG_* flags (all backends), so runtime code need not
# #include <VX_config.h>.
XCONFIGS := $(call vx_xconfigs,$(CONFIGS) -DVX_CFG_XLEN=$(XLEN))
CXXFLAGS += $(XCONFIGS)