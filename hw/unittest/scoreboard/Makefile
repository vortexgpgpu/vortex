ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := scoreboard

RTL_DIR := $(VORTEX_HOME)/hw/rtl

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

# The register count comes from CONFIGS, and the table takes the core's shape
# for it unless SB_ENTRIES / SB_SECTOR set a smaller one, as testbench
# parameters (a build is one configuration: clean before changing it), e.g.
#   make run CONFIGS="-DVX_CFG_NUM_RV_REGS=256" SB_ENTRIES=4 SB_SECTOR=8
CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(ROOT_DIR)/sw $(CONFIGS)

ifdef SB_ENTRIES
PARAMS += -GSB_ENTRIES=$(SB_ENTRIES)
endif
ifdef SB_SECTOR
PARAMS += -GSB_SECTOR=$(SB_SECTOR)
endif

SRCS := $(SRC_DIR)/main.cpp

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/core -I$(SRC_DIR)

TOP := VX_scoreboard_table_top

include ../common.mk
