ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := scoreboard

RTL_DIR := $(VORTEX_HOME)/hw/rtl

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

# The register count and the table shape come from CONFIGS (a build is one
# configuration: clean before changing it), e.g.
#   make run CONFIGS="-DVX_CFG_EXT_RWIN_ENABLE -DVX_CFG_NUM_RV_REGS=256 -DVX_CFG_SB_TABLE_SIZE=4 -DVX_CFG_SB_TABLE_SECTOR=8"
CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(ROOT_DIR)/sw $(CONFIGS)

SRCS := $(SRC_DIR)/main.cpp

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/core -I$(SRC_DIR)

TOP := VX_scoreboard_table_top

include ../common.mk
