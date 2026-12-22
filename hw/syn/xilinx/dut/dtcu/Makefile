# One DTCU engine on its own: VX_dtcu_engine with flat ports (it has no interface
# ports), wrapped only to fix its ENGINE parameter.
#   make ENGINE=socket    32 x 16 output tile, 4 PEs, two memory ports (default)
#   make ENGINE=cluster   64 x (16..128) output tile, 16 PEs, one memory port
# From hw/syn/xilinx/dut: make dtcu [ENGINE=cluster PREFIX=build_cluster]
#
# The same tops go through the Yosys flow (cell area; the engine's memories are
# the black boxes VX_sp_ram_asic):
#   make -C hw/syn/yosys techmap TOP_LEVEL_ENTITY=VX_dtcu_cluster_dut \
#     EXTRA_INCLUDE=-I$(VORTEX_HOME)/hw/syn/xilinx/dut/dtcu \
#     EXTRA_CONFIGS="-DVX_CFG_EXT_A_ENABLE -DVX_CFG_L2_ENABLE -DVX_CFG_EXT_TCU_ENABLE \
#       -DVX_CFG_NUM_THREADS=32 -DVX_CFG_EXT_DTCU_ENABLE -DVX_CFG_TCU_TYPE_TFR"
ENGINE ?= socket
PROJECT = VX_dtcu_$(ENGINE)_dut
TOP_LEVEL_ENTITY = $(PROJECT)
SRC_FILE = $(PROJECT).sv

# The engines are built from the in-core TCU's FEDP cell (the synthesizable TFR
# one) and exist only in the 32-thread configuration with L2.
CONFIGS += -DVX_CFG_EXT_A_ENABLE -DVX_CFG_L2_ENABLE -DVX_CFG_NUM_THREADS=32
CONFIGS += -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_TYPE_TFR -DVX_CFG_EXT_DTCU_ENABLE

include ../../common.mk

RTL_INCLUDE  = -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/interfaces
RTL_INCLUDE += -I$(RTL_DIR)/mem
RTL_INCLUDE += -I$(RTL_DIR)/tcu -I$(RTL_DIR)/tcu/tfr -I$(RTL_DIR)/dtcu
RTL_INCLUDE += -I$(SRC_DIR)/dtcu

RTL_PKGS    += $(RTL_DIR)/tcu/VX_tcu_pkg.sv $(RTL_DIR)/dtcu/VX_dtcu_pkg.sv
