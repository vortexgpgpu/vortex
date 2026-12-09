ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := cp_dma

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw

SRCS := $(SRC_DIR)/main.cpp

DBG_TRACE_FLAGS :=

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/VX_trace_pkg.sv \
            $(RTL_DIR)/cp/VX_cp_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) \
               -I$(RTL_DIR)/libs -I$(VORTEX_HOME)/hw/unittest/$(PROJECT)
RTL_INCLUDE += -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/fpu \
               -I$(RTL_DIR)/core -I$(RTL_DIR)/cp

TOP := VX_cp_dma_top

include ../common.mk

# Byte-exact scenarios, then the cycle sweep: every row equal to the engine
# model, aligned rows not above the line-granular engine.
run-ci: $(DESTDIR)/$(PROJECT)
	$(DESTDIR)/$(PROJECT)
	$(DESTDIR)/$(PROJECT) --perf > $(DESTDIR)/$(PROJECT)_perf.csv
