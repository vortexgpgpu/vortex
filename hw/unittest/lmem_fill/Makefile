ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := lmem_fill

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)

SRCS := $(SRC_DIR)/main.cpp

DBG_TRACE_FLAGS :=

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv

# Negative controls: MUT=<n> builds the test against a copy of the fill path
# with one mechanism broken; each must fail (see main.cpp).
#   1 no forwarding   2 no store kill   3 no sub-bank check   4 no forced drain
MUT ?=
MUT_DIR := $(CURDIR)/mut$(MUT)
ifneq ($(MUT),)
MUT_SED_1 := sed -e 's/assign fbe_m\[b\] = (| has);/assign fbe_m[b] = 1'"'"'b0;/'
MUT_SED_2 := sed -e 's/assign kill_hit\[e\]\[j\] = pend\[e\]\[j\] \&\& kill_valid\[j\] \&\& (row_r\[e\] == kill_row\[j\]);/assign kill_hit[e][j] = 1'"'"'b0;/'
MUT_SED_3 := sed -e 's/assign busy\[k\] = acc_valid\[j\] \&\& (acc_row\[j\]\[0\] == 1'"'"'(k));/assign busy[k] = 1'"'"'b0;/'
MUT_SED_4 := sed -e 's/assign fill_force = force_now;/assign fill_force = 1'"'"'b0;/'
MUT_FILE_1 := VX_lmem_fill_buf.sv
MUT_FILE_2 := VX_lmem_fill_buf.sv
MUT_FILE_3 := VX_lmem_fill_buf.sv
MUT_FILE_4 := VX_lmem_unit.sv
$(shell mkdir -p $(MUT_DIR) && $(MUT_SED_$(MUT)) $(RTL_DIR)/mem/$(MUT_FILE_$(MUT)) > $(MUT_DIR)/$(MUT_FILE_$(MUT)))
MUT_CHECK := $(shell test -s $(MUT_DIR)/$(MUT_FILE_$(MUT)) && ! cmp -s $(RTL_DIR)/mem/$(MUT_FILE_$(MUT)) $(MUT_DIR)/$(MUT_FILE_$(MUT)) && echo applied)
ifneq ($(MUT_CHECK),applied)
$(error MUT=$(MUT): the mutation did not apply)
endif
RTL_INCLUDE := -I$(MUT_DIR)
# a broken mechanism leaves its inputs unread
PARAMS += -Wno-UNUSEDSIGNAL
endif

RTL_INCLUDE += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs -I$(SRC_DIR)
RTL_INCLUDE += -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/mem

TOP := VX_lmem_fill_top

include ../common.mk
