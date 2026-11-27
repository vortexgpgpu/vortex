ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := mem_req_pending

RTL_DIR := $(VORTEX_HOME)/hw/rtl

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

NI ?= 9
NO ?= 1

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR) -DNI=$(NI) -DNO=$(NO)

SRCS += $(SRC_DIR)/main.cpp

RTL_PKGS :=

RTL_INCLUDE := -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/mem -I$(SRC_DIR)

# MUTANT=1: a mutated VX_mem_req_pending (empty compares the counter with the
# output count plus one), found first on the include path; the test must FAIL.
ifdef MUTANT
MUT_DIR := $(CURDIR)/mutant
$(shell mkdir -p $(MUT_DIR) && sed 's/(held_r == SIZEW.(out_cnt_w))/(held_r == SIZEW\x27(out_cnt_w) + SIZEW\x27(1))/' $(RTL_DIR)/mem/VX_mem_req_pending.sv > $(MUT_DIR)/VX_mem_req_pending.sv)
RTL_INCLUDE := -I$(MUT_DIR) $(RTL_INCLUDE)
endif

TOP := VX_mem_req_pending_eq_top

PARAMS := -GNUM_INPUTS=$(NI) -GNUM_OUTPUTS=$(NO)

CONFIGS += -DSIMULATION

include ../common.mk
