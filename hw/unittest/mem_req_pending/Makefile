ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := mem_req_pending

RTL_DIR := $(VORTEX_HOME)/hw/rtl

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

NI ?= 9
NO ?= 1
# LAG=1: the form whose empty comes from registers only (LAG_EMPTY)
LAG ?= 0

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -DNI=$(NI) -DNO=$(NO) -DLAG=$(LAG)

SRCS := $(SRC_DIR)/main.cpp

RTL_PKGS :=

RTL_INCLUDE := -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/mem

# MUTANT=1: empty against the count plus one; MUTANT=2: the counter never
# steps. Both mutate the form for more than five inputs (NI > 5) and must FAIL.
# MUTANT=3 and 4: the LAG=1 form forgets the inputs of the last cycle, or of
# the one before, so its empty comes early; both must FAIL.
ifneq ($(MUTANT),)
MUT_DIR := $(CURDIR)/mutant
MUT_SED_1 := s/(held == HELDW'(fire_cnt))/(held == HELDW'(fire_cnt) + HELDW'(1))/
MUT_SED_2 := s/fire_cnt_r <= fire_cnt;/fire_cnt_r <= FIREW'(NUM_INPUTS);/
MUT_SED_3 := s/ \&\& ~(| in_fire_r);/;/
MUT_SED_4 := s/(SIZEW+1)'(count_n) + (SIZEW+1)'(in_cnt) == /(SIZEW+1)'(count_n) == /
$(shell mkdir -p $(MUT_DIR) && sed "$(MUT_SED_$(MUTANT))" $(RTL_DIR)/mem/VX_mem_req_pending.sv > $(MUT_DIR)/VX_mem_req_pending.sv)
ifeq ($(shell cmp -s $(RTL_DIR)/mem/VX_mem_req_pending.sv $(MUT_DIR)/VX_mem_req_pending.sv && echo same),same)
$(error MUTANT=$(MUTANT) did not change VX_mem_req_pending.sv)
endif
RTL_INCLUDE := -I$(MUT_DIR) $(RTL_INCLUDE)
endif

TOP := VX_mem_req_pending

PARAMS := -GNUM_INPUTS=$(NI) -GNUM_OUTPUTS=$(NO) -GLAG_EMPTY=$(LAG)

include ../common.mk

# A build is one (NI, NO, LAG, MUTANT) choice: clean before changing them.
clean: clean-mutant
clean-mutant:
	rm -rf mutant
