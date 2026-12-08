ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := cache_init_eq

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

NR        ?= 4
XBAR_SIZE ?= 0
REQ_STAGE ?= 0

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR) -DNR=$(NR) -DXBAR_SIZE=$(XBAR_SIZE)

SRCS += $(SRC_DIR)/main.cpp

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/mem -I$(RTL_DIR)/cache -I$(SRC_DIR)

# MUTANT=1: the answers end with one token left whether or not it is answered
# now; MUTANT=2: the answered tag is the highest pending input's. Both must
# FAIL.
ifneq ($(MUTANT),)
MUT_DIR := $(CURDIR)/mutant
MUT_SED_1 := s/(flush_rsp_fire \&\& ~rsp_many)/(~rsp_many)/
MUT_SED_2 := s/^            \.DATAW (TAG_WIDTH)$$/            .DATAW (TAG_WIDTH), .REVERSE (1)/
$(shell mkdir -p $(MUT_DIR) && sed "$(MUT_SED_$(MUTANT))" $(RTL_DIR)/cache/VX_cache_init.sv > $(MUT_DIR)/VX_cache_init.sv)
ifeq ($(shell cmp -s $(RTL_DIR)/cache/VX_cache_init.sv $(MUT_DIR)/VX_cache_init.sv && echo same),same)
$(error MUTANT=$(MUTANT) did not change VX_cache_init.sv)
endif
RTL_INCLUDE := -I$(MUT_DIR) $(RTL_INCLUDE)
endif

TOP := VX_cache_init_eq_top

PARAMS := -GNUM_REQS=$(NR) -GXBAR_SIZE=$(XBAR_SIZE) -GREQ_STAGE=$(REQ_STAGE)

CONFIGS += -DSIMULATION

include ../common.mk

# A build is one (parameters, MUTANT) choice: clean before changing them.
clean: clean-mutant
clean-mutant:
	rm -rf mutant
