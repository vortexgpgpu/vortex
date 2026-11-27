ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := cache_init_eq

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

NR ?= 4

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR) -DNR=$(NR)

SRCS += $(SRC_DIR)/main.cpp

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/mem -I$(RTL_DIR)/cache -I$(SRC_DIR)

# MUTANT=1: a mutated VX_cache_init (the answers end with one token left
# whether or not it is answered now), found first on the include path; the
# test must FAIL.
# MUTANT=2: the answered tag the highest pending input's, not the lowest's.
ifeq ($(MUTANT),1)
MUT_DIR := $(CURDIR)/mutant
$(shell mkdir -p $(MUT_DIR) && sed 's/(flush_rsp_fire \&\& ~rsp_many\[0\])/(~rsp_many[0])/' $(RTL_DIR)/cache/VX_cache_init.sv > $(MUT_DIR)/VX_cache_init.sv)
RTL_INCLUDE := -I$(MUT_DIR) $(RTL_INCLUDE)
endif
ifeq ($(MUTANT),2)
MUT_DIR := $(CURDIR)/mutant
$(shell mkdir -p $(MUT_DIR) && sed 's/            \.DATAW (TAG_WIDTH)$$/            .DATAW (TAG_WIDTH), .REVERSE (1)/' $(RTL_DIR)/cache/VX_cache_init.sv > $(MUT_DIR)/VX_cache_init.sv)
RTL_INCLUDE := -I$(MUT_DIR) $(RTL_INCLUDE)
endif

TOP := VX_cache_init_eq_top

PARAMS := -GNUM_REQS=$(NR)

CONFIGS += -DSIMULATION

include ../common.mk
