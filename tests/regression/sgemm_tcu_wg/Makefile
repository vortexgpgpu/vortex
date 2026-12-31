ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# A knob the configuration names (_ENABLE or _DISABLE) is left as named.
named = $(findstring -D$(1)_,$(CONFIGS))

CONFIGS := $(if $(findstring -DVX_CFG_EXT_TCU_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_TCU_ENABLE)
# MX inputs take the TCU's MX path and its FP8 datapath, which the MX formats
# have always been built and tested with, unless the configuration names them.
ifneq ($(filter -DITYPE=mxfp8 -DITYPE=mxbf8 -DITYPE=mxfp4 -DITYPE=nvfp4 -DITYPE=lnsf4,$(CONFIGS)),)
CONFIGS := $(if $(findstring -DVX_CFG_TCU_MX_,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_TCU_MX_ENABLE)
CONFIGS := $(if $(findstring -DVX_CFG_TCU_FP8_,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_TCU_FP8_ENABLE)
endif
ifneq ($(filter -DUMMA -DVX_CFG_TCU_TYPE_UMMA -DVX_CFG_TCU_TYPE=UMMA,$(CONFIGS)),)
$(error UMMA builds are sgemm_tcu_umma)
endif

CONFIGS += -DVX_CFG_TCU_TYPE_WGMMA
# Fragments move with vx_ldm/vx_stm, wide loads and stores on.
CONFIGS := $(if $(call named,VX_CFG_EXT_LDST_MATRIX),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_LDST_MATRIX_ENABLE)
CONFIGS := $(if $(call named,VX_CFG_EXT_LDST_WIDE),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_LDST_WIDE_ENABLE)
# USE_DXA=1 stages through DXA (the default copies through the LSU), with its
# performance features: arrive.expect_tx in one instruction and the swizzled
# shared-memory layout.
ifneq ($(findstring -DUSE_DXA=1,$(CONFIGS)),)
CONFIGS := $(if $(call named,VX_CFG_EXT_DXA),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_DXA_ENABLE)
CONFIGS := $(if $(call named,VX_CFG_BAR_ARRIVE_TX),$(CONFIGS),$(CONFIGS) -DVX_CFG_BAR_ARRIVE_TX_ENABLE)
CONFIGS := $(if $(call named,VX_CFG_TCU_SWIZZLE),$(CONFIGS),$(CONFIGS) -DVX_CFG_TCU_SWIZZLE_ENABLE)
endif
# SPARSE=1 takes a 2:4 sparse A.
ifneq ($(findstring -DSPARSE=1,$(CONFIGS)),)
CONFIGS := $(if $(call named,VX_CFG_TCU_SPARSE),$(CONFIGS),$(CONFIGS) -DVX_CFG_TCU_SPARSE_ENABLE)
endif
# a producer and two consumer warpgroups of ISSUE_WIDTH warps
CONFIGS := $(if $(findstring -DVX_CFG_NUM_WARPS=,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_NUM_WARPS=16)
# STAGES full barriers, the consumers' STAGES-deep commit-group rings and their two order barriers
CONFIGS := $(if $(findstring -DVX_CFG_NUM_BARRIERS=,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_NUM_BARRIERS=16)

PROJECT := sgemm_tcu_wg

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp $(SW_COMMON_DIR)/rvfloats.cpp $(SW_COMMON_DIR)/softfloat_ext.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

CONFIGS := $(if $(findstring -DVX_CFG_ISSUE_WIDTH=,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_ISSUE_WIDTH=4)

CXXFLAGS += -I$(THIRD_PARTY_DIR)/softfloat/source/include

LDFLAGS += $(SOFTFLOAT_LIB)

KERNEL_LIB := vortex2

# The kernel's launch bounds: it is built for at most the registers at which
# its CTA's warps fit the register file, as __launch_bounds__ caps nvcc's
# register count, so a profile whose file holds fewer full sets still runs the
# CTA. The CTA is a producer and WG_CONS consumer warpgroups of ISSUE_WIDTH
# warps (common.h), and the MCAST CTAs of a launch cluster are co-resident on
# one core; warp w takes set w / NC of collector w mod NC, so the cluster
# needs ceil(MCAST x warps / NC) sets of each collector's GPR_ROWS. The count is 32,
# 64, 128 or 256 (the counts -riscv-vortex-max-regs takes), at most
# NUM_RV_REGS, which a full file leaves it at. KERNEL_MAX_REGS on the command
# line or in the environment wins.
cfg_value = $(patsubst -D$(1)=%,%,$(filter -D$(1)=%,$(XCONFIGS)))
KERNEL_MAX_REGS ?= $(shell \
  nw=$(call cfg_value,VX_CFG_NUM_WARPS); iw=$(call cfg_value,VX_CFG_ISSUE_WIDTH); \
  nc=$$(( iw * $(call cfg_value,VX_CFG_NUM_OPCS) )); nwg=$$(( nw / iw )); \
  c=$(patsubst -DWG_CONS=%,%,$(filter -DWG_CONS=%,$(CONFIGS))); \
  [ -n "$$c" ] || { [ $$nwg -ge 3 ] && c=2 || c=1; }; \
  if [ -n "$(findstring -DUSE_DXA=1,$(CONFIGS))" ]; then p=1; else p=$$(( nwg - c < c ? nwg - c : c )); fi; \
  g=$(patsubst -DMCAST=%,%,$(filter -DMCAST=%,$(CONFIGS))); g=$${g:-1}; \
  sets=$$(( (g * iw * (c + p) + nc - 1) / nc )); r=$$(( $(call cfg_value,VX_CFG_GPR_ROWS) / sets / 32 * 32 )); \
  for m in 256 128 64 32; do [ $$m -le $$r ] && [ $$m -le $(NUM_RV_REGS) ] && break; done; echo $$m)

include ../common.mk
