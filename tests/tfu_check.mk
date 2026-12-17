# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# After a passing run-simx, checks which operations of the kernels the driver
# compiled in that run are TFU instructions (ci/check_tfu_use.py). The device's
# CONFIGS decide what is expected, so one test covers every configuration.
#
# A test sets TFU_OPS := <kernel>:<op>[,<op>]... and includes this file after
# ../common.mk. <kernel> is a function, or <dir>/ for a shader the host program
# has vortexpipe compile in $TFU_ELF_DIR/<dir>. TFU_RUN_TARGETS names the suite's
# targets that run SimX, if there are more than run-simx.

TFU_RUN_TARGETS ?= run-simx

TFU_ELF_DIR := $(CURDIR)/tfu_elf
CHECK_TFU_USE := python3 $(VORTEX_HOME)/ci/check_tfu_use.py

# pocl, and HIP through it: keep the ELF that pocl deletes, and compile every
# program in this run rather than take it from pocl's or chipStar's cache.
VX_BINTOOL := $(CHECK_TFU_USE) keep $(TFU_ELF_DIR) $(VX_BINTOOL)
POCL_CC_FLAGS += POCL_KERNEL_CACHE=0 CHIP_MODULE_CACHE_DIR=

# vortexpipe, likewise.
$(TFU_RUN_TARGETS): RUN_ENV += VORTEXPIPE_NO_CACHE=1 VORTEXPIPE_KEEP_TMP=1 TMPDIR=$(TFU_ELF_DIR) TFU_ELF_DIR=$(TFU_ELF_DIR)

POST_RUN = $(CHECK_TFU_USE) check --objdump=$(LLVM_PATH)/bin/llvm-objdump \
           --configs='$(call vx_xconfigs,$(CONFIGS) -DVX_CFG_XLEN=$(XLEN))' $(TFU_ELF_DIR) $(TFU_OPS)

$(TFU_RUN_TARGETS): tfu-elf-dir

.PHONY: tfu-elf-dir tfu-elf-clean
tfu-elf-dir: tfu-elf-clean
	mkdir -p $(TFU_ELF_DIR) $(addprefix $(TFU_ELF_DIR)/,$(filter %/,$(subst :, ,$(TFU_OPS))))

tfu-elf-clean:
	rm -rf $(TFU_ELF_DIR)

clean: tfu-elf-clean
