ROOT_DIR := $(realpath ../..)
include $(ROOT_DIR)/config.mk

XCONFIGS := $(shell python3 $(ROOT_DIR)/ci/gen_config.py --config=$(VORTEX_HOME)/VX_config.toml --cflags='$(CONFIGS) -DVX_CFG_XLEN=$(XLEN)')

# FP is Zfinx (Zdinx on RV64): FP values live in the x registers.
ifeq ($(XLEN),64)
CFLAGS += -march=rv64ima_zdinx -mabi=lp64
else
CFLAGS += -march=rv32ima_zfinx -mabi=ilp32
endif

INC_DIR := $(VORTEX_HOME)/sw/kernel/include
SRC_DIR := $(VORTEX_HOME)/sw/kernel/src

LLVM_CFLAGS += --sysroot=$(RISCV_SYSROOT)
LLVM_CFLAGS += --gcc-toolchain=$(RISCV_TOOLCHAIN_PATH)
LLVM_CFLAGS += -Xclang -target-feature -Xclang +xvortex -mllvm -vortex-branch-divergence=0
# No errno from libm on the device: fmaf, sqrtf and the like compile inline
LLVM_CFLAGS += -fno-math-errno
#LLVM_CFLAGS += -I$(RISCV_SYSROOT)/include/c++/9.2.0/$(RISCV_PREFIX)
#LLVM_CFLAGS += -I$(RISCV_SYSROOT)/include/c++/9.2.0
#LLVM_CFLAGS += -Wl,-L$(RISCV_TOOLCHAIN_PATH)/lib/gcc/$(RISCV_PREFIX)/9.2.0
#LLVM_CFLAGS += --rtlib=libgcc

#CC  = $(LLVM_PATH)/bin/clang $(LLVM_CFLAGS)
#AR  = $(LLVM_PATH)/bin/llvm-ar
#DP  = $(LLVM_PATH)/bin/llvm-objdump
#CP  = $(LLVM_PATH)/bin/llvm-objcopy

CC  = $(RISCV_TOOLCHAIN_PATH)/bin/$(RISCV_PREFIX)-gcc
AR  = $(RISCV_TOOLCHAIN_PATH)/bin/$(RISCV_PREFIX)-gcc-ar
DP  = $(RISCV_TOOLCHAIN_PATH)/bin/$(RISCV_PREFIX)-objdump
CP  = $(RISCV_TOOLCHAIN_PATH)/bin/$(RISCV_PREFIX)-objcopy

CFLAGS += -O3 -mcmodel=medany -fno-exceptions -fdata-sections -ffunction-sections -D__VORTEX__
CFLAGS += -Wall -Wextra -Wfatal-errors -Werror
CFLAGS += -I$(INC_DIR) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw
XCONFIGS := $(call vx_xconfigs,$(CONFIGS) -DVX_CFG_XLEN=$(XLEN))
CFLAGS += $(XCONFIGS)

PROJECT := libvortex
PROJECT2 := libvortex2

# The library is compiled with CONFIGS: a stamp of the flags makes a change
# rebuild it, as the runtimes and simulators do.
CONFIG_FILE := kernel_config.stamp

SRCS := $(SRC_DIR)/vx_start.S $(SRC_DIR)/vx_syscalls.c $(SRC_DIR)/vx_print.S $(SRC_DIR)/tinyprintf.c $(SRC_DIR)/vx_print.c $(SRC_DIR)/vx_spawn.c $(SRC_DIR)/vx_serial.S

OBJS := $(addsuffix .o, $(notdir $(SRCS)))
OBJS2 := $(addsuffix .2.o, $(notdir $(SRCS)))

all: $(PROJECT).a $(PROJECT).dump $(PROJECT2).a $(PROJECT2).dump

$(PROJECT).dump: $(PROJECT).a
	$(DP) -D $(PROJECT).a > $(PROJECT).dump

$(PROJECT2).dump: $(PROJECT2).a
	$(DP) -D $(PROJECT2).a > $(PROJECT2).dump

STARTUP_FLAGS := -DNEED_GP -DNEED_TLS -DNEED_INITFINI

%.S.o: $(SRC_DIR)/%.S $(CONFIG_FILE)
	$(CC) $(CFLAGS) $(STARTUP_FLAGS) -c $< -o $@

%.c.o: $(SRC_DIR)/%.c $(CONFIG_FILE)
	$(CC) $(CFLAGS) -c $< -o $@

%.S.2.o: $(SRC_DIR)/%.S $(CONFIG_FILE)
	$(CC) $(CFLAGS) $(STARTUP_FLAGS) -DKMU_ENABLE -c $< -o $@

%.c.2.o: $(SRC_DIR)/%.c $(CONFIG_FILE)
	$(CC) $(CFLAGS) -DKMU_ENABLE -c $< -o $@

$(PROJECT).a: $(OBJS)
	$(AR) rcs $@ $^

$(PROJECT2).a: $(OBJS2)
	$(AR) rcs $@ $^

.depend: $(SRCS)
	$(CC) $(CFLAGS) -MM $^ > .depend;

# updates the timestamp when flags changed.
# PID-suffixed tmp file: test Makefiles may enter here concurrently.
$(CONFIG_FILE): force
	@TMP=$@.tmp.$$$$ ; \
	 printf '%s\n' "$(CFLAGS)" > $$TMP ; \
	 if ! cmp -s $$TMP $@ 2>/dev/null; then \
	   mv -f $$TMP $@ ; \
	 else \
	   rm -f $$TMP ; \
	 fi

# Each tensor header compiles on its own, the way kernels compile it (clang++),
# with no TCU, with WMMA, with WGMMA and with matrix load/store but no TCU.
HDR_CXX := $(LLVM_PATH)/bin/clang++ --target=riscv$(XLEN)-unknown-elf $(LLVM_CFLAGS)
HDR_FLAGS := $(filter -march=% -mabi=%,$(CFLAGS)) -std=c++17 -fsyntax-only -Wall -Wextra -Werror \
             -D__VORTEX__ -I$(INC_DIR) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(SW_COMMON_DIR)
HDR_CHECKED := vx_tensor.h vx_tensor_common.h vx_tensor_wmma.h vx_tensor_wgmma.h
HDR_CFG_notcu :=
HDR_CFG_wmma  := -DVX_CFG_EXT_TCU_ENABLE
HDR_CFG_wgmma := -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_TYPE_WGMMA
HDR_CFG_umma  := -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_TCU_TYPE_UMMA
HDR_CFG_ldsm  := -DVX_CFG_EXT_LDST_MATRIX_ENABLE

define hdr_check
	@echo "check-headers: $(2) ($(1))"
	@echo '#include <$(2)>' | $(HDR_CXX) $(HDR_FLAGS) $(call vx_xconfigs,$(HDR_CFG_$(1)) -DVX_CFG_XLEN=$(XLEN)) -x c++ -

endef

check-headers:
	$(call hdr_check,umma,vx_umma.h)
	$(foreach v,notcu wmma wgmma ldsm,$(foreach h,$(HDR_CHECKED),$(call hdr_check,$(v),$(h))))

.PHONY: all force clean check-headers

force:

clean:
	rm -rf *.a *.o *.dump .depend $(CONFIG_FILE)
