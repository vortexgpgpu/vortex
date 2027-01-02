ROOT_DIR := $(realpath ../../..)

ifeq ($(XLEN),64)
CFLAGS += -march=rv64ima_zdinx -mabi=lp64
else
CFLAGS += -march=rv32ima_zfinx -mabi=ilp32
endif
STARTUP_ADDR ?= 0x80000000

VORTEX_KN_PATH ?= $(ROOT_DIR)/sw/kernel

# Apps whose CONFIGS differ from the caller's build into their own directories.
include $(VORTEX_HOME)/tests/config_dir.mk

LLVM_CFLAGS += --target=riscv$(XLEN)-unknown-elf
LLVM_CFLAGS += --sysroot=$(RISCV_SYSROOT)
LLVM_CFLAGS += --gcc-toolchain=$(RISCV_TOOLCHAIN_PATH)
LLVM_CFLAGS += -Xclang -target-feature -Xclang +xvortex
# No errno from libm on the device: fmaf, sqrtf and the like compile inline
LLVM_CFLAGS += -fno-math-errno

CC  = $(LLVM_PATH)/bin/clang $(LLVM_CFLAGS)
CXX = $(LLVM_PATH)/bin/clang++ $(LLVM_CFLAGS)
AR  = $(LLVM_PATH)/bin/llvm-ar
DP  = $(LLVM_PATH)/bin/llvm-objdump
CP  = $(LLVM_PATH)/bin/llvm-objcopy

CFLAGS += -Wall -Wextra -Wfatal-errors -Werror -Wno-unused-command-line-argument
CFLAGS += -O3 -mcmodel=medany -fno-exceptions -nostartfiles -nostdlib -fdata-sections -ffunction-sections
CFLAGS += -I$(VORTEX_HOME)/sw/kernel/include -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(SW_COMMON_DIR)
CFLAGS += -DNDEBUG $(CONFIGS) -D__VORTEX__
# Expand VX_config.toml + CONFIGS overrides into -DVX_CFG_* flags.
XCONFIGS := $(call vx_xconfigs,$(CONFIGS) -DVX_CFG_XLEN=$(XLEN))
CFLAGS += $(XCONFIGS)

# Kernels are compiled for the device's registers per thread
# (VX_CFG_NUM_RV_REGS): the compiler allocates up to that many through the
# register windows and records the count in the image, which the loader checks
# against the device. The flag is in the config stamp, so a new count rebuilds
# the kernel. The libraries a kernel links (libc, libcrt, the kernel library)
# stay in x0-x31 and window 0 and serve every count.
NUM_RV_REGS := $(patsubst -DVX_CFG_NUM_RV_REGS=%,%,$(filter -DVX_CFG_NUM_RV_REGS=%,$(XCONFIGS)))
CFLAGS += -mllvm -riscv-vortex-max-regs=$(NUM_RV_REGS)

# The TFU as a compiler extension (see tests/regression/common.mk).
ifneq (,$(filter -DVX_CFG_EXT_TFU_ENABLE, $(XCONFIGS)))
	CFLAGS += -Xclang -target-feature -Xclang +xvortextfu
endif

LIBC_LIB += -L$(LIBC_PATH)/lib -lm -lc
LIBC_LIB += $(LIBCRT_PATH)/lib/baremetal/libclang_rt.builtins-riscv$(XLEN).a

LDFLAGS += -Wl,-Bstatic,--gc-sections,-T,$(VORTEX_HOME)/sw/kernel/scripts/link$(XLEN).ld,--defsym=STARTUP_ADDR=$(STARTUP_ADDR) $(VORTEX_KN_PATH)/libvortex.a $(LIBC_LIB)

VX_STARTUP_SRC := $(VORTEX_HOME)/sw/kernel/src/vx_start.S
APP_OBJS = $(addsuffix .o, $(basename $(notdir $(SRCS))))
KERNEL_STARTUP := $(VORTEX_HOME)/sw/kernel/scripts/kernel_startup.sh

all: $(PROJECT).elf $(PROJECT).vxbin $(PROJECT).dump

$(PROJECT).dump: $(PROJECT).elf
	$(DP) -D $< > $@

$(PROJECT).vxbin: $(PROJECT).elf
	OBJCOPY=$(CP) $(VORTEX_HOME)/sw/kernel/scripts/vxbin.py $< $@

# FORCE: the kernel library's own make rebuilds it when CONFIGS changed (its
# config stamp); a bare rule would link the first build's library forever.
# Only the library linked here: its sibling and the disassemblies are not
# rebuilt on every CONFIGS change.
$(VORTEX_KN_PATH)/libvortex.a: FORCE
	$(VX_KN_LOCK) $(MAKE) -C $(VORTEX_KN_PATH) $(VX_KN_ARGS) $(notdir $@)

# The kernel is compiled with CONFIGS: a stamp of the flags makes a change
# (a register count among them) rebuild it.
CONFIG_STAMP = config.stamp
$(CONFIG_STAMP): FORCE
	@TMP=$@.tmp.$$$$ ; \
	 printf '%s\n' '$(LLVM_CFLAGS)' '$(CFLAGS)' '$(LDFLAGS)' > $$TMP ; \
	 if ! cmp -s $$TMP $@ 2>/dev/null; then \
	   mv -f $$TMP $@ ; \
	 else \
	   rm -f $$TMP ; \
	 fi

vx_start.o: $(SRCS) $(VORTEX_KN_PATH)/libvortex.a $(CONFIG_STAMP)
	$(CC) $(CFLAGS) -c $(SRCS)
	$(CC) $(CFLAGS) -DNEED_GP -DNEED_TLS -DNEED_INITFINI -c $(VX_STARTUP_SRC) -o $@
	$(CC) $(CFLAGS) $@ $(APP_OBJS) $(LDFLAGS) -o $@.elf
	$(CC) $(CFLAGS) $$($(KERNEL_STARTUP) $(DP) $@.elf) -c $(VX_STARTUP_SRC) -o $@ && rm -f $@.elf

$(PROJECT).elf: vx_start.o $(SRCS) $(VORTEX_KN_PATH)/libvortex.a $(CONFIG_STAMP)
	$(CC) $(CFLAGS) vx_start.o $(APP_OBJS) $(LDFLAGS) -o $@

SIMX_BIN   := $(ROOT_DIR)/sim/simx/simx
RTLSIM_BIN := $(ROOT_DIR)/sim/rtlsim/rtlsim

# Auto-build the simulator binary on demand so callers don't need
# to pre-build `sim/{simx,rtlsim}` before invoking these targets.
$(SIMX_BIN):
	$(MAKE) -C $(ROOT_DIR)/sim/simx

$(RTLSIM_BIN):
	$(MAKE) -C $(ROOT_DIR)/sim/rtlsim

run-rtlsim: $(PROJECT).vxbin $(RTLSIM_BIN)
	$(RTLSIM_BIN) $(PROJECT).vxbin

run-simx: $(PROJECT).vxbin $(SIMX_BIN)
	$(SIMX_BIN) $(PROJECT).vxbin

.depend: $(SRCS)
	$(CC) $(CFLAGS) -MM $^ > .depend;

clean:
	rm -rf *.elf *.bin *.dump *.o *.log .depend $(CONFIG_STAMP)

FORCE:
