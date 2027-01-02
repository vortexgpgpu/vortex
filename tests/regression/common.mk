ROOT_DIR := $(realpath ../../..)

TARGET ?= opaesim

XRT_SYN_DIR ?= $(VORTEX_HOME)/hw/syn/xilinx/xrt
XRT_DEVICE_INDEX ?= 0

VORTEX_RT_SRC ?= $(ROOT_DIR)/sw/runtime
VORTEX_RT_LIB ?= $(VORTEX_RT_SRC)
VORTEX_KN_PATH ?= $(ROOT_DIR)/sw/kernel

KERNEL_LIB ?= vortex

# config.mk folded the profile in before this app appended its own flags; fold
# again so an app flag replaces the profile's or the caller's setting of the
# same knob (an app's X_DISABLE over a caller's X_ENABLE).
CONFIGS := $(shell python3 $(ROOT_DIR)/ci/gen_config.py --config=$(VORTEX_HOME)/VX_config.toml --profile=$(PROFILE) --xlen=$(XLEN) --merge-configs --cflags='$(CONFIGS)')

XCONFIGS := $(call vx_xconfigs,$(CONFIGS) -DVX_CFG_XLEN=$(XLEN))

# Apps whose CONFIGS differ from the caller's build into their own directories.
include $(VORTEX_HOME)/tests/config_dir.mk

ifneq (,$(filter -DVX_CFG_EXT_C_ENABLE, $(XCONFIGS)))
	C_EXT := c
else
	C_EXT :=
endif

# Zacas rides after the single-letter extensions, which is where the ISA
# string wants multi-letter names. It extends the A set rather than replacing
# it, so it is only meaningful alongside it.
# The pinned GNU assembler does not know the extension, so a test that builds
# its kernel through that toolchain declares GNU_KERNEL and keeps the base
# string. Such a kernel gets the compare-exchange retry loop instead.
ifneq (,$(filter -DVX_CFG_EXT_ZACAS_ENABLE, $(XCONFIGS)))
ifeq ($(GNU_KERNEL),)
	ZACAS_EXT := _zacas
else
	ZACAS_EXT :=
endif
else
	ZACAS_EXT :=
endif

# FP is Zfinx (Zdinx on RV64), so Zfhmin is Zhinxmin: half conversions on x registers
ifneq (,$(filter -DVX_CFG_EXT_ZFHMIN_ENABLE, $(XCONFIGS)))
	ZHINXMIN_EXT := _zhinxmin
else
	ZHINXMIN_EXT :=
endif

# The TFU as a compiler extension: with fast math, f32 exp/log/sin/cos/tanh
# lower to it, and with -mrecip also divide (rcp) and reciprocal square root
# (rsqrt). -mrecip stays a kernel's choice, since fdiv.s and fsqrt.s have more
# throughput at the default TFU lane count. sqrtf is always fsqrt.s.
ifneq (,$(filter -DVX_CFG_EXT_TFU_ENABLE, $(XCONFIGS)))
	TFU_FEATURES := -Xclang -target-feature -Xclang +xvortextfu
else
	TFU_FEATURES :=
endif

# The wide loads and stores as a compiler extension: vx_flw.d/.q and
# vx_fsw.d/.q on register groups of 2 and 4 x registers (Zfinx).
ifneq (,$(filter -DVX_CFG_EXT_LDST_WIDE_ENABLE, $(XCONFIGS)))
	LDST_WIDE_FEATURES := -Xclang -target-feature -Xclang +xvortexldstwide
else
	LDST_WIDE_FEATURES :=
endif

# The tensor core as a compiler extension: vx_wmma, vx_wgmma and vx_tcu_ld,
# whose register fields name the fragment and accumulator groups the compiler
# allocates, and their builtins. A kernel built for a device without the TCU
# cannot select them, and its image does not claim the extension.
ifneq (,$(filter -DVX_CFG_EXT_TCU_ENABLE, $(XCONFIGS)))
	TCU_FEATURES := -Xclang -target-feature -Xclang +xvortextcu
else
	TCU_FEATURES :=
endif

ifeq ($(XLEN),64)
	VX_CFLAGS += -march=rv64ima$(C_EXT)_zdinx$(ZACAS_EXT)$(ZHINXMIN_EXT) -mabi=lp64
	STARTUP_ADDR ?= 0x180000000
else
	VX_CFLAGS += -march=rv32ima$(C_EXT)_zfinx$(ZACAS_EXT)$(ZHINXMIN_EXT) -mabi=ilp32
	STARTUP_ADDR ?= 0x80000000
endif

# Kernels are compiled for the device's registers per thread
# (VX_CFG_NUM_RV_REGS): the compiler allocates up to that many through the
# register windows and records the count in the image, which the loader checks
# against the device. The flag is in the config stamp, so a new count rebuilds
# the kernel. The libraries a kernel links (libc, libcrt, the kernel library)
# stay in x0-x31 and window 0 and serve every count.
NUM_RV_REGS := $(patsubst -DVX_CFG_NUM_RV_REGS=%,%,$(filter -DVX_CFG_NUM_RV_REGS=%,$(XCONFIGS)))
# A kernel may be compiled for fewer (KERNEL_MAX_REGS, 32 up): it names no
# more, so more of its warps stay resident. Its sources see the count as
# VX_KERNEL_MAX_REGS (vx_intrinsics.h picks its register-pinned forms by it).
#
# A kernel that needs N warps resident at once (a CTA, a launch cluster, every
# hart) is built for at most the registers at which they fit the register
# file, as __launch_bounds__ caps nvcc's register count:
#   KERNEL_MAX_REGS ?= $(call kernel_regs_for_warps,N[,MIN])
# Warp w takes set w / NC of collector w mod NC (NC = ISSUE_WIDTH x
# NUM_OPCS), so N warps need ceil(N / NC) sets of each collector's GPR_ROWS.
# The count is 256, 128, 64 or 32 (the counts -riscv-vortex-max-regs takes),
# at most NUM_RV_REGS, which a full file leaves it at; where not even 32 fit,
# 32, and the launch refuses the CTA. MIN is the fewest the kernel compiles at
# (64 for a tensor-core kernel at XLEN 64): a file that holds the warps only
# below it stops the build here. KERNEL_MAX_REGS on the command line or in
# the environment wins.
vx_cfg_value = $(patsubst -D$(1)=%,%,$(filter -D$(1)=%,$(XCONFIGS)))
kernel_regs_for_warps = $(call _kernel_regs_min,$(shell \
  nc=$$(( $(call vx_cfg_value,VX_CFG_ISSUE_WIDTH) * $(call vx_cfg_value,VX_CFG_NUM_OPCS) )); \
  sets=$$(( ($(1) + nc - 1) / nc )); r=$$(( $(call vx_cfg_value,VX_CFG_GPR_ROWS) / sets / 32 * 32 )); \
  for m in 256 128 64 32; do [ $$m -le $$r ] && [ $$m -le $(NUM_RV_REGS) ] && break; done; echo $$m),$(1),$(2))
_kernel_regs_min = $(if $(3),$(if $(shell [ $(1) -ge $(3) ] && echo ok),$(1),$(error \
  $(PROJECT): its $(2) resident warps fit the register file ($(call vx_cfg_value,VX_CFG_GPR_ROWS) rows \
  per collector) only below $(3) registers per thread, the fewest this kernel compiles at; build it \
  for a larger file, or with fewer warps per CTA)),$(1))
KERNEL_MAX_REGS ?= $(NUM_RV_REGS)
LLVM_CFLAGS += -mllvm -riscv-vortex-max-regs=$(KERNEL_MAX_REGS) -DVX_KERNEL_MAX_REGS=$(KERNEL_MAX_REGS)

LLVM_CFLAGS += --target=riscv$(XLEN)-unknown-elf
LLVM_CFLAGS += --sysroot=$(RISCV_SYSROOT)
LLVM_CFLAGS += --gcc-toolchain=$(RISCV_TOOLCHAIN_PATH)
LLVM_CFLAGS += -Xclang -target-feature -Xclang +xvortex
LLVM_CFLAGS += $(TCU_FEATURES)
LLVM_CFLAGS += $(TFU_FEATURES)
LLVM_CFLAGS += $(LDST_WIDE_FEATURES)
# No errno from libm on the device: fmaf, sqrtf and the like compile inline
LLVM_CFLAGS += -fno-math-errno
LLVM_CFLAGS += -Xclang -target-feature -Xclang +zicond
LLVM_CFLAGS += -mllvm -disable-loop-idiom-all # disable memset/memcpy loop idiom
LLVM_CFLAGS += -Wno-unused-command-line-argument
#LLVM_CFLAGS += -mllvm -vortex-branch-divergence=0
#LLVM_CFLAGS += -mllvm -debug -mllvm -print-after-all
#LLVM_CFLAGS += -I$(RISCV_SYSROOT)/include/c++/9.2.0/$(RISCV_PREFIX)
#LLVM_CFLAGS += -I$(RISCV_SYSROOT)/include/c++/9.2.0
#LLVM_CFLAGS += -Wl,-L$(RISCV_TOOLCHAIN_PATH)/lib/gcc/$(RISCV_PREFIX)/9.2.0
#LLVM_CFLAGS += --rtlib=libgcc

VX_CC  = $(LLVM_PATH)/bin/clang $(LLVM_CFLAGS)
VX_CXX = $(LLVM_PATH)/bin/clang++ $(LLVM_CFLAGS)
VX_DP  = $(LLVM_PATH)/bin/llvm-objdump
VX_CP  = $(LLVM_PATH)/bin/llvm-objcopy

#VX_CC  = $(RISCV_TOOLCHAIN_PATH)/bin/$(RISCV_PREFIX)-gcc
#VX_CXX = $(RISCV_TOOLCHAIN_PATH)/bin/$(RISCV_PREFIX)-g++
#VX_DP  = $(RISCV_TOOLCHAIN_PATH)/bin/$(RISCV_PREFIX)-objdump
#VX_CP  = $(RISCV_TOOLCHAIN_PATH)/bin/$(RISCV_PREFIX)-objcopy

VX_CFLAGS += -Wall -Wextra -Wfatal-errors -Werror -Wno-unused-command-line-argument
VX_CFLAGS += -O3 -mcmodel=medany -fno-rtti -fno-exceptions -nostartfiles -nostdlib -fdata-sections -ffunction-sections
VX_CFLAGS += -I$(VORTEX_HOME)/sw/kernel/include -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(SW_COMMON_DIR)
VX_CFLAGS += -DNDEBUG -D__VORTEX__
VX_CFLAGS += $(CONFIGS)
# Project the resolved hardware config to -DVX_CFG_* flags so kernel/test code
# need not #include <VX_config.h>.
VX_CFLAGS += $(XCONFIGS)

VX_LIBS += -L$(LIBC_PATH)/lib -lm -lc

VX_LIBS += $(LIBCRT_PATH)/lib/baremetal/libclang_rt.builtins-riscv$(XLEN).a
#VX_LIBS += -lgcc

include $(VORTEX_HOME)/sw/kernel/scripts/kernel_link.mk
VX_LDFLAGS += $(VX_KERNEL_LDFLAGS) $(VORTEX_KN_PATH)/lib$(KERNEL_LIB).a $(VX_LIBS)

VX_STARTUP_SRC := $(VORTEX_HOME)/sw/kernel/src/vx_start.S
VX_KMU_FLAG := $(if $(filter vortex2,$(KERNEL_LIB)),-DKMU_ENABLE)
VX_APP_OBJS = $(addsuffix .o, $(basename $(notdir $(VX_SRCS))))
KERNEL_STARTUP := $(VORTEX_HOME)/sw/kernel/scripts/kernel_startup.sh

CXXFLAGS += -std=c++17 -Wall -Wextra -pedantic -Wfatal-errors -Werror
# Skip the deprecated MPI C++ bindings (MPI::*). The MPI tests use the C API
# only; pulling in <mpicxx.h> drags in an internal function-pointer cast that
# trips -Werror=cast-function-type under GCC. Harmless no-op for non-MPI tests.
CXXFLAGS += -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX
CXXFLAGS += -I$(VORTEX_HOME)/sw/runtime/include -I$(VORTEX_HOME)/sw/kernel/include -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(SW_COMMON_DIR)
CXXFLAGS += $(CONFIGS)
# Project the resolved hardware config to -DVX_CFG_* flags (host side).
CXXFLAGS += $(XCONFIGS)

# HOST_ARCH selects the host compiler for the test binary
# (the .vxbin always builds with the RISC-V toolchain regardless).
# When non-native, the binary is suffixed (e.g. vecadd-aarch64) and
# linked against the cross-compiled stub in $(VORTEX_RT_LIB)/$(HOST_ARCH)/.
#
# Cross-compiled ELFs use the default PT_INTERP for their target arch;
# gem5's setInterpDir() prepends a sysroot prefix to resolve the
# dynamic linker when DRIVER=gem5-aarch64.
HOST_ARCH ?= x86_64
ifeq ($(HOST_ARCH),x86_64)
    PROJECT_SUFFIX :=
    RT_LIB_DIR := $(VORTEX_RT_LIB)
    SOFTFLOAT_LIB := $(THIRD_PARTY_DIR)/softfloat/build/Linux-x86_64-GCC/softfloat.a
else ifeq ($(HOST_ARCH),aarch64)
    CXX := aarch64-linux-gnu-g++
    PROJECT_SUFFIX := -aarch64
    RT_LIB_DIR := $(VORTEX_RT_LIB)/aarch64
    SOFTFLOAT_LIB := $(THIRD_PARTY_DIR)/softfloat_cross/aarch64/softfloat.a
else ifeq ($(HOST_ARCH),armhf)
    CXX := arm-linux-gnueabihf-g++
    PROJECT_SUFFIX := -armhf
    RT_LIB_DIR := $(VORTEX_RT_LIB)/armhf
    SOFTFLOAT_LIB := $(THIRD_PARTY_DIR)/softfloat_cross/armhf/softfloat.a
else
    $(error HOST_ARCH must be one of: x86_64, aarch64, armhf (got $(HOST_ARCH)))
endif

LDFLAGS += -L$(RT_LIB_DIR) -lvortex

# Debugging
ifdef DEBUG
	CXXFLAGS += -g -O0
else
	CXXFLAGS += -O2 -DNDEBUG
endif

ifeq ($(TARGET), fpga)
	OPAE_DRV_PATHS ?= libopae-c.so
else
ifeq ($(TARGET), asesim)
	OPAE_DRV_PATHS ?= libopae-c-ase.so
else
ifeq ($(TARGET), opaesim)
	OPAE_DRV_PATHS ?= libopae-c-sim.so
endif
endif
endif

CONFIG_STAMP = config.stamp

# HOST_ARCH-suffixed binary name (vecadd, vecadd-aarch64, …) so
# x86 and cross-compiled variants coexist in the same dir.
APP := $(PROJECT)$(PROJECT_SUFFIX)

all: $(APP) kernel.vxbin kernel.dump

# Force rebuild when CONFIGS (defines) change between runs.
# PID-suffixed tmp + tolerate concurrent invocations across test
# Makefiles + blackbox.sh-driven runtime builds (mv -f).
$(CONFIG_STAMP): FORCE
	@TMP=$@.tmp.$$$$ ; \
	 printf '%s\n' '$(LLVM_CFLAGS)' '$(VX_CFLAGS)' '$(CXXFLAGS)' '$(LDFLAGS)' > $$TMP ; \
	 if ! cmp -s $$TMP $@ 2>/dev/null; then \
	   mv -f $$TMP $@ ; \
	 else \
	   rm -f $$TMP ; \
	 fi
FORCE:

kernel.dump: kernel.elf
	$(VX_DP) -D $< > $@

kernel.vxbin: kernel.elf
	OBJCOPY=$(VX_CP) $(VORTEX_HOME)/sw/kernel/scripts/vxbin.py $< $@

# FORCE: the kernel library's own make rebuilds it when CONFIGS changed (its
# config stamp); a bare rule would link the first build's library forever.
# Only the library linked here: its sibling and the disassemblies are not
# rebuilt on every CONFIGS change.
$(VORTEX_KN_PATH)/lib$(KERNEL_LIB).a: FORCE
	$(VX_KN_LOCK) $(MAKE) -C $(VORTEX_KN_PATH) $(VX_KN_ARGS) $(notdir $@)

RUNTIME_ARGS = CONFIGS="$(CONFIGS)" $(if $(SIM_TOOL),SIM_TOOL=$(SIM_TOOL)) $(if $(DEBUG),DEBUG=$(DEBUG)) $(if $(PERF),PERF=$(PERF)) $(if $(SCOPE),SCOPE=$(SCOPE)) $(if $(SAIF),SAIF=$(SAIF))

# FORCE, not a bare rule: a rule with no prerequisites runs only when its target
# is missing, so once this library exists make never re-enters the sub-make that
# owns it and every test goes on linking whichever build happened to land first.
$(VORTEX_RT_LIB)/libvortex.so: FORCE
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/stub DESTDIR=$(VORTEX_RT_LIB)

# Headers the device kernel and the host binary are built from. Neither target
# lists any by default, so editing a shared header under sw/common or sw/gfx
# rebuilds nothing and both sides go on running against the previous layout --
# silently, and reporting a pass or a mismatch that describes the old build. A
# test that includes such headers declares them here. They are filtered out of
# the compiler's inputs below, being prerequisites only.
VX_HDRS ?=
HDRS ?=

ifneq ($(filter %.S,$(VX_SRCS)),)
kernel.elf: $(VX_SRCS) $(VX_HDRS) $(VORTEX_KN_PATH)/lib$(KERNEL_LIB).a $(CONFIG_STAMP)
	$(VX_CXX) $(VX_CFLAGS) $(filter-out $(CONFIG_STAMP) $(VX_HDRS),$^) $(VX_LDFLAGS) -o $@
else
vx_start.o: $(VX_SRCS) $(VX_HDRS) $(VORTEX_KN_PATH)/lib$(KERNEL_LIB).a $(CONFIG_STAMP)
	$(VX_CXX) $(VX_CFLAGS) -c $(VX_SRCS)
	$(VX_CXX) $(VX_CFLAGS) -DNEED_GP -DNEED_TLS -DNEED_INITFINI $(VX_KMU_FLAG) -c $(VX_STARTUP_SRC) -o $@
	$(VX_CXX) $(VX_CFLAGS) $@ $(VX_APP_OBJS) $(VX_LDFLAGS) -o $@.elf
	$(VX_CXX) $(VX_CFLAGS) $$($(KERNEL_STARTUP) $(VX_DP) $@.elf) $(VX_KMU_FLAG) -c $(VX_STARTUP_SRC) -o $@ && rm -f $@.elf

kernel.elf: vx_start.o $(VX_SRCS) $(VX_HDRS) $(VORTEX_KN_PATH)/lib$(KERNEL_LIB).a $(CONFIG_STAMP)
	$(VX_CXX) $(VX_CFLAGS) vx_start.o $(VX_APP_OBJS) $(VX_LDFLAGS) -o $@
endif

$(APP): $(SRCS) $(HDRS) $(RT_LIB_DIR)/libvortex.so $(CONFIG_STAMP)
	$(CXX) $(CXXFLAGS) $(filter-out $(CONFIG_STAMP) $(HDRS),$^) $(LDFLAGS) -o $@

# Cross-compiled stub for non-native HOST_ARCH.
ifneq ($(HOST_ARCH),x86_64)
$(RT_LIB_DIR)/libvortex.so:
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/stub HOST_ARCH=$(HOST_ARCH) DESTDIR=$(VORTEX_RT_LIB)
endif

# A host program that links softfloat (a test's reference arithmetic) links the
# archive for its own HOST_ARCH; a cross one is built on first use, with CC and
# AR naming the cross tools (the native one comes with third_party).
ifneq ($(HOST_ARCH),x86_64)
ifneq ($(filter $(SOFTFLOAT_LIB),$(LDFLAGS)),)
$(APP): $(SOFTFLOAT_LIB)
$(SOFTFLOAT_LIB):
	$(MAKE) -C $(THIRD_PARTY_DIR) softfloat-$(HOST_ARCH)
endif
endif

# The runtime for one driver, built with the CONFIGS this app resolved, so a
# caller that builds ahead of the run builds the model the run will use.
runtime-%:
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/$* DESTDIR=$(VORTEX_RT_LIB)

run-simx: $(PROJECT) kernel.vxbin
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/simx DESTDIR=$(VORTEX_RT_LIB)
	LD_LIBRARY_PATH=$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=simx ./$(PROJECT) $(OPTS)

run-rtlsim: $(PROJECT) kernel.vxbin
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/rtlsim DESTDIR=$(VORTEX_RT_LIB)
	LD_LIBRARY_PATH=$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=rtlsim ./$(PROJECT) $(OPTS)

# FireSim takes the same targets as the card's native driver: xrtsim, hw_emu
# and hw on an XRT card; avedsim, sim and hw on an aved card. An image target
# runs FPGA_BIN_DIR's firesim.xclbin or firesim.vbin; the card is decided in
# sw/runtime/firesim/card.mk, and named to the run with its native driver's
# variables. With no TARGET given it runs the in-process metasimulator.
ifneq ($(filter run-firesim,$(MAKECMDGOALS)),)
ifeq ($(origin TARGET),file)
override TARGET :=
endif
include $(VORTEX_HOME)/sw/runtime/firesim/card.mk
endif

run-firesim: $(PROJECT) kernel.vxbin
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/firesim DESTDIR=$(VORTEX_RT_LIB) FIRESIM_CARD=$(FIRESIM_CARD) TARGET=$(TARGET)
ifneq ($(filter $(TARGET),xrtsim avedsim),)
	LD_LIBRARY_PATH=$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=firesim ./$(PROJECT) $(OPTS)
else ifeq ($(FIRESIM_PLATFORM), aved)
ifeq ($(TARGET), hw)
	$(VORTEX_HOME)/ci/v80_preflight.sh
endif
	VRT_DEVICE_BDF=$(VRT_DEVICE_BDF) VRT_VBIN_PATH=$(FPGA_BIN_DIR)/firesim.vbin LD_LIBRARY_PATH=$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=firesim ./$(PROJECT) $(OPTS)
else ifeq ($(TARGET), hw)
	XCLBIN_PATH=$(FPGA_BIN_DIR)/firesim.xclbin LD_LIBRARY_PATH=$(XILINX_XRT)/lib:$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=firesim ./$(PROJECT) $(OPTS)
else
	XCL_EMULATION_MODE=$(TARGET) XRT_INI_PATH=$(VORTEX_RT_SRC)/firesim/xrt.ini EMCONFIG_PATH=$(FPGA_BIN_DIR) XCLBIN_PATH=$(FPGA_BIN_DIR)/firesim.xclbin LD_LIBRARY_PATH=$(XILINX_XRT)/lib:$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=firesim ./$(PROJECT) $(OPTS)
endif

# foldsim: TARGET=hw runs FPGA_BIN_DIR's image (hw/syn/foldsim) on its card: foldsim.vbin
# on the V80, foldsim.xclbin on an XRT card (sw/runtime/foldsim/card.mk);
# TARGET=avedsim, the default, simulates the same kernel in-process. The card
# of TARGET=hw (FOLDSIM_CARD, FOLDSIM_RUN_ENV) is decided as the runtime decides it.
ifneq ($(filter run-foldsim,$(MAKECMDGOALS)),)
include $(VORTEX_HOME)/sw/runtime/foldsim/card.mk
endif

run-foldsim: $(PROJECT) kernel.vxbin
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/foldsim DESTDIR=$(VORTEX_RT_LIB) TARGET=$(if $(filter hw,$(TARGET)),hw,avedsim)
ifeq ($(TARGET), hw)
ifeq ($(FOLDSIM_CARD_FLOW), aved)
	$(VORTEX_HOME)/ci/v80_preflight.sh
endif
	$(FOLDSIM_RUN_ENV) LD_LIBRARY_PATH=$(FOLDSIM_RUN_LIBS)$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=foldsim ./$(PROJECT) $(OPTS)
else
	LD_LIBRARY_PATH=$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=foldsim ./$(PROJECT) $(OPTS)
endif

run-opae: $(PROJECT) kernel.vxbin
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/opae DESTDIR=$(VORTEX_RT_LIB)
	SCOPE_JSON_PATH=$(VORTEX_RT_LIB)/scope.json OPAE_DRV_PATHS=$(OPAE_DRV_PATHS) LD_LIBRARY_PATH=$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=opae ./$(PROJECT) $(OPTS)

run-xrt: $(PROJECT) kernel.vxbin
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/xrt DESTDIR=$(VORTEX_RT_LIB)
ifeq ($(TARGET), hw)
	SCOPE_JSON_PATH=$(FPGA_BIN_DIR)/scope.json XRT_INI_PATH=$(VORTEX_RT_SRC)/xrt/xrt.ini EMCONFIG_PATH=$(FPGA_BIN_DIR) XRT_DEVICE_INDEX=$(XRT_DEVICE_INDEX) XCLBIN_PATH=$(FPGA_BIN_DIR)/vortex_afu.xclbin LD_LIBRARY_PATH=$(XILINX_XRT)/lib:$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=xrt ./$(PROJECT) $(OPTS)
else ifeq ($(TARGET), hw_emu)
	SCOPE_JSON_PATH=$(FPGA_BIN_DIR)/scope.json XCL_EMULATION_MODE=$(TARGET) XRT_INI_PATH=$(VORTEX_RT_SRC)/xrt/xrt.ini EMCONFIG_PATH=$(FPGA_BIN_DIR) XRT_DEVICE_INDEX=$(XRT_DEVICE_INDEX) XCLBIN_PATH=$(FPGA_BIN_DIR)/vortex_afu.xclbin LD_LIBRARY_PATH=$(XILINX_XRT)/lib:$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=xrt ./$(PROJECT) $(OPTS)
else
	SCOPE_JSON_PATH=$(VORTEX_RT_LIB)/scope.json LD_LIBRARY_PATH=$(XILINX_XRT)/lib:$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=xrt ./$(PROJECT) $(OPTS)
endif

run-aved: $(PROJECT) kernel.vxbin
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/aved DESTDIR=$(VORTEX_RT_LIB)
ifeq ($(filter hw sim, $(TARGET)),)
	SCOPE_JSON_PATH=$(VORTEX_RT_LIB)/scope.json LD_LIBRARY_PATH=$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=aved ./$(PROJECT) $(OPTS)
else
	SCOPE_JSON_PATH=$(FPGA_BIN_DIR)/scope.json VRT_DEVICE_BDF=$(VRT_DEVICE_BDF) VRT_VBIN_PATH=$(FPGA_BIN_DIR)/vortex_afu.vbin LD_LIBRARY_PATH=$(VRT_HOME)/lib:$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=aved ./$(PROJECT) $(OPTS)
endif

# kria: TARGET=hw runs on the Kria board through its kernel driver
# (/dev/vortex-kria0, or VORTEX_KRIA_DEV); any other TARGET, kriasim, simulates
# the Kria AFU in-process.
run-kria: $(PROJECT) kernel.vxbin
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/kria DESTDIR=$(VORTEX_RT_LIB) TARGET=$(if $(filter hw,$(TARGET)),hw,kriasim)
ifeq ($(TARGET), hw)
	SCOPE_JSON_PATH=$(FPGA_BIN_DIR)/scope.json LD_LIBRARY_PATH=$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=kria ./$(PROJECT) $(OPTS)
else
	SCOPE_JSON_PATH=$(VORTEX_RT_LIB)/scope.json LD_LIBRARY_PATH=$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=kria ./$(PROJECT) $(OPTS)
endif

.depend: $(SRCS)
	$(CXX) $(CXXFLAGS) -MM $^ > .depend;

clean-kernel:
	rm -rf *.elf *.vxbin *.dump

clean-host:
	rm -rf $(PROJECT) *.o *.log .depend

clean: clean-kernel clean-host
	rm -f $(CONFIG_STAMP) $(CONFIG_STAMP).tmp

ifneq ($(MAKECMDGOALS),clean)
    -include .depend
endif
