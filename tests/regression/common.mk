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

# The wide loads and stores as a compiler extension (vx_flw.d/.q, vx_fsw.d/.q).
ifneq (,$(filter -DVX_CFG_EXT_LDST_WIDE_ENABLE, $(XCONFIGS)))
	LDST_WIDE_FEATURES := -Xclang -target-feature -Xclang +xvortexldstwide
else
	LDST_WIDE_FEATURES :=
endif

ifeq ($(XLEN),64)
	VX_CFLAGS += -march=rv64ima$(C_EXT)_zdinx$(ZACAS_EXT)$(ZHINXMIN_EXT) -mabi=lp64
	STARTUP_ADDR ?= 0x180000000
else
	VX_CFLAGS += -march=rv32ima$(C_EXT)_zfinx$(ZACAS_EXT)$(ZHINXMIN_EXT) -mabi=ilp32
	STARTUP_ADDR ?= 0x80000000
endif

# Register windows: let the compiler allocate up to VX_CFG_NUM_RV_REGS registers.
ifneq (,$(filter -DVX_CFG_EXT_RWIN_ENABLE, $(XCONFIGS)))
	RWIN_REGS := $(patsubst -DVX_CFG_NUM_RV_REGS=%,%,$(filter -DVX_CFG_NUM_RV_REGS=%, $(XCONFIGS)))
	LLVM_CFLAGS += -mllvm -riscv-vortex-max-regs=$(RWIN_REGS)
# Dynamic warps: the compiler sizes a kernel's registers per thread to keep
# its __launch_bounds__ blocks resident, or else half of each partition's
# warps; REG_BUDGET (a multiple of 4) replaces the latter. Those options are
# passed only when the register file holds fewer than every warp's full set
# (VX_CFG_GPR_ROWS below the default) or a REG_BUDGET is given: they need a
# compiler with the dynamic-warp register budget.
cfg_val = $(patsubst -DVX_CFG_$(1)=%,%,$(filter -DVX_CFG_$(1)=%, $(XCONFIGS)))
GPR_ROWS_FULL := $(shell expr $(RWIN_REGS) \* \( \( $(call cfg_val,NUM_WARPS) / $(call cfg_val,ISSUE_WIDTH) + $(call cfg_val,NUM_OPCS) - 1 \) / $(call cfg_val,NUM_OPCS) \))
ifneq ($(call cfg_val,GPR_ROWS)$(REG_BUDGET),$(GPR_ROWS_FULL))
	LLVM_CFLAGS += -mllvm -riscv-vortex-gpr-rows=$(call cfg_val,GPR_ROWS)
	LLVM_CFLAGS += -mllvm -riscv-vortex-reg-parts=$(shell expr $(call cfg_val,ISSUE_WIDTH) \* $(call cfg_val,NUM_OPCS))
	LLVM_CFLAGS += -mllvm -riscv-vortex-num-warps=$(call cfg_val,NUM_WARPS)
	LLVM_CFLAGS += -mllvm -riscv-vortex-warp-size=$(call cfg_val,NUM_THREADS)
endif
ifneq ($(REG_BUDGET),)
	LLVM_CFLAGS += -mllvm -riscv-vortex-reg-budget=$(REG_BUDGET)
endif
endif

LLVM_CFLAGS += --target=riscv$(XLEN)-unknown-elf
LLVM_CFLAGS += --sysroot=$(RISCV_SYSROOT)
LLVM_CFLAGS += --gcc-toolchain=$(RISCV_TOOLCHAIN_PATH)
LLVM_CFLAGS += -Xclang -target-feature -Xclang +xvortex
# The tensor core instructions and builtins (vx_wmma, vx_wgmma, vx_tcu_ld): the
# feature only enables them, so every kernel is built with it.
LLVM_CFLAGS += -Xclang -target-feature -Xclang +xvortextcu
LLVM_CFLAGS += $(TFU_FEATURES)
LLVM_CFLAGS += $(LDST_WIDE_FEATURES)
# No errno from libm on the device: fmaf, sqrtf and the like compile inline
LLVM_CFLAGS += -fno-math-errno
LLVM_CFLAGS += -Xclang -target-feature -Xclang +zicond
# Uniform registers: the compiler keeps warp-uniform values in them.
XVORTEXU_CODEGEN ?= 1
ifneq (,$(filter -DVX_CFG_EXT_U_ENABLE, $(XCONFIGS)))
ifeq ($(XVORTEXU_CODEGEN),1)
LLVM_CFLAGS += -Xclang -target-feature -Xclang +xvortexu
endif
endif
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

# Compact registers: allocate the lowest free register first and rename the
# linked image densely, so a kernel's register count (and thus the warps that
# fit in a register file) reflects the registers it really uses.
VX_REG_COMPACT ?= 0
ifeq ($(VX_REG_COMPACT),1)
VX_CFLAGS += -mllvm -riscv-vortex-compact-regs
endif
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
ifeq ($(VX_REG_COMPACT),1)
	python3 $(VORTEX_HOME)/sw/kernel/scripts/vx_regpack.py $<
endif
	OBJCOPY=$(VX_CP) $(VORTEX_HOME)/sw/kernel/scripts/vxbin.py $< $@

# FORCE: the kernel library's own make rebuilds it when CONFIGS changed (its
# config stamp); a bare rule would link the first build's library forever.
$(VORTEX_KN_PATH)/lib$(KERNEL_LIB).a: FORCE
	$(MAKE) -C $(VORTEX_KN_PATH)

RUNTIME_ARGS = CONFIGS="$(CONFIGS)" $(if $(SIM_TOOL),SIM_TOOL=$(SIM_TOOL)) $(if $(DEBUG),DEBUG=$(DEBUG)) $(if $(PERF),PERF=$(PERF)) $(if $(SCOPE),SCOPE=$(SCOPE)) $(if $(SAIF),SAIF=$(SAIF))

# FORCE, not a bare rule: a rule with no prerequisites runs only when its target
# is missing, so once this library exists make never re-enters the sub-make that
# owns it and every test goes on linking whichever build happened to land first.
$(VORTEX_RT_LIB)/libvortex.so: FORCE
	$(RUNTIME_ARGS) $(MAKE) -C $(VORTEX_RT_SRC)/stub DESTDIR=$(VORTEX_RT_LIB)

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
	$(RUNTIME_ARGS) $(MAKE) -C $(VORTEX_RT_SRC)/stub HOST_ARCH=$(HOST_ARCH) DESTDIR=$(VORTEX_RT_LIB)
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
	$(RUNTIME_ARGS) $(MAKE) -C $(VORTEX_RT_SRC)/$* DESTDIR=$(VORTEX_RT_LIB)

run-simx: $(PROJECT) kernel.vxbin
	$(RUNTIME_ARGS) $(MAKE) -C $(VORTEX_RT_SRC)/simx DESTDIR=$(VORTEX_RT_LIB)
	LD_LIBRARY_PATH=$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=simx ./$(PROJECT) $(OPTS)

run-rtlsim: $(PROJECT) kernel.vxbin
	$(RUNTIME_ARGS) $(MAKE) -C $(VORTEX_RT_SRC)/rtlsim DESTDIR=$(VORTEX_RT_LIB)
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
	$(RUNTIME_ARGS) $(MAKE) -C $(VORTEX_RT_SRC)/firesim DESTDIR=$(VORTEX_RT_LIB) FIRESIM_CARD=$(FIRESIM_CARD) TARGET=$(TARGET)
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
	$(RUNTIME_ARGS) $(MAKE) -C $(VORTEX_RT_SRC)/foldsim DESTDIR=$(VORTEX_RT_LIB) TARGET=$(if $(filter hw,$(TARGET)),hw,avedsim)
ifeq ($(TARGET), hw)
ifeq ($(FOLDSIM_CARD_FLOW), aved)
	$(VORTEX_HOME)/ci/v80_preflight.sh
endif
	$(FOLDSIM_RUN_ENV) LD_LIBRARY_PATH=$(FOLDSIM_RUN_LIBS)$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=foldsim ./$(PROJECT) $(OPTS)
else
	LD_LIBRARY_PATH=$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=foldsim ./$(PROJECT) $(OPTS)
endif

run-opae: $(PROJECT) kernel.vxbin
	$(RUNTIME_ARGS) $(MAKE) -C $(VORTEX_RT_SRC)/opae DESTDIR=$(VORTEX_RT_LIB)
	SCOPE_JSON_PATH=$(VORTEX_RT_LIB)/scope.json OPAE_DRV_PATHS=$(OPAE_DRV_PATHS) LD_LIBRARY_PATH=$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=opae ./$(PROJECT) $(OPTS)

run-xrt: $(PROJECT) kernel.vxbin
	$(RUNTIME_ARGS) $(MAKE) -C $(VORTEX_RT_SRC)/xrt DESTDIR=$(VORTEX_RT_LIB)
ifeq ($(TARGET), hw)
	SCOPE_JSON_PATH=$(FPGA_BIN_DIR)/scope.json XRT_INI_PATH=$(VORTEX_RT_SRC)/xrt/xrt.ini EMCONFIG_PATH=$(FPGA_BIN_DIR) XRT_DEVICE_INDEX=$(XRT_DEVICE_INDEX) XCLBIN_PATH=$(FPGA_BIN_DIR)/vortex_afu.xclbin LD_LIBRARY_PATH=$(XILINX_XRT)/lib:$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=xrt ./$(PROJECT) $(OPTS)
else ifeq ($(TARGET), hw_emu)
	SCOPE_JSON_PATH=$(FPGA_BIN_DIR)/scope.json XCL_EMULATION_MODE=$(TARGET) XRT_INI_PATH=$(VORTEX_RT_SRC)/xrt/xrt.ini EMCONFIG_PATH=$(FPGA_BIN_DIR) XRT_DEVICE_INDEX=$(XRT_DEVICE_INDEX) XCLBIN_PATH=$(FPGA_BIN_DIR)/vortex_afu.xclbin LD_LIBRARY_PATH=$(XILINX_XRT)/lib:$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=xrt ./$(PROJECT) $(OPTS)
else
	SCOPE_JSON_PATH=$(VORTEX_RT_LIB)/scope.json LD_LIBRARY_PATH=$(XILINX_XRT)/lib:$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=xrt ./$(PROJECT) $(OPTS)
endif

run-aved: $(PROJECT) kernel.vxbin
	$(RUNTIME_ARGS) $(MAKE) -C $(VORTEX_RT_SRC)/aved DESTDIR=$(VORTEX_RT_LIB)
ifeq ($(filter hw sim, $(TARGET)),)
	SCOPE_JSON_PATH=$(VORTEX_RT_LIB)/scope.json LD_LIBRARY_PATH=$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=aved ./$(PROJECT) $(OPTS)
else
	SCOPE_JSON_PATH=$(FPGA_BIN_DIR)/scope.json VRT_DEVICE_BDF=$(VRT_DEVICE_BDF) VRT_VBIN_PATH=$(FPGA_BIN_DIR)/vortex_afu.vbin LD_LIBRARY_PATH=$(VRT_HOME)/lib:$(VORTEX_RT_LIB):$(LD_LIBRARY_PATH) VORTEX_DRIVER=aved ./$(PROJECT) $(OPTS)
endif

# kria: TARGET=hw runs on the Kria board through its kernel driver
# (/dev/vortex-kria0, or VORTEX_KRIA_DEV); any other TARGET, kriasim, simulates
# the Kria AFU in-process.
run-kria: $(PROJECT) kernel.vxbin
	$(RUNTIME_ARGS) $(MAKE) -C $(VORTEX_RT_SRC)/kria DESTDIR=$(VORTEX_RT_LIB) TARGET=$(if $(filter hw,$(TARGET)),hw,kriasim)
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
