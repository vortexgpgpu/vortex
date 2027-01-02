ROOT_DIR := $(realpath ../../..)

TARGET ?= opaesim

# OpenMPI one-sided (RMA / MPI_Win_*) component. The apt OpenMPI 4.1.2 on the
# ubuntu-22.04 CI image defaults to an osc component that fails MPI_Win_create
# in this single-node setup (mpi_put_dotproduct's window test aborts with
# MPI_ERR_WIN). pt2pt is the portable single-node one-sided component and works
# on both the apt and the source-built OpenMPI; export so every run recipe
# (which launches the MPI program directly) inherits it. Overridable.
OMPI_MCA_osc ?= pt2pt
export OMPI_MCA_osc

XRT_SYN_DIR ?= $(VORTEX_HOME)/hw/syn/xilinx/xrt
XRT_DEVICE_INDEX ?= 0

VORTEX_RT_SRC ?= $(ROOT_DIR)/sw/runtime
VORTEX_RT_LIB ?= $(VORTEX_RT_SRC)
VORTEX_KN_PATH ?= $(ROOT_DIR)/sw/kernel

# Apps whose CONFIGS differ from the caller's build into their own directories.
include $(VORTEX_HOME)/tests/config_dir.mk

KERNEL_LIB ?= vortex

XCONFIGS := $(call vx_xconfigs,$(CONFIGS) -DVX_CFG_XLEN=$(XLEN))

ifneq (,$(filter -DVX_CFG_EXT_C_ENABLE, $(XCONFIGS)))
	C_EXT := c
else
	C_EXT :=
endif

ifeq ($(XLEN),64)
	VX_CFLAGS += -march=rv64ima$(C_EXT)_zdinx -mabi=lp64
	STARTUP_ADDR ?= 0x180000000
else
	VX_CFLAGS += -march=rv32ima$(C_EXT)_zfinx -mabi=ilp32
	STARTUP_ADDR ?= 0x80000000
endif

# Kernels are compiled for the device's registers per thread
# (VX_CFG_NUM_RV_REGS): the compiler allocates up to that many through the
# register windows and records the count in the image, which the loader checks
# against the device. The flag is in the config stamp, so a new count rebuilds
# the kernel. The libraries a kernel links (libc, libcrt, the kernel library)
# stay in x0-x31 and window 0 and serve every count.
NUM_RV_REGS := $(patsubst -DVX_CFG_NUM_RV_REGS=%,%,$(filter -DVX_CFG_NUM_RV_REGS=%,$(XCONFIGS)))
LLVM_CFLAGS += -mllvm -riscv-vortex-max-regs=$(NUM_RV_REGS)
LLVM_CFLAGS += --target=riscv$(XLEN)-unknown-elf
LLVM_CFLAGS += --sysroot=$(RISCV_SYSROOT)
LLVM_CFLAGS += --gcc-toolchain=$(RISCV_TOOLCHAIN_PATH)
LLVM_CFLAGS += -Xclang -target-feature -Xclang +xvortex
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

# HOST_ARCH selects the host-side compiler for the test binary.
# Non-native values (aarch64, armhf) produce a suffixed binary linked
# against a cross-compiled runtime stub. The .vxbin always builds with
# the RISC-V toolchain regardless.
#
# Cross-compiled ELFs use the default dynamic linker (PT_INTERP) so that
# gem5's setInterpDir() can prepend a sysroot to the interpreter lookup.
HOST_ARCH ?= x86_64
ifeq ($(HOST_ARCH),x86_64)
    PROJECT_SUFFIX :=
    RT_LIB_DIR := $(VORTEX_RT_LIB)
else ifeq ($(HOST_ARCH),aarch64)
    CXX := aarch64-linux-gnu-g++
    PROJECT_SUFFIX := -aarch64
    RT_LIB_DIR := $(VORTEX_RT_LIB)/aarch64
else ifeq ($(HOST_ARCH),armhf)
    CXX := arm-linux-gnueabihf-g++
    PROJECT_SUFFIX := -armhf
    RT_LIB_DIR := $(VORTEX_RT_LIB)/armhf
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

# Binary name, suffixed by HOST_ARCH for non-native builds.
APP := $(PROJECT)$(PROJECT_SUFFIX)

all: $(APP) kernel.vxbin kernel.dump

# Force rebuild when CONFIGS change; PID-suffixed tmp tolerates concurrent invocations.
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

RUNTIME_ARGS = CONFIGS="$(CONFIGS)" $(if $(SIM_TOOL),SIM_TOOL=$(SIM_TOOL)) $(if $(DEBUG),DEBUG=$(DEBUG)) $(if $(PERF),PERF=$(PERF)) $(if $(SCOPE),SCOPE=$(SCOPE))

# FORCE, not a bare rule: a rule with no prerequisites runs only when its target
# is missing, so once this library exists make never re-enters the sub-make that
# owns it and every test goes on linking whichever build happened to land first.
$(VORTEX_RT_LIB)/libvortex.so: FORCE
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/stub DESTDIR=$(VORTEX_RT_LIB)

ifneq ($(filter %.S,$(VX_SRCS)),)
kernel.elf: $(VX_SRCS) $(VORTEX_KN_PATH)/lib$(KERNEL_LIB).a $(CONFIG_STAMP)
	$(VX_CXX) $(VX_CFLAGS) $(filter-out $(CONFIG_STAMP),$^) $(VX_LDFLAGS) -o $@
else
vx_start.o: $(VX_SRCS) $(VORTEX_KN_PATH)/lib$(KERNEL_LIB).a $(CONFIG_STAMP)
	$(VX_CXX) $(VX_CFLAGS) -c $(VX_SRCS)
	$(VX_CXX) $(VX_CFLAGS) -DNEED_GP -DNEED_TLS -DNEED_INITFINI $(VX_KMU_FLAG) -c $(VX_STARTUP_SRC) -o $@
	$(VX_CXX) $(VX_CFLAGS) $@ $(VX_APP_OBJS) $(VX_LDFLAGS) -o $@.elf
	$(VX_CXX) $(VX_CFLAGS) $$($(KERNEL_STARTUP) $(VX_DP) $@.elf) $(VX_KMU_FLAG) -c $(VX_STARTUP_SRC) -o $@ && rm -f $@.elf

kernel.elf: vx_start.o $(VX_SRCS) $(VORTEX_KN_PATH)/lib$(KERNEL_LIB).a $(CONFIG_STAMP)
	$(VX_CXX) $(VX_CFLAGS) vx_start.o $(VX_APP_OBJS) $(VX_LDFLAGS) -o $@
endif

$(APP): $(SRCS) $(RT_LIB_DIR)/libvortex.so $(CONFIG_STAMP)
	$(CXX) $(CXXFLAGS) $(filter-out $(CONFIG_STAMP),$^) $(LDFLAGS) -o $@

# Build the cross-compiled runtime stub for non-native HOST_ARCH.
ifneq ($(HOST_ARCH),x86_64)
$(RT_LIB_DIR)/libvortex.so:
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/stub HOST_ARCH=$(HOST_ARCH) DESTDIR=$(VORTEX_RT_LIB)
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
