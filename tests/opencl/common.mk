ROOT_DIR := $(realpath ../../..)

TARGET ?= opaesim

XRT_SYN_DIR ?= $(VORTEX_HOME)/hw/syn/xilinx/xrt
XRT_DEVICE_INDEX ?= 0

STARTUP_ADDR ?= 0x80000000

XCONFIGS := $(call vx_xconfigs,$(CONFIGS) -DVX_CFG_XLEN=$(XLEN))

ifneq (,$(filter -DVX_CFG_EXT_C_ENABLE, $(XCONFIGS)))
	C_EXT := c
else
	C_EXT :=
endif

ifeq ($(XLEN),64)
	VX_CFLAGS += -march=rv64ima$(C_EXT)_zdinx -mabi=lp64
	POCL_CC_FLAGS += POCL_VORTEX_XLEN=64
else
	VX_CFLAGS += -march=rv32ima$(C_EXT)_zfinx -mabi=ilp32
	POCL_CC_FLAGS += POCL_VORTEX_XLEN=32
endif

VORTEX_RT_SRC ?= $(ROOT_DIR)/sw/runtime
VORTEX_RT_LIB ?= $(VORTEX_RT_SRC)
VORTEX_KN_PATH ?= $(ROOT_DIR)/sw/kernel

# Apps whose CONFIGS differ from the caller's build into their own directories.
include $(VORTEX_HOME)/tests/config_dir.mk

POCL_PATH ?= $(TOOLDIR)/pocl

LLVM_POCL ?= $(TOOLDIR)/llvm-vortex

# OpenCL ICD loader: PoCL is built ICD-only, so host programs link the system
# ocl-icd loader (-lOpenCL) which discovers the Vortex platform via the vendor
# .icd shipped in the PoCL install. OCL_ICD_LIB_DIR pins the ocl-icd loader so a
# coexisting vendor loader (e.g. CUDA's libOpenCL) is not picked up at runtime.
OCL_ICD_VENDORS ?= $(POCL_PATH)/etc/OpenCL/vendors
OCL_ICD_LIB_DIR ?= /usr/lib/x86_64-linux-gnu

VX_LIBS += -L$(LIBC_PATH)/lib -lm -lc

VX_LIBS += $(LIBCRT_PATH)/lib/baremetal/libclang_rt.builtins-riscv$(XLEN).a
#VX_LIBS += -lgcc

VX_CFLAGS  += --target=riscv$(XLEN)-unknown-elf
VX_CFLAGS  += -O3 -mcmodel=medany --sysroot=$(RISCV_SYSROOT) --gcc-toolchain=$(RISCV_TOOLCHAIN_PATH)
VX_CFLAGS  += -fno-rtti -fno-exceptions -nostartfiles -nostdlib -fdata-sections -ffunction-sections
VX_CFLAGS  += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(VORTEX_HOME)/sw/kernel/include -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN) -DNDEBUG $(CONFIGS) -D__VORTEX__
VX_CFLAGS  += -Xclang -target-feature -Xclang +xvortex
# No errno from libm on the device: fmaf, sqrtf and the like compile inline
VX_CFLAGS  += -fno-math-errno
VX_CFLAGS  += -Xclang -target-feature -Xclang +zicond
VX_LDFLAGS += -fuse-ld=lld
VX_CFLAGS  += -mllvm -disable-loop-idiom-all	# disable memset/memcpy loop replacement
VX_CFLAGS  += -Wall -Wextra -Wfatal-errors -Werror
VX_LDFLAGS += -Wl,-z,norelro
#VX_CFLAGS += -mllvm -vortex-branch-divergence=0
#VX_CFLAGS += -mllvm -debug -mllvm -print-after-all

VX_LDFLAGS += -Wl,-Bstatic,--gc-sections,-T$(VORTEX_HOME)/sw/kernel/scripts/link$(XLEN).ld,--defsym=STARTUP_ADDR=$(STARTUP_ADDR) $(VORTEX_KN_PATH)/libvortex2.a $(VX_LIBS)

VX_BINTOOL += OBJCOPY=$(LLVM_PATH)/bin/llvm-objcopy $(VORTEX_HOME)/sw/kernel/scripts/vxbin.py

CXXFLAGS += -std=c++17 -Wall -Wextra -Wfatal-errors -Werror
CXXFLAGS += -pthread
CXXFLAGS += -I$(POCL_PATH)/include
# The tests are written against the OpenCL 1.2 host API.
CXXFLAGS += -DCL_TARGET_OPENCL_VERSION=120
CXXFLAGS += $(CONFIGS)

POCL_CC_FLAGS += LLVM_PREFIX=$(LLVM_PATH) POCL_VORTEX_BINTOOL="$(VX_BINTOOL)" POCL_VORTEX_CFLAGS="$(VX_CFLAGS)" POCL_VORTEX_LDFLAGS="$(VX_LDFLAGS)"

# Debugging
ifdef DEBUG
	CXXFLAGS += -g -O0
	POCL_CC_FLAGS += POCL_DEBUG=all
else
	CXXFLAGS += -O2 -DNDEBUG
endif

LDFLAGS += -Wl,-rpath,$(LLVM_PATH)/lib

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

OBJS := $(addsuffix .o, $(notdir $(SRCS)))

all: $(PROJECT)

%.cc.o: $(SRC_DIR)/%.cc
	$(CXX) $(CXXFLAGS) -c $< -o $@

%.cpp.o: $(SRC_DIR)/%.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Host C sources share the C++ flags except the language standard.
%.c.o: $(SRC_DIR)/%.c
	$(CC) $(filter-out -std=c++%,$(CXXFLAGS)) -c $< -o $@

# FORCE: the kernel library's own make rebuilds it when CONFIGS changed (its
# config stamp); a bare rule would link the first build's library forever.
# Only the library linked here: its sibling and the disassemblies are not
# rebuilt on every CONFIGS change.
$(VORTEX_KN_PATH)/libvortex.a: FORCE
	$(VX_KN_LOCK) $(MAKE) -C $(VORTEX_KN_PATH) $(VX_KN_ARGS) $(notdir $@)

RUNTIME_ARGS = CONFIGS="$(CONFIGS)" $(if $(SIM_TOOL),SIM_TOOL=$(SIM_TOOL)) $(if $(DEBUG),DEBUG=$(DEBUG)) $(if $(PERF),PERF=$(PERF)) $(if $(SCOPE),SCOPE=$(SCOPE))

# FORCE, not a bare rule: a rule with no prerequisites runs only when its target
# is missing, so once this library exists make never re-enters the sub-make that
# owns it and every test goes on linking whichever build happened to land first.
$(VORTEX_RT_LIB)/libvortex.so: FORCE
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/stub DESTDIR=$(VORTEX_RT_LIB)

$(PROJECT): $(OBJS) $(VORTEX_KN_PATH)/libvortex.a $(VORTEX_RT_LIB)/libvortex.so
	$(CXX) $(CXXFLAGS) $(OBJS) $(LDFLAGS) -L$(VORTEX_RT_LIB) -lvortex -L$(OCL_ICD_LIB_DIR) -lOpenCL -o $@

$(PROJECT).host: $(OBJS)
	$(CXX) $(CXXFLAGS) $(OBJS) $(LDFLAGS) -lOpenCL -o $@

run-gpu: $(PROJECT).host $(KERNEL_SRCS)
	./$(PROJECT).host $(OPTS)

# The runtime for one driver, built with the CONFIGS this app resolved, so a
# caller that builds ahead of the run builds the model the run will use.
runtime-%:
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/$* DESTDIR=$(VORTEX_RT_LIB)

# POST_RUN, if a test sets it, runs after a passing run-simx.
run-simx: $(PROJECT) $(KERNEL_SRCS)
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/simx DESTDIR=$(VORTEX_RT_LIB)
	LD_LIBRARY_PATH=$(OCL_ICD_LIB_DIR):$(POCL_PATH)/lib:$(VORTEX_RT_LIB):$(LLVM_PATH)/lib:$(LD_LIBRARY_PATH) $(POCL_CC_FLAGS) OCL_ICD_VENDORS=$(OCL_ICD_VENDORS) VORTEX_DRIVER=simx ./$(PROJECT) $(OPTS)
	$(POST_RUN)

run-rtlsim: $(PROJECT) $(KERNEL_SRCS)
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/rtlsim DESTDIR=$(VORTEX_RT_LIB)
	LD_LIBRARY_PATH=$(OCL_ICD_LIB_DIR):$(POCL_PATH)/lib:$(VORTEX_RT_LIB):$(LLVM_PATH)/lib:$(LD_LIBRARY_PATH) $(POCL_CC_FLAGS) OCL_ICD_VENDORS=$(OCL_ICD_VENDORS) VORTEX_DRIVER=rtlsim ./$(PROJECT) $(OPTS)

run-opae: $(PROJECT) $(KERNEL_SRCS)
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/opae DESTDIR=$(VORTEX_RT_LIB)
	SCOPE_JSON_PATH=$(VORTEX_RT_LIB)/scope.json OPAE_DRV_PATHS=$(OPAE_DRV_PATHS) LD_LIBRARY_PATH=$(OCL_ICD_LIB_DIR):$(POCL_PATH)/lib:$(VORTEX_RT_LIB):$(LLVM_PATH)/lib:$(LD_LIBRARY_PATH) $(POCL_CC_FLAGS) OCL_ICD_VENDORS=$(OCL_ICD_VENDORS) VORTEX_DRIVER=opae ./$(PROJECT) $(OPTS)

run-xrt: $(PROJECT) $(KERNEL_SRCS)
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/xrt DESTDIR=$(VORTEX_RT_LIB)
ifeq ($(TARGET), hw)
	SCOPE_JSON_PATH=$(FPGA_BIN_DIR)/scope.json XRT_INI_PATH=$(VORTEX_RT_SRC)/xrt/xrt.ini EMCONFIG_PATH=$(FPGA_BIN_DIR) XRT_DEVICE_INDEX=$(XRT_DEVICE_INDEX) XCLBIN_PATH=$(FPGA_BIN_DIR)/vortex_afu.xclbin LD_LIBRARY_PATH=$(XILINX_XRT)/lib:$(OCL_ICD_LIB_DIR):$(POCL_PATH)/lib:$(VORTEX_RT_LIB):$(LLVM_PATH)/lib:$(LD_LIBRARY_PATH) $(POCL_CC_FLAGS) OCL_ICD_VENDORS=$(OCL_ICD_VENDORS) VORTEX_DRIVER=xrt ./$(PROJECT) $(OPTS)
else ifeq ($(TARGET), hw_emu)
	SCOPE_JSON_PATH=$(FPGA_BIN_DIR)/scope.json XCL_EMULATION_MODE=$(TARGET) XRT_INI_PATH=$(VORTEX_RT_SRC)/xrt/xrt.ini EMCONFIG_PATH=$(FPGA_BIN_DIR) XRT_DEVICE_INDEX=$(XRT_DEVICE_INDEX) XCLBIN_PATH=$(FPGA_BIN_DIR)/vortex_afu.xclbin LD_LIBRARY_PATH=$(XILINX_XRT)/lib:$(OCL_ICD_LIB_DIR):$(POCL_PATH)/lib:$(VORTEX_RT_LIB):$(LLVM_PATH)/lib:$(LD_LIBRARY_PATH) $(POCL_CC_FLAGS) OCL_ICD_VENDORS=$(OCL_ICD_VENDORS) VORTEX_DRIVER=xrt ./$(PROJECT) $(OPTS)
else
	SCOPE_JSON_PATH=$(VORTEX_RT_LIB)/scope.json LD_LIBRARY_PATH=$(XILINX_XRT)/lib:$(OCL_ICD_LIB_DIR):$(POCL_PATH)/lib:$(VORTEX_RT_LIB):$(LLVM_PATH)/lib:$(LD_LIBRARY_PATH) $(POCL_CC_FLAGS) OCL_ICD_VENDORS=$(OCL_ICD_VENDORS) VORTEX_DRIVER=xrt ./$(PROJECT) $(OPTS)
endif

# FireSim takes the same targets as the card's native driver; the card and its
# variables are decided in sw/runtime/firesim/card.mk (convention established
# in tests/regression/common.mk).
ifneq ($(filter run-firesim,$(MAKECMDGOALS)),)
ifeq ($(origin TARGET),file)
override TARGET :=
endif
include $(VORTEX_HOME)/sw/runtime/firesim/card.mk
endif

run-firesim: $(PROJECT) $(KERNEL_SRCS)
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/firesim DESTDIR=$(VORTEX_RT_LIB) FIRESIM_CARD=$(FIRESIM_CARD) TARGET=$(TARGET)
ifneq ($(filter $(TARGET),xrtsim avedsim),)
	LD_LIBRARY_PATH=$(OCL_ICD_LIB_DIR):$(POCL_PATH)/lib:$(VORTEX_RT_LIB):$(LLVM_PATH)/lib:$(LD_LIBRARY_PATH) $(POCL_CC_FLAGS) OCL_ICD_VENDORS=$(OCL_ICD_VENDORS) VORTEX_DRIVER=firesim ./$(PROJECT) $(OPTS)
else ifeq ($(FIRESIM_PLATFORM), aved)
ifeq ($(TARGET), hw)
	$(VORTEX_HOME)/ci/v80_preflight.sh
endif
	VRT_DEVICE_BDF=$(VRT_DEVICE_BDF) VRT_VBIN_PATH=$(FPGA_BIN_DIR)/firesim.vbin LD_LIBRARY_PATH=$(OCL_ICD_LIB_DIR):$(POCL_PATH)/lib:$(VORTEX_RT_LIB):$(LLVM_PATH)/lib:$(LD_LIBRARY_PATH) $(POCL_CC_FLAGS) OCL_ICD_VENDORS=$(OCL_ICD_VENDORS) VORTEX_DRIVER=firesim ./$(PROJECT) $(OPTS)
else ifeq ($(TARGET), hw)
	XCLBIN_PATH=$(FPGA_BIN_DIR)/firesim.xclbin LD_LIBRARY_PATH=$(XILINX_XRT)/lib:$(OCL_ICD_LIB_DIR):$(POCL_PATH)/lib:$(VORTEX_RT_LIB):$(LLVM_PATH)/lib:$(LD_LIBRARY_PATH) $(POCL_CC_FLAGS) OCL_ICD_VENDORS=$(OCL_ICD_VENDORS) VORTEX_DRIVER=firesim ./$(PROJECT) $(OPTS)
else
	XCL_EMULATION_MODE=$(TARGET) XRT_INI_PATH=$(VORTEX_RT_SRC)/firesim/xrt.ini EMCONFIG_PATH=$(FPGA_BIN_DIR) XCLBIN_PATH=$(FPGA_BIN_DIR)/firesim.xclbin LD_LIBRARY_PATH=$(XILINX_XRT)/lib:$(OCL_ICD_LIB_DIR):$(POCL_PATH)/lib:$(VORTEX_RT_LIB):$(LLVM_PATH)/lib:$(LD_LIBRARY_PATH) $(POCL_CC_FLAGS) OCL_ICD_VENDORS=$(OCL_ICD_VENDORS) VORTEX_DRIVER=firesim ./$(PROJECT) $(OPTS)
endif

# foldsim: TARGET=hw runs FPGA_BIN_DIR's image (hw/syn/foldsim) on its card: foldsim.vbin
# on the V80, foldsim.xclbin on an XRT card (sw/runtime/foldsim/card.mk); any
# other TARGET, avedsim, simulates the same kernel in-process (convention
# established in tests/regression/common.mk).
# The card of TARGET=hw (FOLDSIM_CARD, FOLDSIM_RUN_ENV), as the runtime decides it.
ifneq ($(filter run-foldsim,$(MAKECMDGOALS)),)
include $(VORTEX_HOME)/sw/runtime/foldsim/card.mk
endif

run-foldsim: $(PROJECT) $(KERNEL_SRCS)
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/foldsim DESTDIR=$(VORTEX_RT_LIB) TARGET=$(if $(filter hw,$(TARGET)),hw,avedsim)
ifeq ($(TARGET), hw)
ifeq ($(FOLDSIM_CARD_FLOW), aved)
	$(VORTEX_HOME)/ci/v80_preflight.sh
endif
	$(FOLDSIM_RUN_ENV) LD_LIBRARY_PATH=$(FOLDSIM_RUN_LIBS)$(OCL_ICD_LIB_DIR):$(POCL_PATH)/lib:$(VORTEX_RT_LIB):$(LLVM_PATH)/lib:$(LD_LIBRARY_PATH) $(POCL_CC_FLAGS) OCL_ICD_VENDORS=$(OCL_ICD_VENDORS) VORTEX_DRIVER=foldsim ./$(PROJECT) $(OPTS)
else
	LD_LIBRARY_PATH=$(OCL_ICD_LIB_DIR):$(POCL_PATH)/lib:$(VORTEX_RT_LIB):$(LLVM_PATH)/lib:$(LD_LIBRARY_PATH) $(POCL_CC_FLAGS) OCL_ICD_VENDORS=$(OCL_ICD_VENDORS) VORTEX_DRIVER=foldsim ./$(PROJECT) $(OPTS)
endif

# kria: TARGET=hw runs on the Kria board through its kernel driver
# (/dev/vortex-kria0, or VORTEX_KRIA_DEV); any other TARGET, kriasim, simulates
# the Kria AFU in-process (convention established in tests/regression/common.mk).
run-kria: $(PROJECT) $(KERNEL_SRCS)
	$(RUNTIME_ARGS) $(VX_RT_LOCK) $(MAKE) -C $(VORTEX_RT_SRC)/kria DESTDIR=$(VORTEX_RT_LIB) TARGET=$(if $(filter hw,$(TARGET)),hw,kriasim)
ifeq ($(TARGET), hw)
	SCOPE_JSON_PATH=$(FPGA_BIN_DIR)/scope.json LD_LIBRARY_PATH=$(OCL_ICD_LIB_DIR):$(POCL_PATH)/lib:$(VORTEX_RT_LIB):$(LLVM_PATH)/lib:$(LD_LIBRARY_PATH) $(POCL_CC_FLAGS) OCL_ICD_VENDORS=$(OCL_ICD_VENDORS) VORTEX_DRIVER=kria ./$(PROJECT) $(OPTS)
else
	SCOPE_JSON_PATH=$(VORTEX_RT_LIB)/scope.json LD_LIBRARY_PATH=$(OCL_ICD_LIB_DIR):$(POCL_PATH)/lib:$(VORTEX_RT_LIB):$(LLVM_PATH)/lib:$(LD_LIBRARY_PATH) $(POCL_CC_FLAGS) OCL_ICD_VENDORS=$(OCL_ICD_VENDORS) VORTEX_DRIVER=kria ./$(PROJECT) $(OPTS)
endif

.depend: $(SRCS)
	$(CXX) $(CXXFLAGS) -MM $^ > .depend;

clean-kernel:
	rm -rf *.dump *.ll

clean-host:
	rm -rf $(PROJECT) $(PROJECT).host *.o *.log .depend

clean: clean-kernel clean-host

ifneq ($(MAKECMDGOALS),clean)
    -include .depend
endif

FORCE:
