ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# The probes name windows up to 7 (x255), so the test needs 256 registers:
# it defaults to 256, and kernel.cpp stops the build at fewer.
CONFIGS := $(if $(findstring -DVX_CFG_NUM_RV_REGS=,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_NUM_RV_REGS=256)

# A register file given fewer rows than one 256-register set
# (-DVX_CFG_GPR_ROWS below 256, as in a dynamic-warp configuration sized for
# fewer registers) cannot hold a warp of this test, and the simulators reject
# that configuration: the test does not run there, and says so with a failing
# status (a test that did not run is not a pass).
GPR_ROWS_CFG := $(patsubst -DVX_CFG_GPR_ROWS=%,%,$(filter -DVX_CFG_GPR_ROWS=%,$(CONFIGS)))
RWIN_SKIP := $(if $(GPR_ROWS_CFG),$(shell test $(lastword $(GPR_ROWS_CFG)) -lt 256 && echo 1))

PROJECT := rwin

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

VX_HDRS := $(SRC_DIR)/common.h

OPTS ?= -n2

KERNEL_LIB := vortex2

# The kernel keeps values in x200 and x225 across asm statements, out of the
# compiler's sight; compiled code stays in window 0 so it cannot overwrite them.
# override: a KERNEL_MAX_REGS from the command line or a parent make must
# not lift it.
override KERNEL_MAX_REGS := 32

ifeq ($(RWIN_SKIP),1)
.PHONY: all clean run-simx run-rtlsim run-opae run-xrt run-firesim run-foldsim run-aved run-kria
all run-simx run-rtlsim run-opae run-xrt run-firesim run-foldsim run-aved run-kria:
	@echo "NOT RUN: $(PROJECT): VX_CFG_GPR_ROWS=$(lastword $(GPR_ROWS_CFG)) holds no 256-register set"; exit 1
clean:
	rm -rf $(PROJECT) *.o *.elf *.vxbin *.dump .depend
else
include ../common.mk
endif
