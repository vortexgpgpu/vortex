ROOT_DIR := $(realpath ../../../..)
include $(ROOT_DIR)/config.mk
# exports CIRCT_VERILOG, the preprocessor gen_sources.sh resolves from the
# environment rather than PATH
include $(VORTEX_HOME)/hw/syn/common.mk

ifneq ($(findstring Makefile, $(MAKEFILE_LIST)), Makefile)
help:
	$(ECHO) "Makefile Usage:"
	$(ECHO) "  make all PLATFORM=kv260 TARGET=hw [PREFIX=..] [CONFIGS=..]"
	$(ECHO) "      Build the Kria platform (PS + Vortex AFU) to a bitstream and"
	$(ECHO) "      package it as a Kria app in <PREFIX>_<PLATFORM>_<TARGET>/bin."
	$(ECHO) "  make validate"
	$(ECHO) "      Build and validate the block design only."
	$(ECHO) "  make clean"
	$(ECHO) "      Remove the build directory."
endif

TARGET ?= hw
PLATFORM ?= kv260

PREFIX ?= build$(XLEN)

# The device-tree fragment that describes the AFU to Linux (registers,
# interrupt, IOMMU stream IDs); the driver owns it.
AFU_DTSI ?= $(VORTEX_HOME)/sw/driver/kria/vortex-kria-overlay.dtsi

# Kria app descriptor: a flat (non-DFX) shell with one slot.
SHELL_TYPE ?= XRT_FLAT

SRC_DIR := $(VORTEX_HOME)/hw/syn/xilinx/kria
AFU_DIR := $(VORTEX_HOME)/hw/rtl/afu/kria

BUILD_DIR := $(PREFIX)_$(PLATFORM)_$(TARGET)
BIN_DIR := $(BUILD_DIR)/bin
IP_DIR := $(BUILD_DIR)/ip

# The AFU in simulation is sim/kriasim, not a target of this flow.
ifneq ($(TARGET), hw)
$(error TARGET must be hw (got '$(TARGET)'); simulate the Kria AFU with sim/kriasim)
endif

# Card facts, ahead of the shared configuration so that it resolves the
# card's CONFIGS (display, memory geometry) with everything else.
PLATFORM_GEN_ARGS := --flow=kria --card=$(PLATFORM)
include $(VORTEX_HOME)/hw/syn/xilinx/platform.mk

.DEFAULT_GOAL := all
include $(VORTEX_HOME)/hw/syn/xilinx/common.mk

RTL_INCLUDE += -I$(RTL_DIR)/display

ifdef DEBUG
	CFLAGS += -DVX_DBG_DEBUG_LEVEL=$(DEBUG) $(DBG_TRACE_FLAGS)
else
	CFLAGS += -DNDEBUG
endif

CFLAGS += $(COMPILE_CFLAGS)

# One AXI memory master per GPU memory port. The kernel top must declare its
# ports literally, so resolve the count from the elaborated configuration.
AFU_MEM_PORTS := $(shell $(SCRIPT_DIR)/afu_mem_ports.sh -c $(BUILD_DIR)/.afu_mem_ports $(VERILATOR_PATH)/bin/verilator $(filter-out -J%,$(XML_CFLAGS)))
ifeq ($(AFU_MEM_PORTS),)
$(error cannot resolve the AFU memory port count for this configuration)
endif
CFLAGS += -DAFU_MEM_PORTS=$(AFU_MEM_PORTS)

# The PS has two HP ports for device memory; HP2 carries scanout and HP3 is
# shared with the FPD DMA.
ifeq ($(filter 1 2,$(AFU_MEM_PORTS)),)
$(error the Kria platform binds 1 or 2 device-memory masters to HP0/HP1, not AFU_MEM_PORTS=$(AFU_MEM_PORTS))
endif

# The Vortex AFU in the platform's block design (kria_platform.tcl): host
# memory on the coherent HPC0, scanout on HP2, device memory on HP0/HP1; the
# CP's and the display's interrupts; the DisplayPort live video.
AFU_MASTERS := m_axi_host:HPC0 m_axi_disp:HP2 m_axi_mem_0:HP0 $(if $(filter 2,$(AFU_MEM_PORTS)),m_axi_mem_1:HP1)

KRIA_ENV := TOOL_DIR=$(SCRIPT_DIR) KRIA_PART=$(PLATFORM_PART) KRIA_BOARD=$(PLATFORM_BOARD) \
	KRIA_BOARD_CONNECTIONS="$(PLATFORM_BOARD_CONNECTIONS)" KERNEL_FREQ=$(KERNEL_FREQ) \
	AFU_MODULE=vortex_afu AFU_CTRL=s_axi_ctrl AFU_MASTERS="$(AFU_MASTERS)" \
	AFU_IRQS="interrupt disp_interrupt" AFU_VIDEO=1 APP_NAME=vortex_afu JOBS=$(JOBS) \
	$(if $(IMPL_STRATEGY),IMPL_STRATEGY=$(IMPL_STRATEGY)) \
	$(if $(IMPL_MAX_THREADS),IMPL_MAX_THREADS=$(IMPL_MAX_THREADS))

XSA := $(BUILD_DIR)/vortex_afu.xsa
APP_FILES := $(BIN_DIR)/vortex_afu.bit.bin $(BIN_DIR)/vortex_afu.dtbo $(BIN_DIR)/shell.json

.PHONY: all clean ip validate gen-xsa package

all: $(BIN_DIR)/.packaged $(SCOPE_JSON)

ip: $(IP_DIR)/.done
$(IP_DIR)/.done:
	$(RMDIR) $(IP_DIR)
	mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR); $(VIVADO) -mode batch -nojournal -log ip_gen.log -source $(SCRIPT_DIR)/xilinx_ip_gen.tcl -tclargs ip $(PLATFORM_PART)
	touch $@

validate: $(BUILD_DIR)/sources.txt $(IP_DIR)/.done
	cd $(BUILD_DIR); $(KRIA_ENV) $(VIVADO) -mode batch -nojournal -log validate.log -source $(SRC_DIR)/kria_platform.tcl -tclargs validate sources.txt ip

gen-xsa: $(XSA)
$(XSA): $(BUILD_DIR)/sources.txt $(IP_DIR)/.done
	cd $(BUILD_DIR); $(KRIA_ENV) $(VIVADO) -mode batch -nojournal -log vivado.log -source $(SRC_DIR)/kria_platform.tcl -tclargs impl sources.txt ip

# The Kria app: the bitstream in the FPGA manager's format, the device-tree
# overlay that loads it and describes the PL to Linux, and the app descriptor.
package: $(BIN_DIR)/.packaged
$(BIN_DIR)/.packaged: $(XSA) $(AFU_DTSI)
	mkdir -p $(BIN_DIR)
	$(SRC_DIR)/package_app.sh --xsa $(XSA) --app vortex_afu --out $(BIN_DIR) \
		--afu-dtsi $(AFU_DTSI) --shell-type $(SHELL_TYPE) --work $(BUILD_DIR)/package
	cp $(XSA) $(BUILD_DIR)/vortex_afu.bit $(BIN_DIR)
	cp $(BUILD_DIR)/reports/*.rpt $(BUILD_DIR)/reports/address_map.txt $(BIN_DIR)
	touch $@

clean:
	$(RMDIR) $(BUILD_DIR)
