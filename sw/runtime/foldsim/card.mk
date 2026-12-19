# Which card a foldsim run is for, decided the same way wherever it is asked --
# the runtime build, run-foldsim -- from what the caller already has: TARGET
# and, for TARGET=hw, FPGA_BIN_DIR:
#
#   TARGET=hw           the card hw/syn/foldsim recorded beside the image
#                       ($(FPGA_BIN_DIR)/foldsim.card), else the V80
#   TARGET=avedsim      no card: the kernel in-process (also when the caller
#                       sets no TARGET)
#
# Any other TARGET the caller sets is an error, so a run never silently
# simulates something other than what was asked for.
#
# FOLDSIM_CARD overrides the card. Sets FOLDSIM_CARD and FOLDSIM_CARD_FLOW (the
# card's flow, hw/syn/xilinx/platforms/<card>.toml: aved, xrt or kria), and
# FOLDSIM_RUN_ENV, the environment a run of the card's image takes (its image
# under FPGA_BIN_DIR, named the way the card's native runtime names it), and
# FOLDSIM_RUN_LIBS, the libraries it adds to LD_LIBRARY_PATH.

# A TARGET from the command line or the environment; the test makefiles' own
# default (TARGET ?= opaesim, for their OPAE runs) is not the caller's.
ifneq ($(filter-out file undefined default,$(origin TARGET)),)
ifeq ($(filter hw avedsim,$(TARGET)),)
$(error foldsim: TARGET=$(TARGET) is not a Foldsim target (hw, avedsim))
endif
endif

ifeq ($(TARGET),hw)
FOLDSIM_CARD ?= $(or $(shell cat $(FPGA_BIN_DIR)/foldsim.card 2>/dev/null),v80)
FOLDSIM_CARD_FLOW := $(shell python3 -c "import sys; sys.path.insert(0, '$(VORTEX_HOME)/hw/scripts'); import gen_platform as g; \
	print(g.resolve(g.load_all(g.PLATFORM_DIR), '', '', '', '', '$(FOLDSIM_CARD)').flow)" 2>/dev/null)
ifeq ($(FOLDSIM_CARD_FLOW),aved)
FOLDSIM_RUN_ENV := VRT_DEVICE_BDF=$(VRT_DEVICE_BDF) VRT_VBIN_PATH=$(FPGA_BIN_DIR)/foldsim.vbin
FOLDSIM_RUN_LIBS :=
else ifeq ($(FOLDSIM_CARD_FLOW),xrt)
FOLDSIM_RUN_ENV := XRT_DEVICE_INDEX=$(XRT_DEVICE_INDEX) XCLBIN_PATH=$(FPGA_BIN_DIR)/foldsim.xclbin
FOLDSIM_RUN_LIBS := $(XILINX_XRT)/lib:
else ifeq ($(FOLDSIM_CARD_FLOW),kria)
# The SoM runs the program itself (HOST_ARCH=aarch64) after its app is loaded
# (docs/kria_setup.md); VORTEX_KRIA_DEV names its device, /dev/vortex-kria0 by default.
FOLDSIM_RUN_ENV := $(if $(VORTEX_KRIA_DEV),VORTEX_KRIA_DEV=$(VORTEX_KRIA_DEV))
FOLDSIM_RUN_LIBS :=
else
$(error FOLDSIM_CARD=$(FOLDSIM_CARD): not a card foldsim runs on (its flow: '$(FOLDSIM_CARD_FLOW)'))
endif
endif
