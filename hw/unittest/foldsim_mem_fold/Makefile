ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# The folded memory ports against their reference (tb_fold.sv through run.sh):
# a threaded-endpoint snapshot of PORTS ports from the Foldsim flow
# (portfold_gen.sh, on CIRCT and foldsim-opt), then every stimulus mode and
# per-bank refresh, with the record streams driven directly and then through
# foldsim_mem_xrsp and foldsim_mem_ser as a simulator's per-port channels.
# PORTS 4 (the default) or 32 (the image's).
PORTS ?= 4

CIRCT_PATH  ?= $(TOOLDIR)/circt
FOLDSIM_OPT ?= $(FOLDSIM_PATH)/bin/foldsim-opt
SRC_DIR     := $(VORTEX_HOME)/hw/unittest/foldsim_mem_fold

CH_SHIFT := $(if $(filter 4,$(PORTS)),2,$(if $(filter 32,$(PORTS)),5,$(error PORTS $(PORTS): 4 or 32)))

MODES := "+n=200 +mode=one" "+n=200 +mode=random" "+n=200 +mode=all" "+n=200 +mode=rows" \
         "+n=200 +mode=random +refresh=pb"

# The endpoint threaded PORTS ways: ID_W 9, DATA_W 512, CH_SHIFT log2(PORTS), SPEC 2.
snap$(PORTS)/foldsim_mem_threaded.sv: $(FOLDSIM_OPT)
	FOLDSIM_KERNEL_RTL=$(FOLDSIM_SHELL)/rtl CIRCT_BIN=$(CIRCT_PATH)/bin FOLDSIM_OPT=$(FOLDSIM_OPT) \
	  bash $(FOLDSIM_PATH)/bin/flow/v80/portfold_gen.sh $(CURDIR)/snap$(PORTS) $(PORTS) 9 512 $(CH_SHIFT) 2

RUN_ENV := TB_DEFS="-DTB_PORTS=$(PORTS) -DTB_ID_W=9" VERILATOR=$(VERILATOR_PATH)/bin/verilator FOLDSIM_SHELL=$(FOLDSIM_SHELL)

run: snap$(PORTS)/foldsim_mem_threaded.sv
	$(RUN_ENV) bash $(SRC_DIR)/run.sh $(CURDIR)/p$(PORTS) $(CURDIR)/snap$(PORTS) $(MODES)
	$(RUN_ENV) SER=1 bash $(SRC_DIR)/run.sh $(CURDIR)/p$(PORTS)ser $(CURDIR)/snap$(PORTS) $(MODES)

clean:
	rm -rf snap4 snap32 p4 p32 p4ser p32ser

.PHONY: run clean
