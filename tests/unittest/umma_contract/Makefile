ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

SIMX := $(ROOT_DIR)/sim/simx
CONFIGS := -DVX_CFG_NUM_THREADS=8 -DVX_CFG_ISSUE_WIDTH=2 -DVX_CFG_FETCH_WIDTH=2 \
           -DVX_CFG_LMEM_NUM_BANKS=8 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE \
           -DVX_CFG_TCU_TYPE_UMMA -DVX_CFG_TCU_TMEM_COLS=128
# The DSP FEDP's long pipeline for the queue modes; it takes no MX format, so
# the MX modes have their own build.
DEPTH_DIR := $(CURDIR)/depth
MX_DIR    := $(CURDIR)/mx
TEST      := $(DEPTH_DIR)/umma_contract
MX_TEST   := $(MX_DIR)/umma_contract

.PHONY: all run clean
all:
	mkdir -p $(DEPTH_DIR) $(MX_DIR)
	$(MAKE) -C $(SIMX) $(TEST) DESTDIR=$(DEPTH_DIR) CONFIGS="$(CONFIGS) -DVX_CFG_TCU_FEDP_TYPE_DSP"
	$(MAKE) -C $(SIMX) $(MX_TEST) DESTDIR=$(MX_DIR) CONFIGS="$(CONFIGS) -DVX_CFG_TCU_FEDP_TYPE_TFR -DVX_CFG_TCU_MX_ENABLE"

run: all
	$(TEST) depth
	$(TEST) copy
	$(TEST) alloc
	$(TEST) alloc-after-free
	$(TEST) port-held
	@ulimit -c 0; for mode in mx-store mx-prologue; do \
	    if $(MX_TEST) $$mode >$$mode.log 2>&1; then exit 1; fi; \
	    grep 'Error: TMEM contract violation:' $$mode.log || exit 1; \
	done

clean:
	rm -rf $(DEPTH_DIR) $(MX_DIR) mx-store.log mx-prologue.log
