ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

SIMX := $(ROOT_DIR)/sim/simx
TEST := $(SIMX)/umma_contract
CONFIGS := -DVX_CFG_NUM_THREADS=8 -DVX_CFG_ISSUE_WIDTH=2 -DVX_CFG_FETCH_WIDTH=2 \
           -DVX_CFG_LMEM_NUM_BANKS=8 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE \
           -DVX_CFG_TCU_TYPE_UMMA -DVX_CFG_TCU_FEDP_TYPE_DSP \
           -DVX_CFG_TCU_MX_ENABLE -DVX_CFG_TCU_TMEM_COLS=128

.PHONY: all run clean
all:
	$(MAKE) -C $(SIMX) $(TEST) CONFIGS="$(CONFIGS)"

run: all
	$(TEST) depth
	$(TEST) copy
	$(TEST) alloc
	$(TEST) alloc-after-free
	$(TEST) port-held
	@ulimit -c 0; for mode in mx-store mx-prologue; do \
	    if $(TEST) $$mode >$$mode.log 2>&1; then exit 1; fi; \
	    grep 'Error: TMEM contract violation:' $$mode.log || exit 1; \
	done

clean:
	rm -f $(TEST) mx-store.log mx-prologue.log
