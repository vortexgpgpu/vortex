ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := wgmma_decode

SIMX_DIR := $(ROOT_DIR)/sim/simx
TEST := $(SIMX_DIR)/wgmma_decode_test
CONFIGS := -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_TYPE_WGMMA \
           -DVX_CFG_NUM_RV_REGS=256

.PHONY: all run clean

all:
	$(MAKE) -C $(SIMX_DIR) $(TEST) CONFIGS="$(CONFIGS)"

run:
	$(MAKE) -C $(SIMX_DIR) test-wgmma-decode CONFIGS="$(CONFIGS)"

clean:
	rm -f $(TEST) $(SIMX_DIR)/obj/tests/wgmma_decode_test.o $(SIMX_DIR)/obj/tests/wgmma_decode_test.d
