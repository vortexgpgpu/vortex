ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := wmma_decode

SIMX_DIR := $(ROOT_DIR)/sim/simx
TEST := $(SIMX_DIR)/wmma_decode_test
CONFIGS := -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_TYPE_WMMA -DVX_CFG_TCU_SPARSE_ENABLE \
           -DVX_CFG_NUM_RV_REGS=256

.PHONY: all run clean

all:
	$(MAKE) -C $(SIMX_DIR) $(TEST) CONFIGS="$(CONFIGS)"

run:
	$(MAKE) -C $(SIMX_DIR) test-wmma-decode CONFIGS="$(CONFIGS)"

clean:
	rm -f $(TEST) $(SIMX_DIR)/obj/tests/wmma_decode_test.o $(SIMX_DIR)/obj/tests/wmma_decode_test.d
