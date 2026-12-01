ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := tlb_issue_order

SIMX_DIR := $(ROOT_DIR)/sim/simx

CONFIGS := $(if $(findstring -DVX_CFG_VM_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_VM_ENABLE)

.PHONY: all run clean

all:
	$(MAKE) -C $(SIMX_DIR) $(SIMX_DIR)/tlb_issue_order_test CONFIGS="$(CONFIGS)"

run:
	$(MAKE) -C $(SIMX_DIR) test-tlb-issue-order CONFIGS="$(CONFIGS)"

clean:
	rm -f $(SIMX_DIR)/tlb_issue_order_test $(SIMX_DIR)/obj/tests/tlb_issue_order_test.o $(SIMX_DIR)/obj/tests/tlb_issue_order_test.d
