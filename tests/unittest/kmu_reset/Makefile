ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := kmu_reset

SIMX_DIR := $(ROOT_DIR)/sim/simx

.PHONY: all run clean

all:
	$(MAKE) -C $(SIMX_DIR) $(SIMX_DIR)/kmu_reset_test CONFIGS="$(CONFIGS)"

run:
	$(MAKE) -C $(SIMX_DIR) test-kmu-reset CONFIGS="$(CONFIGS)"

clean:
	rm -f $(SIMX_DIR)/kmu_reset_test $(SIMX_DIR)/obj/tests/kmu_reset_test.o $(SIMX_DIR)/obj/tests/kmu_reset_test.d
