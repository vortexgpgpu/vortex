ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := cache_flush

SIMX_DIR := $(ROOT_DIR)/sim/simx

.PHONY: all run clean

all:
	$(MAKE) -C $(SIMX_DIR) $(SIMX_DIR)/cache_flush_test CONFIGS="$(CONFIGS)"

run:
	$(MAKE) -C $(SIMX_DIR) test-cache-flush CONFIGS="$(CONFIGS)"

clean:
	rm -f $(SIMX_DIR)/cache_flush_test $(SIMX_DIR)/obj/tests/cache_flush_test.o $(SIMX_DIR)/obj/tests/cache_flush_test.d
