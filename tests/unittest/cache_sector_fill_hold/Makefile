ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := cache_sector_fill_hold

SIMX_DIR := $(ROOT_DIR)/sim/simx

.PHONY: all run clean

all:
	$(MAKE) -C $(SIMX_DIR) $(SIMX_DIR)/cache_sector_fill_hold_test CONFIGS="$(CONFIGS)"

run:
	$(MAKE) -C $(SIMX_DIR) test-cache-sector-fill-hold CONFIGS="$(CONFIGS)"

clean:
	rm -f $(SIMX_DIR)/cache_sector_fill_hold_test $(SIMX_DIR)/obj/tests/cache_sector_fill_hold_test.o $(SIMX_DIR)/obj/tests/cache_sector_fill_hold_test.d
