ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := cache_replay_evict

SIMX_DIR := $(ROOT_DIR)/sim/simx

.PHONY: all run clean

all:
	$(MAKE) -C $(SIMX_DIR) $(SIMX_DIR)/cache_replay_evict_test CONFIGS="$(CONFIGS)"

run:
	$(MAKE) -C $(SIMX_DIR) test-cache-replay-evict CONFIGS="$(CONFIGS)"

clean:
	rm -f $(SIMX_DIR)/cache_replay_evict_test $(SIMX_DIR)/obj/tests/cache_replay_evict_test.o $(SIMX_DIR)/obj/tests/cache_replay_evict_test.d
