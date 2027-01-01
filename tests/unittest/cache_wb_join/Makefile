ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := cache_wb_join
SRC_DIR := $(VORTEX_HOME)/tests/unittest/$(PROJECT)
# The functional kernel: every port latency above one cycle is one cycle.
CONFIGS += -DSIMX_FUNCTIONAL
include ../cache_simx.mk

.PHONY: run
run: $(PROJECT)
	./$(PROJECT)
