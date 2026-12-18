ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := cache_queues
CONFIGS += -DVX_CFG_CACHE_QUEUE_MODEL=1
OBJS += cache_cluster.o
SRC_DIR := $(VORTEX_HOME)/tests/unittest/$(PROJECT)

include ../cache_simx.mk

.PHONY: run
run: $(PROJECT)
	./$(PROJECT)
