ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

SRC_DIR := $(VORTEX_HOME)/tests/unittest/cache_lazy_fair
PROJECT := cache_lazy_fair
CONFIGS += -DVX_CFG_CACHE_LAZY_FAIR=1

include ../cache_simx.mk

.PHONY: all run-simx run-rtl
all: $(PROJECT)

run-simx: $(PROJECT)
	./$(PROJECT)
	./$(PROJECT) stream

run-rtl:
	$(MAKE) -C $(ROOT_DIR)/hw/unittest/cache run PROJECT=cache_lazy_fair
	$(MAKE) -C $(ROOT_DIR)/hw/unittest/cache run PROJECT=cache_lazy_fair OPTS=stream
