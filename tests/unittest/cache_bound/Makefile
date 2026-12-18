ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := cache_bound
CONFIGS += -DVX_CFG_CACHE_QUEUE_MODEL=1
SRC_DIR := $(VORTEX_HOME)/tests/unittest/$(PROJECT)
include ../cache_simx.mk

.PHONY: run
run: $(PROJECT)
	$(MAKE) -C $(ROOT_DIR)/hw/unittest/cache PROJECT=cache_bound_2
	$(MAKE) -C $(ROOT_DIR)/hw/unittest/cache PROJECT=cache_bound_8
	set -e; for n in 2 8; do \
	  $(ROOT_DIR)/hw/unittest/cache/cache_bound_$$n > rtl_$$n.log; \
	  ./$(PROJECT) $$n > simx_$$n.log; \
	  diff -u rtl_$$n.log simx_$$n.log; \
	done
