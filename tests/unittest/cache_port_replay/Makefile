ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := cache_port_replay
SRC_DIR := $(VORTEX_HOME)/tests/unittest/$(PROJECT)
PATTERNS := single merge lines stream sgemm fence

include ../cache_simx.mk

$(OBJS): $(SRC_DIR)/stimulus.h

# The SimX and the RTL data cache take the same port traffic; their event
# logs must match cycle for cycle.
.PHONY: run
run: $(PROJECT)
	$(MAKE) -C $(ROOT_DIR)/hw/unittest/cache PROJECT=$(PROJECT)
	set -e; for p in $(PATTERNS); do \
	  $(ROOT_DIR)/hw/unittest/cache/$(PROJECT) $$p > rtl_$$p.log; \
	  ./$(PROJECT) $$p > simx_$$p.log; \
	  diff -u rtl_$$p.log simx_$$p.log; \
	done
