ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := cache_nc_rsp
CONFIGS += -DVX_CFG_CACHE_NC_ARB=1
SRC_DIR := $(VORTEX_HOME)/tests/unittest/$(PROJECT)

include ../cache_simx.mk

.PHONY: run
run: $(PROJECT)
	./$(PROJECT) 0 0
	./$(PROJECT) 0 1
	./$(PROJECT) 2 0
	./$(PROJECT) 2 1
	./$(PROJECT) 0 0 1
	./$(PROJECT) 0 1 1
