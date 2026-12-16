ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := sgemmx_nosmem

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

OPTS ?= -n32

KERNEL_LIB := vortex2

# The CTA tiling and the FP32 main loop are generated for the build's configuration.
TILE_HDR := sgemmx_nosmem_tile.h
VX_HDRS := $(TILE_HDR)
HDRS := $(TILE_HDR)
VX_CFLAGS += -I.
CXXFLAGS += -I.

include ../common.mk

$(TILE_HDR): $(SRC_DIR)/gen_tile.py $(CONFIG_STAMP)
	python3 $< $(XCONFIGS) $(CONFIGS) > $@

clean: clean-tile
clean-tile:
	rm -f $(TILE_HDR)

# the dependency scan reads the generated header
.depend: | $(TILE_HDR)
