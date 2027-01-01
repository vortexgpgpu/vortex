ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := ldm_layout

# The fragment layout is header-only: one binary per thread count, each
# against this build's XLEN.
THREADS := 4 8 16 32
CXXFLAGS := -std=c++17 -Wall -Wextra -Werror -I$(VORTEX_HOME)/sim/simx -I$(VORTEX_HOME)/sw/common \
            -I$(ROOT_DIR)/sw -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_EXT_TCU_ENABLE
SRC := $(VORTEX_HOME)/tests/unittest/$(PROJECT)/main.cpp
BINS := $(foreach t,$(THREADS),$(PROJECT)_nt$(t))

.PHONY: all run clean

all: $(BINS)

$(PROJECT)_nt%: $(SRC) $(VORTEX_HOME)/sim/simx/fragment_layout.h
	$(CXX) $(CXXFLAGS) -DVX_CFG_NUM_THREADS=$* $< -o $@

run: $(BINS)
	@for b in $(BINS); do ./$$b || exit 1; done

clean:
	rm -f $(BINS)
