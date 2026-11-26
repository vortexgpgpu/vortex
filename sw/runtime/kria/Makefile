include ../common.mk

# kriasim (the default) links the in-process model; hw drives the Kria board
# through the vortex-kria kernel driver and is built for its A53 host.
TARGET ?= kriasim

# HOST_ARCH selects the cross-compiler for non-native host builds; cross-arch
# outputs land in $(DESTDIR)/$(HOST_ARCH)/, beside the libvortex.so built for
# the same architecture.
HOST_ARCH ?= x86_64

DESTDIR ?= $(CURDIR)/..

SRC_DIR := $(VORTEX_HOME)/sw/runtime/kria

CXXFLAGS += -std=c++17 -Wall -Wextra -Wfatal-errors -Werror
CXXFLAGS += -I$(INC_DIR) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(SW_COMMON_DIR) -I$(RT_COMMON_DIR)
CXXFLAGS += -I$(VORTEX_HOME)/sw/driver/kria
CXXFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN)
CXXFLAGS += -fPIC
CXXFLAGS += $(CONFIGS)

LDFLAGS += -shared -pthread

SRCS := $(SRC_DIR)/vortex.cpp $(SW_COMMON_DIR)/util.cpp

ifeq ($(HOST_ARCH),x86_64)
    OUT_DIR := $(DESTDIR)
else ifeq ($(HOST_ARCH),aarch64)
    ifeq ($(origin CXX),default)
        CXX := aarch64-linux-gnu-g++
    endif
    OUT_DIR := $(DESTDIR)/aarch64
else
    $(error HOST_ARCH must be one of: x86_64, aarch64 (got $(HOST_ARCH)))
endif

CONFIG_FILE := $(OUT_DIR)/kria_config.stamp

ifeq ($(TARGET), kriasim)
ifneq ($(HOST_ARCH),x86_64)
$(error TARGET=kriasim runs the model in-process on the build host; use TARGET=hw for HOST_ARCH=$(HOST_ARCH))
endif
	KRIASIM = $(DESTDIR)/libkriasim.so
	CXXFLAGS += -DKRIASIM -I$(SIM_DIR)/kriasim
	LDFLAGS += -L$(DESTDIR) -lkriasim
else ifneq ($(TARGET), hw)
$(error TARGET must be kriasim or hw (got $(TARGET)))
endif

PROJECT := libvortex-kria.so

# Debugging
ifdef DEBUG
	CXXFLAGS += -g -O0
else
	CXXFLAGS += -O2 -DNDEBUG
endif

# Enable scope logic analyzer
ifdef SCOPE
	CXXFLAGS += -DSCOPE
	SRCS += $(RT_COMMON_DIR)/scope.cpp
endif

.PHONY: all force driver clean-driver clean-runtime clean

all: $(OUT_DIR)/$(PROJECT)

driver: $(DESTDIR)/libkriasim.so

$(DESTDIR)/libkriasim.so: force
	DESTDIR=$(DESTDIR) $(MAKE) -C $(ROOT_DIR)/sim/kriasim $(DESTDIR)/libkriasim.so

$(OUT_DIR)/$(PROJECT): $(SRCS) $(KRIASIM) $(CONFIG_FILE)
	@mkdir -p $(OUT_DIR)
	$(CXX) $(CXXFLAGS) $(SRCS) $(LDFLAGS) -o $@

# updates the timestamp when flags changed.
# Use a PID-suffixed tmp file and tolerate concurrent invocations
# (blackbox.sh + tests/regression/*/Makefile both invoke `make -C` here).
$(CONFIG_FILE): force
	@mkdir -p $(@D)
	@TMP=$@.tmp.$$$$ ; \
	 printf '%s\n' "$(CXX) $(CXXFLAGS)" > $$TMP ; \
	 if ! cmp -s $$TMP $@ 2>/dev/null; then \
	   mv -f $$TMP $@ ; \
	 else \
	   rm -f $$TMP ; \
	 fi

clean-driver:
	DESTDIR=$(DESTDIR) $(MAKE) -C $(ROOT_DIR)/sim/kriasim clean

clean-runtime:
	rm -f $(DESTDIR)/$(PROJECT) $(DESTDIR)/aarch64/$(PROJECT)

clean: clean-driver clean-runtime
