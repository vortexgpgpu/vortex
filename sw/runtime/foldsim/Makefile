include ../common.mk

# TARGET=hw runs a foldsim image (hw/syn/foldsim) on its card (card.mk): the
# V80 through VRT, an XRT card (the U55C, ...) through XRT, a Kria SoM (the
# KV260) through vortex-kria.ko, on its A53s (HOST_ARCH=aarch64);
# TARGET=avedsim simulates the same kernel in-process (sim/foldsim);
# TARGET=cpu runs Vortex compiled by Foldsim-CPU, in-process (sim/foldsim_cpu).
ifeq ($(strip $(TARGET)),)
override TARGET := avedsim
endif
include $(VORTEX_HOME)/sw/runtime/foldsim/card.mk

DESTDIR ?= $(CURDIR)/..

# HOST_ARCH selects the cross-compiler of a non-native host (a Kria SoM's
# A53s); its outputs land in $(DESTDIR)/$(HOST_ARCH)/, beside the libvortex.so
# built for it (sw/runtime/kria's convention).
HOST_ARCH ?= x86_64
ifeq ($(HOST_ARCH),aarch64)
ifeq ($(origin CXX),default)
CXX := aarch64-linux-gnu-g++
endif
override DESTDIR := $(DESTDIR)/aarch64
else ifneq ($(HOST_ARCH),x86_64)
$(error HOST_ARCH must be one of: x86_64, aarch64 (got $(HOST_ARCH)))
endif

CONFIG_FILE := $(DESTDIR)/foldsim_rt_config.stamp
SRC_DIR := $(VORTEX_HOME)/sw/runtime/foldsim

CXXFLAGS += -std=c++17 -Wall -Wextra -Wfatal-errors -Werror
CXXFLAGS += -I$(INC_DIR) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(SIM_COMMON_DIR) -I$(SW_COMMON_DIR) -I$(RT_COMMON_DIR)
# The shell's register map and in-process host, from the Foldsim installation.
CXXFLAGS += -I$(FOLDSIM_SHELL)/include
CXXFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN)
CXXFLAGS += -fPIC
CXXFLAGS += $(CONFIGS)

LDFLAGS += -shared -pthread -Wl,-rpath,'$$ORIGIN'

SRCS := $(SRC_DIR)/vortex.cpp $(RT_COMMON_DIR)/utils.cpp $(SIM_COMMON_DIR)/cmd_processor.cpp

ifeq ($(TARGET), avedsim)
CXXFLAGS += -DFOLDSIM_EMUL
LDFLAGS += -L$(DESTDIR) -lfoldsim_emul
EMUL := $(DESTDIR)/libfoldsim_emul.so
else ifeq ($(TARGET), cpu)
CXXFLAGS += -DFOLDSIM_EMUL
LDFLAGS += -L$(DESTDIR) -lfoldsim_cpu
EMUL := $(DESTDIR)/libfoldsim_cpu.so
else ifeq ($(TARGET)$(FOLDSIM_CARD_FLOW), hwkria)
ifneq ($(HOST_ARCH),aarch64)
$(error FOLDSIM_CARD=$(FOLDSIM_CARD) runs on the SoM's A53s: build it with HOST_ARCH=aarch64)
endif
CXXFLAGS += -DFOLDSIM_KRIA -I$(VORTEX_HOME)/sw/driver/kria -I$(VORTEX_HOME)/sw/runtime/kria
else ifeq ($(TARGET)$(FOLDSIM_CARD_FLOW), hwxrt)
CXXFLAGS += -DFOLDSIM_XRT -I$(XILINX_XRT)/include
LDFLAGS += -L$(XILINX_XRT)/lib -lxrt_coreutil -luuid
else ifeq ($(TARGET), hw)
# VRT's public headers include <json/json.h> and <libxml/parser.h> from
# versioned subdirectories.
CXXFLAGS += $(if $(VRT_HOME),-I$(VRT_HOME)/include) $(shell pkg-config --cflags jsoncpp libxml-2.0 2>/dev/null)
LDFLAGS += $(if $(VRT_HOME),-L$(VRT_HOME)/lib) -lvrt -lvrtdpp
else
$(error TARGET must be hw, avedsim or cpu (got '$(TARGET)'))
endif

ifdef DEBUG
	CXXFLAGS += -g -O0
else
	CXXFLAGS += -O2 -DNDEBUG
endif

PROJECT := libvortex-foldsim.so

.PHONY: all afu-ctl force driver clean-driver clean-runtime clean

all: $(DESTDIR)/$(PROJECT)

# TARGET=hw: foldsim_afu_ctl, the kernel on the card through its registers alone (no vrt::Device: no clock change, so
# no shell reset of the kernel), for register dumps and the drain-then-reset.
afu-ctl: $(DESTDIR)/foldsim_afu_ctl

$(DESTDIR)/foldsim_afu_ctl: $(SRC_DIR)/foldsim_afu_ctl.cpp
	$(CXX) -std=c++17 -Wall -Wextra -Werror -O2 -I$(FOLDSIM_SHELL)/include $(if $(VRT_HOME),-I$(VRT_HOME)/include) $< \
		$(if $(VRT_HOME),-L$(VRT_HOME)/lib) -lvrtdpp -lvrtd -o $@

driver: $(EMUL)

$(DESTDIR)/libfoldsim_emul.so: force
	DESTDIR=$(DESTDIR) $(MAKE) -C $(ROOT_DIR)/sim/foldsim lib CONFIGS='$(CONFIGS)' $(if $(PERF),PERF=$(PERF))

$(DESTDIR)/libfoldsim_cpu.so: force
	DESTDIR=$(DESTDIR) $(MAKE) -C $(ROOT_DIR)/sim/foldsim_cpu lib CONFIGS='$(CONFIGS)'

$(DESTDIR)/$(PROJECT): $(SRCS) $(EMUL) $(CONFIG_FILE)
	$(CXX) $(CXXFLAGS) $(SRCS) $(LDFLAGS) -o $@

$(CONFIG_FILE): force
	@mkdir -p $(@D)
	@TMP=$@.tmp.$$$$ ; \
	 printf '%s\n' "$(CXX) $(CXXFLAGS)" "$(TARGET)" "$(FOLDSIM_CARD)" > $$TMP ; \
	 if ! cmp -s $$TMP $@ 2>/dev/null; then mv -f $$TMP $@ ; else rm -f $$TMP ; fi

clean-driver:
	DESTDIR=$(DESTDIR) $(MAKE) -C $(ROOT_DIR)/sim/foldsim clean
	DESTDIR=$(DESTDIR) $(MAKE) -C $(ROOT_DIR)/sim/foldsim_cpu clean

clean-runtime:
	rm -f $(DESTDIR)/$(PROJECT)

clean: clean-driver clean-runtime
