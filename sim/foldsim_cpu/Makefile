include ../common.mk

# Foldsim-CPU: Vortex compiled into a CPU simulator by Foldsim (hw/syn/foldsim
# TARGET=cpu: each class one compiled copy, every instance its own state),
# behind the foldsim kernel's host interface (Foldsim's CPU host, shell/cpu),
# as the library the runtime's cpu target links in place of avedsim's.

DESTDIR ?= $(CURDIR)

WORK_DIR := $(DESTDIR)/foldsim_cpu
CPU_DIR := $(WORK_DIR)/cpu
ENGINE := $(CPU_DIR)/engine.cpp
FOLDSIM_CPU_HOST ?= $(FOLDSIM_SHELL)/cpu/foldsim_cpu_host.cpp

# No waveform: the engine has no trace (the image targets have none either).
ifneq ($(filter 1,$(VCD) $(SAIF)),)
$(error the foldsim cpu target writes no waveform (VCD=1 or SAIF=1, --vcd or --saif))
endif

CONFIG_FILE := $(DESTDIR)/foldsim_cpu_config.stamp

CXXFLAGS += -std=c++17 -fPIC -O2 -DNDEBUG
CXXFLAGS += -I$(FOLDSIM_SHELL)/include -I$(FOLDSIM_SHELL)/model -I$(CPU_DIR)
LDFLAGS += -shared -pthread

PROJECT := libfoldsim_cpu.so

.PHONY: all lib force clean

all: lib
lib: $(DESTDIR)/$(PROJECT)

# The engine, built for these CONFIGS by the flow; up to date when nothing it
# depends on changed.
$(ENGINE): force
	$(MAKE) -C $(ROOT_DIR)/hw/syn/foldsim cpu TARGET=cpu FOLDSIM_WORK_DIR=$(WORK_DIR) CONFIGS='$(CONFIGS)' \
		$(if $(FOLDSIM_MANIFEST),FOLDSIM_MANIFEST=$(FOLDSIM_MANIFEST)) \
		$(if $(FOLDSIM_CLASSES),FOLDSIM_CLASSES='$(FOLDSIM_CLASSES)') \
		$(if $(FOLDSIM_LIFT),FOLDSIM_LIFT='$(FOLDSIM_LIFT)') $(if $(FOLDSIM_FLAGS),FOLDSIM_FLAGS='$(FOLDSIM_FLAGS)') \
		$(if $(CIRCT_BIN),CIRCT_BIN=$(CIRCT_BIN)) $(if $(LIFT_PYTHON),LIFT_PYTHON=$(LIFT_PYTHON)) \
		$(if $(FOLDSIM),FOLDSIM=$(FOLDSIM)) $(if $(FOLDSIM_CPU),FOLDSIM_CPU=$(FOLDSIM_CPU)) \
		$(if $(FOLDSIM_CPU_CIRCT_BIN),FOLDSIM_CPU_CIRCT_BIN=$(FOLDSIM_CPU_CIRCT_BIN)) \
		$(if $(FOLDSIM_CPU_JOBS),FOLDSIM_CPU_JOBS=$(FOLDSIM_CPU_JOBS))

FOLDSIM_CPU_HEADERS := $(wildcard $(FOLDSIM_SHELL)/include/*.h $(FOLDSIM_SHELL)/model/*.h)

$(DESTDIR)/$(PROJECT): $(ENGINE) $(FOLDSIM_CPU_HOST) $(FOLDSIM_CPU_HEADERS) $(CONFIG_FILE)
	$(CXX) $(CXXFLAGS) $(FOLDSIM_CPU_HOST) $(ENGINE) $(CPU_DIR)/units/*/m.o $(LDFLAGS) -o $@

$(CONFIG_FILE): force
	@mkdir -p $(@D)
	@printf '%s\n' "$(CXXFLAGS)" "$(CONFIGS)" > $@.tmp
	@if ! cmp -s $@.tmp $@; then mv $@.tmp $@; else rm $@.tmp; fi

clean:
	rm -rf $(DESTDIR)/$(PROJECT) $(WORK_DIR)
