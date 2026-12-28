# The engines other than Verilator (SIM_TOOL, sim/common.mk) for a driver that
# simulates its own top behind its own harness. The driver's Makefile sets
# what Verilator gets (TOP, VL_FLAGS with its defines, RTL_INCLUDE, RTL_PKGS,
# RTL_PRE_SRCS, RTL_SRCS), CONFIG_FILE, PROJECT and THREADS, and:
#   SIM_TOOLS          the engines besides verilator its harness supports
#   MODEL_SRCS         its harness's C++ sources
#   MODEL_HEADER_SRCS  those of them that include the model's header
#   MODEL_TARGETS      the files it builds (its library or executable)
# then, after its default goal, includes this file under
# `ifneq ($(SIM_TOOL),verilator)` and links each of MODEL_TARGETS from
# $(MODEL_OBJS) and $(MODEL_LIB) with $(MODEL_CXXFLAGS), under
# `ifdef MODEL_INNER`, and records $(MODEL_STAMP) in its config stamp.
#
# The engine builds the top into a model in $(MODEL_DIR), from Verilator's
# sources and defines, with the classes Foldsim discovers in them; the harness
# includes the model's header in place of Verilator's.
#   fsim: Foldsim's engine ($(FOLDSIM_PATH)/bin/fsim), each class compiled once:
#         <top>_model.h and libmodel.a.
# It writes no waveform and has no debug trace: those stay Verilator's.

ifeq ($(filter $(SIM_TOOL),$(SIM_TOOLS)),)
$(error SIM_TOOL=$(SIM_TOOL): this driver runs on verilator $(SIM_TOOLS))
endif
ifneq ($(filter 1,$(VCD) $(SAIF)),)
$(error SIM_TOOL=$(SIM_TOOL) writes no waveform (VCD=1 or SAIF=1): build with SIM_TOOL=verilator)
endif
ifdef DEBUG
$(error SIM_TOOL=$(SIM_TOOL) has no debug trace (DEBUG): build with SIM_TOOL=verilator)
endif
ifdef SCOPE
$(error SIM_TOOL=$(SIM_TOOL) has no scope analyzer (SCOPE): build with SIM_TOOL=verilator)
endif

CIRCT_PATH ?= $(TOOLDIR)/circt
CIRCT_BIN ?= $(CIRCT_PATH)/bin
LIFT_PYTHON ?= python3
MODEL_DIR := $(DESTDIR)/$(basename $(notdir $(PROJECT)))_$(SIM_TOOL)
MODEL_OBJ_DIR := $(MODEL_DIR)_obj
MODEL_CXXFLAGS := $(CXXFLAGS) -O2 -I$(MODEL_DIR) -I$(VERILATOR_PATH)/share/verilator/include/vltstd
# (as Verilator compiles a harness: its makefile adds these)
MODEL_CXXFLAGS += -Wno-sign-compare -Wno-unused-parameter -Wno-unused-variable
# The model's defines are Verilator's; its library directories (-y: a module
# is found in its file there) are Verilator's -I and -y directories.
MODEL_DEFINES := $(filter -D%,$(VL_FLAGS))
MODEL_DIRS := $(patsubst -I%,%,$(filter -I%,$(RTL_INCLUDE))) \
              $(patsubst -y%,%,$(filter -y%,$(subst -y ,-y,$(RTL_INCLUDE))))

ifeq ($(SIM_TOOL),fsim)
FSIM ?= $(FOLDSIM_PATH)/bin/fsim
# The backend's CIRCT and LLVM tools, if not the Foldsim installation's.
FSIM_CIRCT_BIN ?= $(FOLDSIM_CPU_CIRCT_BIN)
MODEL_FLAGS := --top $(TOP) $(MODEL_DEFINES) $(addprefix -y,$(MODEL_DIRS)) $(RTL_PKGS) $(RTL_PRE_SRCS) \
               --circt-bin $(CIRCT_BIN) --lift-python $(LIFT_PYTHON) \
               $(if $(FSIM_CIRCT_BIN),--cpu-circt-bin $(FSIM_CIRCT_BIN))
MODEL_LIB := $(MODEL_DIR)/libmodel.a
MODEL_TOOLS := $(FSIM)
MODEL_CXXFLAGS += -DSIM_TOOL_FSIM -I$(FOLDSIM_PATH)/share/fsim/include
MODEL_BUILD = $(FSIM) build $(MODEL_FLAGS) --out $(MODEL_DIR) --jobs $(THREADS)
endif

MODEL_STAMP := "$(MODEL_FLAGS)" "$(MODEL_TOOLS)"

# The harness's objects compile through OBJCACHE, as Verilator's makefile
# compiles a Verilator build's (verilated.mk: OBJCACHE ?= ccache); OBJCACHE=
# turns it off.
OBJCACHE ?= $(if $(shell command -v ccache 2>/dev/null),ccache)

model_obj = $(MODEL_OBJ_DIR)/$(basename $(notdir $(1))).o
MODEL_OBJS := $(foreach s,$(MODEL_SRCS),$(call model_obj,$(s)))

# The harness's objects compile while the engine builds the model, by a
# parallel make of the driver's Makefile (THREADS jobs, or the jobs of a
# parallel make that runs this one); the objects of MODEL_HEADER_SRCS wait for
# the model.
ifndef MODEL_INNER
$(MODEL_TARGETS): force
	@$(MAKE) $(if $(findstring jobserver,$(MAKEFLAGS)),,-j$(THREADS)) MODEL_INNER=1 $@
else
$(MODEL_LIB): $(CONFIG_FILE) $(RTL_SRCS) $(MODEL_TOOLS)
	$(MODEL_BUILD)

define model_obj_rule
$(call model_obj,$(1)): $(1) $(CONFIG_FILE) $(if $(filter $(1),$(MODEL_HEADER_SRCS)),$(MODEL_LIB))
	@mkdir -p $$(@D)
	$$(OBJCACHE) $$(CXX) $$(MODEL_CXXFLAGS) -c $$< -o $$@
endef
$(foreach s,$(MODEL_SRCS),$(eval $(call model_obj_rule,$(s))))
endif
