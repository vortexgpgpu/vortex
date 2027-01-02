# Per-configuration outputs for an app that builds its own runtime or kernel
# library. Included by a test group's common.mk once CONFIGS is final and
# VORTEX_RT_LIB / VORTEX_KN_PATH are set, before either is expanded.
#
# An aggregate make (`make -C tests/<group> run-<driver>` under -j) runs apps
# with different CONFIGS side by side. Each one rebuilds the runtime and the
# kernel library for its CONFIGS, so a shared output would be relinked under a
# sibling that is loading it, and a sibling could load another configuration's
# simulator. An app whose CONFIGS differ from the caller's therefore builds into
# a directory of its own, named by a digest of everything that changes that
# build; the caller's configuration keeps sw/runtime and sw/kernel. Builds of
# one directory take its lock, so apps of one configuration build it once.

vx_cfg_digest = $(shell printf '%s' '$(1)' | sha1sum | cut -c1-16)

# The caller's CONFIGS (VX_BASE_CONFIGS, config.mk), as given or as this
# group's common.mk resolves them.
ifeq ($(strip $(CONFIGS)),$(strip $(VX_BASE_CONFIGS)))
VX_CFG_OWN_DIR :=
else ifeq ($(strip $(CONFIGS)),$(strip $(shell python3 $(VORTEX_HOME)/ci/gen_config.py --config=$(VORTEX_HOME)/VX_config.toml --profile=$(PROFILE) --xlen=$(XLEN) --merge-configs --cflags='$(VX_BASE_CONFIGS)')))
VX_CFG_OWN_DIR :=
else
VX_CFG_OWN_DIR := 1
endif

ifneq ($(VX_CFG_OWN_DIR),)
# The runtime is built from the CONFIGS it reads (vx_sim_configs, config.mk)
# and the caller's build knobs (RUNTIME_ARGS): apps whose CONFIGS differ only in
# defines their kernels read share one runtime and simulator.
VORTEX_RT_LIB := $(VORTEX_RT_LIB)/cfg/$(call vx_cfg_digest,XLEN=$(XLEN) CONFIGS=$(call vx_sim_configs,$(CONFIGS)) SIM_TOOL=$(SIM_TOOL) DEBUG=$(DEBUG) PERF=$(PERF) SCOPE=$(SCOPE) SAIF=$(SAIF))
$(shell mkdir -p $(VORTEX_RT_LIB))
# The kernel library sees CONFIGS only when the caller exported them.
ifneq ($(VX_CONFIGS_EXPORTED),)
VX_KN_ARGS := -f $(VORTEX_KN_PATH)/Makefile ROOT_DIR=$(ROOT_DIR)
VORTEX_KN_PATH := $(VORTEX_KN_PATH)/cfg/$(call vx_cfg_digest,XLEN=$(XLEN) CONFIGS=$(CONFIGS))
$(shell mkdir -p $(VORTEX_KN_PATH))
endif
endif

VX_RT_LOCK = flock $(VORTEX_RT_LIB)/.build.lock
VX_KN_LOCK = flock $(VORTEX_KN_PATH)/.build.lock
