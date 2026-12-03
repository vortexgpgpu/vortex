ROOT_DIR := $(realpath ../..)
include $(ROOT_DIR)/config.mk

# --- master list ------------------------------------------------------
# All RTU smoke tests. Same shape as tests/regression/Makefile; only
# the test list differs. See ../regression/common.mk for the
# per-test build/run rules (shared via include below).
TESTS := \
    rt_smoke rt_smoke_ahs rt_smoke_reform rt_smoke_reform_mw      \
    rt_smoke_reform_sbt rt_smoke_multitri rt_smoke_chs             \
    rt_smoke_miss rt_smoke_is rt_smoke_sbt rt_smoke_tlas          \
    rt_smoke_ahs_mixed rt_smoke_recursive                           \
    rt_smoke_bvh_basic rt_smoke_bvh_multilevel                      \
    rt_smoke_bvh_instanced rt_smoke_ahs_bvh rt_smoke_ahs_multi      \
    rt_smoke_partial_mask rt_smoke_proc_inst                        \
    rt_smoke_shadow rt_smoke_cull_back                              \
    rt_smoke_async_batch rt_smoke_cull_mask                         \
    rt_smoke_proc rt_smoke_bvh6 rt_bvh_multinode rt_smoke_numctx   \
    rt_smoke_inst_flags rt_smoke_tlas_builder rt_smoke_deep_stack       \
    rt_smoke_ahs_custom rt_smoke_fat_leaf rt_smoke_ahs_geom             \
    rt_smoke_host_cfg rt_smoke_deep_tlas rt_raycast

# --- common exclude list ---------------------------------------------
# Deferred on every backend: both tests need multi-trace-per-warp staging, which
# the RTL does not build. Staging holds one trace per {core, warp}, and SimX
# models that staging, so a second trace from a warp before its WAIT is an error
# in both models.
#   - rt_smoke_async_batch: issues 4 vx_rt_wtrace back to back before any wait.
#   - rt_smoke_recursive  : starts a nested trace inside a callback; it also
#                           needs a per-warp context stack.
# Plan: an RTL multi-trace feature (several staging entries per warp, plus the
# context stack for recursion) brings both back, together with its SimX model.
# Both still build with `all`, so they keep compiling until then.
DEFERRED := \
    rt_smoke_recursive rt_smoke_async_batch
EXCLUDE :=

# --- per-backend exclude lists ---------------------------------------
# The RTL RTU runs the opaque trace path (flat WIDTH=0 + CW-BVH WIDTH=4/6),
# TLAS/instancing (flat-TLAS, CW-BVH LEAF_INST via the XformUnit), and the
# candidate-return shader path (AHS/IS/CHS/MISS/SBT/proc — a returned candidate
# is serviced inline by the warp's CONTINUE loop) plus reformation
# (rt_smoke_reform / rt_smoke_reform_sbt / rt_smoke_reform_mw) — all green on
# rtlsim. rt_raycast and rt_bvh_multinode issue one trace per thread and wait on
# it before the next, so they run on rtlsim too (full framebuffer, 36-node BVH).
EXCLUDE_simx   :=
EXCLUDE_rtlsim :=
EXCLUDE_opae   := $(TESTS)
EXCLUDE_xrt    := $(TESTS)

BACKENDS := simx rtlsim opae xrt

# --- aggregate targets ------------------------------------------------
.PHONY: all clean $(addprefix run-,$(BACKENDS))

ACTIVE_TESTS = $(filter-out $(EXCLUDE),$(TESTS))
backend_tests = $(filter-out $(EXCLUDE) $(DEFERRED) $(EXCLUDE_$(1)),$(TESTS))

all:   $(addprefix build-,$(ACTIVE_TESTS))
clean: $(addprefix clean-,$(TESTS))

define backend_rule
.PHONY: run-$(1)
run-$(1): $$(addprefix run-$(1)-,$$(call backend_tests,$(1)))
endef
$(foreach b,$(BACKENDS),$(eval $(call backend_rule,$(b))))

# --- pattern recipes --------------------------------------------------
.PHONY: build-% clean-%

build-%:
	$(MAKE) -C $* all

clean-%:
	$(MAKE) -C $* clean

run-%:
	$(MAKE) -C $(word 2,$(subst -, ,$*)) run-$(word 1,$(subst -, ,$*))
