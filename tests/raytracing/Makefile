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
    rt_smoke_host_cfg rt_smoke_deep_tlas rt_raycast                    \
    rt_smoke_proc_flags rt_smoke_abort rt_smoke_leave                \
    rt_smoke_proc_inst_flags rt_perlane rt_nested rt_smoke_leak rt_evict \
    rt_smoke_blas_addr rt_evict_race rt_prune

# --- common exclude list ---------------------------------------------
EXCLUDE :=

# --- per-backend exclude lists ---------------------------------------
# The RTL RTU runs every test here: the opaque trace path (flat WIDTH=0 +
# CW-BVH WIDTH=4/6), TLAS/instancing, the candidate-return shader path
# (AHS/IS/CHS/MISS/SBT/proc), reformation, per-lane ray configuration and
# several traces per warp.
EXCLUDE_simx   :=
EXCLUDE_rtlsim :=
EXCLUDE_opae   := $(TESTS)
EXCLUDE_xrt    := $(TESTS)

BACKENDS := simx rtlsim opae xrt

# --- aggregate targets ------------------------------------------------
.PHONY: all clean $(addprefix run-,$(BACKENDS))

# rt_suite runs on rtlsim as one case per SHARD_<k> list below (the whole suite
# took ~10,300 s at x32, past the 7,200 s case timeout). SHARD=<k> runs the
# backend's tests listed in SHARD_<k>; SHARD=rest runs those no list names, so a
# test added to TESTS still runs (in the rest case) until it is sized into a
# list. The lists are contiguous runs of TESTS, sized from measured rtlsim walls
# (each test's run plus the rtlsim rebuild its CONFIGS change costs).
SHARD_IDS := 1 2 3 4 5
SHARD_1 := rt_smoke rt_smoke_ahs rt_smoke_reform rt_smoke_reform_mw rt_smoke_reform_sbt rt_smoke_multitri rt_smoke_chs rt_smoke_miss rt_smoke_is rt_smoke_sbt rt_smoke_tlas rt_smoke_ahs_mixed rt_smoke_recursive rt_smoke_bvh_basic rt_smoke_bvh_multilevel rt_smoke_bvh_instanced rt_smoke_ahs_bvh rt_smoke_ahs_multi rt_smoke_partial_mask rt_smoke_proc_inst rt_smoke_shadow rt_smoke_cull_back rt_smoke_cull_mask
SHARD_2 := rt_smoke_proc rt_smoke_bvh6 rt_bvh_multinode rt_smoke_numctx
SHARD_3 := rt_smoke_inst_flags rt_smoke_tlas_builder rt_smoke_ahs_custom
SHARD_4 := rt_smoke_fat_leaf rt_smoke_ahs_geom rt_smoke_host_cfg
SHARD_5 := rt_smoke_leak rt_smoke_blas_addr rt_evict_race rt_prune
# The sharded rtlsim sweep (rt_suite-s<k>, rt_suite-rest) leaves out the apps
# whose model_parity case (ci/testcases/raytracing.yaml) runs the same app with
# the same CONFIGS and no args on rtlsim, at XLEN 32 and 64, and asserts its
# clean exit; rt_suite-x64 and the simx suite still run them.
PARITY_RUN := rt_raycast rt_smoke_abort rt_smoke_proc_flags rt_smoke_leave rt_smoke_proc_inst_flags rt_perlane rt_nested rt_smoke_async_batch rt_smoke_deep_stack rt_smoke_deep_tlas rt_evict
# SHARD=flat (rt_suite-tlas): the apps on the flat walker (RTU_BVH_WIDTH=0),
# the only ones RTU_TLAS changes; it is inert on the CW-BVH walker.
FLAT := rt_smoke rt_smoke_ahs rt_smoke_reform rt_smoke_reform_mw rt_smoke_reform_sbt rt_smoke_multitri rt_smoke_chs rt_smoke_miss rt_smoke_is rt_smoke_sbt rt_smoke_tlas rt_smoke_ahs_mixed rt_smoke_recursive rt_smoke_shadow rt_smoke_cull_back rt_smoke_async_batch rt_smoke_cull_mask rt_smoke_numctx rt_smoke_inst_flags rt_perlane rt_nested rt_smoke_leak rt_evict rt_evict_race
SHARDED = $(foreach k,$(SHARD_IDS),$(SHARD_$(k))) $(PARITY_RUN)
ifneq ($(words $(SHARDED)),$(words $(sort $(SHARDED))))
$(error a test is in two SHARD_<k> lists)
endif
ifneq ($(filter-out $(TESTS),$(SHARDED) $(FLAT)),)
$(error SHARD_<k>, PARITY_RUN or FLAT name tests not in TESTS: $(filter-out $(TESTS),$(SHARDED) $(FLAT)))
endif
SHARD ?=
shard = $(if $(SHARD),$(if $(filter rest,$(SHARD)),$(filter-out $(SHARDED),$(1)),$(if $(filter flat,$(SHARD)),$(filter $(FLAT),$(1)),$(if $(filter $(SHARD),$(SHARD_IDS)),$(filter $(SHARD_$(SHARD)),$(1)),$(error SHARD=$(SHARD) is neither rest, flat nor one of $(SHARD_IDS))))),$(1))

ACTIVE_TESTS = $(filter-out $(EXCLUDE),$(TESTS))
backend_tests = $(call shard,$(filter-out $(EXCLUDE) $(EXCLUDE_$(1)),$(TESTS)))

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
