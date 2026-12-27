ROOT_DIR := $(realpath ../..)
include $(ROOT_DIR)/config.mk

# --- master list ------------------------------------------------------
TESTS := \
    minimal trap                                                      \
    basic demo dogfood dropout dotproduct dotproduct2 mstress io_addr \
    arith printf diverge diverge_large diverge_ptrarg sort fence      \
    trap_order trap_war kernel_regs                                   \
    fence_mp ldst_order                                               \
    vecadd vecadd_v1 sgemm sgemmx sgemm_v1 conv3 relu sgemv           \
    sgemm2 sgemm2_v1 madmax mixfu intfp_mix stencil3d raycast bfs jacobi \
    pathfinder softmax uniform_ld lmem_access ldst_wide ldst_matrix tfu zfhmin fp_flags \
    flash_attn flash_attn_tcu_wg flashattention4 umma_ops              \
    sgemm_tcu sgemm_tcu_wg sgemm_tcu_umma                             \
    sgemm2_dxa sgemm2_dxa_mcast                                       \
    dxa_copy dxa_copy_mcast dxa_kmajor_check dxa_lane dxa_overlap     \
    async_barrier async_gbarrier gbar_phase gbar_retire bar_slot_phase bar_vis packld wgather wsync vote shfl fmaf quad_lod \
    occupancy multikernel indirect reopen module_reload module_reloc single_cta \
    flush_coherence lazy_fetch sector_merge raw_order cache_ways chase \
    display                                                           \
    vm_test vm_fault vm_stress vm_sparse trap_illegal cp_host_alias wb_drain \
    rwin rp_bigmul rp_epilogue rp_fft rp_keccak rp_softmax rp_sortnet

# --- common exclude list ---------------------------------------------
# The tensor-unit and matrix load/store intrinsics (vx_tensor.h, vx_ldm/vx_stm)
# still name f registers, which Zfinx does not have.
EXCLUDE := flash_attn_tcu_wg ldst_matrix sgemm2_tcu sgemm_tcu sgemm_tcu_mx \
           sgemm_tcu_sp sgemm_tcu_sp_mx sgemm_tcu_wg sgemm_tcu_wg_dxa      \
           sgemm_tcu_wg_dxa_mcast sgemm_tcu_wg_mx sgemm_tcu_wg_sp          \
           sgemm_tcu_wg_sp_dxa

# --- per-backend exclude lists ---------------------------------------
EXCLUDE_simx   :=
# The flash_attn tests' default sizes run tens of millions of cycles; their
# rtlsim coverage is the small cases in ci/testcases.
EXCLUDE_rtlsim := flash_attn flash_attn_tcu_wg
EXCLUDE_opae   :=
EXCLUDE_xrt    :=

BACKENDS := simx rtlsim opae xrt

# --- aggregate targets ------------------------------------------------
.PHONY: all clean $(addprefix run-,$(BACKENDS))

# `all` and every `run-<backend>` honor BOTH the common EXCLUDE and the
# backend-specific EXCLUDE_<backend>. `clean` walks the FULL list so a
# disabled tree still gets scrubbed.
ACTIVE_TESTS = $(filter-out $(EXCLUDE),$(TESTS))
backend_tests = $(filter-out $(EXCLUDE) $(EXCLUDE_$(1)),$(TESTS))

all:   $(addprefix build-,$(ACTIVE_TESTS))
clean: $(addprefix clean-,$(TESTS))

define backend_rule
.PHONY: run-$(1)
run-$(1): $$(addprefix run-$(1)-,$$(call backend_tests,$(1)))
endef
$(foreach b,$(BACKENDS),$(eval $(call backend_rule,$(b))))

# --- shared kernel library -------------------------------------------
# Every test links a sw/kernel library. Build it once, before the per-test
# makes run in parallel, so they don't each start the same build.
.PHONY: kernel-lib
kernel-lib:
	$(MAKE) -C $(ROOT_DIR)/sw/kernel

# --- pattern recipes --------------------------------------------------
.PHONY: build-% clean-%

build-%: kernel-lib
	$(MAKE) -C $* all

clean-%:
	$(MAKE) -C $* clean

# run-<backend>-<test>: split "<backend>-<test>" on the first dash.
# Subdir names must not contain '-' (none currently do).
run-%: kernel-lib
	$(MAKE) -C $(word 2,$(subst -, ,$*)) run-$(word 1,$(subst -, ,$*))
