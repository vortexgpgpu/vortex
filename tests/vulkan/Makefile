# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Vulkan test suite -- exercises the vortexpipe Gallium driver
# through Mesa's lavapipe ICD.

ROOT_DIR := $(realpath ../..)
include $(ROOT_DIR)/config.mk

# --- master list ------------------------------------------------------
TESTS := compute cflow shmem triangle indexed tristrip cull ubo depth multidraw swom swom_draw3d textured draw3d raytrace rtquery rtquery_id \
         ssbo instanced mrt ubo_multiset rtquery_anyhit \
         tex_fetch tex_gather tex_shadow tex_lod tex_array tex_cube tex_3d tex_1d tex_border \
         stencil logicop blend dsclear firstvertex \
         alu fp16 fp64 subgroup atomic atomic_shared atomic_float

# --- common exclude list ---------------------------------------------
# Unsupported on the vortexpipe/simx path:
#   (none)
#
# An entry here is a claim about today's driver, not a property of the test, so
# it has to be re-checked rather than inherited. instanced, mrt and ubo_multiset
# sat here for a month under "render hang" after the hang had been fixed, which
# cost three features their only coverage. Re-run an excluded test before
# trusting its entry.
EXCLUDE :=

# --- driver-defect coverage ------------------------------------------
# Each of these pins a specific defect in the vortexpipe driver and fails when
# it regresses; they are a separate assignment only so the master list above
# stays one block to edit.
TESTS += blendorder clipdepth primitives redraw realloc fallback_mix hostcoherent rtinplace xfer_inplace tex_rtt subgroup_vs bigwg pcunset depthplane manyvary image imgfmt imglayers imgsat bgra bgra_om omfmt mrtfmt intrt rtfield srgbblend srgbblend_exact flatvary subgroup_fs quadops descidx gfximg zeroshared deriv discard dispatchq imagedraw rtqdraw localarr multiview occlusion csstats condrender manydesc csmultiset ubo_lastset msaa texwrap earlyz tex_trilinear msaa2x msaa_read texnpot tex_stages tex_reduction tex_aniso tex_bc drawindirect drawcomplete earlytests viewindex msaa_cov msaa_rate msaa_mrt msaa_resolve msaa_dsresolve msaa_ds msaa_lines msaa_interp gfxstats primgen multiviewport xfb varypack imgsparse sparsefb sparse_image sparse_xfer sparse_tex sparse_rt sparse_buffer sparse_atomic sparse_layers3d tex_422 robust_desc tex_robust dispatchindirect rtquery_full rtpipe rtquery_full_cpu rtpipe_cpu rtqdraw_cpu rtqinterleave rtqbarrier geometry gsxfb msgpass iaasm iacut tess rqmulti headless rtprune blit_srgb rast_sliver short_rt msaa_srgb_resolve quadderiv fsout_unbound devcaps cullmatrix perspinterp unorm_round imgoob transc imgviewfmt rastorder tex16pack trig tex_aniso_ff tex_fmt ubo8 iub64 twoinst

# tex_aniso_ff (32 cases, 64x64, every route) alone took 6,508 s on xrtsim x32,
# so the FPGA backends run it as tex_aniso_ff_p1..p2, the even- and the
# odd-numbered cases (-c); simx and rtlsim run it whole.
TAF_PARTS := tex_aniso_ff_p1 tex_aniso_ff_p2
TESTS += $(TAF_PARTS)

# --- software-only tests: SimX at XLEN 32 only -------------------------
# Each checks a feature that vortexpipe, the sw/gfx kernels or the shader
# compiler implement as ordinary SIMT code; no RTL unit is specific to it, and
# the fixed-function units its draws reach are covered by the tests that stay on
# every backend (user decision 2026-11-29: "no business" running such a test on
# RTL, and 32-bit is enough). They run on simx at XLEN 32 (isa-1) and nowhere
# else: the RTL backends exclude them, and so does XLEN 64.
#   stages:  tessellation (gfx_tess_k.h), geometry shaders, transform feedback,
#            multiview, the device/llvmpipe interleave
#   queries: pipeline statistics, primitives generated (counted by the kernels)
#   formats: the software merger and resolve, blit, the SW sampler's BC and
#            format decode (the suite builds no TEX_FMT), offered sample counts
#   sparse:  tile addressing in the shaders (sw/common/gfx_sparse.h)
#   rt cpu:  ray queries and traces handed to llvmpipe on purpose
#   driver:  descriptors, push constants, storage-image encode, instances,
#            presentation, workgroup shapes, compiler lowering
SWONLY := tess geometry gsxfb xfb viewindex multiview fallback_mix
SWONLY += gfxstats primgen csstats
SWONLY += swom swom_draw3d rtfield msaa_srgb_resolve blit_srgb msaa2x tex_bc tex_fmt
SWONLY += imgsparse sparsefb sparse_image sparse_xfer sparse_buffer sparse_atomic sparse_layers3d
SWONLY += rtquery_full_cpu rtpipe_cpu rtqdraw_cpu
SWONLY += ubo ubo_multiset ubo_lastset ubo8 descidx manydesc csmultiset pcunset robust_desc dispatchq
SWONLY += image imgfmt imglayers imgsat imgoob imgviewfmt imagedraw gfximg
SWONLY += twoinst headless bigwg zeroshared localarr compute cflow varypack transc trig

# --- per-backend exclude lists ---------------------------------------
EXCLUDE_simx   := $(TAF_PARTS)
# msgpass runs the CTS shape, four 32x32 cores, which is not an rtlsim build.
EXCLUDE_rtlsim := msgpass $(TAF_PARTS) $(SWONLY)
EXCLUDE_opae   := tex_aniso_ff $(SWONLY)
EXCLUDE_xrt    := tex_aniso_ff $(SWONLY)
# Per XLEN: the software-only tests run at 32 bits only.
EXCLUDE_XLEN64 := $(SWONLY)

BACKENDS := simx rtlsim opae xrt

# --- aggregate targets ------------------------------------------------
.PHONY: all clean $(addprefix run-,$(BACKENDS))

ACTIVE_TESTS = $(filter-out $(EXCLUDE),$(TESTS))

# isa-4 runs the suite on xrtsim, weekly, as one case per SHARD_<k> list below:
# the whole suite took 58,454 s at x32. SHARD=<k> runs the backend's tests listed in
# SHARD_<k>; SHARD=rest runs those no list names, so a test added to TESTS
# still runs (in the rest case) until it is sized into a list. The lists are
# sized from measured xrtsim wall times so each case stays well inside the
# 7,200 s case timeout on a loaded host (the CI catalog notes the figures).
SHARD_IDS := 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 26 28 29 31 32 34 35 36
SHARD_1 := tex_lod realloc subgroup_fs texnpot dsclear depthplane msaa_cov tex_robust devcaps
SHARD_2 := rtqdraw
SHARD_3 := draw3d fp16 occlusion msaa_resolve unorm_round
SHARD_4 := fp64 msaa_dsresolve
SHARD_5 := rtquery subgroup condrender msaa_ds
SHARD_6 := atomic bgra msaa_lines
SHARD_7 := ssbo atomic_shared bgra_om msaa_interp rastorder indexed tex_3d rtinplace tex_aniso sparse_rt
SHARD_8 := instanced atomic_float omfmt tex16pack depth logicop earlytests tex_422 quadderiv
SHARD_9 := tex_fetch clipdepth srgbblend tex_trilinear iaasm mrt mrtfmt msaa shmem tex_array quadops tex_stages
SHARD_10 := cull tex_border tex_rtt deriv drawindirect short_rt tristrip tex_1d xfer_inplace rast_sliver multidraw blend fsout_unbound
SHARD_11 := tex_shadow redraw flatvary msaa_read stencil subgroup_vs discard drawcomplete firstvertex manyvary msaa_rate dispatchindirect cullmatrix tex_gather primitives srgbblend_exact iacut iub64
SHARD_12 := textured alu msaa_mrt perspinterp
SHARD_13 := intrt texwrap multiviewport earlyz
SHARD_14 := triangle tex_cube hostcoherent
SHARD_15 := tex_reduction sparse_tex
SHARD_16 := blendorder
SHARD_17 := msgpass
SHARD_18 := tex_aniso_ff_p1
SHARD_19 := rtquery_full
SHARD_20 := tex_aniso_ff_p2
SHARD_21 := rqmulti
SHARD_22 := rtpipe
SHARD_23 := raytrace
SHARD_26 := rtquery_id
SHARD_28 := rtqinterleave
SHARD_29 := rtqbarrier
SHARD_31 := rtprune
SHARD_32 := rtquery_anyhit
SHARD_34 := gsxfb xfb viewindex primgen csstats rtfield msaa_srgb_resolve msaa2x tex_bc imgsparse sparse_image sparse_atomic rtquery_full_cpu rtpipe_cpu rtqdraw_cpu ubo_multiset ubo8 manydesc pcunset robust_desc imglayers imgoob gfximg headless bigwg zeroshared compute cflow transc
SHARD_35 := tess fallback_mix swom swom_draw3d blit_srgb tex_fmt sparsefb sparse_xfer sparse_buffer sparse_layers3d ubo_lastset csmultiset dispatchq imgfmt imgsat imgviewfmt twoinst localarr varypack trig
# The software-only smoke set (isa-1-s36): geometry shaders, uniform buffers,
# multiview, pipeline-statistics queries, descriptor indexing and storage images.
SHARD_36 := geometry ubo multiview gfxstats descidx image imagedraw
# isa-4-integ, the suite on xrtsim per pull request and push, is SHARD=integ:
# the tests that drive a command-processor or AFU path rtlsim's C++ CP model
# replaces (indirect, predicated and recorded launches, DMA of partial lines, a
# host-coherent buffer, the caps regfile, a draw's ring batch, an RTU behind
# AXI). Under Verilator line coverage of the CP and AFU RTL over 54 default-shape
# tests, dispatchindirect, drawindirect, xfer_inplace and condrender reach every
# point the others reach; textured (where the CP DMA wrote whole lines),
# hostcoherent, devcaps, draw3d and rtquery add what line coverage cannot see.
# Both XLENs run the whole set (the coverage was measured at XLEN 32). The unit
# RTL runs on rtlsim, the suite's breadth on simx (isa-1), and the whole suite
# on xrtsim (isa-4-s<k>) in the weekly tier `long`.
INTEG := draw3d devcaps dispatchindirect drawindirect xfer_inplace condrender hostcoherent textured rtquery
ifneq ($(filter-out $(TESTS),$(INTEG)),)
$(error INTEG names tests not in TESTS: $(filter-out $(TESTS),$(INTEG)))
endif
ifneq ($(filter $(EXCLUDE_xrt),$(INTEG)),)
$(error INTEG names tests xrtsim excludes: $(filter $(EXCLUDE_xrt),$(INTEG)))
endif
SHARDED = $(foreach k,$(SHARD_IDS),$(SHARD_$(k)))
ifneq ($(words $(SHARDED)),$(words $(sort $(SHARDED))))
$(error a test is in two SHARD_<k> lists)
endif
ifneq ($(filter-out $(TESTS),$(SHARDED)),)
$(error SHARD_<k> lists name tests not in TESTS: $(filter-out $(TESTS),$(SHARDED)))
endif
SHARD ?=
shard = $(if $(SHARD),$(if $(filter rest,$(SHARD)),$(filter-out $(SHARDED),$(1)),$(if $(filter integ,$(SHARD)),$(filter $(INTEG),$(1)),$(if $(filter $(SHARD),$(SHARD_IDS)),$(filter $(SHARD_$(SHARD)),$(1)),$(error SHARD=$(SHARD) is neither rest, integ nor one of $(SHARD_IDS))))),$(1))
backend_tests = $(call shard,$(filter-out $(EXCLUDE) $(EXCLUDE_$(1)) $(EXCLUDE_XLEN$(XLEN)),$(TESTS)))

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
