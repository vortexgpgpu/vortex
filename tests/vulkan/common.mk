# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# Shared build rules for tests/vulkan/*.
#
# Unlike tests/opencl Vulkan test is an # ordinary host program:
# it links the Vulkan loader and drives the
# Vortex GPU through Mesa's lavapipe ICD and the vortexpipe Gallium
# driver. The RISC-V kernel is generated inside vortexpipe at run
# time (NIR -> LLVM -> .vxbin), so no RISC-V toolchain build is
# needed here -- only glslc, to turn the GLSL compute shaders into
# the SPIR-V the test feeds to Vulkan.
#
# A per-test Makefile sets PROJECT, SRC_DIR, SRCS and SHADERS, then
# includes this file -- see tests/vulkan/compute/Makefile.

# Mesa-with-vortexpipe install + supporting toolchain libraries.
MESA_PATH ?= $(TOOLDIR)/mesa-vortex
# The Khronos loader of the toolchain (ci/toolchain_install.sh --vulkan-loader), linked and
# run ahead of the host's libvulkan.so.1.
VULKAN_LOADER_PATH ?= $(TOOLDIR)/vulkan-loader
ZSTD_PATH ?= $(TOOLDIR)/zstd

# Vortex runtime, built out-of-tree under the configure build dir.
# Mesa's libgallium links libvortex.so; at run time it dlopens
# libvortex-<NAME>.so via an $ORIGIN rpath to select the backend.
VORTEX_RT_SRC ?= $(ROOT_DIR)/sw/runtime
VORTEX_RT_LIB ?= $(VORTEX_RT_SRC)

# FPGA/HW backend selectors — same names + defaults as tests/regression.
#   opae : TARGET picks the libopae shape (real FPGA vs ASE/opaesim emulators)
#   xrt  : TARGET picks among Xilinx hw / hw_emu / sw_emu;
#          FPGA_BIN_DIR points at the built xclbin tree for hw/hw_emu.
TARGET ?= opaesim
XRT_SYN_DIR ?= $(VORTEX_HOME)/hw/syn/xilinx/xrt
XRT_DEVICE_INDEX ?= 0

ifeq ($(TARGET), fpga)
    OPAE_DRV_PATHS ?= libopae-c.so
else ifeq ($(TARGET), asesim)
    OPAE_DRV_PATHS ?= libopae-c-ase.so
else ifeq ($(TARGET), opaesim)
    OPAE_DRV_PATHS ?= libopae-c-sim.so
endif

# Graphics fixed-function units required by vortexpipe. Each unit can be dropped
# independently with a per-test knob (set before including this file); vortexpipe
# then runs that stage in SIMT software (the gfx_*_sw ABI), so any FF/SW mix — up
# to all-software emulation — can be exercised against the same golden as the HW
# path. Use the VX_CFG_EXT_* names recognized by VX_config.toml + gen_config.py.
#   NO_OM := 1      -> output-merger in software (SW-OM)
#   NO_TEX := 1     -> texture sampling in software (SW-TEX)
#   NO_RASTER := 1  -> rasterizer/fragment dispatch in software (SW-RASTER)
#   NO_RTU := 1     -> no ray-tracing unit (misa ext bit 11), even for a test that
#                      asks for one: ray queries and pipelines walk the BVH in software
#   NO_OM_SRGB := 1 -> output merger without its sRGB conversion (misa ext bit 18)
# A knob turns its unit off with an explicit _DISABLE, not only by leaving the
# _ENABLE out: a hardware profile (PROFILE, e.g. rtx5080) that enables the unit
# is merged under CONFIGS, and only a _DISABLE in CONFIGS overrides it. The
# unit's dependents go with it: GEOM on RASTER, OM_SRGB on OM and TEX_FMT on
# TEX, which gen_config.py enforces, and early-Z (RASTER_EARLYZ) on both RASTER
# and OM, which only the builds enforce (VX_define.vh stops the RTL; SimX does
# not compile early-Z without the OM).
ifneq ($(NO_RASTER),1)
CONFIGS += -DVX_CFG_EXT_RASTER_ENABLE
else
CONFIGS += -DVX_CFG_EXT_RASTER_DISABLE -DVX_CFG_RASTER_EARLYZ_DISABLE
ifneq ($(GEOM),1)
CONFIGS += -DVX_CFG_EXT_GEOM_DISABLE
endif
endif
ifneq ($(NO_TEX),1)
CONFIGS += -DVX_CFG_EXT_TEX_ENABLE
else
CONFIGS += -DVX_CFG_EXT_TEX_DISABLE -DVX_CFG_EXT_TEX_FMT_DISABLE
endif
ifneq ($(NO_OM),1)
CONFIGS += -DVX_CFG_EXT_OM_ENABLE
else
CONFIGS += -DVX_CFG_EXT_OM_DISABLE -DVX_CFG_EXT_OM_SRGB_DISABLE -DVX_CFG_RASTER_EARLYZ_DISABLE
endif
# TEX_FMT := 1 -> the TEX format extension (BC1-7, half and packed float, sRGB,
# snorm and packed 16-bit formats decoded by the unit, canonical layout; on
# with TEX by default); with it vortexpipe samples those formats on the TEX
# unit instead of in software. TEX_FMT := 0 -> the unit without it.
ifeq ($(TEX_FMT),1)
ifneq ($(NO_TEX),1)
CONFIGS += -DVX_CFG_EXT_TEX_FMT_ENABLE
endif
endif
ifeq ($(TEX_FMT),0)
CONFIGS += -DVX_CFG_EXT_TEX_FMT_DISABLE
endif
# TEX_FMT_BPTC := 0 -> the format extension without its BC6H/BC7 decoders
# (misa bit 32+20 clear: vortexpipe samples BPTC in software).
ifeq ($(TEX_FMT_BPTC),0)
CONFIGS += -DVX_CFG_TEX_FMT_BPTC_DISABLE
endif
# TEX_FMT_BAD := <n> -> a known-bad control of the format extension
# (VX_DBG_TEX_FMT_BAD=<n>, in SimX's model and the RTL; CI negative controls).
ifneq ($(TEX_FMT_BAD),)
CONFIGS += -DVX_DBG_TEX_FMT_BAD=$(TEX_FMT_BAD)
endif
# TEX_DESC_SLOTS := <n> -> a descriptor cache of <n> slots (VX_DBG_TEX_DESC_SLOTS);
# TEX_DESC_BAD := <n> -> a known-bad control of the descriptor cache
# (VX_DBG_TEX_DESC_BAD, sim/simx/tex/tex_desc.h; CI negative controls).
ifneq ($(TEX_DESC_SLOTS),)
CONFIGS += -DVX_DBG_TEX_DESC_SLOTS=$(TEX_DESC_SLOTS)
endif
ifneq ($(TEX_DESC_BAD),)
CONFIGS += -DVX_DBG_TEX_DESC_BAD=$(TEX_DESC_BAD)
endif

# The RISC-V A extension, which VX_config.toml leaves off by default. vortexpipe
# compiles every kernel for -march=rv32ima_zfinx (rv64ima_zdinx on RV64), for the
# device's register count (VX_CAPS_NUM_RV_REGS, read at run time), and
# advertises Vulkan's integer atomics, so a shader that uses one
# emits an AMO the hardware must be configured to execute. Without this the
# decoder produces an AMO the LSU was compiled not to accept and the run aborts
# with "build mismatch" — which is what a build honestly reports, but only after
# the test has already been written. Any Vulkan test touching atomics needs it.
# NO_A := 1 builds the device without it (and without Zacas and AMO64, which
# are atomics too): the configuration vortexpipe must refuse
# (tests/vulkan/devcaps). All are disabled explicitly, so a profile that
# enables them (rtx5080: A and Zacas; fullgpu32: AMO64) cannot put them back.
NO_A ?= 0
ifneq ($(NO_A),1)
CONFIGS += -DVX_CFG_EXT_A_ENABLE
# Zacas, so a compare-and-swap is one AMO (vortexpipe compiles with it when the
# device reports it). Without it the toolchain expands a CAS into an LR/SC
# loop after its divergence passes, which breaks whenever more than one lane
# runs it -- a fragment quad, a vertex batch.
CONFIGS += -DVX_CFG_EXT_ZACAS_ENABLE
else
CONFIGS += -DVX_CFG_EXT_A_DISABLE -DVX_CFG_EXT_ZACAS_DISABLE -DVX_CFG_EXT_AMO64_DISABLE
endif
# GEOM := 1 -> the rasterizer's fixed-function geometry front end
# (VX_CFG_EXT_GEOM_ENABLE): vortexpipe then sets every hardware-rasterized draw
# up on it instead of in the SIMT setup and binning launches. It requires the
# rasterizer: GEOM := 1 with NO_RASTER := 1 is a build error. vortexpipe takes
# the unit only when the device reports RASTER and VX_ISA_EXT_GEOM, and logs the
# front end it chose ("vortexpipe: front end: ...").
ifeq ($(GEOM),1)
CONFIGS += -DVX_CFG_EXT_GEOM_ENABLE
endif
# WIDE := 1 -> 32 warps x 32 threads per core. A workgroup of up to 1024
# invocations then fits one CTA, so the driver's own kernels -- lavapipe's
# acceleration-structure build, whose PLOC pass is 1024 wide -- run on the
# device instead of on llvmpipe, specialized for the warp width.
ifeq ($(WIDE),1)
CONFIGS += -DVX_CFG_NUM_WARPS=32 -DVX_CFG_NUM_THREADS=32
endif
# $(call cta_fits,N) is 1 when a workgroup of N invocations fits one CTA of the
# configured core: NUM_WARPS x NUM_THREADS as gen_config.py resolves CONFIGS (a
# part profile's geometry, WIDE's, or VX_config.toml's 4 x 4). vortexpipe runs a
# larger workgroup on llvmpipe, so a test that pins where a big workgroup runs
# (EXPECT_ATTRIB, EXPECT_CPU) chooses its expectation with it, defined with `=`
# so it expands after this file has defined it and finished editing CONFIGS.
# The resolution runs once: the first expansion (the VORTEXPIPE_ATTRIB check
# below) fixes it, so nothing may add to CONFIGS after that. It models CONFIGS,
# not the device: a prebuilt bitstream's geometry is not seen.
vx_cta_raw = $(patsubst -DVX_CFG_$(1)=%,%,$(filter -DVX_CFG_$(1)=%,$(VX_CTA_XCONFIGS)))
vx_cta_value = $(or $(call vx_cta_raw,$(1)),$(error gen_config.py resolved no VX_CFG_$(1)))
VX_CTA_XCONFIGS = $(eval VX_CTA_XCONFIGS := $$(call vx_xconfigs,$$(CONFIGS) -DVX_CFG_XLEN=$$(XLEN)))$(VX_CTA_XCONFIGS)
cta_fits = $(shell [ $$(( $(call vx_cta_value,NUM_WARPS) * $(call vx_cta_value,NUM_THREADS) )) -ge $(1) ] && echo 1)
# Applied after the test's own CONFIGS (a ray-tracing test adds the RTU before it
# includes this file), so the knob removes the unit whoever asked for it.
ifeq ($(NO_RTU),1)
CONFIGS := $(filter-out -DVX_CFG_EXT_RTU_ENABLE,$(CONFIGS)) -DVX_CFG_EXT_RTU_DISABLE
endif
ifeq ($(NO_OM_SRGB),1)
CONFIGS += -DVX_CFG_EXT_OM_SRGB_DISABLE
endif
# A test's check that its draws took a unit's hardware path (FF_OM, FF_RASTER,
# the rasterizer's ordering skips, the RTU's counters) holds only on a build
# with that unit; without it vortexpipe takes the software path by design, and
# the test's image and value checks are what remain to hold.
ifeq ($(NO_OM),1)
FF_OM :=
endif
ifeq ($(NO_RASTER),1)
# (a draw the rasterizer does not run merges in software too)
FF_OM :=
FF_RASTER :=
EXPECT_FRAG_SKIPS :=
endif
ifeq ($(NO_RTU),1)
EXPECT_RTU_EVICTIONS :=
EXPECT_RTU_MAX_BOX_PER_RAY :=
endif
# The counters those checks read (the RTU's, the rasterizer's ordering skips)
# exist in the RTL only under PERF_ENABLE, so a test that checks them builds the
# device with them; without it rtlsim and xrt report zeros.
ifneq ($(filter 1,$(EXPECT_RTU_EVICTIONS) $(EXPECT_FRAG_SKIPS))$(EXPECT_RTU_MAX_BOX_PER_RAY),)
CONFIGS += -DPERF_ENABLE
endif

GLSLC ?= glslc
CC    ?= cc

CFLAGS += -O2 -Wall -Wextra -Wfatal-errors -Werror
LDLIBS += -L$(VULKAN_LOADER_PATH)/lib -lvulkan

# One SPIR-V module per shader source, stage kept in the name so a
# test's .vert/.frag/.comp never collide (foo.vert -> foo.vert.spv).
SPVS := $(addsuffix .spv, $(notdir $(SHADERS)))

# Run the test under the lavapipe ICD with the vortexpipe driver
# selected; LD_LIBRARY_PATH covers the toolchain's Vulkan loader, Mesa, host LLVM, zstd and the
# Vortex runtime. VORTEX_HOME / VORTEX_TOOLDIR tell vortexpipe's
# .vxbin compiler where the Vortex tree and toolchain are -- needed
# because a prebuilt Mesa's baked-in paths point at the build host.
VK_ICD  := $(MESA_PATH)/share/vulkan/icd.d/lvp_icd.x86_64.json
# MESA_VORTEX_STRICT=1: vortexpipe refuses to silently fall back to llvmpipe
# (the CPU rasterizer it inherits from). With strict mode off, a missing
# kernel / runtime failure / NIR-translation gap was just a logw + CPU
# fallback, and the test would still PASS because llvmpipe correctly
# computed the result. Tests that EXPECT to run on Vortex set STRICT=1
# (the default below) and the harness fails on any fallback.
#
# A test that intentionally runs on llvmpipe (e.g. raytrace's lavapipe
# correctness oracle for future Vortex-SIMT RT phases) sets `STRICT := 0`
# in its own Makefile BEFORE including common.mk.
STRICT ?= 1
# Common env every run-* recipe sets. The per-backend recipes below each
# prepend backend-specific entries to LD_LIBRARY_PATH (e.g. $XILINX_XRT/lib
# for run-xrt) and add extra env vars (SCOPE_JSON_PATH, OPAE_DRV_PATHS,
# XCL_EMULATION_MODE, …) inline, matching tests/opencl/common.mk's shape.
RUN_ENV := VK_ICD_FILENAMES=$(VK_ICD) \
           GALLIUM_DRIVER=vortexpipe \
           MESA_VORTEX_XLEN=$(XLEN) \
           MESA_VORTEX_STRICT=$(STRICT) \
           VORTEX_HOME=$(VORTEX_HOME) \
           VORTEX_TOOLDIR=$(TOOLDIR) \
           VORTEX_BUILD=$(ROOT_DIR)
# NO_IMPORT=1 runs with VORTEXPIPE_NO_IMPORT: every allocation is mirrored in
# device memory rather than imported, as on a backend that cannot import, so a
# render pass runs in the driver's resident planes.
NO_IMPORT ?= 0
ifeq ($(NO_IMPORT),1)
RUN_ENV += VORTEXPIPE_NO_IMPORT=1
endif
# A test whose subject is the fixed-function output merger sets `FF_OM := 1`
# before including common.mk. Its result would be the same merged in software,
# so the run logs every fragment variant vortexpipe compiles and fails if any of
# them merges in software.
FF_OM ?= 0
# FF_RASTER := 1 likewise fails the run if any fragment variant rasterizes in
# software rather than on the RASTER unit.
FF_RASTER ?= 0
ifneq ($(FF_OM)$(FF_RASTER),00)
RUN_ENV += VORTEXPIPE_DEBUG=1
endif
# A test that runs some of its work on llvmpipe on purpose (STRICT := 0) can
# still pin down which work stays on the device: EXPECT_ATTRIB lists, one word
# per context, the vortexpipe-attrib placement it must report, with '_' for
# the space -- e.g. launches=0/0_draws=2/3. The line goes on with the staging
# counters; a word pins as many of its leading fields as it names.
EXPECT_ATTRIB ?=
# A test of the llvmpipe fallback itself (STRICT := 0) hands work there on
# purpose: FORCE_LLVMPIPE names the work vortexpipe must run on llvmpipe though
# the device could ("launch", "draw" or "all"), reported by reason as forced.
FORCE_LLVMPIPE ?=
ifneq ($(FORCE_LLVMPIPE),)
RUN_ENV += VORTEXPIPE_FORCE_LLVMPIPE=$(FORCE_LLVMPIPE)
endif
# EXPECT_CPU lists, one word per reason, the llvmpipe executions some context
# must report by reason, as its vortexpipe-cpu line prints them -- e.g.
# sparse-image=2.
EXPECT_CPU ?=
# EXPECT_NO_HOSTREAD := 1 requires every context to report, on its
# vortexpipe-hostread line, that the host read no indirect dispatch record, no
# render-condition word, no mesh draw count and no byte-count draw's counter:
# the device evaluated them all.
EXPECT_NO_HOSTREAD ?= 0
# EXPECT_MAX_INSTRS bounds the instructions the device retires over the run, as
# the runtime's PERF line reports them: a test whose subject is work the device
# must not do (a launch a device predicate skips) leaves no other trace.
EXPECT_MAX_INSTRS ?=
# EXPECT_LINES lists further lines the run must print with VORTEXPIPE_ATTRIB
# set, '_' for the space -- e.g. vortexpipe-tess:_static=2_dynamic=1.
EXPECT_LINES ?=
# A test that finds the device without a feature it needs prints
# "NotSupported: ..." and returns: it did none of its work, so the checks of
# where that work ran do not apply (a backend that cannot import host memory
# offers no sparse resources). ALLOW_UNSUPPORTED := 0 fails such a run instead,
# for a case whose device must offer the feature.
ALLOW_UNSUPPORTED ?= 1
ifneq ($(EXPECT_ATTRIB)$(EXPECT_CPU)$(filter 1,$(EXPECT_NO_HOSTREAD))$(EXPECT_LINES),)
RUN_ENV += VORTEXPIPE_ATTRIB=1
endif
# NO_TEX_DESC := 1 -> vortexpipe ignores descriptor-mode TEX (VORTEXPIPE_NO_TEX_DESC,
# misa bit 32+22): bindless and compute textures fall back to the software
# sampler on a device that has the mode.
ifeq ($(NO_TEX_DESC),1)
RUN_ENV += VORTEXPIPE_NO_TEX_DESC=1
endif
# TEX_DESC_BAD_CSRW := 1 -> vortexpipe's known-bad descriptor-mode control: the
# warp's VX_CSR_TEX_DESC written once ahead of the handle loop, not per trip.
ifeq ($(TEX_DESC_BAD_CSRW),1)
RUN_ENV += VORTEXPIPE_TEX_DESC_BAD=1
endif
# A test whose subject is descriptor-mode TEX sets `EXPECT_TEX_DESC := 1`: the run
# fails unless the TEX unit resolved descriptors (its PERF tex_desc line). Only
# SimX prints that line; on the RTL the descriptor cache's known-bad controls
# (VX_DBG_TEX_DESC_BAD) are what show the unit took the samples.
EXPECT_TEX_DESC ?= 0
# A test whose subject is the ray-tracing unit evicting a trace parked on its
# warp sets `EXPECT_RTU_EVICTIONS := 1`: the run prints the RTU counters and
# fails unless at least one trace was evicted.
EXPECT_RTU_EVICTIONS ?= 0
ifeq ($(EXPECT_RTU_EVICTIONS),1)
RUN_ENV += VORTEX_PROFILING=15   # VX_DCR_MPM_CLASS_RTU
endif
# A test whose subject is how much traversal work a ray costs sets
# EXPECT_RTU_MAX_BOX_PER_RAY: the run prints the RTU counters and fails unless
# rays were traced and their box tests per ray stay within the bound.
EXPECT_RTU_MAX_BOX_PER_RAY ?=
ifneq ($(EXPECT_RTU_MAX_BOX_PER_RAY),)
RUN_ENV += VORTEX_PROFILING=15   # VX_DCR_MPM_CLASS_RTU
endif
# EXPECT_MATCH := <extended regex>: the run fails unless its output matches it.
# A test whose subject is the fragment-ordering skip sets `EXPECT_FRAG_SKIPS := 1`:
# the run prints the core counters and fails unless some fragment warp's
# ordering wait was granted while an older, non-overlapping warp still held its
# ticket.
EXPECT_FRAG_SKIPS ?= 0
ifeq ($(EXPECT_FRAG_SKIPS),1)
RUN_ENV += VORTEX_PROFILING=1   # VX_DCR_MPM_CLASS_CORE
endif
RUN_LD_PATH := $(VULKAN_LOADER_PATH)/lib:$(MESA_PATH)/lib:$(LLVM_PATH)/lib:$(ZSTD_PATH)/lib:$(VORTEX_RT_LIB)

# Before each run: name the loader the test will load, and stop on a loader
# that would crash the ICD (ci/vk_loader_check.sh).
VK_LOADER_CHECK := LD_LIBRARY_PATH=$(RUN_LD_PATH) VK_ICD_FILENAMES=$(VK_ICD) bash $(VORTEX_HOME)/ci/vk_loader_check.sh

RUNTIME_ARGS = CONFIGS="$(CONFIGS)" $(if $(SIM_TOOL),SIM_TOOL=$(SIM_TOOL)) $(if $(DEBUG),DEBUG=$(DEBUG)) $(if $(PERF),PERF=$(PERF)) $(if $(SCOPE),SCOPE=$(SCOPE))

# Post-run sanity gates, applied to every run-* recipe via $(call check_run,$out,$status).
# Catches the silent-green-light failure modes:
#   - any "MESA: error" line in stderr → fail (every mesa_loge in vortexpipe:
#     toolchain failures, runtime API failures, STRICT-mode fallback refusals).
#   - the device printed by the test must contain "vortex" → guards against
#     lavapipe silently selecting a non-vortex ICD (llvmpipe reports
#     "llvmpipe (LLVM …)").
define check_run
	status=$$?; \
	echo "$$out"; \
	if [ $$status -ne 0 ]; then \
	   echo "FAIL: $(PROJECT) exited $$status"; exit $$status; \
	fi; \
	if echo "$$out" | grep -q 'MESA: error'; then \
	   echo "FAIL: vortexpipe reported MESA: error (see above)"; exit 1; \
	fi; \
	if ! echo "$$out" | grep -qi 'device:.*vortex'; then \
	   echo "FAIL: $(PROJECT) did not report a Vortex device (likely fell back to llvmpipe)"; \
	   exit 1; \
	fi; \
	if echo "$$out" | grep -q '^NotSupported:'; then \
	   if [ "$(ALLOW_UNSUPPORTED)" != 1 ]; then \
	      echo "FAIL: $(PROJECT) reported NotSupported on a device that must offer what it tests"; exit 1; \
	   fi; \
	   echo "SKIP: $(PROJECT): the device does not offer what it tests"; exit 0; \
	fi; \
	if [ "$(FF_OM)" = 1 ] && echo "$$out" | grep -q 'compiled FS variant.*sw_om=1'; then \
	   echo "FAIL: $(PROJECT) merged a draw in software, not on the output merger"; \
	   exit 1; \
	fi; \
	if [ "$(FF_OM)" = 1 ] && ! echo "$$out" | grep -q 'compiled FS variant.*sw_om=0'; then \
	   echo "FAIL: $(PROJECT) reported no fragment variant, so the merger path is unverified"; \
	   exit 1; \
	fi; \
	if [ "$(FF_RASTER)" = 1 ] && echo "$$out" | grep -q 'compiled FS variant.*sw_raster=1'; then \
	   echo "FAIL: $(PROJECT) rasterized a draw in software, not on the rasterizer"; \
	   exit 1; \
	fi; \
	if [ "$(FF_RASTER)" = 1 ] && ! echo "$$out" | grep -q 'compiled FS variant.*sw_raster=0'; then \
	   echo "FAIL: $(PROJECT) reported no fragment variant, so the rasterizer path is unverified"; \
	   exit 1; \
	fi; \
	if [ "$(EXPECT_RTU_EVICTIONS)" = 1 ] && ! echo "$$out" | grep -q '^PERF: rtu: .*evictions=[1-9]'; then \
	   echo "FAIL: $(PROJECT) evicted no trace"; exit 1; \
	fi; \
	if [ -n "$(EXPECT_RTU_MAX_BOX_PER_RAY)" ]; then \
	   l=`echo "$$out" | grep '^PERF: rtu: ' | tail -1`; \
	   r=`echo "$$l" | sed -n 's/.*rays=\([0-9]*\),.*/\1/p'`; \
	   b=`echo "$$l" | sed -n 's/.*box_tests=\([0-9]*\) .*/\1/p'`; \
	   echo "rtu box tests per ray: $${b:-?} / $${r:-?} (bound $(EXPECT_RTU_MAX_BOX_PER_RAY))"; \
	   if [ -z "$$r" ] || [ -z "$$b" ] || [ "$$r" -eq 0 ] || [ "$$b" -eq 0 ]; then \
	      echo "FAIL: $(PROJECT) reported no RTU box tests"; exit 1; \
	   fi; \
	   if [ "$$b" -gt `expr $$r \* $(EXPECT_RTU_MAX_BOX_PER_RAY)` ]; then \
	      echo "FAIL: $(PROJECT) ran more than $(EXPECT_RTU_MAX_BOX_PER_RAY) box tests per ray"; exit 1; \
	   fi; \
	fi; \
	if [ "$(EXPECT_TEX_DESC)" = 1 ] && [ "$@" = run-simx ] && ! echo "$$out" | grep -q '^PERF: .*tex_desc: lookups=[1-9]'; then \
	   echo "FAIL: $(PROJECT) resolved no texture descriptor on the TEX unit"; exit 1; \
	fi; \
	if [ "$(EXPECT_FRAG_SKIPS)" = 1 ] && ! echo "$$out" | grep -q '^PERF: frag_order: .*skips=[1-9]'; then \
	   echo "FAIL: $(PROJECT) skipped no fragment-ordering wait"; exit 1; \
	fi; \
	for p in $(EXPECT_ATTRIB); do \
	   if ! echo "$$out" | grep -q "^vortexpipe-attrib: `echo $$p | tr _ ' '`\( \|$$\)"; then \
	      echo "FAIL: $(PROJECT) did not place its work as $$p"; exit 1; \
	   fi; \
	done; \
	if [ "$(EXPECT_NO_HOSTREAD)" = 1 ]; then \
	   if ! echo "$$out" | grep -q '^vortexpipe-hostread:'; then \
	      echo "FAIL: $(PROJECT) reported no vortexpipe-hostread line"; exit 1; \
	   fi; \
	   if echo "$$out" | grep '^vortexpipe-hostread:' | grep -qvE ' dispatch=0 cond=0 mesh=0( bytecount=0)?$$'; then \
	      echo "FAIL: $(PROJECT) read launch arguments on the host"; exit 1; \
	   fi; \
	fi; \
	for p in $(EXPECT_CPU); do \
	   if ! echo "$$out" | grep -q "^vortexpipe-cpu:.* $$p\( \|$$\)"; then \
	      echo "FAIL: $(PROJECT) did not report llvmpipe work $$p"; exit 1; \
	   fi; \
	done; \
	if [ -n "$(EXPECT_MAX_INSTRS)" ]; then \
	   n=`echo "$$out" | sed -n 's/^PERF: instrs=\([0-9]*\),.*/\1/p' | sort -n | tail -1`; \
	   if [ -z "$$n" ] || [ "$$n" -gt $(EXPECT_MAX_INSTRS) ]; then \
	      echo "FAIL: $(PROJECT) retired $${n:-no} instructions, more than $(EXPECT_MAX_INSTRS)"; exit 1; \
	   fi; \
	fi; \
	if [ -n "$(EXPECT_MATCH)" ] && ! echo "$$out" | grep -qE '$(EXPECT_MATCH)'; then \
	   echo "FAIL: $(PROJECT) printed nothing matching $(EXPECT_MATCH)"; exit 1; \
	fi; \
	for p in $(EXPECT_LINES); do \
	   if ! echo "$$out" | grep -qx "`echo $$p | tr _ ' '`"; then \
	      echo "FAIL: $(PROJECT) did not print $$p"; exit 1; \
	   fi; \
	done
endef

.PHONY: all run run-simx run-rtlsim run-opae run-xrt clean

all: $(PROJECT) $(SPVS)

$(PROJECT): $(SRCS)
	$(CC) $(CFLAGS) $(SRCS) $(LDLIBS) -o $@

# glslc infers the shader stage from the source extension.
%.spv: $(SRC_DIR)/%
	$(GLSLC) $< -o $@

# libvortex.so: the vortex2.h API layer Mesa's libgallium links.
# FORCE, not a bare rule: a rule with no prerequisites runs only when its target
# is missing, so once this library exists make never re-enters the sub-make that
# owns it and every test goes on linking whichever build happened to land first.
$(VORTEX_RT_LIB)/libvortex.so: FORCE
	$(RUNTIME_ARGS) $(MAKE) -C $(VORTEX_RT_SRC)/stub DESTDIR=$(VORTEX_RT_LIB)

# The runtime for one driver, built with the CONFIGS this app resolved, so a
# caller that builds ahead of the run builds the model the run will use.
runtime-%:
	$(RUNTIME_ARGS) $(MAKE) -C $(VORTEX_RT_SRC)/$* DESTDIR=$(VORTEX_RT_LIB)

# `run` defaults to the SimX backend; explicit recipes select simx / rtlsim
# / opae / xrt. vortexpipe is backend-agnostic — same .vxbin, the stub
# libvortex.so dlopens libvortex-<VORTEX_DRIVER>.so at runtime.

# POST_RUN, if a test sets it, runs after a passing run-simx.
run run-simx: all $(VORTEX_RT_LIB)/libvortex.so
	$(RUNTIME_ARGS) $(MAKE) -C $(VORTEX_RT_SRC)/simx DESTDIR=$(VORTEX_RT_LIB)
	@$(VK_LOADER_CHECK)
	@out=`$(RUN_ENV) LD_LIBRARY_PATH=$(RUN_LD_PATH) VORTEX_DRIVER=simx ./$(PROJECT) $(SPVS) $(OPTS) 2>&1`; \
	$(check_run)
	$(POST_RUN)

run-rtlsim: all $(VORTEX_RT_LIB)/libvortex.so
	$(RUNTIME_ARGS) $(MAKE) -C $(VORTEX_RT_SRC)/rtlsim DESTDIR=$(VORTEX_RT_LIB)
	@$(VK_LOADER_CHECK)
	@out=`$(RUN_ENV) LD_LIBRARY_PATH=$(RUN_LD_PATH) VORTEX_DRIVER=rtlsim ./$(PROJECT) $(SPVS) $(OPTS) 2>&1`; \
	$(check_run)

run-opae: all $(VORTEX_RT_LIB)/libvortex.so
	$(RUNTIME_ARGS) $(MAKE) -C $(VORTEX_RT_SRC)/opae DESTDIR=$(VORTEX_RT_LIB)
	@$(VK_LOADER_CHECK)
	@out=`SCOPE_JSON_PATH=$(VORTEX_RT_LIB)/scope.json OPAE_DRV_PATHS=$(OPAE_DRV_PATHS) $(RUN_ENV) LD_LIBRARY_PATH=$(RUN_LD_PATH) VORTEX_DRIVER=opae ./$(PROJECT) $(SPVS) $(OPTS) 2>&1`; \
	$(check_run)

run-xrt: all $(VORTEX_RT_LIB)/libvortex.so
	$(RUNTIME_ARGS) $(MAKE) -C $(VORTEX_RT_SRC)/xrt DESTDIR=$(VORTEX_RT_LIB)
ifeq ($(TARGET), hw)
	@$(VK_LOADER_CHECK)
	@out=`SCOPE_JSON_PATH=$(FPGA_BIN_DIR)/scope.json XRT_INI_PATH=$(VORTEX_RT_SRC)/xrt/xrt.ini EMCONFIG_PATH=$(FPGA_BIN_DIR) XRT_DEVICE_INDEX=$(XRT_DEVICE_INDEX) XCLBIN_PATH=$(FPGA_BIN_DIR)/vortex_afu.xclbin $(RUN_ENV) LD_LIBRARY_PATH=$(XILINX_XRT)/lib:$(RUN_LD_PATH) VORTEX_DRIVER=xrt ./$(PROJECT) $(SPVS) $(OPTS) 2>&1`; \
	$(check_run)
else ifeq ($(TARGET), hw_emu)
	@$(VK_LOADER_CHECK)
	@out=`SCOPE_JSON_PATH=$(FPGA_BIN_DIR)/scope.json XCL_EMULATION_MODE=$(TARGET) XRT_INI_PATH=$(VORTEX_RT_SRC)/xrt/xrt.ini EMCONFIG_PATH=$(FPGA_BIN_DIR) XRT_DEVICE_INDEX=$(XRT_DEVICE_INDEX) XCLBIN_PATH=$(FPGA_BIN_DIR)/vortex_afu.xclbin $(RUN_ENV) LD_LIBRARY_PATH=$(XILINX_XRT)/lib:$(RUN_LD_PATH) VORTEX_DRIVER=xrt ./$(PROJECT) $(SPVS) $(OPTS) 2>&1`; \
	$(check_run)
else
	@$(VK_LOADER_CHECK)
	@out=`SCOPE_JSON_PATH=$(VORTEX_RT_LIB)/scope.json $(RUN_ENV) LD_LIBRARY_PATH=$(XILINX_XRT)/lib:$(RUN_LD_PATH) VORTEX_DRIVER=xrt ./$(PROJECT) $(SPVS) $(OPTS) 2>&1`; \
	$(check_run)
endif

clean:
	rm -rf $(PROJECT) $(SPVS) ramulator.stats.log trace *.dump *.log

FORCE:
