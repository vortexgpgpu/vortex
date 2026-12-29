# Shared configuration for the riscv-tests suites (isa + benchmarks).
#
# Resolve the repo/build root from this file's own location so the same
# common.mk works whether it is included from tests/riscv/ or from
# tests/riscv/{isa,benchmarks}/.
COMMON_MK_DIR := $(dir $(lastword $(MAKEFILE_LIST)))
ROOT_DIR := $(realpath $(COMMON_MK_DIR)/../..)
include $(ROOT_DIR)/config.mk

SIM_DIR := $(ROOT_DIR)/sim

# Upstream riscv-tests. The ISA suites and benchmarks are cloned and built
# on demand from a pinned commit, out-of-tree under the build directory,
# and cached behind a stamp file. `make clean` keeps the cache; the build
# is forced fresh by removing $(RISCV_TESTS_DIR).
RISCV_TESTS_REPO   ?= https://github.com/riscv-software-src/riscv-tests.git
RISCV_TESTS_COMMIT ?= 1eb47d946c55f55cab8653c224c2993acc0276bd

RISCV_TESTS_DIR   := $(ROOT_DIR)/tests/riscv/upstream
ISA_DIR           := $(RISCV_TESTS_DIR)/isa
BENCHMARKS_DIR    := $(RISCV_TESTS_DIR)/benchmarks
RISCV_TESTS_STAMP := $(RISCV_TESTS_DIR)/.installed

# The upstream benchmarks default to a hard-double ABI (ilp32d/lp64d);
# Vortex has no f registers, so they build for the integer ABI with Zfinx.
# The riscv GNU toolchain's libgcc is single-ABI (ilp32f/lp64d), which an
# ilp32/lp64 object cannot link against, so the benchmarks take their
# integer helpers (64-bit divide, clz) from the compiler-rt builtins the
# kernels link, and no libm. Restrict to the scalar suite (the
# mt-*/pmp/vec-* benchmarks need features Vortex lacks).
ifeq ($(XLEN),64)
  BENCH_ABI   ?= lp64
  BENCH_MARCH ?= rv64ima_zdinx
else
  BENCH_ABI   ?= ilp32
  BENCH_MARCH ?= rv32im_zfinx_zicsr
endif
BENCH_LIST := median qsort rsort towers memcpy multiply dhrystone spmv
BENCH_LINK_OPTS := -static -nostdlib -nostartfiles \
  $(LIBCRT_PATH)/lib/baremetal/libclang_rt.builtins-riscv$(XLEN).a \
  -T $(BENCHMARKS_DIR)/common/test.ld

# Zfinx/Zdinx/Zhinxmin conformance (tests/riscv/isa/zfinx). The upstream F and
# D tests run unchanged where only their macros name f registers: the
# zfinx/test_macros.h overlay redefines those macros on x registers. The
# few tests that name f registers in their own bodies (fcvt_w, move, the
# rv64ud fcvt NaN case) are rewritten onto x registers by ZFINX_XREGS: FP
# loads become integer loads, fmv between register files a plain mv, and
# f0-f2 the scratch registers t3-t5; the rule fails if any f register is
# left. ldst, recoding and structural test f-register loads, stores and
# NaN-boxing, which Zfinx does not have, and are not built. fcvt_h (the
# Zhinxmin conversions) and move_d (fsgnj.d) are Vortex's own: upstream's
# half tests need full Zfh and its rv64ud move tests NaN-boxing.
ZFINX_SRC_DIR  := $(VORTEX_HOME)/tests/riscv/isa/zfinx
ZFINX_GEN_DIR  := $(RISCV_TESTS_DIR)/zfinx
ZFINX_STAMP    := $(RISCV_TESTS_DIR)/.zfinx
ZFINX_S_TESTS  := fadd fdiv fclass fcmp fcvt fcvt_w fmadd fmin move
ZDINX_TESTS    := fadd fdiv fclass fcmp fcvt fcvt_w fmadd fmin
ZFINX_XREGS    := sed -e 's/\<flw\>/lw/g' -e 's/\<fld\>/ld/g' \
  -e 's/\<fmv\.[sdw]\.x\>/mv/g' -e 's/\<fmv\.x\.[sdw]\>/mv/g' \
  -e 's/\<f0\>/t3/g' -e 's/\<f1\>/t4/g' -e 's/\<f2\>/t5/g'
ZFINX_CC       := $(RISCV_TOOLCHAIN_PATH)/bin/$(RISCV_PREFIX)-gcc -static -mcmodel=medany \
  -fvisibility=hidden -nostdlib -nostartfiles -I$(ZFINX_SRC_DIR) -I$(RISCV_TESTS_DIR)/env/p \
  -I$(ISA_DIR)/macros/scalar -T$(RISCV_TESTS_DIR)/env/p/link.ld
ifeq ($(XLEN),64)
  ZFINX_ARCH := -march=rv64im_zfinx_zicsr -mabi=lp64
  ZDINX_ARCH := -march=rv64im_zdinx_zicsr -mabi=lp64
  ZHINX_ARCH := -march=rv64im_zdinx_zhinxmin_zicsr -mabi=lp64
else
  ZFINX_ARCH := -march=rv32im_zfinx_zicsr -mabi=ilp32
  ZHINX_ARCH := -march=rv32im_zfinx_zhinxmin_zicsr -mabi=ilp32
endif

# One test: $(1) = source, $(2) = output, $(3) = -march/-mabi. A test taken
# from an rv64 directory runs as rv32 under RVTEST_RV32UF, as upstream's
# rv32uf wrappers do.
define zfinx_build
@mkdir -p $(ZFINX_GEN_DIR)
{ [ $(XLEN) = 64 ] || printf '#include "riscv_test.h"\n#undef RVTEST_RV64UF\n#define RVTEST_RV64UF RVTEST_RV32UF\n'; \
  $(ZFINX_XREGS) $(1); } > $(ZFINX_GEN_DIR)/$(notdir $(2)).S
@! grep -n -E '\<f[0-9]+\>|\<f[st][0-9]+\>|\<fa[0-9]\>' $(ZFINX_GEN_DIR)/$(notdir $(2)).S \
  || { echo "zfinx: f registers left in $(1)"; exit 1; }
$(ZFINX_CC) $(3) -I$(dir $(1)) $(ZFINX_GEN_DIR)/$(notdir $(2)).S -o $(2)
$(RISCV_TOOLCHAIN_PATH)/bin/$(RISCV_PREFIX)-objdump -d $(2) > $(2).dump
endef

ZFINX_DEPS := $(RISCV_TESTS_STAMP) $(wildcard $(ZFINX_SRC_DIR)/*) $(COMMON_MK_DIR)common.mk
ZFINX_BINS := $(addprefix $(ISA_DIR)/rv$(XLEN)uzfinx-p-,$(ZFINX_S_TESTS)) \
              $(ISA_DIR)/rv$(XLEN)uzhinxmin-p-fcvt
ifeq ($(XLEN),64)
ZFINX_BINS += $(addprefix $(ISA_DIR)/rv64uzdinx-p-,$(ZDINX_TESTS) move)
endif

# Clone + build the upstream riscv-tests ISA suites and benchmarks for
# this build's XLEN. Uses the riscv toolchain installed under $(TOOLDIR).
#
# The benchmark binaries link in the generated VX_types.h symbols
# (VX_MEM_IO_EXIT_CODE, VX_MEM_IO_COUT_*) via the patched crt.S +
# syscalls.c, so the stamp must invalidate when those values change.
# Listing $(ROOT_DIR)/sw/VX_types.h as a prerequisite forces a rebuild
# after a memory-map shift (e.g. a COUT region size change), listing
# the patch re-applies an edited patch to a fresh clone, and listing this
# file rebuilds the cache when the set of built suites changes.
$(RISCV_TESTS_STAMP): $(ROOT_DIR)/sw/VX_types.h $(VORTEX_HOME)/miscs/patches/riscv-benchmarks.patch $(COMMON_MK_DIR)common.mk
	rm -rf $(RISCV_TESTS_DIR)
	git clone $(RISCV_TESTS_REPO) $(RISCV_TESTS_DIR)
	cd $(RISCV_TESTS_DIR) && git checkout --quiet $(RISCV_TESTS_COMMIT) && git submodule update --init --recursive
	# Benchmark-only patch: route console output / exit through Vortex
	# MMIO instead of HTIF.
	cd $(RISCV_TESTS_DIR) && git apply $(VORTEX_HOME)/miscs/patches/riscv-benchmarks.patch
	# Relocate the HTIF `tohost` word to VX_MEM_IO_EXIT_CODE (uncached IO) so its store bypasses the write-back dcache and the host_monitor (reading DRAM) sees it; the ISA test sources are otherwise unmodified.
	TOHOST=$$(sed -n 's/.*define VX_MEM_IO_EXIT_CODE \([0-9]*\).*/\1/p' $(ROOT_DIR)/sw/VX_types.h); \
	sed -i -e '/^[[:space:]]*\.tohost : { \*(\.tohost) }/d' \
	       -e "/^[[:space:]]*_end = \.;/a\\  .tohost $$TOHOST : { *(.tohost) }" \
	       $(RISCV_TESTS_DIR)/env/p/link.ld
	PATH=$(RISCV_TOOLCHAIN_PATH)/bin:$$PATH $(MAKE) -C $(ISA_DIR) \
	  XLEN=$(XLEN) RISCV_PREFIX=$(RISCV_PREFIX)- \
	  rv$(XLEN)ui rv$(XLEN)um rv$(XLEN)ua rv$(XLEN)uc rv$(XLEN)mi
ifeq ($(XLEN),64)
	# Even on XLEN=64, the debug suite's test_csv_trace32 (called
	# unconditionally) drives the simulators with the rv32* ISA ELFs.
	# Build them alongside the native-XLEN set so both -32* and -64*
	# run-* targets resolve. Relies on the 64-bit toolchain's multilib
	# path with -march=rv32* picked by the upstream Makefile from the
	# target name — fails if the toolchain ships single-ABI only.
	PATH=$(RISCV_TOOLCHAIN_PATH)/bin:$$PATH $(MAKE) -C $(ISA_DIR) \
	  XLEN=32 RISCV_PREFIX=$(RISCV_PREFIX)- \
	  rv32ui rv32um rv32ua rv32uc
endif
	# The patched crt.S/syscalls.c reference VX_MEM_IO_* symbols from
	# the generated sw/VX_types.h; inject that include path into the
	# upstream Makefile via RISCV_GCC (the only compile entry point).
	PATH=$(RISCV_TOOLCHAIN_PATH)/bin:$$PATH $(MAKE) -C $(BENCHMARKS_DIR) \
	  XLEN=$(XLEN) RISCV_PREFIX=$(RISCV_PREFIX)- src_dir=$(BENCHMARKS_DIR) \
	  ABI=$(BENCH_ABI) RISCV_MARCH=$(BENCH_MARCH) \
	  RISCV_GCC="$(RISCV_PREFIX)-gcc -I$(ROOT_DIR)/sw" \
	  RISCV_LINK_OPTS="$(BENCH_LINK_OPTS)" \
	  $(addsuffix .riscv,$(BENCH_LIST))
	touch $@

$(ISA_DIR)/rv$(XLEN)uzfinx-p-%: $(ZFINX_DEPS)
	$(call zfinx_build,$(ISA_DIR)/rv64uf/$*.S,$@,$(ZFINX_ARCH))

$(ISA_DIR)/rv64uzdinx-p-move: $(ZFINX_DEPS)
	$(call zfinx_build,$(ZFINX_SRC_DIR)/move_d.S,$@,$(ZDINX_ARCH))

$(ISA_DIR)/rv64uzdinx-p-%: $(ZFINX_DEPS)
	$(call zfinx_build,$(ISA_DIR)/rv64ud/$*.S,$@,$(ZDINX_ARCH))

$(ISA_DIR)/rv$(XLEN)uzhinxmin-p-fcvt: $(ZFINX_DEPS)
	$(call zfinx_build,$(ZFINX_SRC_DIR)/fcvt_h.S,$@,$(ZHINX_ARCH))

$(ZFINX_STAMP): $(ZFINX_BINS)
	touch $@

install: $(RISCV_TESTS_STAMP) $(ZFINX_STAMP)

distclean-upstream:
	rm -rf $(RISCV_TESTS_DIR)

.PHONY: install distclean-upstream
