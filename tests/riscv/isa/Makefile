include ../common.mk

# Upstream RISC-V ISA tests (riscv-tests/isa). The upstream tree is cloned
# and built by the $(RISCV_TESTS_STAMP) rule in ../common.mk; the run-*
# targets below depend on it, so the first invocation auto-installs.
#
# These tests run unmodified — Vortex's synchronous trap path (ECALL ->
# mtvec) lets the test's own trap_vector run, and the HTIF `tohost`
# watcher in the simulators harvests pass/fail.

# Skip an extension's ISA tests when the build is configured without it:
# AMO and double-precision instructions are illegal there. Resolve the
# post-preprocessor value of EXT_<X>_ENABLED rather than grepping (the header
# always lists both 0 and 1 branches inside an #ifdef block). The header also
# defines functions, so the value is the last line of the output, and D
# defaults on with XLEN, so XLEN is defined too.
cfg_value = $(shell echo '$(1)' | gcc -E -P -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN) $(CONFIGS) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -include VX_config.h - 2>/dev/null | tail -n 1 | tr -d ' \t\n')
HAS_EXT_A := $(call cfg_value,VX_CFG_EXT_A_ENABLED)
HAS_EXT_C := $(call cfg_value,VX_CFG_EXT_C_ENABLED)
HAS_EXT_F := $(call cfg_value,VX_CFG_EXT_F_ENABLED)
HAS_EXT_D := $(call cfg_value,VX_CFG_EXT_D_ENABLED)
HAS_EXT_ZFHMIN := $(call cfg_value,VX_CFG_EXT_ZFHMIN_ENABLED)

# Test-suite prefixes (extension-gated). A/C/F/D/Zfhmin are only run when the
# build was configured with the corresponding extension. F, D and Zfhmin are
# Zfinx, Zdinx and Zhinxmin: the upstream F and D tests on x registers
# (rv*uzfinx, rv64uzdinx) and the half conversions (rv*uzhinxmin), built for
# this build's XLEN by ../common.mk. D exists at XLEN 64 only, and the RV64
# half test also converts to and from double, so it needs D.
P_32I := rv32ui-p
P_32M := rv32um-p
P_32F :=
P_32D :=
P_32A :=
P_32C :=
P_64I := rv64ui-p
P_64M := rv64um-p
P_64F :=
P_64D :=
P_64A :=
P_64C :=
P_32MI := rv32mi-p
P_64MI := rv64mi-p
ifneq ($(HAS_EXT_A),0)
P_32A := rv32ua-p
P_64A := rv64ua-p
endif
ifneq ($(HAS_EXT_F),0)
ifeq ($(XLEN),32)
P_32F := rv32uzfinx-p
ifneq ($(HAS_EXT_ZFHMIN),0)
P_32F += rv32uzhinxmin-p
endif
else
P_64F := rv64uzfinx-p
ifneq ($(HAS_EXT_D),0)
P_64D := rv64uzdinx-p
ifneq ($(HAS_EXT_ZFHMIN),0)
P_64D += rv64uzhinxmin-p
endif
endif
endif
endif
ifneq ($(HAS_EXT_C),0)
P_32C := rv32uc-p
P_64C := rv64uc-p
endif

# Known-unsupported tests, skipped by run_isa: fence_i (no instruction-cache
# coherence), ma_data (no misaligned-access trap), rv64uc-p-rvc (misaligned
# C.FLD the upstream test expects to trap on).
ISA_SKIP := *-fence_i|*-ma_data|rv64uc-p-rvc
# The machine-mode suites run mcsr, scall, sbreak, illegal, shamt, csr, and
# ma_fetch. The tests that need a trap source or a CSR Vortex does not model
# are skipped:
#   ma_addr, *-misaligned - misaligned load/store traps
#   breakpoint           - Sdtrig trigger CSRs (tselect, tdata1/2, tcontrol)
#   zicntr               - user counters cycle/instret (Zicntr)
#   instret_overflow     - writable minstret and mcountinhibit
#   pmpaddr              - PMP
ISA_SKIP := $(ISA_SKIP)|rv*mi-p-ma_addr|rv*mi-p-*-misaligned
ISA_SKIP := $(ISA_SKIP)|rv*mi-p-breakpoint|rv*mi-p-zicntr|rv*mi-p-instret_overflow
ISA_SKIP := $(ISA_SKIP)|rv*mi-p-pmpaddr

# Run one or more test-suite prefixes against a simulator.
#   $(1) = simulator (simx | rtlsim)
#   $(2) = space-separated test prefixes (e.g. "rv32ui-p rv32um-p")
# A run that finds no test fails: an empty prefix list (an extension the
# build leaves out) must not read as a pass.
define run_isa
@fail=; ran=0; for pfx in $(2); do for t in $(ISA_DIR)/$$pfx-*; do \
  case "$$t" in *.dump) continue;; esac; [ -f "$$t" ] || continue; \
  b=`basename $$t`; \
  case "$$b" in $(ISA_SKIP)) echo "[skip] $$b"; continue;; esac; \
  echo "[run]  $$b"; ran=`expr $$ran + 1`; $(SIM_DIR)/$(1)/$(1) "$$t" || { echo "[FAIL] $$b"; fail="$$fail $$b"; }; \
done; done; [ $$ran -gt 0 ] || { echo "[$(1)] FAILED: no test ran for '$(strip $(2))'"; exit 1; }; \
[ -z "$$fail" ] || { echo "[$(1)] FAILED:$$fail"; exit 1; }; echo "[$(1)] passed: $(2)"
endef

all:

run-simx-32imf: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_32I) $(P_32M) $(P_32F))

run-simx-64imf: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_64I) $(P_64M) $(P_64F))

run-simx-32imafd: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_32I) $(P_32M) $(P_32F) $(P_32D) $(P_32A) $(P_32C))

run-simx-64imafd: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_64I) $(P_64M) $(P_64F) $(P_64D) $(P_64A) $(P_64C))

run-simx-32i: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_32I))

run-simx-32im: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_32I) $(P_32M))

run-simx-32f: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_32F))

run-simx-32d: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_32D))

run-simx-32a: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_32A))

run-simx-32c: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_32C))

run-simx-32mi: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_32MI))

run-simx-64im: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_64I) $(P_64M))

run-simx-64f: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_64F))

run-simx-64d: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_64D))

run-simx-64a: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_64A))

run-simx-64c: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_64C))

run-simx-64mi: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_64MI))

# Zfinx conformance alone: F (and Zhinxmin) at XLEN 32; F, D (and Zhinxmin)
# at XLEN 64.
run-simx-32zfinx: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_32F) $(P_32D))

run-simx-64zfinx: $(ZFINX_STAMP)
	$(call run_isa,simx,$(P_64F) $(P_64D))

run-simx-32: run-simx-32imafd run-simx-32mi

run-simx-64: run-simx-32imafd run-simx-64imafd run-simx-64mi

run-simx: run-simx-$(XLEN)

run-rtlsim-32imf: $(ZFINX_STAMP)
	$(call run_isa,rtlsim,$(P_32I) $(P_32M) $(P_32F))

run-rtlsim-64imf: $(ZFINX_STAMP)
	$(call run_isa,rtlsim,$(P_64I) $(P_64M) $(P_64F))

run-rtlsim-32i: $(ZFINX_STAMP)
	$(call run_isa,rtlsim,$(P_32I))

run-rtlsim-32im: $(ZFINX_STAMP)
	$(call run_isa,rtlsim,$(P_32I) $(P_32M))

run-rtlsim-32f: $(ZFINX_STAMP)
	$(call run_isa,rtlsim,$(P_32F))

run-rtlsim-32a: $(ZFINX_STAMP)
	$(call run_isa,rtlsim,$(P_32A))

run-rtlsim-32c: $(ZFINX_STAMP)
	$(call run_isa,rtlsim,$(P_32C))

run-rtlsim-32mi: $(ZFINX_STAMP)
	$(call run_isa,rtlsim,$(P_32MI))

run-rtlsim-64im: $(ZFINX_STAMP)
	$(call run_isa,rtlsim,$(P_64I) $(P_64M))

run-rtlsim-64f: $(ZFINX_STAMP)
	$(call run_isa,rtlsim,$(P_64F))

run-rtlsim-64d: $(ZFINX_STAMP)
	$(call run_isa,rtlsim,$(P_64D))

run-rtlsim-64a: $(ZFINX_STAMP)
	$(call run_isa,rtlsim,$(P_64A))

run-rtlsim-64c: $(ZFINX_STAMP)
	$(call run_isa,rtlsim,$(P_64C))

run-rtlsim-64mi: $(ZFINX_STAMP)
	$(call run_isa,rtlsim,$(P_64MI))

run-rtlsim-64d: $(ZFINX_STAMP)
	$(call run_isa,rtlsim,$(P_64D))

run-rtlsim-32zfinx: $(ZFINX_STAMP)
	$(call run_isa,rtlsim,$(P_32F) $(P_32D))

run-rtlsim-64zfinx: $(ZFINX_STAMP)
	$(call run_isa,rtlsim,$(P_64F) $(P_64D))

run-rtlsim-32: run-rtlsim-32imf run-rtlsim-32mi

run-rtlsim-64: run-rtlsim-32imf run-rtlsim-64imf run-rtlsim-64mi

run-rtlsim: run-rtlsim-$(XLEN)

clean:

.PHONY: all clean \
        run-simx run-simx-32 run-simx-64 run-rtlsim run-rtlsim-32 run-rtlsim-64 \
        run-simx-32zfinx run-simx-64zfinx run-rtlsim-32zfinx run-rtlsim-64zfinx
