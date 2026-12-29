include common.mk

# `install` and the $(RISCV_TESTS_STAMP) rule come from common.mk; it
# clones + builds the upstream riscv-tests ISA suites and benchmarks.

all:

# The ISA suites and the benchmarks are separate targets, so that make -k runs
# the benchmarks after a failing ISA test.
run-simx: run-simx-isa run-simx-benchmarks
run-rtlsim: run-rtlsim-isa run-rtlsim-benchmarks

run-simx-isa run-simx-benchmarks: $(RISCV_TESTS_STAMP)
	$(MAKE) -C $(patsubst run-simx-%,%,$@) run-simx

run-rtlsim-isa run-rtlsim-benchmarks: $(RISCV_TESTS_STAMP)
	$(MAKE) -C $(patsubst run-rtlsim-%,%,$@) run-rtlsim

clean:

.PHONY: all run-simx run-rtlsim clean
.PHONY: run-simx-isa run-simx-benchmarks run-rtlsim-isa run-rtlsim-benchmarks
