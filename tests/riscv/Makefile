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

# The same runs on a SimX of its own, built at -O1 with UBSan: any undefined
# behaviour aborts the run, so no emulated result depends on the optimizer.
UBSAN_SIM_DIR := $(CURDIR)/ubsan
UBSAN_SIMX_OPT := -O1 -fsanitize=undefined -fno-sanitize-recover=undefined -fno-semantic-interposition

ubsan-simx:
	$(MAKE) -C $(SIM_DIR)/simx DESTDIR=$(UBSAN_SIM_DIR)/simx SIMX_OPT="$(UBSAN_SIMX_OPT)"

run-simx-ubsan: run-simx-ubsan-isa run-simx-ubsan-benchmarks

run-simx-ubsan-isa run-simx-ubsan-benchmarks: ubsan-simx $(RISCV_TESTS_STAMP)
	$(MAKE) -C $(patsubst run-simx-ubsan-%,%,$@) run-simx SIM_DIR=$(UBSAN_SIM_DIR)

clean:

.PHONY: all run-simx run-rtlsim clean ubsan-simx run-simx-ubsan
.PHONY: run-simx-isa run-simx-benchmarks run-rtlsim-isa run-rtlsim-benchmarks
.PHONY: run-simx-ubsan-isa run-simx-ubsan-benchmarks
