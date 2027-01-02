ROOT_DIR := $(realpath ../..)
include $(ROOT_DIR)/config.mk

INC_DIR := $(VORTEX_HOME)/sw/runtime/include
# libvortex.so + libvortex-<driver>.so live in the build tree's sw/runtime;
# ROOT_DIR is the build directory (realpath ../..) so this works for any
# build dir name (build, build32, build64).
RT_DIR  := $(ROOT_DIR)/sw/runtime

# test_module_kernel exercises a real kernel launch via vx_kernel_h; point
# it at the `basic` regression kernel image. The runtime() target in
# ci/regression.sh builds this before invoking run-simx.
VXBIN := $(ROOT_DIR)/tests/regression/basic/kernel.vxbin
# test_indirect launches the kernels of the `indirect` regression image.
INDIRECT_VXBIN := $(ROOT_DIR)/tests/regression/indirect/kernel.vxbin

CXXFLAGS += -std=c++17 -Wall -Wextra -Wfatal-errors -Werror
CXXFLAGS += -O2 -DNDEBUG
CXXFLAGS += -I$(INC_DIR) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(SW_COMMON_DIR)
# Resolve the toml + CONFIGS overrides into the canonical -D... list, the
# same way sim/simx/Makefile does. Project as -DVX_CFG_* flags.
XCONFIGS := $(call vx_xconfigs,$(CONFIGS) -DVX_CFG_XLEN=$(XLEN))
CXXFLAGS += $(XCONFIGS)

LDFLAGS += -Wl,-rpath,$(RT_DIR) -L$(RT_DIR) -lvortex -pthread

TESTS := test_basic test_async test_timeline_events test_module_kernel test_rect_fill \
         test_indirect
# Imported host memory needs a backend that implements it, so it runs on its
# own (run-import-<driver>) rather than in every driver's sweep.
IMPORT_TESTS ?= test_import_host test_import_reuse

.PHONY: all run run-simx run-rtlsim run-xrt clean FORCE

all: $(TESTS) $(IMPORT_TESTS)

# The stub library is compiled with CONFIGS (its device memory layout among
# them), and the case run before this one may have left another configuration's
# build in place: rebuild it for this one before any test links or runs.
$(RT_DIR)/libvortex.so: FORCE
	CONFIGS="$(CONFIGS)" flock $(RT_DIR)/.build.lock $(MAKE) -C $(RT_DIR)/stub DESTDIR=$(RT_DIR)

$(TESTS) $(IMPORT_TESTS): $(RT_DIR)/libvortex.so

test_basic: $(VORTEX_HOME)/tests/runtime/test_basic.cpp
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

test_async: $(VORTEX_HOME)/tests/runtime/test_async.cpp
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

test_timeline_events: $(VORTEX_HOME)/tests/runtime/test_timeline_events.cpp
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

test_module_kernel: $(VORTEX_HOME)/tests/runtime/test_module_kernel.cpp
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

test_rect_fill: $(VORTEX_HOME)/tests/runtime/test_rect_fill.cpp
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

test_import_host: $(VORTEX_HOME)/tests/runtime/test_import_host.cpp
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

test_import_reuse: $(VORTEX_HOME)/tests/runtime/test_import_reuse.cpp
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

test_indirect: $(VORTEX_HOME)/tests/runtime/test_indirect.cpp $(VORTEX_HOME)/tests/regression/indirect/common.h
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

# Bare run — honours whatever VORTEX_DRIVER is in the environment.
run: $(TESTS)
	@for t in $(TESTS); do \
	  echo "[RUN] $$t"; \
	  ./$$t || exit 1; \
	done

# CI entry points — pin the backend driver + locate the runtime libs and
# the test kernel image. VX_TEST_VXBIN is consumed by test_module_kernel.
run-simx: $(TESTS)
	@for t in $(TESTS); do \
	  echo "[RUN] $$t (simx)"; \
	  VORTEX_DRIVER=simx LD_LIBRARY_PATH=$(RT_DIR) \
	  VX_TEST_VXBIN=$(VXBIN) VX_TEST_INDIRECT_VXBIN=$(INDIRECT_VXBIN) ./$$t || exit 1; \
	done

run-rtlsim: $(TESTS)
	@for t in $(TESTS); do \
	  echo "[RUN] $$t (rtlsim)"; \
	  VORTEX_DRIVER=rtlsim LD_LIBRARY_PATH=$(RT_DIR) \
	  VX_TEST_VXBIN=$(VXBIN) VX_TEST_INDIRECT_VXBIN=$(INDIRECT_VXBIN) ./$$t || exit 1; \
	done

# Imported host memory alone, per backend. IMPORT_TESTS=<name> runs one.
run-import-%: $(IMPORT_TESTS)
	@for t in $(IMPORT_TESTS); do \
	  echo "[RUN] $$t ($*)"; \
	  VORTEX_DRIVER=$* LD_LIBRARY_PATH=$(RT_DIR) VX_TEST_VXBIN=$(VXBIN) ./$$t || exit 1; \
	done

# vx_dev_close prints the performance report with VORTEX_PROFILING set, and
# not again when the host printed it after its last launch completed. Each
# check: expected reports, VORTEX_PROFILING (none: unset), test_basic args.
run-legacy-perf-%: test_basic
	@echo "[RUN] test_basic legacy perf report ($*)"
	@for c in "0 none" "1 none --dump-perf" "1 1" "1 all" "1 1 --dump-perf" \
	          "2 1 --dump-perf --launch" "1 1 --launch --dump-perf"; do \
	  set -- $$c; want=$$1; prof=$$2; shift 2; \
	  out=$$(unset VORTEX_PROFILING; if [ "$$prof" != none ]; then VORTEX_PROFILING=$$prof; export VORTEX_PROFILING; fi; \
	         VORTEX_DRIVER=$* LD_LIBRARY_PATH=$(RT_DIR) VX_TEST_VXBIN=$(VXBIN) ./test_basic "$$@" 2>&1) \
	    || { printf '%s\n' "$$out"; echo "FAILED: VORTEX_PROFILING=$$prof test_basic $$*"; exit 1; }; \
	  n=$$(printf '%s\n' "$$out" | grep -c '^PERF: instrs='); \
	  if [ "$$n" != "$$want" ]; then \
	    printf '%s\n' "$$out"; \
	    echo "FAILED: VORTEX_PROFILING=$$prof test_basic $$*: $$n reports, expected $$want"; exit 1; \
	  fi; \
	done; echo PASSED

run-xrt: $(TESTS)
	@for t in $(TESTS); do \
	  echo "[RUN] $$t (xrt)"; \
	  VORTEX_DRIVER=xrt LD_LIBRARY_PATH=$(RT_DIR) \
	  VX_TEST_VXBIN=$(VXBIN) VX_TEST_INDIRECT_VXBIN=$(INDIRECT_VXBIN) ./$$t || exit 1; \
	done

clean:
	rm -f $(TESTS) $(IMPORT_TESTS)
