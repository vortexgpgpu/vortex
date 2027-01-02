all: cvfpu softfloat ramulator cocogfx

cvfpu:

SOFTFLOAT_DIR := softfloat/build/Linux-x86_64-GCC
SOFTFLOAT_OPTS := -fPIC -DSOFTFLOAT_ROUND_ODD -DINLINE_LEVEL=5 -DSOFTFLOAT_FAST_DIV32TO16 -DSOFTFLOAT_FAST_DIV64TO32 -DTHREAD_LOCAL=_Thread_local

# softfloat's own makefile does not track SOFTFLOAT_OPTS, so an archive built
# with older options (e.g. non-TLS softfloat_exceptionFlags) is otherwise kept.
softfloat:
	@echo '$(SOFTFLOAT_OPTS)' | cmp -s - softfloat.opts || $(MAKE) -C $(SOFTFLOAT_DIR) clean
	SPECIALIZE_TYPE=RISCV SOFTFLOAT_OPTS="$(SOFTFLOAT_OPTS)" $(MAKE) -C $(SOFTFLOAT_DIR)
	@echo '$(SOFTFLOAT_OPTS)' > softfloat.opts

# softfloat for a cross-compiled host program, in softfloat_cross/<arch>
# (softfloat-aarch64, with CC and AR naming the cross tools): the native
# build's options and specialization, so a test's reference results do not
# depend on the host it runs on.
softfloat-%:
	mkdir -p softfloat_cross/$*
	cp $(SOFTFLOAT_DIR)/platform.h softfloat_cross/$*/
	SPECIALIZE_TYPE=RISCV SOFTFLOAT_OPTS="$(SOFTFLOAT_OPTS)" $(MAKE) -C softfloat_cross/$* \
	  -f $(CURDIR)/$(SOFTFLOAT_DIR)/Makefile SOURCE_DIR=$(CURDIR)/softfloat/source \
	  COMPILE_C='$(CC) -c -Werror-implicit-function-declaration -DSOFTFLOAT_FAST_INT64 $$(SOFTFLOAT_OPTS) $$(C_INCLUDES) -O2 -o $$@' \
	  MAKELIB='$(AR) crs $$@'

ramulator/libramulator.so:
	cd ramulator && mkdir -p build && cd build && cmake .. && make -j4

# The GDDR6 device model Ramulator ships but does not build. It registers with
# Ramulator's factory when the library loads, built as Ramulator builds itself.
# Ramulator's cmake fetches spdlog and yaml-cpp into ramulator/ext, so the
# model compiles after it; otherwise the host's spdlog/fmt headers are used.
RAMULATOR_EXT_DIR := ramulator_ext
RAMULATOR_EXT_INCS := -isystem ramulator/src -isystem ramulator/ext/spdlog/include -isystem ramulator/ext/yaml-cpp/include
RAMULATOR_EXT_CXXFLAGS := -std=c++20 -O3 -DNDEBUG -fPIC $(RAMULATOR_EXT_INCS)

$(RAMULATOR_EXT_DIR)/gddr6.o: ramulator/src/dram/impl/GDDR6.cpp | ramulator/libramulator.so
	mkdir -p $(RAMULATOR_EXT_DIR)
	$(CXX) $(RAMULATOR_EXT_CXXFLAGS) -c $< -o $@

# Derive the sized controller from the same source as Generic, including
# its scheduling policy and command plugins. Keep the submodule pristine.
GENERIC_CONTROLLER := ramulator/src/dram_controller/impl/generic_dram_controller.cpp
$(RAMULATOR_EXT_DIR)/windowed_controller.cpp: $(GENERIC_CONTROLLER) ramulator_vortex/windowed.py ramulator_vortex/LICENSE
	mkdir -p $(RAMULATOR_EXT_DIR)
	python3 ramulator_vortex/windowed.py $< ramulator_vortex/LICENSE > $@.tmp
	mv $@.tmp $@

$(RAMULATOR_EXT_DIR)/windowed_controller.o: $(RAMULATOR_EXT_DIR)/windowed_controller.cpp | ramulator/libramulator.so
	$(CXX) $(RAMULATOR_EXT_CXXFLAGS) -c $< -o $@

$(RAMULATOR_EXT_DIR)/libramulator-vortex.so: $(RAMULATOR_EXT_DIR)/gddr6.o $(RAMULATOR_EXT_DIR)/windowed_controller.o ramulator/libramulator.so
	$(CXX) -shared $(filter %.o,$^) -Lramulator -lramulator -o $@.tmp
	mv $@.tmp $@

ramulator: ramulator/libramulator.so $(RAMULATOR_EXT_DIR)/libramulator-vortex.so

cocogfx/libcocogfx.a:
	$(MAKE) -C cocogfx
cocogfx: cocogfx/libcocogfx.a

# cocogfx for a cross-compiled host program, in cocogfx_cross/<arch>
# (cocogfx-aarch64, with CXX and AR naming the cross tools): cocogfx's sources
# and its own flags, built outside its tree so the native archive is kept.
COCOGFX_SRCS := $(wildcard cocogfx/src/*.cpp)
COCOGFX_FLAGS := -std=c++11 -fPIC -Wall -Wextra -Wfatal-errors -O2 -DNDEBUG -Icocogfx/include
cocogfx-%:
	mkdir -p cocogfx_cross/$*
	for s in $(COCOGFX_SRCS); do \
	  $(CXX) $(COCOGFX_FLAGS) -c $$s -o cocogfx_cross/$*/$$(basename $$s .cpp).o || exit 1; \
	done
	rm -f cocogfx_cross/$*/libcocogfx.a
	$(AR) rcs cocogfx_cross/$*/libcocogfx.a $(patsubst cocogfx/src/%.cpp,cocogfx_cross/$*/%.o,$(COCOGFX_SRCS))

clean:
	$(MAKE) -C $(SOFTFLOAT_DIR) clean
	rm -f softfloat.opts
	rm -rf ramulator/build ramulator/libramulator.so
	rm -f $(RAMULATOR_EXT_DIR)/windowed_controller.cpp $(RAMULATOR_EXT_DIR)/*.o $(RAMULATOR_EXT_DIR)/*.so
	$(MAKE) -C cocogfx clean
	rm -rf cocogfx_cross

.PHONY: all cvfpu softfloat ramulator cocogfx