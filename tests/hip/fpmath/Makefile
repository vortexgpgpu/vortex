ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := fpmath

SRC_DIR := $(VORTEX_HOME)/tests/hip/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

common.h: $(SRC_DIR)/common.h
	cp $< $@

include ../common.mk

HIPCC_FLAGS += -I$(VORTEX_HOME)/tests

fast_math.o: $(SRC_DIR)/fast_math.cpp common.h
	HIP_CLANG_PATH=$(HIP_CLANG_PATH) LD_LIBRARY_PATH=$(LLVM_PATH)/lib:$(LD_LIBRARY_PATH) $(HIPCC) $(filter-out -L% -Wl%,$(HIPCC_FLAGS)) --use_fast_math -I. -c $< -o $@

$(PROJECT): fast_math.o $(VORTEX_HOME)/tests/fp_accuracy.h
$(PROJECT): private HIPCC_FLAGS += fast_math.o

# The intrinsics CUDA lets be approximate use the TFU in every build, and the f32
# functions and divides under --use_fast_math; sqrtf, 64-bit divides and the
# intrinsics with a stated rounding never do.
intrinsics = $1___expf:ex2 $1___exp10f:ex2 $1___logf:lg2 $1___log2f:lg2 $1___log10f:lg2 \
             $1___sinf:trig $1___cosf:trig $1___sincosf:trig $1___tanf:trig,rcp \
             $1___powf:lg2,ex2 $1___fdividef:rcp $1_rsqrtf:rsqrt
rounded = $1___fadd_rn:none $1___fadd_rn_error:none $1___fmul_rn:none $1___fmaf_rn:none \
          $1___fdiv_rn:fdiv $1___frcp_rn:fdiv $1___fsqrt_rn:fsqrt $1___frsqrt_rn:fdiv,fsqrt

TFU_OPS := $(foreach p,std fast,$(call intrinsics,$p) $(call rounded,$p) $p_sqrtf:fsqrt $p_div_f64:none)
TFU_OPS += std_div:fdiv std_invsqrt:fdiv,fsqrt std_expf:none std_logf:none std_sinf:none \
           std_sincosf:none std_powf:none
TFU_OPS += fast_div:rcp fast_invsqrt:rsqrt fast_expf:ex2 fast_logf:lg2 fast_sinf:trig \
           fast_sincosf:trig fast_powf:lg2,ex2
include $(VORTEX_HOME)/tests/tfu_check.mk
