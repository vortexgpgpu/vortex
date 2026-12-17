ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := fpmath

SRC_DIR := $(VORTEX_HOME)/tests/hip/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

common.h: $(SRC_DIR)/common.h
	cp $< $@

include ../common.mk

HIPCC_FLAGS += -I$(VORTEX_HOME)/tests

# The device code's lowering is in chipStar's headers.
CHIPSTAR_DEPS := $(wildcard $(HIPCC) $(addprefix $(CHIPSTAR_PATH)/include/hip/devicelib/,*.hh */*.hh))

fast_math.o: $(SRC_DIR)/fast_math.cpp common.h $(CHIPSTAR_DEPS)
	HIP_CLANG_PATH=$(HIP_CLANG_PATH) LD_LIBRARY_PATH=$(LLVM_PATH)/lib:$(LD_LIBRARY_PATH) $(HIPCC) $(filter-out -L% -Wl%,$(HIPCC_FLAGS)) --use_fast_math -I. -c $< -o $@

$(PROJECT): fast_math.o $(VORTEX_HOME)/tests/fp_accuracy.h $(CHIPSTAR_DEPS)
$(PROJECT): private HIPCC_FLAGS += fast_math.o

# The kernels to run, by prefix: a run may take a part of them.
PREFIXES := std intr fast fastintr
override OPTS += $(PREFIXES)

# The intrinsics CUDA lets be approximate use the TFU in every build, and the f32
# functions and divides under --use_fast_math; sqrtf, 64-bit divides and the
# intrinsics with a stated rounding never do.
TFU_OPS := $(foreach p,intr_ fastintr_, \
             $p__expf:ex2 $p__exp10f:ex2 $p__logf:lg2 $p__log2f:lg2 $p__log10f:lg2 \
             $p__sinf:sinpi $p__cosf:cospi $p__sincosf:sinpi,cospi $p__tanf:sinpi,cospi,rcp \
             $p__powf:lg2,ex2 $p__fdividef:rcp \
             $p__fadd_rn:none $p__fadd_rn_error:none $p__fmul_rn:none $p__fmaf_rn:none \
             $p__fdiv_rn:fdiv $p__frcp_rn:fdiv $p__fsqrt_rn:fsqrt $p__frsqrt_rn:fdiv,fsqrt)
TFU_OPS += std_div:fdiv std_sqrtf:fsqrt std_rsqrtf:rsqrt std_invsqrt:fdiv,fsqrt std_expf:none \
           std_logf:none std_sinf:none std_sincosf:none std_powf:none std_div_f64:none
TFU_OPS += fast_div:rcp fast_sqrtf:fsqrt fast_rsqrtf:rsqrt fast_invsqrt:rsqrt fast_expf:ex2 \
           fast_logf:lg2 fast_sinf:sinpi fast_sincosf:sinpi,cospi fast_powf:lg2,ex2 fast_div_f64:none
TFU_OPS := $(filter $(PREFIXES:%=%_%),$(TFU_OPS))
include $(VORTEX_HOME)/tests/tfu_check.mk
