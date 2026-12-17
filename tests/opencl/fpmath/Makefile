ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := fpmath

SRC_DIR := $(VORTEX_HOME)/tests/opencl/$(PROJECT)

SRCS := $(SRC_DIR)/main.cc

CXXFLAGS += -I$(VORTEX_HOME)/tests

kernel.cl: $(SRC_DIR)/kernel.cl
	cp $< $@

KERNEL_SRCS := kernel.cl

include ../common.mk

# The kernels to run, by prefix: a run may take a part of them. vec is for a device
# with the TFU: without it, pocl treats a vector call like any other.
PREFIXES := std native half fast $(if $(filter -DVX_CFG_EXT_TFU_ENABLE,$(XCONFIGS)),vec) cr crfast
override OPTS += $(PREFIXES)

# What pocl may run on the TFU. sqrt never; nothing that replaces a divide or a
# square root under -cl-fp32-correctly-rounded-divide-sqrt; nothing in a default
# build but native_*, half_* and rsqrt, which OpenCL lets be approximate.
family = $(foreach f,exp exp2 exp10,$1$f:ex2) $(foreach f,log log2 log10,$1$f:lg2) \
         $1sin:sinpi $1cos:cospi $1powr:lg2,ex2

TFU_OPS := std_div:fdiv std_recip:fdiv std_sqrt:fsqrt std_rsqrt:rsqrt std_invsqrt:fdiv,fsqrt
TFU_OPS += $(foreach f,exp exp2 exp10 log log2 log10 sin cos tanh,std_$f:none)
TFU_OPS += $(foreach p,native_native_ half_half_,$(filter-out half_half_cos%,$(call family,$p)) \
             $precip:rcp $pdivide:rcp $prsqrt:rsqrt $psqrt:fsqrt)
# half_* reduces to sine, whatever the function.
TFU_OPS += native_native_tan:sinpi,cospi,rcp half_half_cos:sinpi half_half_tan:sinpi,rcp
TFU_OPS += fast_div:rcp fast_recip:rcp fast_sqrt:fsqrt fast_rsqrt:rsqrt fast_invsqrt:rsqrt
TFU_OPS += $(call family,fast_) fast_tanh:tanh fast_tan:sinpi,cospi,rcp fast_pow:lg2,ex2,cospi
TFU_OPS += vec_exp_2:ex2 vec_exp2_4:ex2 vec_exp10_8:ex2 vec_log_2:lg2 vec_log2_4:lg2 \
           vec_log10_8:lg2 vec_sin_2:sinpi vec_cos_4:cospi vec_tanh_8:tanh \
           vec_tan_2:sinpi,cospi,rcp vec_pow_4:lg2,ex2,cospi vec_powr_8:lg2,ex2
TFU_OPS += cr_div:fdiv cr_recip:fdiv cr_sqrt:fsqrt cr_rsqrt:fdiv,fsqrt cr_invsqrt:fdiv,fsqrt
TFU_OPS += $(call family,cr_native_) cr_native_tan:sinpi,cospi,fdiv cr_native_recip:fdiv \
           cr_native_divide:fdiv cr_native_rsqrt:fdiv,fsqrt cr_native_sqrt:fsqrt
TFU_OPS += crfast_div:fdiv crfast_recip:fdiv crfast_sqrt:fsqrt crfast_rsqrt:fdiv,fsqrt \
           crfast_invsqrt:fdiv,fsqrt

TFU_OPS := $(filter $(PREFIXES:%=%_%),$(TFU_OPS))

main.cc.o: $(VORTEX_HOME)/tests/fp_accuracy.h

include $(VORTEX_HOME)/tests/tfu_check.mk
