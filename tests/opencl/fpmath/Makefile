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

# What pocl may run on the TFU. sqrt never; nothing that replaces a divide or a
# square root under -cl-fp32-correctly-rounded-divide-sqrt; nothing in a default
# build but native_*, half_* and rsqrt, which OpenCL lets be approximate.
family = $(foreach f,exp exp2 exp10,$1$f:ex2) $(foreach f,log log2 log10,$1$f:lg2) \
         $1sin:trig $1cos:trig $1powr:lg2,ex2

TFU_OPS := std_div:fdiv std_recip:fdiv std_sqrt:fsqrt std_rsqrt:rsqrt std_invsqrt:fdiv,fsqrt
TFU_OPS += $(foreach f,exp exp2 exp10 log log2 log10 sin cos,std_$f:none)
TFU_OPS += $(foreach p,native_native_ half_half_,$(call family,$p) $ptan:trig,rcp $precip:rcp \
             $pdivide:rcp $prsqrt:rsqrt $psqrt:fsqrt)
TFU_OPS += fast_div:rcp fast_recip:rcp fast_sqrt:fsqrt fast_rsqrt:rsqrt fast_invsqrt:rsqrt
TFU_OPS += $(filter-out fast_powr%,$(call family,fast_))
TFU_OPS += cr_div:fdiv cr_recip:fdiv cr_sqrt:fsqrt cr_rsqrt:fdiv,fsqrt cr_invsqrt:fdiv,fsqrt
TFU_OPS += $(call family,cr_native_) cr_native_tan:trig,fdiv cr_native_recip:fdiv \
           cr_native_divide:fdiv cr_native_rsqrt:fdiv,fsqrt cr_native_sqrt:fsqrt
TFU_OPS += crfast_div:fdiv crfast_recip:fdiv crfast_sqrt:fsqrt crfast_rsqrt:fdiv,fsqrt \
           crfast_invsqrt:fdiv,fsqrt

main.cc.o: $(VORTEX_HOME)/tests/fp_accuracy.h

include $(VORTEX_HOME)/tests/tfu_check.mk
