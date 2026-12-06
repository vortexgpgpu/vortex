ROOT_DIR := $(realpath ../..)
include $(ROOT_DIR)/config.mk

all:
	$(MAKE) -C generic_queue
	$(MAKE) -C mem_scheduler
	$(MAKE) -C mmu_park
	$(MAKE) -C mem_wrsp
	$(MAKE) -C cache
	$(MAKE) -C cache_mem_bp
	$(MAKE) -C mem_to_axi
	$(MAKE) -C core
	$(MAKE) -C issue
	$(MAKE) -C lmem_unit
	$(MAKE) -C mem_unit
	$(MAKE) -C tcu_fedp
	$(MAKE) -C cta_dispatcher
	$(MAKE) -C mmu
	$(MAKE) -C tlb_l2
	$(MAKE) -C kmu
	$(MAKE) -C dxa_core
	$(MAKE) -C tcu_unit
	$(MAKE) -C cp_arbiter
	$(MAKE) -C cp_engine
	$(MAKE) -C cp_launch
	$(MAKE) -C cp_dcr_proxy
	$(MAKE) -C cp_dcr_mmu
	$(MAKE) -C cp_unpack
	$(MAKE) -C cp_axil_regfile
	$(MAKE) -C afu_axil_demux
	$(MAKE) -C afu_reset_seq
	$(MAKE) -C foldsim_mem
	$(MAKE) -C foldsim_mem_staged
	$(MAKE) -C foldsim_mem_spec
	$(MAKE) -C foldsim_mem_spec2
	$(MAKE) -C foldsim_mem_s8
	$(MAKE) -C foldsim_mem_spec_s8
	$(MAKE) -C foldsim_mem_spec2_s8
	$(MAKE) -C foldsim_mem_ch2
	$(MAKE) -C foldsim_mem_war
	$(MAKE) -C foldsim_vmem
	$(MAKE) -C foldsim_vmem_dw32
	$(MAKE) -C foldsim_vmem_dw1024
	$(MAKE) -C foldsim_vmem_dw128m1
	$(MAKE) -C foldsim_vmem_q10
	$(MAKE) -C foldsim_vmem_dw4096
	$(MAKE) -C foldsim_vmem_c64
	$(MAKE) -C foldsim_vmem_c1024m1
	$(MAKE) -C foldsim_vmem_c256dw1024
	$(MAKE) -C foldsim_vmem_c16q10
	$(MAKE) -C foldsim_vmem_c8dw4096
	$(MAKE) -C foldsim_vmem_i1
	$(MAKE) -C foldsim_vmem_eng_f1
	$(MAKE) -C foldsim_vmem_eng_f0
	$(MAKE) -C foldsim_vmem_c64f0
	$(MAKE) -C foldsim_vmem_i1f0
	$(MAKE) -C foldsim_vmem_i1c256
	$(MAKE) -C foldsim_vmem_i4c64
	$(MAKE) -C foldsim_vmem_c16pin
	$(MAKE) -C foldsim_vmem_np2c512
	$(MAKE) -C foldsim_vmem_kz0
	$(MAKE) -C foldsim_vmem_kzbig
	$(MAKE) -C foldsim_vmem_i1a12c1024
	$(MAKE) -C foldsim_vmem_share
	$(MAKE) -C foldsim_vmem_share_w
	$(MAKE) -C foldsim_vmem_share_c
	$(MAKE) -C foldsim_vmem_group
	$(MAKE) -C foldsim_vmem_group_c64
	$(MAKE) -C foldsim_vmem_group_np2
	$(MAKE) -C foldsim_vmem_group_m1
	$(MAKE) -C foldsim_vmem_group_l2
	$(MAKE) -C foldsim_ctrl
	$(MAKE) -C foldsim_ctrl_p2
	$(MAKE) -C mm_axi_arb
	$(MAKE) -C cp_axi_path
	$(MAKE) -C cp_dma
	$(MAKE) -C cp_llc_port
	$(MAKE) -C stream_arb
	$(MAKE) -C sticky_arb
	$(MAKE) -C cp_core
	$(MAKE) -C fma_unit
	$(MAKE) -C fdiv_unit
	$(MAKE) -C fsqrt_unit
	$(MAKE) -C fcvt_unit
	$(MAKE) -C fdivsqrt_unit
	$(MAKE) -C tex_lerp
	$(MAKE) -C tex_bc15
# Descriptor-mode TEX exists at XLEN=32 only (VX_define.vh's EXT_TEX_DESC_ENABLE
# guard, misa bit 32+22's XLEN term in VX_config.toml): a 64-bit tree has no
# VX_tex_desc to build.
ifeq ($(XLEN),32)
	$(MAKE) -C tex_desc
endif
	$(MAKE) -C tex_decode
	$(MAKE) -C tex_wide
	$(MAKE) -C tex_bptc
	$(MAKE) -C tfu_unit
	$(MAKE) -C raster_geom_setup
	$(MAKE) -C raster_geom_fetch
	$(MAKE) -C raster_geom_core
	$(MAKE) -C raster_geom_cull
	$(MAKE) -C raster_geom_writer
	$(MAKE) -C raster_geom
	$(MAKE) -C serial_muldiv
	$(MAKE) -C alu_muldiv
	$(MAKE) -C mem_req_pending
	$(MAKE) -C cache_init_eq
	$(MAKE) -C cache_req_flush
	$(MAKE) -C ipdom_stack
	$(MAKE) -C serial_div

run:
	$(MAKE) -C generic_queue run
	$(MAKE) -C mem_scheduler run
	$(MAKE) -C mmu_park run
	$(MAKE) -C mem_wrsp run
	$(MAKE) -C cache run
	$(MAKE) -C cache_mem_bp run
	$(MAKE) -C mem_to_axi run
	$(MAKE) -C core run
	$(MAKE) -C issue run
	$(MAKE) -C lmem_unit run
	$(MAKE) -C mem_unit run
	$(MAKE) -C tcu_fedp run
	$(MAKE) -C cta_dispatcher run
	$(MAKE) -C mmu run
	$(MAKE) -C mmu run OPTS=--fair
	$(MAKE) -C tlb_l2 run
	$(MAKE) -C tlb_l2 run OPTS=--fair
	$(MAKE) -C kmu run
	$(MAKE) -C dxa_core run
	$(MAKE) -C tcu_unit run
	$(MAKE) -C cp_arbiter run
	$(MAKE) -C cp_engine run
	$(MAKE) -C cp_launch run
	$(MAKE) -C cp_dcr_proxy run
	$(MAKE) -C cp_dcr_mmu run
	$(MAKE) -C cp_unpack run
	$(MAKE) -C cp_axil_regfile run
	$(MAKE) -C afu_axil_demux run
	$(MAKE) -C afu_reset_seq run
	$(MAKE) -C foldsim_mem run
	$(MAKE) -C foldsim_mem_staged run
	$(MAKE) -C foldsim_mem_spec run
	$(MAKE) -C foldsim_mem_spec2 run
	$(MAKE) -C foldsim_mem_s8 run
	$(MAKE) -C foldsim_mem_spec_s8 run
	$(MAKE) -C foldsim_mem_spec2_s8 run
	$(MAKE) -C foldsim_mem_ch2 run
	$(MAKE) -C foldsim_vmem run
	$(MAKE) -C foldsim_vmem_dw32 run
	$(MAKE) -C foldsim_vmem_dw1024 run
	$(MAKE) -C foldsim_vmem_dw128m1 run
	$(MAKE) -C foldsim_vmem_q10 run
	$(MAKE) -C foldsim_vmem_dw4096 run
	$(MAKE) -C foldsim_vmem_c64 run
	$(MAKE) -C foldsim_vmem_c1024m1 run
	$(MAKE) -C foldsim_vmem_c256dw1024 run
	$(MAKE) -C foldsim_vmem_c16q10 run
	$(MAKE) -C foldsim_vmem_c8dw4096 run
	$(MAKE) -C foldsim_vmem_i1 run
	$(MAKE) -C foldsim_vmem_eng_f1 run
	$(MAKE) -C foldsim_vmem_eng_f0 run
	$(MAKE) -C foldsim_vmem_c64f0 run
	$(MAKE) -C foldsim_vmem_i1f0 run
	$(MAKE) -C foldsim_vmem_i1c256 run
	$(MAKE) -C foldsim_vmem_i4c64 run
	$(MAKE) -C foldsim_vmem_c16pin run
	$(MAKE) -C foldsim_vmem_np2c512 run
	$(MAKE) -C foldsim_vmem_kz0 run
	$(MAKE) -C foldsim_vmem_kzbig run
	$(MAKE) -C foldsim_vmem_i1a12c1024 run
	$(MAKE) -C foldsim_vmem_share run
	$(MAKE) -C foldsim_vmem_share_w run
	$(MAKE) -C foldsim_vmem_share_c run
	$(MAKE) -C foldsim_ctrl run
	$(MAKE) -C foldsim_ctrl_p2 run
	$(MAKE) -C mm_axi_arb run
	$(MAKE) -C cp_axi_path run
	$(MAKE) -C cp_dma run
	$(MAKE) -C cp_llc_port run
	$(MAKE) -C stream_arb run
	$(MAKE) -C sticky_arb run
	$(MAKE) -C cp_core run
	$(MAKE) -C fma_unit run
	$(MAKE) -C fdiv_unit run
	$(MAKE) -C fsqrt_unit run
	$(MAKE) -C fcvt_unit run
	$(MAKE) -C fdivsqrt_unit run
	$(MAKE) -C tex_lerp run
	$(MAKE) -C tex_bc15 run
ifeq ($(XLEN),32)
	$(MAKE) -C tex_desc run
endif
	$(MAKE) -C tex_decode run
	$(MAKE) -C tex_wide run
	$(MAKE) -C tex_bptc run
	$(MAKE) -C tfu_unit run
	$(MAKE) -C raster_geom_setup run
	$(MAKE) -C raster_geom_fetch run
	$(MAKE) -C raster_geom_core run
	$(MAKE) -C raster_geom_cull run
	$(MAKE) -C raster_geom_writer run
	$(MAKE) -C raster_geom run
	$(MAKE) -C serial_muldiv run
	$(MAKE) -C alu_muldiv run
	$(MAKE) -C mem_req_pending run
	$(MAKE) -C cache_init_eq run
	$(MAKE) -C cache_req_flush run
	$(MAKE) -C ipdom_stack run
	$(MAKE) -C serial_div run

# Command processor blocks only — executed (not just built) so CI gates the CP.
run-cp:
	$(MAKE) -C cp_arbiter run
	$(MAKE) -C cp_engine run
	$(MAKE) -C cp_launch run
	$(MAKE) -C cp_dcr_proxy run
	$(MAKE) -C cp_unpack run
	$(MAKE) -C cp_axil_regfile run
	$(MAKE) -C cp_axi_path run
	$(MAKE) -C cp_dma run
	$(MAKE) -C cp_core run

# FPU arithmetic units only — executed (not just built) so CI gates correctness.
run-fpu:
	$(MAKE) -C fma_unit run
	$(MAKE) -C fdiv_unit run
	$(MAKE) -C fsqrt_unit run
	$(MAKE) -C fdiv_unit clean
	$(MAKE) -C fdiv_unit run LATENCY=31 SPLIT=1
	$(MAKE) -C fdiv_unit clean
	$(MAKE) -C fsqrt_unit clean
	$(MAKE) -C fsqrt_unit run LATENCY=31 SPLIT=1
	$(MAKE) -C fsqrt_unit clean
	$(MAKE) -C fsqrt_unit run FLEN=64 LATENCY=32
	$(MAKE) -C fsqrt_unit clean
	$(MAKE) -C fcvt_unit run
	$(MAKE) -C fdivsqrt_unit run
	$(MAKE) -C fdivsqrt_unit clean
	$(MAKE) -C fdivsqrt_unit run FLEN=64 LATENCY=32
	$(MAKE) -C fdivsqrt_unit clean

# CTA dispatch, its warp lane records checked: compute launches, then compute
# and lane-payload launches interleaved and back to back at 16 threads (a
# 15-stage thread-index pipeline), from a generic launch master, on one launch
# lane and on two.
run-cta-dispatcher:
	$(MAKE) -C cta_dispatcher clean
	$(MAKE) -C cta_dispatcher run
	$(MAKE) -C cta_dispatcher clean
	$(MAKE) -C cta_dispatcher run CONFIGS="-DVX_CFG_NUM_THREADS=16 -DKMU_LANE_PAYLOAD_ENABLE -DKMU_LANE_PAYLOAD_BITS=12"
	$(MAKE) -C cta_dispatcher clean
	$(MAKE) -C cta_dispatcher run CONFIGS="-DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=8 -DVX_CFG_ISSUE_WIDTH=2 -DKMU_LANE_PAYLOAD_ENABLE -DKMU_LANE_PAYLOAD_BITS=12"
	$(MAKE) -C cta_dispatcher clean
	$(MAKE) -C cta_dispatcher run CONFIGS="-DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_FETCH_WIDTH=2 -DKMU_LANE_PAYLOAD_ENABLE -DKMU_LANE_PAYLOAD_BITS=12"
	$(MAKE) -C cta_dispatcher clean

# Geometry front end: setup engine and primitive datapath against the setup
# source; small-primitive cull against the SimX model (and its 1x control);
# the fetch against its primitive model;
# record writer: the release rule's coherence check passes, and fails on its
# known-bad controls (a memory acknowledging before performing; a release
# window shorter than a line's span).
# (raster_geom_setup's watchdog allows -c cycles per vector: the a64s engine's
# initiation interval is 64, the default, so it gets twice that)
run-geom:
	$(MAKE) -C raster_geom_setup run OPTS="-c 128"
	$(MAKE) -C raster_geom_fetch run
	$(MAKE) -C raster_geom_core run
	$(MAKE) -C raster_geom_cull run
	! $(MAKE) -C raster_geom_cull run OPTS=-c
	$(MAKE) -C raster_geom_writer run
	! $(MAKE) -C raster_geom_writer run OPTS=-e
	$(MAKE) -C raster_geom_writer clean
	! $(MAKE) -C raster_geom_writer run CONTROL=1
	$(MAKE) -C raster_geom_writer clean
	$(MAKE) -C raster_geom run
	! $(MAKE) -C raster_geom run OPTS=-e

# TCU_LD's address unit, its 32 metadata lanes through an LSU port as wide as
# the TCU (one batch) and a quarter as wide (four batches).
run-tcu-agu:
	$(MAKE) -C tcu_agu clean
	$(MAKE) -C tcu_agu run LSU_LANES=32
	$(MAKE) -C tcu_agu clean
	$(MAKE) -C tcu_agu run LSU_LANES=8
	$(MAKE) -C tcu_agu clean

# The launch bus's 1 -> N distribute against its reference: eight outputs, and
# six whose fragment digit is dest / 3 (a level of non-power-of-two width).
run-kmu-bus-arb:
	$(MAKE) -C kmu_bus_arb clean
	$(MAKE) -C kmu_bus_arb run
	$(MAKE) -C kmu_bus_arb clean
	$(MAKE) -C kmu_bus_arb run CONFIGS="-DKBA_N=6 -DKBA_DIV=3"
	$(MAKE) -C kmu_bus_arb clean

# The Foldsim shell's host endpoints, every bench that has a Makefile, in three
# groups: the AXI memory endpoint (its folded ports at 4 ports among them) and
# the control plane, the virtual-memory controller, and its grouped instances.
FOLDSIM_MEM_BENCHES   := $(patsubst %/Makefile,%,$(wildcard foldsim_mem*/Makefile foldsim_ctrl*/Makefile))
FOLDSIM_GROUP_BENCHES := $(patsubst %/Makefile,%,$(wildcard foldsim_vmem_group*/Makefile))
FOLDSIM_VMEM_BENCHES  := $(filter-out $(FOLDSIM_GROUP_BENCHES),$(patsubst %/Makefile,%,$(wildcard foldsim_vmem*/Makefile)))

run-foldsim-mem:
	set -e; for d in $(FOLDSIM_MEM_BENCHES); do $(MAKE) -C $$d run; done

run-foldsim-vmem:
	set -e; for d in $(FOLDSIM_VMEM_BENCHES); do $(MAKE) -C $$d run; done

run-foldsim-vmem-group:
	set -e; for d in $(FOLDSIM_GROUP_BENCHES); do $(MAKE) -C $$d run; done

# TFU datapath, bit-exact against the sw/common golden model.
run-tfu:
	$(MAKE) -C tfu_unit run

# VX_mem_req_pending against its definition, over input/output counts (NI:NO)
# from one input to the widest arbiters, both of its forms (up to five inputs
# and more).
MEM_REQ_PENDING_SHAPES := 1:1 1:2 4:2 5:1 6:1 9:1 2:8 16:16 33:3 64:1
run-mem-req-pending:
	$(foreach s,$(MEM_REQ_PENDING_SHAPES),$(MAKE) -C mem_req_pending clean && \
	  $(MAKE) -C mem_req_pending run NI=$(word 1,$(subst :, ,$(s))) NO=$(word 2,$(subst :, ,$(s))) &&) true
	$(MAKE) -C mem_req_pending clean

# VX_cache_init against its reference over input counts, with and without
# bank arbiters that hold requests and a request stage.
CACHE_INIT_CASES := NR=1 NR=3 NR=4 NR=16 NR=54 \
                    NR=4+XBAR_SIZE=4 NR=54+XBAR_SIZE=4 NR=16+REQ_STAGE=1
run-cache-init:
	$(foreach c,$(CACHE_INIT_CASES),$(MAKE) -C cache_init_eq clean && \
	  $(MAKE) -C cache_init_eq run $(subst +, ,$(c)) &&) true
	$(MAKE) -C cache_init_eq clean

# TCU FEDP datapath — executed per format so a tcu/tfr change is gated by CI.
# Each format must enable its own RTL datapath (FP16-only is the default). Covers
# the native TFR and the DPI reference. Float formats compare against the windowed
# FEDP reference (USE_FEDP) with the datapath window --W=25 and the per-format
# NUM_REGS; DPI compares discrete mul/add (--no-fused). Integer formats use the
# exact reference (no window). Switches mirror ci/regression.sh's tensor() suite.
TCU_BASE := -DSIMULATION -DSV_DPI -DVX_CFG_EXT_TCU_ENABLE
# USE_DSP=1 maps the native-TFR FEDP multipliers onto DSP48 (vs the default
# LUT/Wallace path). Forwarded to tcu_fedp; ignored by the non-TFR datapaths.
USE_DSP ?= 0
# $(1)=NUM_REGS $(2)=extra CONFIGS $(3)=run OPTS
define tcu_case
	$(MAKE) -C tcu_fedp clean
	$(MAKE) -C tcu_fedp NUM_REGS=$(1) USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) $(2)"
	$(MAKE) -C tcu_fedp run NUM_REGS=$(1) USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) $(2)" OPTS="$(3)"
endef
# integer pair on one build (int8/uint8 share INT8; int4/uint4 share INT4)
# $(1)=type $(2)=enable $(3)=fmtA $(4)=fmtB
define tcu_int_pair
	$(MAKE) -C tcu_fedp clean
	$(MAKE) -C tcu_fedp USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) -DVX_CFG_TCU_TYPE_$(1) -DVX_CFG_TCU_$(2)_ENABLE"
	$(MAKE) -C tcu_fedp run USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) -DVX_CFG_TCU_TYPE_$(1) -DVX_CFG_TCU_$(2)_ENABLE" OPTS="--fmt=$(3)"
	$(MAKE) -C tcu_fedp run USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) -DVX_CFG_TCU_TYPE_$(1) -DVX_CFG_TCU_$(2)_ENABLE" OPTS="--fmt=$(4)"
endef
# Native-TFR int8 and int4 on one build with the 2-stage multiply: with USE_DSP
# each byte's DSP48 serves both formats.
TCU_INT_ALL := $(TCU_BASE) -DVX_CFG_TCU_TYPE_TFR -DVX_CFG_TCU_INT8_ENABLE -DVX_CFG_TCU_INT4_ENABLE -DVX_CFG_TCU_LATENCY=5
define tcu_int_all
	$(MAKE) -C tcu_fedp clean
	$(MAKE) -C tcu_fedp USE_DSP=$(USE_DSP) CONFIGS="$(TCU_INT_ALL)"
	$(foreach f,17 18 19 20,$(MAKE) -C tcu_fedp run USE_DSP=$(USE_DSP) CONFIGS="$(TCU_INT_ALL)" OPTS="--fmt=$(f)" &&) true
endef
# Native-TFR float + integer formats; USE_DSP comes from the caller.
# The testbench latency derives from the configured VX_CFG_TCU_LATENCY; the
# last float cases pin the 2-stage multiply used for synthesis
# (VX_CFG_TCU_LATENCY=5) and each second stage cycle of the FPGA wide dot
# product (6: normalize, 7: + accumulate, 8: + align).
define tcu_tfr_suite
	$(call tcu_case,2,-DVX_CFG_TCU_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_TF32_ENABLE,--fmt=1 --W=25)
	$(call tcu_case,2,-DVX_CFG_TCU_TYPE_TFR -DUSE_FEDP,--fmt=2 --W=25)
	$(call tcu_case,4,-DVX_CFG_TCU_TYPE_TFR -DUSE_FEDP,--fmt=3 --W=25)
	$(call tcu_case,4,-DVX_CFG_TCU_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_FP8_ENABLE,--fmt=4 --W=25)
	$(call tcu_case,2,-DVX_CFG_TCU_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_FP8_ENABLE,--fmt=5 --W=25)
	$(call tcu_case,2,-DVX_CFG_TCU_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_LATENCY=5,--fmt=2 --W=25)
	$(call tcu_case,4,-DVX_CFG_TCU_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_LATENCY=6,--fmt=2 --W=25)
	$(call tcu_case,4,-DVX_CFG_TCU_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_LATENCY=7,--fmt=2 --W=25)
	$(call tcu_case,4,-DVX_CFG_TCU_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_LATENCY=8,--fmt=2 --W=25)
	$(call tcu_int_pair,TFR,INT8,17,18)
	$(call tcu_int_pair,TFR,INT4,19,20)
	$(call tcu_int_all)
endef
# HardFloat bf8: two cases whose only inexact step is rounding one pair sum
# a0*b0 + a1*b1 to fp32, checked bit for bit. Random cases cannot use --ulp=0
# here, as the reference adds the products in a different order.
TCU_BHF := $(TCU_BASE) -DVX_CFG_TCU_TYPE_BHF -DVX_CFG_TCU_FP8_ENABLE -DVX_CFG_TCU_TF32_ENABLE
define tcu_bhf_bf8
	$(MAKE) -C tcu_fedp clean
	$(MAKE) -C tcu_fedp NUM_REGS=2 CONFIGS="$(TCU_BHF)"
	$(foreach t,94094 95270,$(MAKE) -C tcu_fedp run NUM_REGS=2 CONFIGS="$(TCU_BHF)" OPTS="--fmt=5 --ulp=0 --test=$(t)" &&) true
endef
run-tcu:
	# native TFR — LUT/Wallace multipliers (USE_DSP=0)
	$(call tcu_tfr_suite)
	# DPI reference — float (discrete mul/add, --no-fused)
	$(call tcu_case,1,-DVX_CFG_TCU_TYPE_DPI -DVX_CFG_TCU_TF32_ENABLE,--fmt=1 --no-fused)
	$(call tcu_case,1,-DVX_CFG_TCU_TYPE_DPI,--fmt=2 --no-fused)
	$(call tcu_case,1,-DVX_CFG_TCU_TYPE_DPI,--fmt=3 --no-fused)
	$(call tcu_case,1,-DVX_CFG_TCU_TYPE_DPI -DVX_CFG_TCU_FP8_ENABLE,--fmt=4 --no-fused)
	$(call tcu_case,1,-DVX_CFG_TCU_TYPE_DPI -DVX_CFG_TCU_FP8_ENABLE,--fmt=5 --no-fused)
	# DPI reference — integer
	$(call tcu_int_pair,DPI,INT8,17,18)
	$(call tcu_int_pair,DPI,INT4,19,20)
	# HardFloat (BHF) — bf8 pair-sum rounding
	$(call tcu_bhf_bf8)

# VX_tcu_unit end to end (dispatch, uops, operand routing, commit), bit for bit
# (--ulp=0) against the reference of each datapath: the native TFR one against
# the TfrFedp reference model, the DPI one against its discrete fp32 mul/add.
# One build per tile shape and datapath: 4 threads (2x2) with tf32/fp16/bf16,
# 8 threads (4x2) fp16 on DPI.
TCU_UNIT_TFR := $(TCU_BASE) -DVX_CFG_TCU_TYPE_TFR -DVX_CFG_TCU_TF32_ENABLE
TCU_UNIT_DPI := $(TCU_BASE) -DVX_CFG_TCU_TYPE_DPI
run-tcu-unit:
	$(MAKE) -C tcu_unit clean
	$(MAKE) -C tcu_unit CONFIGS="$(TCU_UNIT_TFR)"
	$(MAKE) -C tcu_unit run CONFIGS="$(TCU_UNIT_TFR)" OPTS="--fmt=1 --ulp=0 --no-trace"
	$(MAKE) -C tcu_unit run CONFIGS="$(TCU_UNIT_TFR)" OPTS="--fmt=2 --ulp=0 --no-trace"
	$(MAKE) -C tcu_unit run CONFIGS="$(TCU_UNIT_TFR)" OPTS="--fmt=3 --ulp=0 --no-trace"
	$(MAKE) -C tcu_unit clean
	$(MAKE) -C tcu_unit CONFIGS="$(TCU_UNIT_DPI) -DVX_CFG_TCU_TF32_ENABLE"
	$(MAKE) -C tcu_unit run CONFIGS="$(TCU_UNIT_DPI) -DVX_CFG_TCU_TF32_ENABLE" OPTS="--fmt=1 --ulp=0 --no-trace"
	$(MAKE) -C tcu_unit run CONFIGS="$(TCU_UNIT_DPI) -DVX_CFG_TCU_TF32_ENABLE" OPTS="--fmt=2 --ulp=0 --no-trace"
	$(MAKE) -C tcu_unit run CONFIGS="$(TCU_UNIT_DPI) -DVX_CFG_TCU_TF32_ENABLE" OPTS="--fmt=3 --ulp=0 --no-trace"
	$(MAKE) -C tcu_unit clean
	$(MAKE) -C tcu_unit CONFIGS="$(TCU_UNIT_DPI) -DVX_CFG_NUM_THREADS=8"
	$(MAKE) -C tcu_unit run CONFIGS="$(TCU_UNIT_DPI) -DVX_CFG_NUM_THREADS=8" OPTS="--fmt=2 --ulp=0 --no-trace"
	$(call tcu_mx_suite,2,1)
	$(call tcu_mx_suite,4,2)

# The native datapath's fp8 and block-scaled formats against the TfrFedp
# reference model, bit for bit: fp8/bf8, MXFP8/MXBF8 (E8M0 scales), MXFP4 (E8M0)
# and NVFP4 (E4M3). VX_tcu_unit takes its block scales from the metadata path,
# so these run on the FEDP. Two shapes: 2 registers on one scale slot, 4 on two.
# Directed legs pin zero products in an fp8 lane, MXFP4 scales far from one
# (2^-34), MXFP8/MXBF8 scales so small the lane underflows, and NaN scales.
# The NVFP4 scale sweep checks every UE4M3 scale, subnormals and zero included,
# against its exact value instead of TfrFedp, which shares the decode.
TCU_MX := $(TCU_BASE) -DVX_CFG_TCU_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_MX_ENABLE -DVX_CFG_TCU_FP8_ENABLE \
          -DVX_CFG_TCU_FP4_ENABLE -DVX_CFG_TCU_MXFP4_ENABLE -DVX_CFG_TCU_NVFP4_ENABLE
# format:sf_a:sf_b
TCU_MX_DIRECTED := 10:110:110 8:0:3 9:4:2 8:0xff:127 11:0x7f:0x38
# NaN scales over all-zero A (--sparsity=100 clears every lane's valid bit, as
# the dynamic sparsity mask does): the masked elements are still NaN.
TCU_MX_MASKED := 8:0xff:127 10:0xff:127 11:0x7f:0x38
tcu_mx_opts = --fmt=$(word 1,$(subst :, ,$(1))) --sfa=$(word 2,$(subst :, ,$(1))) --sfb=$(word 3,$(subst :, ,$(1)))
# $(1)=NUM_REGS $(2)=SF
define tcu_mx_suite
	$(MAKE) -C tcu_fedp clean
	$(MAKE) -C tcu_fedp NUM_REGS=$(1) SF=$(2) CONFIGS="$(TCU_MX)"
	$(foreach f,4 5 8 9 10 11,$(MAKE) -C tcu_fedp run NUM_REGS=$(1) SF=$(2) CONFIGS="$(TCU_MX)" OPTS="--fmt=$(f) --W=25 --ulp=0 --no-trace" &&) true
	$(foreach f,4 8 9,$(MAKE) -C tcu_fedp run NUM_REGS=$(1) SF=$(2) CONFIGS="$(TCU_MX)" OPTS="--fmt=$(f) --W=25 --ulp=0 --features=zeros --tests=20000 --no-trace" &&) true
	$(foreach o,$(TCU_MX_DIRECTED),$(MAKE) -C tcu_fedp run NUM_REGS=$(1) SF=$(2) CONFIGS="$(TCU_MX)" OPTS="$(call tcu_mx_opts,$(o)) --W=25 --ulp=0 --tests=20000 --no-trace" &&) true
	$(foreach o,$(TCU_MX_MASKED),$(MAKE) -C tcu_fedp run NUM_REGS=$(1) SF=$(2) CONFIGS="$(TCU_MX)" OPTS="$(call tcu_mx_opts,$(o)) --sparsity=100 --W=25 --ulp=0 --tests=2000 --no-trace" &&) true
	$(MAKE) -C tcu_fedp run NUM_REGS=$(1) SF=$(2) CONFIGS="$(TCU_MX)" OPTS="--fmt=11 --W=25 --scale-sweep --no-trace"
endef

# Same native-TFR formats as run-tcu, but with the multipliers mapped onto DSP48
# (USE_DSP=1). USE_DSP is bit-identical to the LUT path by contract, so the same
# references apply — a mismatch here is a DSP-packing bug.
# Descriptor-mode TEX's descriptor cache (VX_tex_desc) against SimX's model:
# the FPGA and ASIC forms, 1 and 16 slots, then the known-bad controls each
# must fail (BAD 1 4-bit tag, 2 no invalidation, 3 stale resolve, 4 the aligner
# ignores handle[3], in both forms).
run-tex-desc:
	$(MAKE) -C tex_desc clean
	$(MAKE) -C tex_desc run
	$(MAKE) -C tex_desc clean
	$(MAKE) -C tex_desc run SLOTS=1
	$(MAKE) -C tex_desc clean
	$(MAKE) -C tex_desc run SLOTS=16
	$(MAKE) -C tex_desc clean
	$(MAKE) -C tex_desc run ASIC=1
	$(MAKE) -C tex_desc clean
	$(MAKE) -C tex_desc run ASIC=1 SLOTS=1
	$(MAKE) -C tex_desc clean
	! $(MAKE) -C tex_desc run BAD=1
	$(MAKE) -C tex_desc clean
	! $(MAKE) -C tex_desc run BAD=2
	$(MAKE) -C tex_desc clean
	! $(MAKE) -C tex_desc run BAD=3
	$(MAKE) -C tex_desc clean
	! $(MAKE) -C tex_desc run BAD=4
	$(MAKE) -C tex_desc clean
	! $(MAKE) -C tex_desc run ASIC=1 BAD=1
	$(MAKE) -C tex_desc clean
	! $(MAKE) -C tex_desc run ASIC=1 BAD=4
	$(MAKE) -C tex_desc clean

run-tcu-dsp: USE_DSP := 1
run-tcu-dsp:
	$(call tcu_tfr_suite)

clean:
	$(MAKE) -C generic_queue clean
	$(MAKE) -C mem_scheduler clean
	$(MAKE) -C mmu_park clean
	$(MAKE) -C mem_wrsp clean
	$(MAKE) -C cache clean
	$(MAKE) -C core clean
	$(MAKE) -C issue clean
	$(MAKE) -C lmem_unit clean
	$(MAKE) -C mem_unit clean
	$(MAKE) -C tcu_fedp clean
	$(MAKE) -C cta_dispatcher clean
	$(MAKE) -C mmu clean
	$(MAKE) -C tlb_l2 clean
	$(MAKE) -C kmu clean
	$(MAKE) -C dxa_core clean
	$(MAKE) -C tcu_unit clean
	$(MAKE) -C cp_arbiter clean
	$(MAKE) -C cp_engine clean
	$(MAKE) -C cp_launch clean
	$(MAKE) -C cp_dcr_proxy clean
	$(MAKE) -C cp_dcr_mmu clean
	$(MAKE) -C cp_unpack clean
	$(MAKE) -C cp_axil_regfile clean
	$(MAKE) -C cp_axi_path clean
	$(MAKE) -C cp_dma clean
	$(MAKE) -C cp_llc_port clean
	$(MAKE) -C stream_arb clean
	$(MAKE) -C sticky_arb clean
	$(MAKE) -C mm_axi_arb clean
	$(MAKE) -C cp_core clean
	$(MAKE) -C foldsim_mem clean
	$(MAKE) -C foldsim_mem_staged clean
	$(MAKE) -C foldsim_mem_spec clean
	$(MAKE) -C foldsim_mem_spec2 clean
	$(MAKE) -C foldsim_mem_s8 clean
	$(MAKE) -C foldsim_mem_spec_s8 clean
	$(MAKE) -C foldsim_mem_spec2_s8 clean
	$(MAKE) -C foldsim_mem_ch2 clean
	$(MAKE) -C foldsim_vmem clean
	$(MAKE) -C foldsim_vmem_dw32 clean
	$(MAKE) -C foldsim_vmem_dw1024 clean
	$(MAKE) -C foldsim_vmem_dw128m1 clean
	$(MAKE) -C foldsim_vmem_q10 clean
	$(MAKE) -C foldsim_vmem_dw4096 clean
	$(MAKE) -C foldsim_vmem_c64 clean
	$(MAKE) -C foldsim_vmem_c1024m1 clean
	$(MAKE) -C foldsim_vmem_c256dw1024 clean
	$(MAKE) -C foldsim_vmem_c16q10 clean
	$(MAKE) -C foldsim_vmem_c8dw4096 clean
	$(MAKE) -C foldsim_vmem_i1 clean
	$(MAKE) -C foldsim_vmem_i1c256 clean
	$(MAKE) -C foldsim_vmem_i4c64 clean
	$(MAKE) -C foldsim_vmem_c16pin clean
	$(MAKE) -C foldsim_vmem_np2c512 clean
	$(MAKE) -C foldsim_vmem_kz0 clean
	$(MAKE) -C foldsim_vmem_kzbig clean
	$(MAKE) -C foldsim_vmem_i1a12c1024 clean
	$(MAKE) -C foldsim_vmem_share clean
	$(MAKE) -C foldsim_vmem_share_w clean
	$(MAKE) -C foldsim_vmem_share_c clean
	$(MAKE) -C foldsim_ctrl clean
	$(MAKE) -C foldsim_ctrl_p2 clean
	$(MAKE) -C fma_unit clean
	$(MAKE) -C fdiv_unit clean
	$(MAKE) -C fsqrt_unit clean
	$(MAKE) -C fcvt_unit clean
	$(MAKE) -C fdivsqrt_unit clean
	$(MAKE) -C tex_lerp clean
	$(MAKE) -C tex_bc15 clean
	$(MAKE) -C tex_desc clean
	$(MAKE) -C tex_decode clean
	$(MAKE) -C tex_wide clean
	$(MAKE) -C tex_bptc clean
	$(MAKE) -C tfu_unit clean
	$(MAKE) -C raster_geom_setup clean
	$(MAKE) -C raster_geom_fetch clean
	$(MAKE) -C raster_geom_core clean
	$(MAKE) -C raster_geom_cull clean
	$(MAKE) -C raster_geom_writer clean
	$(MAKE) -C raster_geom clean
	$(MAKE) -C serial_muldiv clean
	$(MAKE) -C alu_muldiv clean
	$(MAKE) -C mem_req_pending clean
	$(MAKE) -C cache_init_eq clean
	$(MAKE) -C cache_req_flush clean
	$(MAKE) -C ipdom_stack clean
	$(MAKE) -C serial_div clean
