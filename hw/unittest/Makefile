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
	$(MAKE) -C scoreboard
	$(MAKE) -C lmem_unit
	$(MAKE) -C mem_unit
	$(MAKE) -C tcu_fedp
	$(MAKE) -C cta_dispatcher
	$(MAKE) -C mmu
	$(MAKE) -C tlb_l2
	$(MAKE) -C kmu
	$(MAKE) -C dxa_core
	$(MAKE) -C dxa_dispatch
	$(MAKE) -C dxa_lmem_arb
	$(MAKE) -C dxa_lmem_arb_eq
	$(MAKE) -C dxa_row_buf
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
	$(MAKE) -C mm_axi_arb
	$(MAKE) -C mem_from_axi
	$(MAKE) -C cp_axi_path
	$(MAKE) -C cp_dma
	$(MAKE) -C cp_event
	$(MAKE) -C display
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
	$(MAKE) -C tex_desc
	$(MAKE) -C tex_decode
	$(MAKE) -C tex_wide
	$(MAKE) -C tex_bptc
	$(MAKE) -C tfu_unit
	$(MAKE) -C fp_rcp
	$(MAKE) -C geom_setup
	$(MAKE) -C geom_fetch
	$(MAKE) -C geom_engine
	$(MAKE) -C geom_cull
	$(MAKE) -C geom_writer
	$(MAKE) -C geom_pipe
	$(MAKE) -C serial_div_lanes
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
	$(MAKE) -C scoreboard run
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
	$(MAKE) -C dxa_dispatch run
	$(MAKE) -C dxa_lmem_arb run
	$(MAKE) -C dxa_lmem_arb_eq run
	$(MAKE) -C dxa_row_buf run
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
	$(MAKE) -C mm_axi_arb run
	$(MAKE) -C mem_from_axi run
	$(MAKE) -C cp_axi_path run
	$(MAKE) -C cp_dma run
	$(MAKE) -C cp_event run
	$(MAKE) -C display run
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
	$(MAKE) -C tex_desc run
	$(MAKE) -C tex_decode run
	$(MAKE) -C tex_wide run
	$(MAKE) -C tex_bptc run
	$(MAKE) -C tfu_unit run
	$(MAKE) -C fp_rcp run
	$(MAKE) -C geom_setup run
	$(MAKE) -C geom_fetch run
	$(MAKE) -C geom_engine run
	$(MAKE) -C geom_cull run
	$(MAKE) -C geom_writer run
	$(MAKE) -C geom_pipe run
	$(MAKE) -C serial_div_lanes run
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
	$(MAKE) -C fma_unit clean
	$(MAKE) -C fma_unit run FLEN=64 LATENCY=8
	$(MAKE) -C fma_unit clean
	$(MAKE) -C fma_unit run FLEN=64 LATENCY=12
	$(MAKE) -C fma_unit clean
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

# The scoreboard's pending-write table (VX_scoreboard_table) against its
# reference model, in each form: the in-use bits (direct-mapped), and the
# sectored table at the sizes the register count gives it and, as testbench
# parameters, small enough to fill, with and without wide loads, and at a
# wider warp and thread shape.
SB_TABLE_CONFIGS := \
	"-DVX_CFG_NUM_RV_REGS=32" \
	"-DVX_CFG_NUM_RV_REGS=64" \
	"-DVX_CFG_EXT_LDST_WIDE_ENABLE" \
	"-DVX_CFG_EXT_LDST_WIDE_ENABLE -DVX_CFG_NUM_WARPS=32 -DVX_CFG_NUM_THREADS=32" \
	"-DVX_CFG_NUM_RV_REGS=128" \
	"-DVX_CFG_NUM_RV_REGS=256"
run-scoreboard:
	@for c in $(SB_TABLE_CONFIGS); do \
		$(MAKE) -C scoreboard clean && $(MAKE) -C scoreboard run CONFIGS="$$c" || exit 1; \
	done
	$(MAKE) -C scoreboard clean
	$(MAKE) -C scoreboard run CONFIGS="-DVX_CFG_NUM_RV_REGS=256" SB_ENTRIES=4
	$(MAKE) -C scoreboard clean
	$(MAKE) -C scoreboard run CONFIGS="-DVX_CFG_NUM_RV_REGS=128" SB_ENTRIES=4 SB_SECTOR=4
	$(MAKE) -C scoreboard clean
	$(MAKE) -C scoreboard run CONFIGS="-DVX_CFG_EXT_LDST_WIDE_ENABLE -DVX_CFG_NUM_RV_REGS=256" SB_ENTRIES=4
	$(MAKE) -C scoreboard clean

# CTA dispatch, its warp lane records checked: compute launches, then compute
# and lane-payload launches interleaved and back to back at 16 threads (a
# 15-stage thread-index pipeline), from a generic launch master, on one launch
# lane and on two. Kernels of mixed register counts run on reduced register
# files (GPR_ROWS below a full set per warp): 4 banks at 64 registers, 8 banks
# (sets in whole rows of 8) and 256 registers.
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
	$(MAKE) -C cta_dispatcher run CONFIGS="-DVX_CFG_NUM_WARPS=16 -DVX_CFG_ISSUE_WIDTH=2 -DVX_CFG_GPR_ROWS=128"
	$(MAKE) -C cta_dispatcher clean
	$(MAKE) -C cta_dispatcher run CONFIGS="-DVX_CFG_NUM_THREADS=8 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_NUM_GPR_BANKS=8 -DVX_CFG_GPR_ROWS=120"
	$(MAKE) -C cta_dispatcher clean
	$(MAKE) -C cta_dispatcher run CONFIGS="-DVX_CFG_NUM_THREADS=8 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_NUM_RV_REGS=256 -DVX_CFG_GPR_ROWS=512"
	$(MAKE) -C cta_dispatcher clean

# Geometry front end: setup engine and primitive datapath against the setup
# source; small-primitive cull against the SimX model (and its 1x control);
# the fetch against its primitive model;
# record writer: the release rule's coherence check passes, and fails on its
# known-bad controls (a memory acknowledging before performing; a release
# window shorter than a line's span).
# (geom_setup's watchdog allows -c cycles per vector: the a64s engine's
# initiation interval is 64, the default, so it gets twice that)
run-geom:
	$(MAKE) -C geom_setup run OPTS="-c 128"
	$(MAKE) -C geom_fetch run
	$(MAKE) -C geom_engine run
	$(MAKE) -C geom_cull run
	! $(MAKE) -C geom_cull run OPTS=-c
	$(MAKE) -C geom_writer run
	! $(MAKE) -C geom_writer run OPTS=-e
	$(MAKE) -C geom_writer clean
	! $(MAKE) -C geom_writer run CONTROL=1
	$(MAKE) -C geom_writer clean
	$(MAKE) -C geom_pipe run
	! $(MAKE) -C geom_pipe run OPTS=-e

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

# TFU datapath and VX_fp_rcp, bit-exact against the sw/common golden model.
run-tfu:
	$(MAKE) -C tfu_unit run
	$(MAKE) -C fp_rcp run

# VX_mem_req_pending against its definition, over input/output counts (NI:NO)
# from one input to the widest arbiters, both of its forms (up to five inputs
# and more), and its registered-empty form (LAG=1) over the port and bank
# counts the D-cache store counts build.
MEM_REQ_PENDING_SHAPES := 1:1 1:2 4:2 5:1 6:1 9:1 2:8 16:16 33:3 64:1
MEM_REQ_PENDING_LAG_SHAPES := 1:1 4:4 8:1 8:4 8:8 16:16 32:8 33:3
run-mem-req-pending:
	$(foreach s,$(MEM_REQ_PENDING_SHAPES),$(MAKE) -C mem_req_pending clean && \
	  $(MAKE) -C mem_req_pending run NI=$(word 1,$(subst :, ,$(s))) NO=$(word 2,$(subst :, ,$(s))) &&) true
	$(foreach s,$(MEM_REQ_PENDING_LAG_SHAPES),$(MAKE) -C mem_req_pending clean && \
	  $(MAKE) -C mem_req_pending run LAG=1 NI=$(word 1,$(subst :, ,$(s))) NO=$(word 2,$(subst :, ,$(s))) &&) true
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
# RTZ with the h100 per-format windows
TCU_RTZ_W := -DVX_CFG_TCU_FEDP_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_TF32_ENABLE -DVX_CFG_TCU_FP8_ENABLE -DVX_CFG_TCU_ROUND_MODE_RTZ \
  -DVX_CFG_TCU_ALIGN_BITS_TF32=25 -DVX_CFG_TCU_ALIGN_BITS_FP16=25 -DVX_CFG_TCU_ALIGN_BITS_FP8=13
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
	$(MAKE) -C tcu_fedp USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) -DVX_CFG_TCU_FEDP_TYPE_$(1) -DVX_CFG_TCU_$(2)_ENABLE"
	$(MAKE) -C tcu_fedp run USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) -DVX_CFG_TCU_FEDP_TYPE_$(1) -DVX_CFG_TCU_$(2)_ENABLE" OPTS="--fmt=$(3)"
	$(MAKE) -C tcu_fedp run USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) -DVX_CFG_TCU_FEDP_TYPE_$(1) -DVX_CFG_TCU_$(2)_ENABLE" OPTS="--fmt=$(4)"
endef
# Native-TFR int8 and int4 on one build with the 2-stage multiply: with USE_DSP
# each byte's DSP48 serves both formats. The --stream legs issue a dot product
# every cycle, so a side signal registered off its stage (C's high bits ride
# beside the pipeline) meets another product's data and fails.
TCU_INT_ALL := $(TCU_BASE) -DVX_CFG_TCU_FEDP_TYPE_TFR -DVX_CFG_TCU_INT8_ENABLE -DVX_CFG_TCU_INT4_ENABLE -DVX_CFG_TCU_LATENCY=5
define tcu_int_all
	$(MAKE) -C tcu_fedp clean
	$(MAKE) -C tcu_fedp USE_DSP=$(USE_DSP) CONFIGS="$(TCU_INT_ALL)"
	$(foreach f,17 18 19 20,$(MAKE) -C tcu_fedp run USE_DSP=$(USE_DSP) CONFIGS="$(TCU_INT_ALL)" OPTS="--fmt=$(f)" &&) true
	$(foreach f,17 19,$(MAKE) -C tcu_fedp run USE_DSP=$(USE_DSP) CONFIGS="$(TCU_INT_ALL)" OPTS="--fmt=$(f) --stream" &&) true
endef
# Native-TFR float + integer formats; USE_DSP comes from the caller.
# The testbench latency derives from the configured VX_CFG_TCU_LATENCY; the
# last float cases pin the 2-stage multiply used for synthesis
# (VX_CFG_TCU_LATENCY=5) and each second stage cycle of the FPGA wide dot
# product (6: normalize, 7: + accumulate, 8: + align). The fp16 build also runs
# with lanes masked at random from one product to the next (--sparsity=50): a
# masked lane adds nothing, not what its held register kept from an earlier one.
# The FPGA format tiers past 8 cycles (9: join register, 10: + PE fan-out
# copy), and the join-first order at 7 and 8 (VX_CFG_TCU_TFR_JOIN_FIRST):
# fp16, fp8, every block-scaled format and int8 on the unit alone, bit for bit,
# and fp16, mxfp8 and int8 streamed. The PE copy is checked end to end by
# run-tcu-unit.
TCU_TIER := -DVX_CFG_TCU_FEDP_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_MX_ENABLE -DVX_CFG_TCU_FP8_ENABLE -DVX_CFG_TCU_INT8_ENABLE \
            -DVX_CFG_TCU_FP4_ENABLE -DVX_CFG_TCU_MXFP4_ENABLE -DVX_CFG_TCU_NVFP4_ENABLE -DVX_CFG_TCU_LNSF4_ENABLE
define tcu_tier_case
	$(MAKE) -C tcu_fedp clean
	$(MAKE) -C tcu_fedp NUM_REGS=4 SF=2 USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) $(TCU_TIER) -DVX_CFG_TCU_LATENCY=$(1) $(2)"
	$(foreach f,2 4 8 9 10 11 12 17,$(MAKE) -C tcu_fedp run NUM_REGS=4 SF=2 USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) $(TCU_TIER) -DVX_CFG_TCU_LATENCY=$(1) $(2)" OPTS="--fmt=$(f) --W=25 --ulp=0 --no-trace" &&) true
	$(foreach f,2 8 17,$(MAKE) -C tcu_fedp run NUM_REGS=4 SF=2 USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) $(TCU_TIER) -DVX_CFG_TCU_LATENCY=$(1) $(2)" OPTS="--fmt=$(f) --W=25 --ulp=0 --stream --no-trace" &&) true

endef
define tcu_tfr_suite
	$(call tcu_case,2,-DVX_CFG_TCU_FEDP_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_TF32_ENABLE,--fmt=1 --W=25)
	$(call tcu_case,2,-DVX_CFG_TCU_FEDP_TYPE_TFR -DUSE_FEDP,--fmt=2 --W=25)
	$(MAKE) -C tcu_fedp run NUM_REGS=2 USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) -DVX_CFG_TCU_FEDP_TYPE_TFR -DUSE_FEDP" OPTS="--fmt=2 --W=25 --sparsity=50 --no-trace"
	$(call tcu_case,4,-DVX_CFG_TCU_FEDP_TYPE_TFR -DUSE_FEDP,--fmt=3 --W=25)
	$(call tcu_case,4,-DVX_CFG_TCU_FEDP_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_FP8_ENABLE,--fmt=4 --W=25)
	$(call tcu_case,2,-DVX_CFG_TCU_FEDP_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_FP8_ENABLE,--fmt=5 --W=25)
	$(call tcu_case,2,-DVX_CFG_TCU_FEDP_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_LATENCY=5,--fmt=2 --W=25)
	$(call tcu_case,4,-DVX_CFG_TCU_FEDP_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_LATENCY=6,--fmt=2 --W=25)
	$(call tcu_case,4,-DVX_CFG_TCU_FEDP_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_LATENCY=7,--fmt=2 --W=25)
	$(call tcu_case,4,-DVX_CFG_TCU_FEDP_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_LATENCY=8,--fmt=2 --W=25)
	$(foreach l,9 10,$(call tcu_tier_case,$(l)))
	$(foreach l,7 8,$(call tcu_tier_case,$(l),-DVX_CFG_TCU_TFR_JOIN_FIRST=1))
	# RTZ with per-format windows (the h100 settings): truncation and the masked window, bit for bit
	$(call tcu_case,4,$(TCU_RTZ_W),--fmt=2 --ulp=0 --no-trace)
	$(MAKE) -C tcu_fedp run NUM_REGS=4 USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) $(TCU_RTZ_W)" OPTS="--fmt=1 --ulp=0 --no-trace"
	$(MAKE) -C tcu_fedp run NUM_REGS=4 USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) $(TCU_RTZ_W)" OPTS="--fmt=4 --ulp=0 --no-trace"
	$(call tcu_int_pair,TFR,INT8,17,18)
	$(call tcu_int_pair,TFR,INT4,19,20)
	$(call tcu_int_all)
endef
run-tcu:
	# native TFR — LUT/Wallace multipliers (USE_DSP=0)
	$(call tcu_tfr_suite)
	# DPI reference — float (discrete mul/add, --no-fused)
	$(call tcu_case,1,-DVX_CFG_TCU_FEDP_TYPE_DPI -DVX_CFG_TCU_TF32_ENABLE,--fmt=1 --no-fused)
	$(call tcu_case,1,-DVX_CFG_TCU_FEDP_TYPE_DPI,--fmt=2 --no-fused)
	$(call tcu_case,1,-DVX_CFG_TCU_FEDP_TYPE_DPI,--fmt=3 --no-fused)
	$(call tcu_case,1,-DVX_CFG_TCU_FEDP_TYPE_DPI -DVX_CFG_TCU_FP8_ENABLE,--fmt=4 --no-fused)
	$(call tcu_case,1,-DVX_CFG_TCU_FEDP_TYPE_DPI -DVX_CFG_TCU_FP8_ENABLE,--fmt=5 --no-fused)
	# DPI reference — integer
	$(call tcu_int_pair,DPI,INT8,17,18)
	$(call tcu_int_pair,DPI,INT4,19,20)
	# FEDP2K at 8 threads: 4 input words instead of 2, one more adder level
	$(call tcu_case,4,-DVX_CFG_TCU_FEDP_TYPE_DSP -DVX_CFG_NUM_THREADS=8 -DVX_CFG_TCU_FEDP2K,--fmt=2 --no-fused --tests=100)
	$(call tcu_case,4,-DVX_CFG_TCU_FEDP_TYPE_FPNEW -DVX_CFG_NUM_THREADS=8 -DVX_CFG_TCU_FEDP2K,--fmt=2 --no-fused --tests=100)

# VX_tcu_unit end to end (dispatch, uops, operand routing, commit), bit for bit
# (--ulp=0) against the reference of each datapath: the native TFR one against
# the TfrFedp reference model, the DPI one against its discrete fp32 mul/add.
# One build per tile shape and datapath: 4 threads (2x2) with tf32/fp16/bf16,
# 8 threads (4x2) fp16 on DPI.
TCU_UNIT_TFR := $(TCU_BASE) -DVX_CFG_TCU_FEDP_TYPE_TFR -DVX_CFG_TCU_TF32_ENABLE
TCU_UNIT_DPI := $(TCU_BASE) -DVX_CFG_TCU_FEDP_TYPE_DPI
# The TCU and vx_ldm/vx_stm micro-op expanders against SimX's fragment layout
# and micro-op order (packed 64-bit fragments at XLEN 64): M pairing at 4 and
# 16 threads, K pairing at 8 and 32, each with and without the doubled-K FEDP.
TCU_UOPS_CASES := 4 8 8:-DVX_CFG_TCU_FEDP2K=1 16:-DVX_CFG_TCU_FEDP2K=1 32 32:-DVX_CFG_TCU_FEDP2K=1
tcu_uops_cfg = -DVX_CFG_NUM_THREADS=$(word 1,$(subst :, ,$(1))) -DVX_CFG_TCU_TYPE_WGMMA -DVX_CFG_TCU_MX_ENABLE $(word 2,$(subst :, ,$(1)))

run-tcu-uops:
	$(foreach c,$(TCU_UOPS_CASES),$(MAKE) -C tcu_uops clean && $(MAKE) -C tcu_uops run CONFIGS="$(call tcu_uops_cfg,$(c))" &&) true

# An unpacked micro-op between packed ones: a sparse WMMA, one pass,
# ahead of every odd dense one, which at XLEN 64 takes two. The slice and pass
# state must not depend on the micro-ops before it, at PE_RATIO 1, 2 and 4, on
# M pairing (4 and 16 threads) and K pairing (8, also with FEDP2K). At XLEN 32
# every micro-op is unpacked, and the same runs check dense after sparse.
TCU_UNIT_IL := $(TCU_UNIT_DPI) -DVX_CFG_TCU_SPARSE_ENABLE
TCU_UNIT_IL_CASES := 4:1 4:2 4:4 8:1 8:2 8:4 16:1 16:2 16:4 8:1:-DVX_CFG_TCU_FEDP2K=1
tcu_unit_il_cfg = $(TCU_UNIT_IL) -DVX_CFG_NUM_THREADS=$(word 1,$(subst :, ,$(1))) -DVX_CFG_TCU_PE_RATIO=$(word 2,$(subst :, ,$(1))) $(word 3,$(subst :, ,$(1)))

run-tcu-unit-interleave:
	$(foreach c,$(TCU_UNIT_IL_CASES),$(MAKE) -C tcu_unit clean && $(MAKE) -C tcu_unit CONFIGS="$(call tcu_unit_il_cfg,$(c))" && $(MAKE) -C tcu_unit run CONFIGS="$(call tcu_unit_il_cfg,$(c))" OPTS="--fmt=2 --ulp=0 --no-trace --tests=100 --interleave" &&) true

run-tcu-unit: run-tcu-uops run-tcu-unit-interleave
	$(MAKE) -C tcu_umma run-widths
	$(MAKE) -C tcu_unit protocol
	$(MAKE) -C tcu_unit clean
	$(MAKE) -C tcu_unit CONFIGS="$(TCU_UNIT_TFR)"
	$(MAKE) -C tcu_unit run CONFIGS="$(TCU_UNIT_TFR)" OPTS="--fmt=1 --ulp=0 --no-trace"
	$(MAKE) -C tcu_unit run CONFIGS="$(TCU_UNIT_TFR)" OPTS="--fmt=2 --ulp=0 --no-trace"
	$(MAKE) -C tcu_unit run CONFIGS="$(TCU_UNIT_TFR)" OPTS="--fmt=3 --ulp=0 --no-trace"
	# the deepest FPGA tier: the PE fan-out copy and every cut of the unit
	$(MAKE) -C tcu_unit clean
	$(MAKE) -C tcu_unit CONFIGS="$(TCU_UNIT_TFR) -DVX_CFG_TCU_LATENCY=10"
	$(MAKE) -C tcu_unit run CONFIGS="$(TCU_UNIT_TFR) -DVX_CFG_TCU_LATENCY=10" OPTS="--fmt=1 --ulp=0 --no-trace"
	$(MAKE) -C tcu_unit run CONFIGS="$(TCU_UNIT_TFR) -DVX_CFG_TCU_LATENCY=10" OPTS="--fmt=2 --ulp=0 --no-trace"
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
	$(call tcu_mx_nofp8,2,1)
	$(call tcu_mx_nofp8,4,2)

# The native datapath's fp8 and block-scaled formats against the TfrFedp
# reference model, bit for bit: fp8/bf8, MXFP8/MXBF8 (E8M0 scales), MXFP4 (E8M0)
# NVFP4 (E4M3) and LNSF4 (LNS8). VX_tcu_unit takes its block scales from the
# metadata path, so these run on the FEDP. Two shapes: 2 registers on one scale
# slot, 4 on two. Directed legs pin zero products in an fp8 lane, MXFP4 scales
# far from one (2^-34), MXFP8/MXBF8 scales so small the lane underflows, NaN
# scales, and the LNS8 extremes (2^-16 and 2^15.75 together).
# The NVFP4 scale sweep checks every UE4M3 scale, subnormals and zero included,
# against its exact value instead of TfrFedp, which shares the decode.
TCU_MX := $(TCU_BASE) -DVX_CFG_TCU_FEDP_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_MX_ENABLE -DVX_CFG_TCU_FP8_ENABLE \
          -DVX_CFG_TCU_FP4_ENABLE -DVX_CFG_TCU_MXFP4_ENABLE -DVX_CFG_TCU_NVFP4_ENABLE -DVX_CFG_TCU_LNSF4_ENABLE
# format:sf_a:sf_b
TCU_MX_DIRECTED := 10:110:110 8:0:3 9:4:2 8:0xff:127 11:0x7f:0x38 12:0x40:0x40 12:0x3f:0x3f 12:0x47:0x05
# NaN scales over all-zero A (--sparsity=100 clears every lane's valid bit, as
# the zero gate does): the masked elements are still NaN.
TCU_MX_MASKED := 8:0xff:127 10:0xff:127 11:0x7f:0x38
tcu_mx_opts = --fmt=$(word 1,$(subst :, ,$(1))) --sfa=$(word 2,$(subst :, ,$(1))) --sfb=$(word 3,$(subst :, ,$(1)))
# The fp4 formats without the FP8 datapath (#782): VX_config.toml makes them need
# only MX and FP4.
TCU_MX_NOFP8 := $(filter-out -DVX_CFG_TCU_FP8_ENABLE,$(TCU_MX))
# $(1)=NUM_REGS $(2)=SF
define tcu_mx_nofp8
	$(MAKE) -C tcu_fedp clean
	$(MAKE) -C tcu_fedp NUM_REGS=$(1) SF=$(2) CONFIGS="$(TCU_MX_NOFP8)"
	$(foreach f,10 11 12,$(MAKE) -C tcu_fedp run NUM_REGS=$(1) SF=$(2) CONFIGS="$(TCU_MX_NOFP8)" OPTS="--fmt=$(f) --W=25 --ulp=0 --no-trace" &&) true
endef

# $(1)=NUM_REGS $(2)=SF
define tcu_mx_suite
	$(MAKE) -C tcu_fedp clean
	$(MAKE) -C tcu_fedp NUM_REGS=$(1) SF=$(2) CONFIGS="$(TCU_MX)"
	$(foreach f,4 5 8 9 10 11 12,$(MAKE) -C tcu_fedp run NUM_REGS=$(1) SF=$(2) CONFIGS="$(TCU_MX)" OPTS="--fmt=$(f) --W=25 --ulp=0 --no-trace" &&) true
	$(foreach f,4 8 9,$(MAKE) -C tcu_fedp run NUM_REGS=$(1) SF=$(2) CONFIGS="$(TCU_MX)" OPTS="--fmt=$(f) --W=25 --ulp=0 --features=zeros --tests=20000 --no-trace" &&) true
	$(foreach o,$(TCU_MX_DIRECTED),$(MAKE) -C tcu_fedp run NUM_REGS=$(1) SF=$(2) CONFIGS="$(TCU_MX)" OPTS="$(call tcu_mx_opts,$(o)) --W=25 --ulp=0 --tests=20000 --no-trace" &&) true
	$(foreach o,$(TCU_MX_MASKED),$(MAKE) -C tcu_fedp run NUM_REGS=$(1) SF=$(2) CONFIGS="$(TCU_MX)" OPTS="$(call tcu_mx_opts,$(o)) --sparsity=100 --W=25 --ulp=0 --tests=2000 --no-trace" &&) true
	$(MAKE) -C tcu_fedp run NUM_REGS=$(1) SF=$(2) CONFIGS="$(TCU_MX)" OPTS="--fmt=11 --W=25 --scale-sweep --no-trace"
endef

# Same native-TFR formats as run-tcu, but with the multipliers mapped onto DSP48
# (USE_DSP=1). USE_DSP is bit-identical to the LUT path by contract, so the same
# references apply — a mismatch here is a DSP-packing bug.
# The TEX unit's texture-state store (VX_tex_desc with VX_tex_dcr's shadow)
# against SimX's model: the FPGA and ASIC forms, 1 and 16 slots, 4-byte fill
# words (FMT=0), then the known-bad controls each must fail (BAD 1 4-bit tag, 2
# no invalidation, 3 stale resolve, 4 the aligner ignores handle[3], in both
# forms).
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
	$(MAKE) -C tex_desc run FMT=0
	$(MAKE) -C tex_desc clean
	$(MAKE) -C tex_desc run FMT=0 ASIC=1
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
	$(MAKE) -C tcu_umma clean
	$(MAKE) -C scoreboard clean
	$(MAKE) -C generic_queue clean
	$(MAKE) -C mem_scheduler clean
	$(MAKE) -C mmu_park clean
	$(MAKE) -C mem_wrsp clean
	$(MAKE) -C cache clean
	$(MAKE) -C core clean
	$(MAKE) -C issue clean
	$(MAKE) -C scoreboard clean
	$(MAKE) -C lmem_unit clean
	$(MAKE) -C mem_unit clean
	$(MAKE) -C tcu_fedp clean
	$(MAKE) -C cta_dispatcher clean
	$(MAKE) -C mmu clean
	$(MAKE) -C tlb_l2 clean
	$(MAKE) -C kmu clean
	$(MAKE) -C dxa_core clean
	$(MAKE) -C dxa_dispatch clean
	$(MAKE) -C dxa_lmem_arb clean
	$(MAKE) -C dxa_lmem_arb_eq clean
	$(MAKE) -C dxa_row_buf clean
	$(MAKE) -C tcu_unit clean
	$(MAKE) -C tcu_uops clean
	$(MAKE) -C cp_arbiter clean
	$(MAKE) -C cp_engine clean
	$(MAKE) -C cp_launch clean
	$(MAKE) -C cp_dcr_proxy clean
	$(MAKE) -C cp_dcr_mmu clean
	$(MAKE) -C cp_unpack clean
	$(MAKE) -C cp_axil_regfile clean
	$(MAKE) -C cp_axi_path clean
	$(MAKE) -C cp_dma clean
	$(MAKE) -C cp_event clean
	$(MAKE) -C display clean
	$(MAKE) -C cp_llc_port clean
	$(MAKE) -C stream_arb clean
	$(MAKE) -C sticky_arb clean
	$(MAKE) -C mm_axi_arb clean
	$(MAKE) -C mem_from_axi clean
	$(MAKE) -C cp_core clean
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
	$(MAKE) -C fp_rcp clean
	$(MAKE) -C geom_setup clean
	$(MAKE) -C geom_fetch clean
	$(MAKE) -C geom_engine clean
	$(MAKE) -C geom_cull clean
	$(MAKE) -C geom_writer clean
	$(MAKE) -C geom_pipe clean
	$(MAKE) -C serial_div_lanes clean
	$(MAKE) -C alu_muldiv clean
	$(MAKE) -C mem_req_pending clean
	$(MAKE) -C cache_init_eq clean
	$(MAKE) -C cache_req_flush clean
	$(MAKE) -C ipdom_stack clean
	$(MAKE) -C serial_div clean
