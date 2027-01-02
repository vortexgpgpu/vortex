# DUT catalog for the Xilinx synthesis flow.
#
# One entry per DUT, replacing the former dut/<name>/Makefile tree. Included by
# build.mk *around* common.mk: the _CFG/_PRJ/_IP values are needed before it
# (they feed XCONFIGS), the _INC/_PKG values after it (they consume XCONFIGS and
# the RTL_DIR/UNITTEST_DIR/THIRD_PARTY_DIR it defines). The _INC/_PKG variables
# are therefore deferred (`=`, not `:=`) so their $(filter …$(XCONFIGS)) tests
# evaluate at use, not at parse.
#
# Add a DUT: append its name to DUTS and define the five variables. No new
# directory, no dispatcher edit. Optional: <dut>_CLOCKS, its clock ports besides
# clk as <port>=<MHz>, each constrained asynchronous to clk; <dut>_BLACKBOX,
# modules Vivado builds as black boxes (hw/scripts/black_box_modules.py);
# <dut>_BEACON_MEM, circt_elaborate.sh's -m for Beacon (default off);
# <dut>_BEACON_BLACKBOX, modules Beacon leaves as black boxes
# (circt_elaborate.sh -b); <dut>_OOC, replicated modules Vivado synthesizes
# once each and reads into every instance with OOC=1 (common.mk, OOC_UNITS).
#
# A DUT's _CFG goes under the build's CONFIGS (build.mk): it enables the DUT's
# unit, and a build's own flags win over it.

DUTS := cache core cp cp_dma display dxa fpu fpu_unit geom geom_core gfx gfxvm gpu_shell issue kmu llc lmem mem_unit noc tfu om om_unit raster raster_ez \
        rtu scope tcu tcu_fedp tcu_umma tcu_umma_tbuf tensor tex top vm vortex

# ---------------------------------------------------------------------------
# shared include fragments
# ---------------------------------------------------------------------------

BASE_INC = -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/interfaces

# The geometry front end's sources, and the RTL configure generates for it into
# the build tree (its prep engine), each directory only where it exists:
# circt-verilog fails on a missing include directory. An --against-rev
# reference can predate the generator (no generated directory) or keep the unit
# under raster/ (VX_raster_geom*, its prep in <build>/hw/raster).
GEOM_INC = $(addprefix -I,$(wildcard $(RTL_DIR)/geom $(ROOT_DIR)/hw/geom $(ROOT_DIR)/hw/raster))

# cvfpu's headers are -J (library) paths, added only for the FPNEW backend.
FPU_INC = -I$(RTL_DIR)/fpu $(if $(filter -DVX_CFG_FPU_TYPE_FPNEW,$(XCONFIGS)),\
  -J$(THIRD_PARTY_DIR)/cvfpu/src/common_cells/include -J$(THIRD_PARTY_DIR)/cvfpu/src/common_cells/src -J$(THIRD_PARTY_DIR)/cvfpu/src/fpu_div_sqrt_mvp/hdl -J$(THIRD_PARTY_DIR)/cvfpu/src)

# TCU backend selection. Kept here rather than deferred to extensions.mk so the
# flatten is semantics-preserving; folding these into extensions.mk is a
# separate change with its own before/after check.
TCU_INC = -I$(RTL_DIR)/tcu \
  $(if $(filter -DVX_CFG_TCU_FEDP_TYPE_DPI,$(XCONFIGS)),-I$(RTL_DIR)/tcu/dpi) \
  $(if $(filter -DVX_CFG_TCU_FEDP_TYPE_DSP,$(XCONFIGS)),-I$(RTL_DIR)/tcu/dsp) \
  $(if $(filter -DVX_CFG_TCU_FEDP_TYPE_FPNEW,$(XCONFIGS)),-I$(RTL_DIR)/tcu/fpnew -I$(THIRD_PARTY_DIR)/cvfpu/src/common_cells/include -I$(THIRD_PARTY_DIR)/cvfpu/src/common_cells/src -I$(THIRD_PARTY_DIR)/cvfpu/src) \
  $(if $(filter -DVX_CFG_TCU_FEDP_TYPE_TFR,$(XCONFIGS)),-I$(RTL_DIR)/tcu/tfr)

TCU_PKG = $(if $(filter -DVX_CFG_TCU_FEDP_TYPE_FPNEW,$(XCONFIGS)),\
  $(THIRD_PARTY_DIR)/cvfpu/src/fpnew_pkg.sv $(THIRD_PARTY_DIR)/cvfpu/src/common_cells/src/cf_math_pkg.sv)

# ---------------------------------------------------------------------------
# per-DUT: _PRJ top module, _IP FPU IP, _CFG defines, _INC includes, _PKG pkgs
#          (build.mk includes extensions.mk for every DUT)
# ---------------------------------------------------------------------------

cache_PRJ := VX_cache_top
cache_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/cache -I$(UNITTEST_DIR)/cache

# The last-level cache: VX_cluster's L2 instance with its ports flattened.
llc_PRJ := VX_llc_top
llc_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/cache -I$(UNITTEST_DIR)/llc

# One SM group's switch (VX_CFG_NOC_GROUP_SIZE): VX_cluster's noc_switch with
# its ports and lanes flattened. Without a profile, groups of one socket. A
# profile must set VX_CFG_NOC_GROUP_SIZE itself: the DUT has no switch without
# groups.
noc_PRJ := VX_noc_switch_top
noc_CFG  = $(if $(PROFILE),,-DVX_CFG_NOC_GROUP_SIZE=1)
noc_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(UNITTEST_DIR)/noc_switch

core_PRJ  := VX_core_top
core_IP   := 1
core_OOC  := VX_compute_slice
core_INC   = $(BASE_INC) -I$(RTL_DIR)/core -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/cache $(FPU_INC) -I$(UNITTEST_DIR)/core

cp_PRJ := VX_cp_core_top
cp_INC  = $(BASE_INC) -I$(RTL_DIR)/core -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/cache -I$(RTL_DIR)/fpu -I$(RTL_DIR)/cp -I$(UNITTEST_DIR)/cp_core

# The command processor's DMA engine alone: CIRCT does not import the whole
# command processor (VX_cp_core's AXI-Lite response ports).
cp_dma_PRJ := VX_cp_dma_top
cp_dma_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/cp -I$(UNITTEST_DIR)/cp_dma

dxa_PRJ := VX_dxa_core_top
dxa_CFG := -DVX_CFG_EXT_DXA_ENABLE
dxa_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/dxa -I$(UNITTEST_DIR)/dxa_core
dxa_PKG  = $(RTL_DIR)/dxa/VX_dxa_pkg.sv

# The only DUT whose top module depends on the configuration.
fpu_IP  := 1
fpu_PRJ  = $(if $(filter -DVX_CFG_FPU_TYPE_FPNEW,$(XCONFIGS)),VX_fpu_fpnew,$(if $(filter -DVX_CFG_FPU_TYPE_STD,$(XCONFIGS)),VX_fpu_std,VX_fpu_dsp))
fpu_INC  = $(BASE_INC) $(FPU_INC)
# BASE_INC pulls in hw/rtl/VX_cluster.sv, which imports VX_tlb_pkg.
fpu_PKG  = $(RTL_DIR)/vm/VX_tlb_pkg.sv

tfu_PRJ := VX_tfu_unit_top
tfu_CFG := -DVX_CFG_EXT_TFU_ENABLE
tfu_INC  = $(BASE_INC) -I$(RTL_DIR)/core -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm $(FPU_INC) -I$(RTL_DIR)/tfu -I$(UNITTEST_DIR)/tfu_unit
tfu_PKG  = $(RTL_DIR)/vm/VX_tlb_pkg.sv

gfx_PRJ := VX_gfx_top
gfx_IP  := 1
# Every graphics feature: TEX with the format extension (BC6H/BC7 decoders),
# RTU, RASTER with early-Z and the geometry front end, OM with sRGB, DXA.
gfx_CFG := -DVX_CFG_EXT_TEX_ENABLE -DVX_CFG_EXT_RTU_ENABLE -DVX_CFG_EXT_RASTER_ENABLE \
           -DVX_CFG_EXT_OM_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_RASTER_EARLYZ_ENABLE \
           -DVX_CFG_EXT_TEX_FMT_ENABLE -DVX_CFG_TEX_FMT_BPTC_ENABLE \
           -DVX_CFG_EXT_OM_SRGB_ENABLE -DVX_CFG_EXT_GEOM_ENABLE \
           -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_NUM_CORES=2 \
           -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=1 \
           -DVX_CFG_L2_ENABLE -DVX_CFG_L2_SIZE=262144
gfx_INC  = $(BASE_INC) -I$(RTL_DIR)/core -I$(RTL_DIR)/mem -I$(RTL_DIR)/cache -I$(RTL_DIR)/vm -I$(RTL_DIR)/fpu \
           -I$(RTL_DIR)/tex -I$(RTL_DIR)/rtu -I$(RTL_DIR)/raster $(GEOM_INC) -I$(RTL_DIR)/om -I$(RTL_DIR)/dxa \
           -I$(UNITTEST_DIR)/gfx
gfx_PKG  = $(RTL_DIR)/fpu/VX_fpu_pkg.sv $(RTL_DIR)/dxa/VX_dxa_pkg.sv $(RTL_DIR)/tex/VX_tex_pkg.sv \
           $(RTL_DIR)/rtu/VX_rtu_pkg.sv $(RTL_DIR)/raster/VX_raster_pkg.sv $(RTL_DIR)/om/VX_om_pkg.sv

# The graphics slice under VM: the unit MMUs between the graphics caches / DXA
# and memory, which the gfx DUT (VM off) and the vm DUT (no units) never build.
gfxvm_PRJ := VX_gfx_top
gfxvm_IP  := 1
gfxvm_CFG := $(gfx_CFG) -DVX_CFG_VM_ENABLE
gfxvm_INC  = $(gfx_INC)
gfxvm_PKG  = $(gfx_PKG) $(RTL_DIR)/vm/VX_tlb_pkg.sv

# NOTE: the original issue/Makefile listed $(FPU_INCLUDE) twice; a duplicate -I
# is a no-op, so it is listed once here.
# The core's FPU unit (lane dispatch, FPU blocks, lane gather) at the FPU type
# the configuration resolves to: on this flow the DSP FPU, from the vendor's
# floating-point IP, as the core builds it. A build may name another type.
fpu_unit_PRJ := VX_fpu_unit_top
fpu_unit_IP  := 1
fpu_unit_INC  = $(BASE_INC) -I$(RTL_DIR)/core -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm $(FPU_INC) -I$(UNITTEST_DIR)/fpu_unit
fpu_unit_PKG  = $(RTL_DIR)/vm/VX_tlb_pkg.sv

issue_PRJ := VX_issue_top
issue_INC  = $(BASE_INC) -I$(RTL_DIR)/core -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm $(FPU_INC) -I$(UNITTEST_DIR)/issue

lmem_PRJ := VX_lmem_unit_top
lmem_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/cache -I$(UNITTEST_DIR)/lmem_unit

mem_unit_PRJ := VX_mem_unit_top
mem_unit_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/core -I$(RTL_DIR)/fpu -I$(UNITTEST_DIR)/mem_unit

display_PRJ := VX_display_top
display_CFG := -DVX_CFG_DISPLAY_ENABLE
display_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(RTL_DIR)/display -I$(UNITTEST_DIR)/display
# BASE_INC pulls in hw/rtl/VX_socket.sv, which imports VX_tlb_pkg.
display_PKG  = $(RTL_DIR)/vm/VX_tlb_pkg.sv
# The pixel clock, at the fastest mode the Kria platform drives (1080p60).
display_CLOCKS := vid_clk=148.5
# The line buffer is a dual-clock block RAM, whose read CIRCT's read-retiming
# pass rejects (it takes a RAM's clock from its write port): Beacon screens the
# RAMs as written. Beacon's area still places it in block RAM; its read path
# is counted as a distributed-RAM read.
display_BEACON_MEM := none

om_PRJ := VX_om_core_top
om_CFG := -DVX_CFG_EXT_OM_ENABLE -DVX_CFG_EXT_OM_SRGB_ENABLE
om_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/om -I$(UNITTEST_DIR)/om_core
om_PKG  = $(RTL_DIR)/om/VX_om_pkg.sv

# The OM with its export-aperture ingress in front, as a cluster attaches it.
om_unit_PRJ := VX_om_unit_top
om_unit_CFG := -DVX_CFG_EXT_OM_ENABLE -DVX_CFG_EXT_OM_SRGB_ENABLE
om_unit_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/om -I$(UNITTEST_DIR)/om_core
om_unit_PKG  = $(RTL_DIR)/om/VX_om_pkg.sv

# The kernel launch unit alone: DCR state, grid walk, launch stream and draw kick.
kmu_PRJ := VX_kmu_unit_top
kmu_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/raster $(GEOM_INC) -I$(RTL_DIR)/om -I$(RTL_DIR)/fpu -I$(UNITTEST_DIR)/kmu_unit
kmu_PKG  = $(RTL_DIR)/om/VX_om_pkg.sv $(RTL_DIR)/raster/VX_raster_pkg.sv $(RTL_DIR)/fpu/VX_fpu_pkg.sv

raster_PRJ := VX_raster_core_top
raster_CFG := -DVX_CFG_EXT_RASTER_ENABLE -DVX_CFG_EXT_OM_ENABLE -DVX_CFG_RASTER_EARLYZ_ENABLE
raster_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/raster $(GEOM_INC) -I$(RTL_DIR)/om -I$(RTL_DIR)/fpu -I$(UNITTEST_DIR)/raster_core
raster_PKG  = $(RTL_DIR)/om/VX_om_pkg.sv $(RTL_DIR)/raster/VX_raster_pkg.sv $(RTL_DIR)/fpu/VX_fpu_pkg.sv

# The geometry front end alone (VX_geom_pipe: fetch, engines, cull, writer;
# VX_raster_geom in a tree that keeps it under raster/, such as an
# --against-rev reference). Read when used: VORTEX_HOME comes with common.mk.
geom_PRJ = $(if $(wildcard $(VORTEX_HOME)/hw/rtl/geom/VX_geom_pipe.sv),VX_geom_pipe,VX_raster_geom)
geom_CFG := -DVX_CFG_EXT_RASTER_ENABLE
# VX_raster_pkg imports VX_om_pkg (early-Z state) when OM is on, as in raster.
geom_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/raster $(GEOM_INC) -I$(RTL_DIR)/om -I$(RTL_DIR)/fpu
geom_PKG  = $(RTL_DIR)/om/VX_om_pkg.sv $(RTL_DIR)/raster/VX_raster_pkg.sv $(RTL_DIR)/fpu/VX_fpu_pkg.sv

# The cluster's geometry front end unit (VX_geom_core: the pipe, its line-port
# request buffer and the record fork) feeding two raster engines.
geom_core_PRJ := VX_geom_core_top
geom_core_CFG := -DVX_CFG_EXT_RASTER_ENABLE -DVX_CFG_EXT_GEOM_ENABLE
geom_core_INC  = $(geom_INC) -I$(UNITTEST_DIR)/geom_core
geom_core_PKG  = $(geom_PKG)

# The raster engine with OM present, so its early-Z stage is built.
raster_ez_PRJ := VX_raster_core_top
raster_ez_CFG := -DVX_CFG_EXT_RASTER_ENABLE -DVX_CFG_EXT_OM_ENABLE -DVX_CFG_RASTER_EARLYZ_ENABLE
raster_ez_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/raster $(GEOM_INC) -I$(RTL_DIR)/om -I$(RTL_DIR)/fpu -I$(UNITTEST_DIR)/raster_core
raster_ez_PKG  = $(RTL_DIR)/om/VX_om_pkg.sv $(RTL_DIR)/raster/VX_raster_pkg.sv $(RTL_DIR)/fpu/VX_fpu_pkg.sv

rtu_PRJ := VX_rtu_core_top
rtu_IP  := 1
rtu_CFG := -DVX_CFG_EXT_RTU_ENABLE
rtu_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/fpu -I$(RTL_DIR)/rtu -I$(UNITTEST_DIR)/rtu_core
rtu_PKG  = $(RTL_DIR)/fpu/VX_fpu_pkg.sv $(RTL_DIR)/rtu/VX_rtu_pkg.sv

# The only DUT that does not want -I$(RTL_DIR)/interfaces.
scope_PRJ := VX_scope_tap
scope_INC  = -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(RTL_DIR)/libs

tcu_PRJ := VX_tcu_unit_top
tcu_IP  := 1
tcu_CFG := -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_F_DISABLE
tcu_INC  = $(BASE_INC) -I$(RTL_DIR)/core -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(UNITTEST_DIR)/tcu_unit $(TCU_INC)
tcu_PKG  = $(TCU_PKG)

# The tensor core's per-block datapath (VX_tcu_core: the FEDP array and its
# operand and metadata paths) without the unit around it; its metadata write
# port is the wrapper's, so the MX and sparse formats keep their logic.
tcu_fedp_PRJ := VX_tcu_core_top
tcu_fedp_IP  := 1
tcu_fedp_CFG := -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_F_DISABLE
tcu_fedp_INC  = $(BASE_INC) -I$(RTL_DIR)/core -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(UNITTEST_DIR)/tcu_fedp $(TCU_INC)
tcu_fedp_PKG  = $(TCU_PKG)

# The UMMA engine (VX_tcu_umma: tensor memory, the job sequencer, the CTA-pair
# copy path) under its unit-test wrapper, which drives two blocks' operations
# from a few control inputs: UMMA has as many TCU blocks as issue slots, so the
# build's issue width is 2. The tcu DUT's wrapper has no UMMA ports.
tcu_umma_PRJ := VX_tcu_umma_top
tcu_umma_CFG := -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_TCU_TYPE_UMMA
tcu_umma_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/dxa -I$(UNITTEST_DIR)/tcu_umma $(TCU_INC)
tcu_umma_PKG  = $(TCU_PKG) $(RTL_DIR)/tcu/VX_tcu_pkg.sv $(RTL_DIR)/dxa/VX_dxa_pkg.sv

# The UMMA engine with the tile buffers its steps read (the shared B buffer,
# each block's A buffer, their LMEM port), each block's step taken when its
# buffers are ready; no operand field is a constant. The engine's options and
# the tile-buffer ones (TCU_UMMA_B_AHEAD, TCU_UMMA_A_BANKROW) build here.
tcu_umma_tbuf_PRJ := VX_tcu_umma_tbuf_top
tcu_umma_tbuf_CFG := $(tcu_umma_CFG)
tcu_umma_tbuf_INC  = $(tcu_umma_INC)
tcu_umma_tbuf_PKG  = $(tcu_umma_PKG)

tensor_PRJ := VX_tensor_top
tensor_IP  := 1
tensor_CFG := -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_TCU_TYPE_WGMMA \
              -DVX_CFG_TCU_MX_ENABLE -DVX_CFG_EXT_A_ENABLE \
              -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_NUM_CORES=2 \
              -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=1 \
              -DVX_CFG_L2_ENABLE -DVX_CFG_L2_SIZE=262144
tensor_INC  = $(BASE_INC) -I$(RTL_DIR)/core -I$(RTL_DIR)/mem -I$(RTL_DIR)/cache -I$(RTL_DIR)/vm \
              -I$(RTL_DIR)/fpu -I$(RTL_DIR)/dxa -I$(UNITTEST_DIR)/tensor $(TCU_INC)
tensor_PKG  = $(TCU_PKG) $(RTL_DIR)/tcu/VX_tcu_pkg.sv $(RTL_DIR)/dxa/VX_dxa_pkg.sv

tex_PRJ := VX_tex_core_top
tex_CFG := -DVX_CFG_EXT_TEX_ENABLE -DVX_CFG_EXT_TEX_FMT_ENABLE -DVX_CFG_TEX_FMT_BPTC_ENABLE
tex_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/tex -I$(UNITTEST_DIR)/tex_core
tex_PKG  = $(RTL_DIR)/tex/VX_tex_pkg.sv

top_PRJ := Vortex_gpu
top_IP  := 1
top_AFU := 1
top_OOC := VX_core
top_INC  = $(BASE_INC) -I$(RTL_DIR)/core -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/cache \
           -I$(RTL_DIR)/cp -I$(RTL_DIR)/display -I$(AFU_DIR) -I$(AFU_COMMON_DIR) $(FPU_INC)
# With the display engine on (as in the whole-GPU profiles), its pixel clock,
# as for the display DUT. Its line FIFO's dual-clock RAM (VX_async_ram) is a
# read CIRCT's retiming rejects (see display_BEACON_MEM); rather than leave
# every cache and LMEM read asynchronous with -m none, Beacon black-boxes that
# one RAM (one line buffer's storage uncounted; its FIFO logic is counted).
top_display = $(filter -DVX_CFG_DISPLAY_ENABLE -DVX_CFG_DISPLAY_ENABLE=1,$(CONFIGS))
top_CLOCKS = $(if $(top_display),vid_clk=148.5)
top_BEACON_BLACKBOX = $(if $(top_display),VX_async_ram)
# The extension packages extensions.mk appends import VX_gpu_pkg types, so the
# AFU port probe must read VX_gpu_pkg first.
top_PKG  = $(RTL_DIR)/VX_gpu_pkg.sv

# The whole GPU's interconnect: Vortex_gpu at the build's configuration with
# every unit that has a build of its own left as a black box -- the cores, the
# L1/L2/L3 caches, the command processor, display, KMU, page walker, DXA, RTU,
# raster (with its geometry front end), TEX and OM. What remains is what no
# unit build measures: the AXI-Lite demux and control, Vortex_axi, the memory
# arbiters and adapters, the networks, the cluster and socket plumbing, the
# MMUs and the drains. Each unit registers its outgoing interfaces (their
# builds' `interfaces` checks), so a black-box boundary is a register.
gpu_shell_PRJ := Vortex_gpu
gpu_shell_IP  := 1
gpu_shell_AFU := 1
gpu_shell_INC  = $(top_INC)
gpu_shell_PKG  = $(top_PKG)
gpu_shell_CLOCKS = $(top_CLOCKS)
gpu_shell_BLACKBOX := VX_core VX_cache_wrap VX_cp_core VX_display VX_kmu VX_ptw VX_dxa_core \
                      VX_rtu_core VX_raster_core VX_tex_core VX_om_core
gpu_shell_BEACON_BLACKBOX := $(gpu_shell_BLACKBOX)

vm_PRJ := VX_vm_top
# The MMU network alone (no caches). The two-core shape is for builds without
# a hardware profile: this catalog sets its flags over a build's, and a
# profile's machine is the build's shape.
vm_SHAPE := -DVX_CFG_NUM_CORES=2 -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16
vm_CFG   = -DVX_CFG_VM_ENABLE -DVX_CFG_EXT_A_ENABLE $(if $(PROFILE),,$(vm_SHAPE))
vm_INC  = $(BASE_INC) -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(UNITTEST_DIR)/vm
vm_PKG  = $(RTL_DIR)/vm/VX_tlb_pkg.sv

vortex_PRJ := Vortex
vortex_IP  := 1
vortex_OOC := VX_core
vortex_INC  = $(BASE_INC) -I$(RTL_DIR)/core -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/cache $(FPU_INC)
