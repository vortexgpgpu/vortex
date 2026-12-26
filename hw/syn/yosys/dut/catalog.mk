# DUT catalog for the Yosys/OpenSTA synthesis flow.
#
# The Yosys flow needs no per-DUT Makefile: hw/syn/yosys/Makefile already
# includes hw/syn/extensions.mk, which derives each extension's RTL_PKGS and
# include paths from the resolved XCONFIGS. A DUT is therefore just three
# values -- top module, extra include, defines -- forwarded to that flow.
#
# Tops are the same hw/unittest/*/VX_*_top.sv wrappers the Xilinx gate
# synthesizes, so both gates measure the same modules and a divergence between
# them is meaningful rather than an artefact of two DUT lists.
#
# Optional: <dut>_CLOCKS, the DUT's clock ports besides clk as <port>=<MHz>,
# each constrained asynchronous to clk (project.sdc), as in the Xilinx catalog.

DUTS := cache core cp cp_dma fpu_unit kmu llc lmem noc tcu tcu_fedp tcu_umma tcu_umma_tbuf gfx gfxvm tex raster om rtu geom geom_core dxa tfu vm tensor top vortex display

UNITTEST_DIR ?= $(VORTEX_HOME)/hw/unittest
AFU_RTL_DIR  ?= $(VORTEX_HOME)/hw/rtl/afu

cache_TOP := VX_cache_top
cache_INC := -I$(UNITTEST_DIR)/cache
cache_CFG := -DVX_CFG_EXT_A_ENABLE

# The last-level cache: VX_cluster's L2 instance with its ports flattened.
llc_TOP := VX_llc_top
llc_INC := -I$(UNITTEST_DIR)/llc
llc_CFG :=

# One SM group's switch (VX_CFG_NOC_GROUP_SIZE): VX_cluster's noc_switch with
# its ports and lanes flattened. Without a profile, groups of one socket. A
# profile must set VX_CFG_NOC_GROUP_SIZE itself: the DUT has no switch without
# groups.
noc_TOP := VX_noc_switch_top
noc_INC := -I$(UNITTEST_DIR)/noc_switch
noc_CFG  = $(if $(PROFILE),,-DVX_CFG_NOC_GROUP_SIZE=1)

core_TOP := VX_core_top
core_INC := -I$(UNITTEST_DIR)/core
core_CFG := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_EXT_C_ENABLE -DVX_CFG_EXT_A_ENABLE

# The whole command processor (fetch, engine, DMA, launch, completion, AXI-Lite
# registers), as the Xilinx catalog's cp.
cp_TOP := VX_cp_core_top
cp_INC := -I$(VORTEX_HOME)/hw/rtl/cp -I$(UNITTEST_DIR)/cp_core
cp_CFG :=

cp_dma_TOP := VX_cp_dma_top
cp_dma_INC := -I$(VORTEX_HOME)/hw/rtl/cp -I$(UNITTEST_DIR)/cp_dma
cp_dma_CFG :=

# Warp-wide local memory at the configured core shape; its gate builds set the
# shape, as the Xilinx lmem DUT's do.
lmem_TOP := VX_lmem_unit_top
lmem_INC := -I$(UNITTEST_DIR)/lmem_unit
lmem_CFG :=

tcu_TOP := VX_tcu_unit_top
tcu_INC := -I$(UNITTEST_DIR)/tcu_unit
# As the Xilinx catalog: the unit, and EXT_F_DISABLE because this DUT is the
# tensor datapath, and leaving the scalar FPU in inflates it without exercising
# the TCU. Shape, architecture and formats are each build's (logic_gate.yaml).
tcu_CFG := -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_F_DISABLE

# The tensor core's per-block datapath alone, as the Xilinx catalog's tcu_fedp.
tcu_fedp_TOP := VX_tcu_core_top
tcu_fedp_INC := -I$(UNITTEST_DIR)/tcu_fedp
tcu_fedp_CFG := -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_F_DISABLE

# The UMMA engine under its unit-test wrapper, as the Xilinx catalog's tcu_umma.
tcu_umma_TOP := VX_tcu_umma_top
tcu_umma_INC := -I$(UNITTEST_DIR)/tcu_umma
tcu_umma_CFG := -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_TCU_TYPE_UMMA

# The UMMA engine with its tile buffers, as the Xilinx catalog's tcu_umma_tbuf.
tcu_umma_tbuf_TOP := VX_tcu_umma_tbuf_top
tcu_umma_tbuf_INC := $(tcu_umma_INC)
tcu_umma_tbuf_CFG := $(tcu_umma_CFG)

gfx_TOP := VX_gfx_top
gfx_INC := -I$(UNITTEST_DIR)/gfx
# Every graphics feature: TEX with the format extension (BC6H/BC7 decoders),
# RTU, RASTER with early-Z and the geometry front end, OM with sRGB, DXA.
gfx_CFG := -DVX_CFG_EXT_TEX_ENABLE -DVX_CFG_EXT_RTU_ENABLE -DVX_CFG_EXT_RASTER_ENABLE \
           -DVX_CFG_EXT_OM_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_RASTER_EARLYZ_ENABLE \
           -DVX_CFG_EXT_TEX_FMT_ENABLE -DVX_CFG_TEX_FMT_BPTC_ENABLE \
           -DVX_CFG_EXT_OM_SRGB_ENABLE -DVX_CFG_EXT_GEOM_ENABLE \
           -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_NUM_CORES=2 \
           -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=1 \
           -DVX_CFG_L2_ENABLE -DVX_CFG_L2_SIZE=262144

# The graphics slice under VM, as the Xilinx catalog's gfxvm.
gfxvm_TOP := VX_gfx_top
gfxvm_INC := $(gfx_INC)
gfxvm_CFG := $(gfx_CFG) -DVX_CFG_VM_ENABLE

tex_TOP := VX_tex_core_top
tex_INC := -I$(UNITTEST_DIR)/tex_core
tex_CFG := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_EXT_TEX_ENABLE -DVX_CFG_EXT_TEX_FMT_ENABLE -DVX_CFG_TEX_FMT_BPTC_ENABLE

# The kernel launch unit alone: DCR state, grid walk, launch stream and draw kick.
kmu_TOP := VX_kmu_unit_top
kmu_INC := -I$(UNITTEST_DIR)/kmu_unit
kmu_CFG :=

raster_TOP := VX_raster_core_top
raster_INC := -I$(UNITTEST_DIR)/raster_core
raster_CFG := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_EXT_RASTER_ENABLE -DVX_CFG_EXT_OM_ENABLE \
              -DVX_CFG_RASTER_EARLYZ_ENABLE

display_TOP := VX_display_top
display_INC := -I$(UNITTEST_DIR)/display -I$(VORTEX_HOME)/hw/rtl/display -I$(VORTEX_HOME)/hw/rtl/mem
display_CFG := -DVX_CFG_DISPLAY_ENABLE
# The pixel clock, at the fastest mode the Kria platform drives (1080p60).
display_CLOCKS := vid_clk=148.5

om_TOP := VX_om_core_top
om_INC := -I$(UNITTEST_DIR)/om_core
om_CFG := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_EXT_OM_ENABLE -DVX_CFG_EXT_OM_SRGB_ENABLE

# The geometry front end (VX_geom_pipe, the a64s point) alone; RASTER's
# package and defines, the unit needs no GEOM define of its own. VX_raster_geom
# in a tree that keeps it under raster/, such as an --against-rev reference
# (ci/synth_gate.py asks make for a computed top). Read when used.
geom_TOP = $(if $(wildcard $(VORTEX_HOME)/hw/rtl/geom/VX_geom_pipe.sv),VX_geom_pipe,VX_raster_geom)
geom_INC :=
geom_CFG := -DVX_CFG_NUM_THREADS=4 -DVX_CFG_NUM_WARPS=4 -DVX_CFG_EXT_RASTER_ENABLE

# The cluster's geometry front end unit (VX_geom_core) feeding two raster
# engines, so the record fork is built.
geom_core_TOP := VX_geom_core_top
geom_core_INC := -I$(UNITTEST_DIR)/geom_core
geom_core_CFG := -DVX_CFG_NUM_THREADS=4 -DVX_CFG_NUM_WARPS=4 -DVX_CFG_EXT_RASTER_ENABLE -DVX_CFG_EXT_GEOM_ENABLE

rtu_TOP := VX_rtu_core_top
rtu_INC := -I$(UNITTEST_DIR)/rtu_core
rtu_CFG := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_EXT_RTU_ENABLE

dxa_TOP := VX_dxa_core_top
dxa_INC := -I$(UNITTEST_DIR)/dxa_core
dxa_CFG := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_EXT_DXA_ENABLE

# The core's FPU unit, as the Xilinx catalog's fpu_unit, at the FPU type the
# configuration resolves to: STD on this flow.
fpu_unit_TOP := VX_fpu_unit_top
fpu_unit_INC := -I$(UNITTEST_DIR)/fpu_unit
fpu_unit_CFG :=

tfu_TOP := VX_tfu_unit_top
tfu_INC := -I$(UNITTEST_DIR)/tfu_unit
tfu_CFG := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_EXT_TFU_ENABLE

vm_TOP := VX_vm_top
vm_INC := -I$(UNITTEST_DIR)/vm
# Mirrors hw/syn/xilinx/dut/catalog.mk's vm_CFG: the MMU network alone (no
# caches); the two-core shape is for builds without a hardware profile.
vm_SHAPE := -DVX_CFG_NUM_CORES=2 -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16
vm_CFG   = -DVX_CFG_VM_ENABLE -DVX_CFG_EXT_A_ENABLE $(if $(PROFILE),,$(vm_SHAPE))

tensor_TOP := VX_tensor_top
tensor_INC := -I$(UNITTEST_DIR)/tensor
tensor_CFG := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_EXT_TCU_ENABLE \
              -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_TCU_TYPE_WGMMA -DVX_CFG_TCU_MX_ENABLE \
              -DVX_CFG_EXT_A_ENABLE -DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=2 \
              -DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=1 -DVX_CFG_L2_ENABLE -DVX_CFG_L2_SIZE=262144

# Multi-core system top behind the AFU control/memory wrapper, as in the Xilinx
# catalog: 2 cores with atomics and virtual memory.
top_TOP := Vortex_gpu
top_INC := -I$(VORTEX_HOME)/hw/rtl/cp -I$(VORTEX_HOME)/hw/rtl/display -I$(AFU_RTL_DIR)/common
top_CLOCKS = $(if $(filter -DVX_CFG_DISPLAY_ENABLE -DVX_CFG_DISPLAY_ENABLE=1,$(CONFIGS)),vid_clk=148.5)
top_CFG := -DVX_CFG_NUM_THREADS=4 -DVX_CFG_NUM_WARPS=4 -DVX_CFG_NUM_CORES=2 \
           -DVX_CFG_EXT_A_ENABLE -DVX_CFG_VM_ENABLE -DVX_CFG_DCACHE_LATENCY=3

# The whole GPU. Hours-long; nightly only, never a PR gate.
vortex_TOP := Vortex
vortex_INC :=
vortex_CFG :=
