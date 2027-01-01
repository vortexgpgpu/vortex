# Changelog

All notable changes to Vortex are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows the version pins recorded in [VERSION](VERSION) (`VORTEX_VERSION`,
`TOOLCHAIN_REV`, `GEM5_REV`).

## [Unreleased]

### Added

- **`vxbin.py` reads version-2 register notes:** exact counts from 32 up, not whole windows; `VXREGS` stays version 1.
  *Why:* a kernel naming x0–x39 is charged 64 registers from a version-1 note: 16 of rtx5080's 48 warps are resident, 24
  at the exact count (SimX, `VX_CSR_RESIDENT_WARPS`). It lands before the toolchain that writes version 2.
- **A synthesis baseline re-recorded on another design than it merges with is reported, with the commits it did not
  measure** (`ci/check_baseline_design.py`, each entry's `design` digest). *Why:* #1164 re-recorded the asic `core` before
  #1158 and merged after it: 41,380 FF under master's RTL at the same config hash, which nothing showed.
- **The nightly FPGA gate checks every full-system module boundary first** (`ci/interface_gate.sh`, V-IF-2 on `Vortex_gpu`,
  fullgpu64 at one core with and without L2, ~11 min each). *Why:* nothing elaborated the full system ahead of the images, so
  an unregistered request first failed in image B's gen_xo (1342 nets on master 3c03c8a1c).
- **[Unique-module Yosys flow](docs/synthesis_analysis.md#unique-module-flow-yosys_hier), for the builds too big to fit flat.**
  Each unique module is elaborated once, and the units that save the most are mapped and timed once. *Why:* core_simt,
  fpu_block and tcu_fedp ran out of memory or time on a hosted runner flat; now they peak at 10.8 GB or less, area within 0.6 %.
- **[Split STA](docs/synthesis_analysis.md#split-sta-sta_split) (`STA_SPLIT`, on).** A Yosys netlist that kept units is timed
  one unique unit at a time, against its children's interface logic. *Why:* whole-design OpenSTA held 16.7 GB on core_simt.
- **The nightly legs and the ASIC gate's nightly are dispatched on time from orcas1** (`ci/schedule_dispatch.sh`, every
  15 minutes from the crontab). *Why:* GitHub has created this repository's scheduled runs 6.5-8.5 h late since 12-18,
  past each leg's 60 min starting deadline. `ci_schedule.yml` stays as the fallback, and a slot runs once.
- **TEX features query (`VX_CAPS_TEX_FEATURES`, 0x1B; `VX_TEX_FEATURE_*` bits).** The TEX unit's optional decoders get a caps
  query of their own; every device answers 0 until one ships. *Why:* the Zfinx vortexpipe (mesa #13) reads this id to route
  RGB10A2/RGBA16 unorm, so master reserves it before a prebuilt depends on it.
- **[RTU pass diet](docs/designs/ray_tracing_architecture.md#pass-diet-vx_cfg_rtu_pass_diet_enable-off)
  (`VX_CFG_RTU_PASS_DIET_ENABLE`, off).** With the pool, a leaf's last pass also pops and fetches; one pass issues the
  reciprocal. *Why:* SimX at 16 SMs (rtx5080): 1.11–1.30× fewer cycles per ray at 64/1K triangles, −189 LUT, same Fmax.
- **[RTU context pool](docs/designs/ray_tracing_architecture.md#33--slot-pool-and-fill-engine) (`VX_CFG_RTU_CTX_POOL_ENABLE`,
  off).** Slots share the contexts, a core keeps one slot reserve, and BVH scenes walk in fused steps (2 passes a node).
  *Why:* RTL at 1 SM, 5 slots: 2.37–2.76× fewer cycles per ray than without the pool, for +5.8% LUT; same Fmax.
- **[RTU front-end lanes](docs/designs/ray_tracing_architecture.md#411-front-end-lanes-vx_cfg_rtu_fe_width).** Width 2
  (`VX_CFG_RTU_FE_WIDTH`, with the pool and a BVH scene) runs two banked walker pipelines, each with its own box PE. *Why:* one
  walk step per cycle bounds fused walks; RTL at 1 SM runs 1.70–1.94× fewer cycles per ray for +24.5% LUT and +41 BRAM.
- **sim_gate at 256 registers.** Every sim_gate case runs fullgpu64 at 256 registers in its 512-row file: packed sets,
  the resident-warp bound and the sectored scoreboard table. *Why:* no gate compared SimX with the RTL above 64 registers.
- **Descriptor-mode depth compare (`VX_CFG_TEX_DESC_CMP_ENABLE`, default on).** A `vx_tex_cmp` may name the warp's descriptor;
  the compare function rides in three free texstate filter bits. No added state.
  *Why:* shadow samples of any shader stage stay on the TEX unit (texbench `o_cmp`); ≈0 LUT (Beacon tex).
- **`VORTEX_PROFILING=all` (`blackbox.sh --perf=all`).** One run reports every MPM class the device has, core first.
  *Why:* Each class needed its own run; every class counts during the run, so one read-out suffices.
- **[Cluster TLB lookup ports](docs/designs/virtual_memory_subsystem.md#5-the-cluster-tlb--vx_tlb_l2) (`VX_CFG_L2_TLB_NUM_PORTS`,
  1; rtx5080: 4, with uTLB 16 and 2 MB set entries).** *Why:* one lookup a clock capped random texture fetch at 16 SMs;
  4096² random fetch 7.9× → 2.55× of the RTX 5080 (SimX, 2026-12-26), +7.2K LUT per cluster TLB (Beacon `vm`).
- **[2 MB entries in the cluster TLB set array](docs/designs/virtual_memory_subsystem.md#5-the-cluster-tlb--vx_tlb_l2)
  (`VX_CFG_L2_TLB_MEGA_IN_SET`, off).** *Why:* Past the 8-entry superpage array every 2 MB miss walked. A 4096² random
  texture fetch at 16 SMs (rtx5080, SimX, 2026-12-25) ran 19.7× faster, for +1.0K LUT (Beacon `vm`).
- **[Register count check at kernel load](docs/designs/register_windows.md#26-loading-a-kernel-on-a-device-with-fewer-registers)
  (`VX_CAPS_NUM_RV_REGS`, `VX_ERR_KERNEL_REGS`).** `ld.lld` counts the linked code's registers into `.note.vortex`, `vxbin.py`
  keeps it, the runtime refuses a kernel naming more than the device has. *Why:* Such a kernel aliased registers silently.
- **[FP register model check at kernel load](docs/designs/floating_point_unit.md) (`VX_ERR_KERNEL_ISA`).** `vxbin.py`
  records Zfinx, F/D or no FP from `Tag_RISCV_arch` in the `VXLAYOUT` flags; the runtime refuses an image of the other
  model than the device's. *Why:* the two share encodings, so a Zfinx image on an F/D bitstream computed wrong results.
- **[Warp occupancy](docs/designs/register_file.md) (`VX_CFG_GPR_ROWS`, `VX_DCR_KMU_NUM_REGS`, `VX_CSR_RESIDENT_WARPS`).**
  A smaller file keeps resident the warps whose registers fit at the kernel's count; `VX_ERR_OUT_OF_RESOURCES`, occupancy APIs.
  *Why:* Occupancy follows registers per thread, as on a GPU: `h100`/`a100` hold 8 to 64 warps in the parts' 64K registers.
- **Register-file caps (`VX_CAPS_REG_FILE_ROWS`, `VX_CAPS_REG_FILE_PARTS`, `VX_CAPS_REG_FILE_ALIGN`; `GPU_RF_CAPS` 0x038).**
  Rows per partition, partitions per core and the allocation unit: a set takes whole rows of every bank, `max(4, banks)`.
  *Why:* The runtime sizes occupancy as the dispatcher does; 8-bank files (`h200s`, 256 registers, 512 rows) elaborate again.
- **SimX register hazard check (debug builds).** A debug SimX aborts when an instruction issues while a register it names
  has a write in flight; release builds skip it, with no knob. *Why:* A check on the sectored scoreboard and the register-group
  paths; no RTL.
- **[U55C image gate](docs/synthesis_analysis.md#direct-mode-image-gate) (`ci/fpga_image_gate.py`).** Builds the `u55c` profile at
  300 MHz without frequency scaling, runs its workloads on the card and bands their cycles; weekly in `fpga_gate.yml`.
  *Why:* Gate the image the card ships, not only its components.
- **[Scoped barrier drain](docs/designs/barrier_unit.md#waiting-for-requests-or-responses) (`VX_CFG_BAR_DRAIN_SCOPE`, off).**
  *Why:* A load miss in one workgroup can delay a barrier in another. Allowing unrelated reads to finish later
  reduced RV32 RTL cycles by 12.7% in `bar_vis -m3 -w4` with concurrent reads.
- **[H200 memory profiles](docs/simulation.md).** `h200s` exercises a single stack and `h200g2` connects two groups
  to dedicated L2 slices.
  *Why:* Test concurrent copies and shared-memory traffic at two channel counts.
- **H200 builds in the logic gate (`gpu_h200s`, `gpu_h200g2`, opt-in).** h200s at one SM on the AFU top, h200g2 at four SMs
  on the Vortex top, which keeps slice binding. *Why:* the H200 memory system had no depth or area gate.
- **Full-width H200 networks in the logic gate (`llc_h200g2`, `noc_h200g2`, new `noc` DUT).** `VX_llc_top` binds slices as
  `VX_cluster` does. *Why:* the four-SM build narrows the L2 bypass crossbars and the group switch's delivery counters.
- **H200 memory mechanisms in `sim_variants` (`lmem-rows`, `dxa-ports-noc`).** *Why:* no SimX/RTL cycle gate covered the
  LMEM row engines, DXA ports with row packing, SM groups or slice binding.
- **Per-block LMEM stores (`VX_CFG_LMEM_WR_ROW_ENABLE`).** *Why:* stores to disjoint banks can issue together.
  Independent stores matched multi-request mode at 22.6% fewer RTL cycles than the default.
  See [LMEM](docs/designs/lsu_pipeline_design.md#per-block-row-engines).
- **Concurrent LMEM loads (`VX_CFG_LMEM_RD_ROW_ENABLE`).** *Why:* loads need only the banks they access.
  Independent loads matched multi-request mode at 22.7% fewer RTL cycles than with store-only
  [row engines](docs/designs/lsu_pipeline_design.md#per-block-row-engines).
- **LMEM byte merging (`VX_CFG_LMEM_STORE_MERGE_UNIT`).** *Why:* lanes writing separate bytes of one word can share a pass.
  RV32 byte stores took 82.2% fewer RTL cycles with 1-byte units than with 4-byte units.
  See [LMEM](docs/designs/lsu_pipeline_design.md#per-block-row-engines).
- **Grouped L2 links (`VX_CFG_NOC_GROUP_SIZE`, `VX_CFG_NOC_UPLINK_PORTS`).** Sockets share a fixed number of links.
  *Why:* Add sockets without requiring another L2 input for every socket port.
- **[Dedicated L2 channels](docs/designs/cache_subsystem.md#13-grouped-uplinks-and-bound-l2-slices)
  (`VX_CFG_L2_SLICE_BIND`, `VX_CFG_L2_SLICE_GRANULE`).**
  *Why:* Let slices send misses to independent memory channels in parallel.
- **DXA worker selection (`VX_CFG_DXA_PREFER_IDLE`).**
  *Why:* Start a copy on an idle worker instead of queuing it behind a running transfer.
- **DXA read ports (`VX_CFG_DXA_MEM_PORTS`).**
  *Why:* Let separate groups of workers issue global reads concurrently.
- **[DXA row packing](docs/designs/dxa_async_copy_multicast.md#3-rtl-module-inventory) (`VX_CFG_DXA_LMEM_ROW`).**
  *Why:* Use otherwise idle banks in a wide shared-memory write for another worker's data.
- **Data cache channels (`VX_CFG_DCACHE_CHANNELS`).**
  *Why:* Let disjoint lane groups access separate words together without narrowing the cache word.
- **Lazy fill arbitration (`VX_CFG_CACHE_LAZY_FAIR`).**
  *Why:* Prevent a stream of memory responses from starving queued data-less fills.
- **HBM3E timing (`VX_CFG_PLATFORM_MEMORY_TYPE=HBM3E`).**
  *Why:* Model individual channels and four-clock bursts while preserving the paired channels of existing HBM3 profiles.
- **[DRAM scheduling and mapping](docs/simulation.md#configuring-the-dram-model).** Configure
  `VX_CFG_PLATFORM_MEMORY_BANK_GROUPS`, `VX_CFG_PLATFORM_MEMORY_SCHED_WINDOW` and `VX_CFG_PLATFORM_MEMORY_INTERLEAVE_SIZE`.
  *Why:* Control how many banks the scheduler can use and how consecutive addresses spread across channels.

- **[UMMA and tensor memory](docs/designs/tensor_memory.md).** `vx_umma.h` exposes `tc.mma`, `tc.cp` and `tc.commit`
  in `vortex::umma`, descriptor helpers in `vortex::tensor` and storage operations in `vortex::tmem`.
  *Why:* One thread can issue work across all tensor blocks and keep partial sums in TMEM between K steps.
- **Launch budgets.** Chain `vx_launch_tmem_t` (`VX_STRUCT_TYPE_LAUNCH_TMEM`) with `tmem_cols`.
  Query `VX_CAPS_TMEM_COLS` and `VX_CAPS_TCU_BLOCKS`.
  *Why:* Check that all CTAs in a cluster fit before launch without changing the layout of `vx_launch_info_t`.
- **[UMMA controls](docs/designs/tensor_memory.md).** `VX_CFG_TCU_TMEM_COLS` sizes TMEM. `VX_CFG_TCU_WMMA_ENABLE` keeps
  warp MMA available. *Why:* Size the accumulator and choose which instructions share the core. TCU counters report
  operand waits, busy and idle cycles, other work and TMEM transfers.
- **Operand reads.** `VX_CFG_TCU_UMMA_B_AHEAD` prefetches B. `VX_CFG_TCU_UMMA_A_BANKROW` combines A reads.
  *Why:* Reduce operand waits. In the [RV32 measurement](https://github.com/vortexgpgpu/vortex/issues/823) (8 threads,
  issue width 4, 64×64×256 GEMM), B ahead by two cut RTL cycles by 4%. Combining A reads alone increased them by 0.96%.
- **UMMA reads swizzled shared memory (`VX_CFG_TCU_SWIZZLE_ENABLE`).** `tensor::smem_desc(offset, stride, true)` marks a dense
  A or B that the DXA wrote swizzled; `tc.mma` gathers its rows. *Why:* A_BANKROW's A-read savings for +0.8% cells, not +9.1%
  (ASIC, RV32 core, 16 banks), and +0.20% with the DXA's writes, not +1.8%, on `h200s`; a 512³ GEMM ran 1.26× faster (RTL).

- **`SIM_TOOL=fsim`: rtlsim, xrtsim, avedsim and opaesim on Foldsim's fsim engine; CI's RTL cases run on it.** Same harness
  and RTL (`blackbox.sh --sim_tool=fsim`), identical instructions and cycles. Verilator stays the default and the engine of
  traces, waveforms, SAIF and scope (`ci/testcase.py engines`); the Foldsim prebuilt carries fsim. See docs/simulation.md.
- **Every hardware profile builds in CI (`profiles`).** One SimX case per `profiles/*.json` runs vecadd and sgemm on one SM, when
  a diff touches `profiles/`, `VX_config.toml` or `sim/simx/` (`trigger: profile`); lint requires a case for each profile. See
  [CI design](docs/designs/continuous_integration.md) §3.6.
- **LMEM bank-sharing counters.** `--perf=16` also prints a `dxa-lmem` line (MPM CSRs 0xB0D-0xB12, RTL and SimX, summed over
  the cores): the bank rows the LSU passes, DXA row writes and TCU row reads got, and the cycles each lost to another. See
  [DXA doc](docs/designs/dxa_async_copy_multicast.md) §2.
- **WGMMA shared-memory swizzle with gather reads (`VX_CFG_TCU_SWIZZLE_ENABLE`, on in `h100`/`fullgpu64`).** Descriptor bit 0
  marks a swizzled operand; the DXA writes it (`dxa::Swizzle::Wgmma`). *Why:* `sgemmx_tcu_wg` 512^3 (h100, SimX) -24.6% on 1 core,
  -16.1% on 16. See [tensor_core_wgmma_engine.md](docs/designs/tensor_core_wgmma_engine.md) §2.4.
- **DXA occupancy counters.** `--perf=16` also prints `active`, `port_stalls`, `drain_stalls` and `outstanding` (MPM CSRs
  0xB09-0xB0C, RTL and SimX), summed over the DXA workers per cycle: how busy the engine is and whether memory
  back-pressure or the LMEM writer holds it. See [DXA doc](docs/designs/dxa_async_copy_multicast.md) §2.
- **`dxa_copy` is the DXA bandwidth benchmark.** By default one-warp CTAs stream row-major tiles through shared-memory buffers,
  check a few words of every tile, and print `DXA-BENCH:` bytes per cycle, DXA busy fraction and L2 hit rate; `-r` keeps the
  array L2-resident, `-1` keeps one tile per CTA. Every mode now checks the copied data. See `dxa_copy -h`.
- **arrive.expect_tx in one instruction (`VX_CFG_BAR_ARRIVE_TX_ENABLE`, off; DXA).** `vx_barrier_arrive_expect_tx` (two
  instructions without the knob) adds a barrier's transactions and arrives. *Why:* -1.56% on a two-stage ring SGEMM, -0.2% on
  `sgemmx_tcu_wg` (rtlsim, 2026-12-18); +4 LUTs, +8 FFs, same depth. See [DXA doc](docs/designs/dxa_async_copy_multicast.md) §4.
- **Asynchronous WGMMA (`VX_CFG_TCU_TYPE_WGMMA`).** A WGMMA holds only the slice's TCU; `WG_COMMIT` arrives once its WGMMAs
  have read their operands; `rs2[4]` is reserved. *Why:* -9.2% / -10.2% cycles vs FU-locked issue (SimX, 2026-12-17); +≤628 LUT
  on WGMMA builds that lacked the old knob. See [tensor_core_wgmma_engine.md](docs/designs/tensor_core_wgmma_engine.md) §4.13.
- **Local-memory multi-request (`VX_CFG_LMEM_MULTI_REQ_ENABLE`, off by default; on in the `a100` and `h100` profiles).**
  Two LSU blocks' requests share the engine's passes; an atomic goes alone. *Why:* -6.4% / -4.1% cycles over 15 LMEM workloads
  (`h100`, 1 / 16 cores, SimX, 2026-12-19) for +46% LMEM LUTs (Beacon). See [lsu_pipeline_design.md](docs/designs/lsu_pipeline_design.md#52-local-path) §5.2.
- **Local-memory store merging (`VX_CFG_LMEM_STORE_MERGE_ENABLE`, off by default; on in the `a100` and `h100` profiles).**
  At XLEN 64, store lanes writing the two halves of one 8-byte bank word share its access. *Why:* sgemm2 -n128, 531,159 ->
  469,364 cycles (`h100`, 1 core, SimX, 2026-12-17) for +1.4% LMEM LUTs (Beacon). See [lsu_pipeline_design.md](docs/designs/lsu_pipeline_design.md#52-local-path) §5.2.
- **Fast math on the TFU.** With `VX_CFG_EXT_TFU_ENABLE`, the Vortex kernel makefiles add `xvortextfu`: `-ffast-math` lowers
  f32 exp/log/sin/cos/tanh to the TFU, `-mrecip` also `/`, `1/sqrtf`. *Why:* `expf` 6,327,678 -> 125,082 cycles per 4096 points;
  divide stays `fdiv.s`, 109,096 vs 155,616 on rcp (SimX, 2026-12-17). See [FPU doc](docs/designs/floating_point_unit.md) §2.3.
- **DXA transfer contexts (`VX_CFG_DXA_CONTEXTS`, default 2).** A DXA worker fetches the next transfers while earlier ones
  drain. *Why:* against 1 context, wg-dxa-kmajor 72,127 -> 62,785 cycles (-13.0%), wgmma-sp-dxa -3.9%, mcast-nt16 -3.0%, no
  dxa perf_gate case slower (rtlsim, 2026-12-18), for +1% DXA FFs; [§4.1](docs/designs/dxa_async_copy_multicast.md).
- **TFU rate in the ISA caps (`VX_ISA_TFU_RCP_FAST`, `VX_ISA_TFU_RSQRT_FAST`).** Set where TFU rcp / rsqrt keep pace with
  the FP divider / square root. *Why:* tells drivers when fast-math divide and 1/sqrt may move to the TFU at no throughput
  cost. See [floating_point_unit.md](docs/designs/floating_point_unit.md) §2.3.
- **FPU conformance in the ISA caps (`VX_ISA_FPU_FTZ`, `VX_ISA_FPU_RNE_ONLY`).** An FPGA DSP build reports that it
  flushes subnormals and rounds to nearest only. *Why:* lets OpenCL drivers stop over-reporting the fp config. See
  [floating_point_unit.md](docs/designs/floating_point_unit.md) §3.4.
- **LNSF4 tensor format (`VX_CFG_TCU_LNSF4_ENABLE`, `VX_CFG_TCU_LNSF4_ANTILOG_BITS`).** NVFP4's E2M1 blocks with an LNS8
  (Q4.3 log2) scale and an antilog table. *Why:* the scale product becomes an add, −106 LUTs per FEDP against NVFP4 (Beacon).
  See [tensor_core_fused_dot_product_unit.md](docs/designs/tensor_core_fused_dot_product_unit.md) §4.3.
- **Fixed-function geometry front end (`VX_CFG_EXT_GEOM_ENABLE`, off by default).** Primitive assembly, clipping, culling and
  triangle setup run in hardware in front of RASTER instead of in shader code. *Why:* 3.3x fewer cycles on 20 geometry tests,
  6.3x on bigdraw (SimX, 2026-11-20). See [geometry_pipeline_architecture.md](docs/designs/geometry_pipeline_architecture.md).
- **Texture formats and descriptors (`VX_CFG_EXT_TEX_FMT_ENABLE`, `VX_CFG_TEX_FMT_BPTC_ENABLE`).** TEX decodes 8-bit, packed
  16-bit, sRGB and BC1-7 texels and reads Vulkan image descriptors, with cube, array and 3D images, LOD and anisotropic filtering.
  *Why:* no texel decode in shader code. See [texture_sampler_architecture.md](docs/designs/texture_sampler_architecture.md).
- **Output merger for Vulkan (`VX_CFG_EXT_OM_ENABLE`, `VX_CFG_EXT_OM_SRGB_ENABLE`).** Depth, stencil, blending including sRGB,
  logic ops, multiple render targets and MSAA resolve in hardware.
  See [output_merger_architecture.md](docs/designs/output_merger_architecture.md).
- **Vulkan ray queries and ray-tracing pipelines on the RTU (`VX_CFG_EXT_RTU_ENABLE`).** A 4-wide compressed BVH walker
  (`VX_CFG_RTU_BVH_WIDTH`, default 4) with TLAS instances, any-hit and procedural geometry.
  See [ray_tracing_architecture.md](docs/designs/ray_tracing_architecture.md).
- **Vulkan through `vortexpipe` (Mesa v3.0.4).** Mesh, task and tessellation shaders, transform feedback, multiview, sparse
  resources and indirect draws, on the graphics units above.
  See [vortexpipe_architecture.md](docs/designs/vortexpipe_architecture.md).
- **`vx_buffer_import`.** Wraps host memory as a device buffer, for drivers that import client memory (Mesa).
  See [vortex_runtime_api.md](docs/designs/vortex_runtime_api.md).
- **Graphics CI.** The `graphics`, `graphics_parity`, `raytracing`, `vulkan` and `vulkan_long` categories, 12 graphics and
  ray-tracing `perf_gate` baselines, and the TEX, RASTER, OM, GEOM and RTU entries of `logic_gate`, `fpga_gate` and `asic_gate`.
- **Clock gating for idle power on ASIC flows (`VX_CFG_CLOCK_GATING_ENABLE`, off by default).** Each core and cache is gated by
  its parent, opens on its busy or a port valid and closes after 16 quiet cycles; the FPU sub-cores and TCU FEDP get pipeline
  gates. FPGA and Synopsys flows refuse the knob. See [hardware_library.md](docs/hardware_library.md#vx_idle_clockgate).
- **Wide FP loads as one LSU instruction at every XLEN (`VX_CFG_EXT_LDST_WIDE_ENABLE`; on in the NVIDIA and AMD profiles).**
  `vx_flw.d/.q` is one LSU instruction (as `LDS.64/.128`), read in XLEN-bit slots over several passes; no datapath is widened.
  Each slot needs XLEN alignment. See [mlp_optimizations.md](docs/designs/mlp_optimizations.md#wide-loads-and-stores).
- **AMD Kria KV260 platform (`--driver=kria`).** Vortex runs as a graphics GPU on the Zynq UltraScale+ K26 SOM and drives the
  board's HDMI/DisplayPort output. The Kria AFU top ([hw/rtl/afu/kria/](hw/rtl/afu/kria/)) puts every master on a PS port (two
  memory banks on HP0/HP1, scanout on HP2, the CP's host master on HPC0) and feeds the PS DisplayPort controller's
  live-video input. The `kv260` card descriptor and a `kria` flow in `gen_platform.py` give the Vivado block-design flow
  ([hw/syn/xilinx/kria/](hw/syn/xilinx/kria/)) and kriasim the same CONFIGS; the flow packages a Kria app
  (`.bit.bin`, device-tree overlay, `shell.json`) for `xmutil loadapp`. Device addresses are IOVAs translated by the PS SMMU:
  the runtime HAL gains optional `dev_mem_map`/`dev_mem_unmap` callbacks, called on every allocation, reservation and free and
  for the IO and stack windows, and the `vortex-kria.ko` driver ([sw/driver/kria/](sw/driver/kria/)) backs them in an IOMMU
  domain. `libvortex-kria.so` runs the same code in kriasim ([sim/kriasim/](sim/kriasim/): the whole Kria AFU in Verilator,
  one shared memory, a video sink) and on the board. See [docs/designs/kria_port.md](docs/designs/kria_port.md) and
  [docs/kria_setup.md](docs/kria_setup.md).
  The kernel driver is the KMS CRTC of the board's DisplayPort output: it scans out kernel framebuffers (mapped at IOVAs in
  [5 GiB, 6 GiB)) through the display register window, takes the vblank interrupt and maps DRM async page flips onto
  immediate flips, so the console runs on the engine. Three
  images close timing at 200 MHz: `tcu` (sgemm on the tensor core), `gfx` (RASTER + OM, texturing in software) and `gfxtex`
  (RASTER + OM + TEX with one SFU lane). The demos use the native C++ API only.
  *Limits:* not yet run on a board. The stock Kria kernel has no SMMUv2 driver, so `arm-smmu.ko` is built out of tree. The RTU
  does not fit the K26 and is out of the port's scope; so is Mesa.
- **Display engine (`VX_CFG_DISPLAY_ENABLE`, default off).** A scanout CRTC with one primary plane beside the CP
  ([hw/rtl/display/](hw/rtl/display/)), programmed through DCRs `0x300`-`0x315` (`VX_types.toml [dcr_disp]`) or the same
  registers in an AXI-Lite window at `0x2000`: DRM-style mode timing, XRGB8888 and RGB565, 48-bit scanout addresses, a flip
  armed by `FB_ADDR0` and latched with the pitch at vblank, a 16-byte vblank record {frame count, base on screen} written to
  memory, a vblank interrupt (`IRQ_MASK`/`IRQ_STATUS`), and a frame CRC and underflow count for testing. Immediate flips
  (`FLIP_CTRL`) take effect at the next line fetched and tear at a line boundary, as Intel's async flips do; vblanks and
  flips are timestamped with the CP's `CP_CYCLE` counter (`VBLANK_CYCLE`, `FLIP_CYCLE`), and the vblank record is 32 bytes
  {frame count, base on screen, vblank cycle, flip cycle}. Line fetch runs on the AFU clock, timing and unpack on the pixel clock,
  across a Gray-pointer FIFO; frames realign by themselves after an underflow or a modeset. The CP reports it in
  `CP_DEV_CAPS[30]`. The runtime adds `VX_CAPS_DISPLAY`, `vx_display_set_mode`, `vx_enqueue_present` (a system-scope flush and
  the flip as one CP batch), `vx_display_get_status` and `vx_display_crc`; simx, rtlsim and gem5 model it with a functional twin
  ([sim/common/display_engine.cpp](sim/common/display_engine.cpp)). New library modules: `VX_cdc_sync`, `VX_async_ram`,
  `VX_async_fifo`. Tested by `hw/unittest/display`, `tests/regression/display` and `gfx_draw3d -d`. *Why:* every real GPU scans out its own
  frames; Beacon puts the engine at 4.5K LUTs and 9 logic levels.
- **Swap chains.** `vx_swapchain_create`/`_get_images`/`_acquire`/`_present`/`_release` (vortex2.h) give an application a
  ring of framebuffers the display engine shows in turn, in FIFO, MAILBOX or IMMEDIATE present mode, and `vx_display_standard_mode` the
  CEA/VESA timing of 640x480, 1280x720 and 1920x1080. Pacing is on the device: acquire and present enqueue `CMD_EVENT_WAIT`s on
  the engine's vblank record, so the host never polls. `gfx_draw3d -d -n <frames>` renders a rotating scene into a swap chain.
  See [docs/designs/vortex_runtime_api.md](docs/designs/vortex_runtime_api.md). *Why:* the presentation model of Vulkan and DXGI.
- **Branch naming types.** Branches are named `<type>/<name>` with one of six types (`feature/`, `fix/`, `perf/`, `refactor/`,
  `ci/`, `docs/`), plus the maintainers' `release/` and `archive/`. See [CONTRIBUTING.md](CONTRIBUTING.md#submitting-changes).
- **Hardware profiles.** `configure --profile=<name>` or `blackbox.sh --profile=<name>` builds a named machine (`tinygpu`,
  `gtx1080`, `v100`, `a100`, `h100`, `rtx5080`); explicit `CONFIGS` win, and the profile's `xlen` sets the build's XLEN.
  See [simulation.md](docs/simulation.md#hardware-profiles).
- **RHEL 9 toolchain (`rhel/9`).** EL9 hosts get native prebuilt bundles (LLVM 20.1.8, Verilator 5.050, Yosys 0.69, OpenSTA)
  instead of `centos/7`'s, whose riscv toolchain no longer links the kernel library; gem5 is not provided.
  See [install_vortex.md](docs/install_vortex.md#rhel-9-rocky--almalinux--centos-stream-9).
- **Per-partition fetch (`VX_CFG_FETCH_WIDTH`, default 1).** The front end splits into slices with their own scheduler, fetch,
  decode and icache port, serving `wid % FETCH_WIDTH`; with FETCH_WIDTH = ISSUE_WIDTH each slice is an NVIDIA-style processing
  block. *Why:* sgemm at 16 warps x 16 threads, ISSUE_WIDTH 4: -31.6% cycles at FETCH_WIDTH 2.
- **Fetch L0 instruction cache (`VX_CFG_ICACHE_L0_ENABLE`, on).** 32 lines per slice in two-way sets, 8-byte beats; one shared
  icache port and bank. *Why:* SimX core kernels -17.6%, rtlsim perf_gate -15.8%, core LUT +0.6% (12-09); two ways: printf
  196k cycles, not 212k-224k (12-11). See [mlp_optimizations.md](docs/designs/mlp_optimizations.md#fetch-l0).
- **Hashed cache bank select (`VX_CFG_{DCACHE,L2}_BANK_HASH`; on for the L2 and dcaches of 4+ banks).** The bank index XORs a
  hash of the line address, so power-of-two strides spread over the banks. *Why:* rtlsim sgemv 512x512 -32.8%, fp16 TCU SGEMM
  -13.8%, WGMMA with DXA -13.5%.
- **Dcache read merge (`VX_CFG_DCACHE_READ_MERGE`, on by default).** Same-word reads from one LSU block's ports in one cycle take
  one bank access, multicast back; split pairs realign. *Why:* rtlsim sgemm -n128 -6.5% (-17.2% with an 8-byte word), vecadd on
  4 LSU blocks -11.3%.
- **Write-allocate without fetch (`VX_CFG_{DCACHE,L2,L3}_LAZY_FETCH`; on for a write-back LLC).** A store miss installs the
  sector with a dirty-byte mask instead of fetching the line; loads merge memory under unwritten bytes and evictions write only
  dirty bytes. *Why:* 1-core vecadd DRAM reads -33%.
- **Command-processor DMA through the shared LLC (`VX_CFG_CP_LLC_CLIENT`, on by default).** With one LLC for every core, CP
  transfers use their own LLC client slot, so host transfers need only an L1 flush. *Why:* rtlsim at 2 clusters + L2 + L3:
  dogfood -30%, multikernel -42.7%.
- **Foldsim: threaded FPGA simulation of Vortex on the Alveo V80.** Identical units are time-multiplexed through one copy,
  cycle-exact, from CIRCT; `--driver=foldsim`; the shell comes with the Foldsim install. *Why:* sgemm n=128 runs 50x SimX in
  138k LUTs (FireSim: 219k). V80 only. See [foldsim.md](docs/designs/foldsim.md).
- **Hashed dcache set index (`VX_CFG_DCACHE_SET_HASH`, on by default).** The set index XORs a fold of the tag, so power-of-two
  strides walk the sets; the L2 and L3 keep raw sets. *Why:* rtlsim sgemv 512x512 -20.1% to -23.9% (hit rate 29% -> 85%),
  perf_gate geomean -1.1%.
- **Logic-depth gate in CI (`logic_gate`).** Beacon ([orcaslab/beacon](https://github.com/orcaslab/beacon);
  `toolchain_install.sh --beacon`) checks every DUT's deepest path and area against baselines in minutes, beside `perf_gate`.
  *Why:* a Fmax regression is named on the change that causes it, not by the nightly FPGA gate.
- **`[[check]]` rules between knob values in `VX_config.toml`.** A configuration that breaks one stops make with its error;
  the first rejects `FPU_TYPE` FPNEW with any `*_PE_RATIO` other than 1. *Why:* FPnew has no serializer, and profiles such
  as `h100` set ratios. See [build_configuration_system.md](docs/designs/build_configuration_system.md) §4.5.

- **TFR rounding (`VX_CFG_TCU_ROUND_MODE`: `RNE` default, or `RTZ`) and window bits (`VX_CFG_TCU_ALIGN_BITS_{TF32,FP16,FP8}`).**
  *Why:* `a100`/`h100` model those parts' numerics; see [the FEDP doc](docs/designs/tensor_core_fused_dot_product_unit.md).
- **Tests for the drivers' TFU use (`tests/opencl/fpmath`, `tests/hip/fpmath`, `tests/vulkan/{transc,trig}`).** They check the
  f32 math of PoCL, chipStar and Mesa against the API's error limits, and the instructions it compiles to. *Why:* a driver that
  drops the TFU, or uses it for exact math, fails. See [floating_point_unit.md](docs/designs/floating_point_unit.md).
- **[Register windows](docs/designs/register_windows.md) (`VX_CFG_NUM_RV_REGS` 64/128/256).** `vx_rwin`, `vx_rpfx`
  name up to 256 registers in 32-bit instructions; 64 by default. Every kernel flow compiles for the count, without a clean.
  *Why:* More state in registers: SimX regression at 64 registers vs master, Σ cycles -15.9% (XLEN 32), -17.6% (XLEN 64).
- **CI: `sweep:` in the test catalog, and `rwin_sweep`.** A case per point of its knobs' cartesian product; `rwin_sweep` runs
  `rp_sortnet` at every register count by 1 to 64 warps (112 runs, weekly). *Why:* each count and warp count built and run
  on both drivers. It covers `rwin-icache-miss` (code larger than the I-cache at 256 registers), now removed.
- **32 registers (`VX_CFG_NUM_RV_REGS=32`), without register windows.** 4-byte fetch, no window state; `vx_rwin`/`vx_rpfx`
  trap as illegal. TCU, wide and matrix loads/stores need 64 or more. *Why:* -583 LUT, -331 FF vs 64 registers (Beacon `core`);
  SimX regression vs master, Σ cycles -2.0% (XLEN 32), -0.3% (XLEN 64); int and FP share registers (`intfp_mix` 2.7x the cycles).

### Changed

- **DXA least-loaded dispatch takes turns among equally loaded workers** (`VX_CFG_DXA_PREFER_IDLE`, RTL and SimX), from
  a pick registered a cycle ahead. It took the lowest index. *Why:* dxa_h200s Beacon 18 -> 16 levels (1057 -> 741 regs
  at 8+), +70 LUT; h200s SimX, warp-resident cycles -3.4 to +6.1% by row, no consistent change.
- **ci.yml writes its caches in one job** (`caches`: the runtimes record, then the three store merges one at a time).
  *Why:* the tail's four jobs each waited up to 43 min for a slot behind other runs' cells on master run 53150673196;
  `complete`, the required check, stays its own 5-minute job.
- **The DXA row arbiter forms each lead's partner and part writers beside its round-robins** (`VX_dxa_lmem_arb.sv`).
  *Why:* the partner search drove the part selects (fanout 587). Beacon at 16 workers: the arbiter's output register
  10 -> 9 levels, 248.8 -> 286 MHz predicted, -3,150 LUT (-1.3%); same order and cycles (`hw-dxa-lmem-arb-eq`).
- **The LSU scheduler's index buffer takes its next slot from registers** (`IBUF_FREE_REG` in `VX_lsu_scheduler.sv`).
  *Why:* the released slot, two LUTRAM lookups behind the D-cache response tag, fed the free-slot encoder: core_simt's
  deepest ASIC path, 37 -> 35 Beacon stages for 70 cells, with the same full timing and rtlsim cycles.
- **A synthesis or Beacon re-record removes the baseline entries of builds the catalog no longer has** (`ci/synth_gate.py`
  `--update-baseline`). *Why:* six Yosys entries (core, top, gfx, gfxvm, tcu, tensor) outlived their builds, which
  nothing gates or re-records, and removing them by hand would edit golden data.
- **The Vivado DUT flow no longer runs `update_compile_order`** (`hw/syn/xilinx/dut/project.tcl`). *Why:* it took 521 s on
  the fullgpu64 `cp` DUT (3 s on the default one) and changed nothing synthesis needs: the same list elaborates with
  or without it, even with an importer listed first (2027-01-01).
- **A run's wall budget (3 h, 7 h, 12 h) counts from its first job's start, not its creation** (`ci/run_deadline.py`).
  *Why:* a master push run waited 31 min behind the previous one and 25 min for a runner, and its cells then ran out of
  the 3 h before their cases began.
- **At XLEN 64 the tensor library packs two fragment words per register** (#1098): WMMA pairs along K or M, WGMMA along M.
  *Why:* half the fragment registers; SimX sim_tensor/sim_parts at XLEN 64: instructions -11 to -36%, sgemm_tcu 2x2 on
  a100/h100/h200s 16 -> 20 resident warps. XLEN 32 images are byte-identical. Needs the packed SimX/RTL and toolchain.
- **An FPGA gate run fails at 12 h, was 7** (`fpga_gate.yml`, `run_deadline.FPGA_BUDGET_MIN`); the ASIC gate and weekly
  runs keep 7 h, every other run 3 h. Provisional: it is set again from the first green image's wall time. *Why:* the
  U55C images build in about 10 h, so a 7 h run always ended in an interrupted build.
- **The FPGA gate is dispatched at 10:00 UTC, Sunday to Friday, and sim_parts on time at 05:00** (`ci/schedules.py`
  `FPGA_GATE`, `SIM_PARTS`; `ci/schedule_dispatch.sh`). *Why:* the host's 03:00 PST cron is 11:00 UTC, and GitHub delivered
  sim_parts at 11:30-14:00; on the shared runner both, and Saturday's long tier, waited past their budgets.
- **A two-pass LMEM request's second pass follows the first at once** (`VX_lmem_engine`, SimX in lockstep); later passes keep
  the two-cycle replay. *Why:* `fullgpu64` RTL, one core: `wmma-fp16` 13,432 -> 12,622 cycles, `wmma-sparse` -15%; the
  multi-request engine's deepest path goes from 9 to 10 levels.
- **[Toolchain v3.0.17](docs/building_toolchain.md#toolchain-v3017) (`TOOLCHAIN_REV`).** LLVM `25ebd4d80ee7`: window registers
  cost as x16-x31 per use, packed XLEN 64 tensor fragments (#1098), compile-time fixes; pocl, Mesa, chipStar, libc rebuilt.
  *Why:* kernels built for 256 registers named every window (fullgpu64 `amo` 256 -> 64 registers, 8 -> 32 resident warps).
- **fullgpu64 and fullgpu32 run kernels at 256 registers per thread** in the 512 rows they had, so occupancy is per kernel
  and the register file does not grow; the u55c_gate card image keeps its 64-register full file.
- **[Replicated units](docs/synthesis_analysis.md#replicated-units) can be synthesized once in the Vivado flows** (`OOC=1`:
  XRT `VX_core`, DUTs `<dut>_OOC`) and read into every instance. *Why:* image B reaches implementation in 34.5 min, not 54.4
  (+0.31 % LUT); opt-in, as the 2-core DUT `vortex` routes 63 ps worse (WNS -0.147 vs -0.084 ns at 300 MHz).
- **The `fold` U55C image is two sockets of 2 cores** (`ci/testcases/fpga_gate.yaml`, `SOCKET_SIZE=2`), still 4 cores and
  a 1 MB, 4-bank L2. *Why:* with one socket the L2 had a single client; now its arbitration between sockets runs on the
  card. Its baseline is recorded fresh from the card.
- **The `flat` U55C image is two sockets of one core, each placed in one SLR** (`u55c_gate` `SOCKET_SIZE` 1;
  `slr_floorplan: true` in `fpga_gate.yaml`). *Why:* the 2-core socket (338k LUT, 78 % of an SLR) was split across
  SLRs by the placer, and routing failed at congestion level 7.
- **[XRT](docs/synthesis_analysis.md#xrt-full-platform-flow) platform IP comes from a per-card cache (`IP_CACHE_DIR`),**
  the kernel synthesizes at 4 threads, and the interface check runs beside v++, which it still fails. *Why:* image B
  reached implementation in 70 min, now 54; the 155 IP runs were the long pole, and the check held packaging 4-6 min.
- **FPGA image builds default to v++ `--report_level 1`** (`VPP_REPORT_LEVEL`, xrt and foldsim flows). *Why:* level 2's
  per-step reports run before each step's checkpoint; Vivado 2024.2 segfaulted in the placed timing summary and lost a
  4 h placement.
- **The nightly legs alternate rtlsim and simx** (20:07 rtlsim-64, 22:07 simx-64, 00:07 rtlsim-32, 02:07 simx-32), and
  `ci/wall_budget.py` plans each leg beside the previous one's tail. *Why:* rtlsim-64's 154 min ran into rtlsim-32.
- **A PR and a push plan their simulators from the diff alone, with no simx/rtlsim floor**
  ([CI §4.1](docs/designs/continuous_integration.md#selection-by-path)): docs run no test cell, software both engines on what
  it reaches, a build file every smoke case. *Why:* a docs-only PR built and ran about 95 sim cases.
- **The ASIC and FPGA gates and every weekly run fail at 7 h of run wall** ([CI §4](docs/designs/continuous_integration.md));
  PR, push, nightly legs keep 3 h. ASIC: 4 shards of 345 min beside a leg's 16 cells. An interrupted image build resumes
  from its last Vivado step, reported against the commit it began. *Why:* core_simt timed out at the 130 min shard cap.
- **The long tier runs Saturdays from 12:00, dispatched on time and longest first,** in a window no leg, ASIC nightly or
  sim_parts run meets (`ci/wall_budget.py`). *Why:* at 14:07 its 7 h met nightly-rtlsim-64, planned at 155 of 160 min.
- **`tmem::lane_coords()` gives a TMEM fragment's lane -> (row, col) map** (`vx_umma.h`); `sgemm_tcu_umma` and
  `flashattention4` use it in place of hand-written maps. *Why:* hand-moved fragments then follow a layout change
  (#1098's XLEN 64 packing) without kernel edits. Instruction counts are unchanged in every CI configuration.
- **The guidelines name the ASIC flow as the one that decides Fmax and area** ([principles](docs/guidelines/principles.md),
  V-TA-1, V-LIB-4, X-EV-4, X-EV-8, review policy); FPGA numbers are secondary. *Why:* the FPGA is a test platform, and a
  second RAM port is free there but not on an ASIC.
- **A scheduled leg GitHub delivers over 60 min late is not dispatched** (`ci/schedules.py` `LEG_DEADLINE_S`). *Why:* the
  02:07 leg arrived at 09:20 and shared the 20 slots with a master run, which waited for them; the next night's leg runs
  the same cases.
- **Regression, dxa, tensor_wg and cache drop 47 runs that kept runs hold** (14 entries removed, 15 narrowed): regression on
  measured SimX and RTL coverage (at 7e34bcd18), the rest as exact duplicates or a sibling's knobs on the same driver and
  XLEN; ordering, coherence, timing and parity cases stay. *Why:* a night saves 2.3 h on rtlsim-64, 2.9 runner-h in all.
- **Graphics drops 40 SimX runs whose SimX coverage other runs hold, and `gfx_raster-7`** (no code reads its tile-size
  knob; `gfx_raster-msaa-1` keeps its build): 8 entries go, 30 narrow; protections as in the coverage entry below
  (measured at 8c3112268). *Why:* a night saves 0.22 runner-h of runs and builds.
- **`rwin_sweep` drops 2 warps on both drivers and 8 warps on SimX** (112 runs to 88): kept warp counts hold each driver's
  lines and branches at both XLENs (measured at 8c3112268). *Why:* those points repeat kept ones; a night saves 0.9 runner-h.
- **Vulkan drops `ff-raster-tex`, `ff-raster-om` and the XLEN-64 legs of four `shader-sparse-vm-*` cases**: kept runs hold
  their SimX and Mesa lines and branches (measured at 8c3112268). *Why:* each repeats a kept pipeline (`swom_draw3d`,
  `stage-notex`, `shader-sparse-vm-image` at XLEN 64); a night saves about 0.06 runner-h.
- **CI runs other than a pull request's start at most 16 test cells at a time** (`ci.yml`, `ci/wall_budget.py`). *Why:* a
  master run or nightly leg held all 20 hosted slots, and pull requests queued behind it. The measured runs keep their wall
  time, because cells start longest first.
- **[RTU geometry-PE FMA depth](docs/designs/ray_tracing_architecture.md) follows the FP32 datapath (`FMA_F32_LATENCY`, at least
  6 + `LATENCY_IMUL` = 9), not `FMA_LATENCY`.** The PEs hold no FP64, so the D extension no longer deepens them (12 → 9 in
  simulation and ASIC, 26 → 16 on Vivado). Without the D extension the depth goes 8 → 9: at 8 the multiply would get fewer
  stages than `LATENCY_IMUL` and build a hand Wallace tree. *Why:* rtx5080 SimX at 16 SMs: −4.8% trace latency; −16.8K LUT,
  −17% ASIC FF. Builds without D pay one cycle per PE operation: XLEN 32 SimX, rt_raycast +2.5%, rt_prune +3.4% cycles.
- **The long tier's Vulkan scenarios run in pieces of at most 1.5 h, on the device without TEX, RASTER and OM only**
  (`vulkan_long`; tess `-c` takes a list). *Why:* each 8.7-10.2 h case failed the tier's 9,600 s case cap, and the
  draws of both tests (no texture; software raster merges in software) run the same on the device without RASTER alone.
- **CI's weekly legs have no run budget** (`ci.yml` input `weekly`, `ci/schedules.py`). Their jobs keep 3 h each, and
  `ci/wall_budget.py` reports them without failing. *Why:* the 3 h rule now covers PR, master and daily runs only.
- **A weekly run has no wall budget; the long tier runs hosted; sim_parts takes a night's share** (`VX_CI_WEEKLY`,
  `long-plan`, `parts-plan`). *Why:* the long tier ran on one self-hosted runner, and sim_parts' night ran up to 15 h
  of jobs in series; jobs stay ≤ 3 h, and daily runs ≤ 3 h too.
- **A simulator build drops the defines only kernels read** (`ci/sim_defines.py`): its stamps, `cfg/<digest>` and the
  planner's build count use one sorted flag set. *Why:* `-DITYPE`-style kernel defines rebuilt identical RTL; `tensor_wg`
  built 71 rtlsim-64 models for 52 configurations, about 0.9 runner-h a night.
- **A CI pull request, and each push cell, run only the cases their diff reaches** (`path_selected`, pytest `--cases`).
  Cases without `touches`, red cells and `sim_gate` suites run whole. *Why:* `touches` went unused; over the last 15
  merges a PR planned 144 runner-h instead of 176, and a push 47 instead of 59.
- **[fpga_gate builds two whole U55C images and runs them on the card](docs/designs/continuous_integration.md#44-fpga_gateyml)**:
  `fold` (fullgpu64, 4 cores, Foldsim, 250 MHz), `flat` (`u55c_gate`, XRT, 300 MHz), dispatched nightly on an RTL change
  or an unfinished build, which the next run resumes; a finished image is rebuilt when its RTL changes. *Why:* a unit
  synthesized out of context says little about a whole GPU closing on the card; Yosys and Beacon measure units.
- **Only a new toolchain forces every CI driver** (`testcase.py`, `ci.yml`). A `TOOLCHAIN_REV` that differs from the
  base's is an indeterminate diff; a cache miss alone rebuilds the cache and plans as usual. *Why:* GitHub evicts the
  cache after 7 idle days, and each eviction escalated a push to every driver though the same release was rebuilt.
- **A push plans each CI cell from that cell's last pass** (`ci/last_green.py`, `matrix --cell-bases`, `lint-plan`).
  A red cell or rtl-lint shard re-runs alone. *Why:* one red cell kept the whole run red, so every push diffed from
  1db350d55 (254 merges back) and planned every driver; a SimX-only push now plans 36 jobs, not 67.
- **Nightly CI legs; the weekly run splits into legs; a PR runs smoke** (`ci_schedule.yml`, `ci/schedules.py`). Each fits
  3 h by `ci/wall_budget.py`; shards hold ≤ 1 h of cases, longest first. *Why:* `nightly` ran weekly, the weekly run took
  13-28 h, and sim_tensor's 1.77 h job bounded every run; now push and PR ≤ 121 min, every leg ≤ 118 min (estimated).
- **R2/R3 PRs are self-reviewed with the `code-review` skill before opening; new CI cases start `nightly`** (X-EV-9).
  `ci/smoke_budget.py` holds the smoke tier to a runner-hour budget per driver; precheck lists cases added to smoke.
  *Why:* review found what the author could have; smoke grew with every case.
- **The gates a change selects pass before its PR opens ([X-EV-10](docs/guidelines/shared/evidence.md)).** `ci/precheck.sh` lists
  them with their commands, and ends NOT RUN until the gate ledger the gate cases write holds a pass for HEAD.
  *Why:* No rule asked for a passing `sim_gate` or `logic_gate` before review; a PR said only "run".
- **Vulkan moves to the nightly tier, with a smoke suite of 44 entries.** It runs each Vulkan path once per driver (70 of 314
  cases; the weekly xrtsim shards stay `long`); no case is removed. *Why:* a push ran 306 of them and a PR all 313; a push
  saves 6.4 runner-h (SimX) to 9.1 (all drivers), a PR 10.2.
- **Graphics, ray tracing and the graphics parity matrix move to the nightly tier, with a smoke suite of 35 entries.** It runs
  each unit and path once per driver (100 of 1032 cases); 20 rtlsim cases that repeated another case's run exactly are removed.
  *Why:* a push ran 1034 of these cases and a PR all 1052; a push saves 3.2 runner-h (SimX) to 7.3 (all drivers), a PR 8.0.
- **CI lints the RTL on a default-branch push only when `lint-scope` asks; `setup-vortex` installs the baseline apt group.**
  *Why:* A push diffs from its last green commit, so the lint it passed ran again; Vulkan packages delayed every job's setup.
- **Regression moves to the nightly tier, with a smoke suite of 54 entries.** It runs each mechanism once per driver (150 of
  430 cases); 2 rtlsim cases that repeated another case's run exactly are removed. *Why:* 428 of the 432 cases were smoke and a
  PR ran all 432; a push saves 2.8 runner-h (SimX) to 6.8 (all drivers), a PR 6.8.
- **No workflow runs more than 3 h.** Job timeouts ≤ 180 min, also summed along `needs`; a late job stops at its
  deadline step (`ci/run_deadline.py`); case timeouts fit their job (`ci/test_workflow_budget.py`). *Why:* the ASIC gate ran
  6-35 h, the FPGA gate hit its 12 h limit daily, the weekly CI 13-28 h.
- **DXA moves to the nightly tier, with a smoke suite of 33 entries.** It runs each DXA path once per driver (108 of 261
  cases); no case is removed. *Why:* all 261 were smoke and a PR ran them all; a push saves 1.6 runner-h (SimX) to 4.1 (all
  drivers), a PR 4.1.
- **`tensor_wg` moves to the nightly tier, with a smoke suite of 40 entries.** It runs each WGMMA and UMMA/TMEM path once per
  driver (103 of 266 cases); no case is removed. *Why:* 139 were smoke and a PR ran all 266; a push saves 1.0 runner-h (SimX)
  to 1.6 (all drivers), a PR 6.6.
- **Graphics and ray tracing drop the case runs whose coverage other runs hold.** 300 of 992 SimX and RTL runs go (39 entries
  removed, 120 narrowed); SimX lines and branch arms, RTL line points, every mode value and value pair stay covered (measured
  at dd4859935). Controls and their twins, smoke, bug-fix and device-software cases stay. *Why:* weekly runs save 1.0 runner-h.
- **The smoke tier holds a representative per unit, driver and XLEN; every other case is nightly.** It replaces the smoke suites
  above: sim_gate, unit tests, short whole-suite runs and a cover of each category, suite, knob and source directory (237 of
  864 entries). *Why:* smoke cost 51.6 runner-h and is now 19.6, held by `ci/smoke_budget.py`.
- **Vulkan drops the runs other runs repeat.** 4 entries go: two ran a suite test's exact command, and two FF/SW mixes
  route as kept ones do (a software rasterizer merges in software). *Why:* 6 case runs a week fewer.
- **[Fixed kernel prologue](docs/designs/kernel_entry_and_dispatch.md#36--prologue) (`VX_CSR_STACK_PTR`, `VX_CSR_TLS_PTR`).**
  One launch prologue (`sp`, `tp` from per-lane CSRs, `satp` from the host); TLS, constructors once per module. Rebuild cached
  kernels: vxbin v2. *Why:* a first-use prologue's count followed warp concurrency; SimX and the RTL now agree on instructions.
- **Round-robin arbiters of up to 8 requests find the next request with OR trees** (`VX_rr_arbiter` `OR_TREE`, now the default
  there); same grants. *Why:* two carry chains put ~8 levels before the grant: issue scoreboard 16 → 10, CP crossbar arbiters
  17 → 12 levels (Beacon `core`, `cp`); the CP completion's shove address is now a register, off the AXI write address.
- **[Zfinx is the only FP model](docs/designs/floating_point_unit.md) (Zdinx at XLEN 64, Zhinxmin).** FP values live in x
  registers; RV64 singles sign-extend; `mstatus.FS` reads 0; kernels and drivers build for ilp32/lp64. *Why:* One register
  file, which windows extend to 256; the f registers' rows become general registers. The F/D ISA tests run on x registers.
- **[`vx_wmma` and `vx_wgmma` name their register groups](docs/designs/tensor_core_wgmma_engine.md#21-instructions).** They
  replace the fixed-register forms (`funct7` 2, `funct3` 0/1, now illegal); the compiler allocates the fragments. *Why:*
  SimX at 64 registers vs master: `sgemm_tcu_wg` -24.7% (XLEN 32) and -25.5% (XLEN 64) cycles; `sgemm_tcu` within 2%.
- **`h100` and `a100` model the 64K-register file** (`VX_CFG_NUM_RV_REGS=256`, `VX_CFG_GPR_ROWS=512`; the `h200` profiles too).
  8, 16, 32 or 64 warps are resident at 256, 128, 64 or 32 registers. *Why:* The parts' occupancy; 1-SM `sgemm` at 64
  registers keeps 32 warps and takes 8% to 16% more cycles, as on the parts.
- **[Sectored scoreboard](docs/designs/register_file.md#37--scoreboard).** At 256 registers a warp tracks writes in flight in
  12 entries of 8 registers; up to 128, busy bits. The table is sized from the register count, with no knob. *Why:* 241 um^2
  per warp against 337 for 256 busy bits (ASAP7), same rtlsim cycles; the bits were about 90% of the 256-register area.
- **Toolchain v3.0.15 (`TOOLCHAIN_REV`).** LLVM with register windows,
  register groups, the register note and an issue-slot scheduling model; frontends for Zfinx. *Why:* SimX geomean cycles vs
  master at 64 registers: -4.6 % (x32) and -3.1 % (x64) on the regression suite, -8.7 % and -5.5 % on OpenCL.
- **MX formats need the DPI or TFR FEDP.** `VX_config.toml` refuses MX with the DSP or FPNEW FEDP, for the RTL and SimX.
  *Why:* those FEDPs take no scale factors; the RTL stopped at elaboration and SimX modelled a build the RTL cannot make.
- **UMMA needs a dense A block to fill whole LMEM bank rows.** `VX_config.toml` refuses, for example, 8 threads without
  FEDP2K on 16 banks. *Why:* `VX_tcu_abuf` stopped such an RTL build at elaboration, while SimX ran it.
- **`WG_COMMIT` counts arrivals up to the local barrier's limit (1 to 2^`BAR_SIZE_W`), on both models.** *Why:* a warp may
  arrive, or commit a group again, in one generation; the count was held to the core's warps.
- **Slice binding and the DRAM model's bank groups and scheduler window are checked at configuration time.** New `[[check]]`
  rules reject what `Vortex.sv`, SimX and the DRAM models reject only at elaboration or start.
  *Why:* A profile or `CONFIGS` they reject stops before a build.
- **`VX_CFG_TCU_FEDP_TYPE=BHF` is removed, with `hw/rtl/tcu/bhf/` and the `third_party/hardfloat` submodule.** Use `TFR`, the
  default, or `FPNEW` for IEEE rounding per operation; a build that asks for `BHF` stops at its configuration with the allowed
  values. *Why:* The backend was unsupported, tested by two bf8 cases only, and the only user of HardFloat.
- **[Ordered early-Z](docs/designs/graphics_hardware_stack.md#3-how-does-it-work) (`OM_EARLYZ_SAFE` = `OWNED`, `OWNED_ORDERED`).**
  Early-Z tests and writes depth in primitive order, per sample under 4x MSAA; with `OWNED_ORDERED` the OM runs no depth test.
  *Why:* the culled set no longer follows memory timing, so SimX and the RTL cull the same fragments; the OM's depth write goes.
- **[FPGA TFR latency by format](docs/designs/tensor_core_fused_dot_product_unit.md#410-fpga-latency-by-format-mix).**
  On Vivado and Quartus `VX_CFG_TCU_LATENCY` follows the enabled formats, 5 to 10; ASIC and simulation are unchanged.
  *Why:* each format mix closes 300 MHz; the every-format `tcu_fedp` entry goes from 244.4 MHz at 6 to 301.3 MHz at 10.
- **[DXA row packing](docs/designs/dxa_async_copy_multicast.md) pairs beats within groups of four workers.**
  *Why:* each worker buffers its writes, so no ready runs from the arbiter back into it: h200s GPU's DXA unit 51 to 16 levels,
  arbiter paths 10. One-SM `dxa_copy -d2`: 37,641 RTL cycles with packing, 46,894 without.
- **XRT kernel profiling is `PROFILE_KERNEL`, no longer `PROFILE`** (`hw/syn/xilinx/xrt`). Set `PROFILE_KERNEL=1` to add it.
  *Why:* `PROFILE` names the hardware profile, so every image of a profile-configured tree was built with kernel profiling.
- **[`rtx5080` graphics units](docs/simulation.md#hardware-profiles) as GB203's.** One sampler and raster engine,
  128 KB 4-way tcache and RTCache with 64 MSHRs, 4 RTU slots (128 rays) per SM. *Why:* The toml built 10 TEX cores
  per SM and 5 raster engines in the RTL against SimX's one (#843), and 8 KB caches against the part's 128 KB L1.
- **[`sim_gate`](docs/designs/continuous_integration.md#33-sim_gate) replaces `perf_gate` and `model_parity`.** Four suites on one
  `fullgpu64` image (XLEN 64); profiles nightly in `sim_parts`; baselines per XLEN in `ci/baselines/sim_gate/`, re-recorded.
  *Why:* One run checks cost and model accuracy on the configuration the advanced features ship in.
- **SimX dispatch and caches with the new options off.** With all issue slots in one batch, a block starts its next instruction
  without waiting for the batch. Bank-to-memory queues hold max(2 x latency, dirty lines) + MREQ, MRSQ sizes the memory-response
  input and CRSQ the bank responses, which register ready. *Why:* Match RTL backpressure in existing configurations.
- **SimX non-cacheable layer (D-cache, L2, L3).** Hits and uncached replies alternate for one grant across all ports. Uncached
  replies take one more cycle and flush replies one fewer; the hit delay moves from the output into the bank crossbar, and
  read-merged replies join the same grant. *Why:* The RTL bypass and the cache share one registered response port.
- **SimX D-cache clients, cache clusters and DXA.** A private multichannel D-cache with read merging gives each channel 2 response
  slots, not 3. Two caches on one memory arbiter add a response cycle. DXA counters are per socket. *Why:* Match RTL registers.
- **SimX one-port DXA and DRAM reset.** A worker that loses the LMEM write port still latches its next drain slot. A launch reset
  runs Ramulator until it drains the requests it accepted. *Why:* Match the RTL worker, and keep no DRAM command across a launch.

- **TCU selectors.** Move backend selection from `VX_CFG_TCU_TYPE` to `VX_CFG_TCU_FEDP_TYPE` (default `TFR`). Use the former
  for the ISA (`WMMA`, the default, `WGMMA` or `UMMA`). Replace `-DVX_CFG_TCU_WGMMA_ENABLE` with `-DVX_CFG_TCU_TYPE_WGMMA`.
  *Why:* Select the ISA independently of the backend. Both WGMMA and UMMA use the same tile buffers.
- **Launch registers.** All builds reserve `VX_DCR_KMU_TMEM_COLS` at `0x024`. The exclusive `VX_DCR_KMU_STATE_END`
  moves from `0x024` to `0x025`. *Why:* The [dispatcher](docs/designs/cta_dispatch_architecture.md) needs each CTA's TMEM
  budget to limit how many CTAs can run together.
- **[Device capabilities](docs/designs/command_processor.md).** `GPU_DEV_CAPS_EXT` reports TMEM columns in bits
  `[22:12]` and TCU blocks in `[29:23]`. *Why:* Checking only reserved bits `[31:30]` in `caps.h` keeps the runtime
  from treating a word with these fields set as absent. Earlier runtimes checked `[31:12]`.
- **UMMA B lookahead is 0 to 3 (`VX_CFG_TCU_UMMA_B_AHEAD`), and both UMMA operand knobs require `VX_CFG_TCU_TYPE=UMMA`.**
  *Why:* Each block ahead adds a B buffer, and two gave the whole gain (umma_ops: 40,337 → 24,209 RTL cycles).
  Other builds accepted and ignored them.

- **Two TCU GEMM tests remain: `sgemm_tcu` (WMMA; `SPARSE`, MX) and `sgemm_tcu_wg` (WGMMA ping-pong; `USE_DXA`, `SPARSE`, MX, `MCAST`).** They replace
  the other ten `sgemm*_tcu*` apps and run their CI cases; wide copies and `vx_ldm`/`vx_stm` on, DXA with expect_tx and swizzle, 128^3 by
  default. Master's UMMA (TMEM) kernels move unchanged to their own app, `sgemm_tcu_umma` (MX inputs: `mx_*`, formerly in `sgemm_tcu_wg_mx`); its cases are `sgemm_tcu_umma*`. *Why:* wide copy -10% cycles (128^3, 8 x 8 threads); `MCAST=2` 50,051 vs 102,052 cycles without it (SimX, 32 warps).
- **One geometry front end per cluster (`VX_geom_core`, SimX `GeomCore`), not one per raster engine.** It feeds every engine
  through a registered record fork. *Why:* K engines ran K identical copies; Beacon at 4 engines: graphics -38% LUT, -26% FF,
  -165 DSP; cycles within 0.7% at 1-4 engines (rtlsim). See [geometry doc](docs/designs/geometry_pipeline_architecture.md) §4.12.
- **DXA reads are tagless; `VX_CFG_DXA_MAX_INFLIGHT` is removed.** A read's tag says where its line lands, so the DXA keeps no
  slot table and bounds no reads in flight. *Why:* h100 `sgemmx_tcu_wg` 128³, 1 core: 69,625 -> 24,320 cycles (SimX); DXA -4%
  LUT, -17% FF (Beacon); wider memory tag, full GPU +0.4% LUT. See [DXA doc](docs/designs/dxa_async_copy_multicast.md) §4.2.
- **A build stops on a `-D` that is a knob without its `VX_CFG_` prefix.** `-DDCACHE_DISABLE` and the like changed nothing,
  so 32 cache, graphics and config2 cases ran with the caches, LMEM or ISA extensions on; `gen_config.py` and `testcase.py
  lint` reject it and the cases use the full names. See [the build doc](docs/designs/build_configuration_system.md) §4.4.
- **A build stops on a `-DVX_CFG_*` that names no knob.** `ci/gen_config.py` rejected only read-only symbols, so a renamed
  or removed knob built the default silently; it now exits with the name (other `-D` flags pass). Fixed the dead flags this
  found in the Xilinx sandbox Makefile and two docs. See [the build doc](docs/designs/build_configuration_system.md) §4.4.
- **Foldsim simulates `Vortex_gpu` (the XRT top) with its command processor.** The Foldsim runtime is a HAL under the common
  runtime core. *Why:* Foldsim runs the device as it ships. Needs toolchain v3.0.12 (memory endpoints that take AXI4 bursts);
  V80 Foldsim refused. See [foldsim.md](docs/designs/foldsim.md).
- **Foldsim parity is checked against xrtsim, cycle-exact.** `XRTSIM_MEM_MODEL=bank` runs each port as Foldsim's memory
  endpoint; legs `[foldsim, xrt]`, tolerance 0 (was rtlsim, 1 %). *Why:* same top, so any gap is a defect; exact at 1 and
  32 ports. A 2.6-5.2 % gap at 2 ports with caches on is untraced. See [foldsim.md](docs/designs/foldsim.md) §5.
- **Toolchain pinned to v3.0.11** (`TOOLCHAIN_REV`): v3.0.10 with the Foldsim 39017b8 bundle (orcaslab/foldsim #4: shell
  `VERSION` 7, AXI4-Lite target control and a host-memory endpoint), which Foldsim on `Vortex_gpu` needs.
- **Toolchain pinned to v3.0.12** (`TOOLCHAIN_REV`): the Foldsim shell's memory endpoints take AXI4 INCR bursts, so the
  command processor's DMA bursts reach them whole, with no splitter in the Foldsim flow.
- **One GPU top, `Vortex_gpu`, under every platform and OPAE.** `VX_afu_wrap` renamed; OPAE runs it on CCI-P with the display
  engine and the hardware command processor. *Why:* one top for every device as it ships. See
  [fpga_afu_shell.md](docs/designs/fpga_afu_shell.md).
- **`VX_mem_from_axi` keeps `MAX_PENDING` transactions in flight** (default 1, cycle-identical to before): bursts become line
  requests, reads return in order through a reorder buffer, B follows the last line. *Why:* OPAE's ports take the CP's bursts
  with 16 in flight, so `Vortex_gpu` stays platform-agnostic. See [hardware_library.md](docs/hardware_library.md).
- **`logic_gate.yaml` states what the gate runs.** A `platforms:` manifest (fpga, asic) replaces the tools' constants, every
  build lists its `platforms`, and the asic half measures these builds, not `asic_gate.yaml`'s; cases plan by `trigger: rtl`.
  *Why:* one file says what runs where. See [continuous_integration.md](docs/designs/continuous_integration.md) §3.5.
- **`logic_gate` builds 17 component DUTs, each at the `fullgpu64` profile.** Gone: `core_ldst`, `top_vortex`, `tensor`, `gfx`,
  `gfxvm`, `cp_dma`, `cp_dma_vm`, `l1-sector`; new: `fpu`, `llc` (a cluster's L2), `kmu`, `cp`. *Why:* one profile defines
  "every feature"; the opt-in `gpu` group measures what joins the units. Component baselines re-recorded on both platforms.
- **Unit-test wrappers fit the `fullgpu64` shape.** `VX_core_top` tags TEX/RTU per core, `VX_dxa_core_top` has one LMEM
  port, `VX_cp_core_top`'s debug taps are simulation-only; new `VX_llc_top` and `VX_kmu_unit_top`. *Why:* the wider
  shape failed elaboration or CIRCT lowering.
- **`VX_vm_top` is the MMU network alone, with the socket unit MMU.** No L1s or L2 (the `cache`/`llc` builds'); the `vm`
  catalog keeps a two-core shape without a profile. *Why:* with its caches, `vm` at `fullgpu64` passed 16 GB.
- **Each `logic_gate` platform plans its own CI shard** (`est_s`, about 80 minutes with the merge-base reference). *Why:*
  both platforms in one cell would pass the 170-minute interrupt.
- **`ram_fold.py` ties interface twins of a type holding a union where no fold drives them.** *Why:* CIRCT keeps an
  undriven net of such a type an LLHD signal, which failed `tcu` on ASIC once its metadata RAM grew to fold size.
- **`fullgpu64`/`fullgpu32`: the LLC is an L2 per cluster (16 MB, 16 banks), no L3.** Four clusters give rtx5080's 64 MB
  and 64 banks. *Why:* L3 stays off in every Vortex configuration; a bank's RAM now fits CIRCT, so the gpu builds drop
  their 32 MB override.
- **WGMMA is asynchronous only (`vx_tensor.h`).** `wgmma_context::wgmma_sync`/`wgmma_async` become `mma_async`; completion
  is `ctx::commit_groups<D>` (`commit_group`, `wait_group<N>`) or `ctx::commit`; `wg_*` helpers lose the prefix. *Why:* the
  Hopper model, one WGMMA path. See [tensor_core_wgmma_engine.md](docs/designs/tensor_core_wgmma_engine.md) §2.6.
- **`VX_CFG_TCU_DSM_ENABLE` renamed `VX_CFG_TCU_ZERO_GATE_ENABLE`.** `VX_tcu_dsm` is `tcu/tfr/VX_tcu_tfr_zero_gate`; a non-TFR
  backend now fails to build. *Why:* DSM reads as distributed shared memory, and the gate is TFR-only, not sparsity. Same RTL.
  See [tensor_core_fused_dot_product_unit.md](docs/designs/tensor_core_fused_dot_product_unit.md) §4.8.
- **`VX_fpu_fpnew` no longer patches cvfpu:** F2F infinity/tininess, div/sqrt NaN-boxing, 0/0 DZ and FP32-only int64
  conversions come from cvfpu as is. *Why:* FPnew is optional (STD is the default); its bugs belong upstream. See
  [floating_point_unit.md](docs/designs/floating_point_unit.md) §5.
- **Narrow platform beats are rejected** (`VX_CFG_PLATFORM_MEMORY_DATA_SIZE` below the last-level sector); rtlsim's split path is
  gone. *Why:* No profile or card uses them, SimX refused them, and only rtlsim kept split beats in order.
- **`fcsr` (`frm`, `fflags`) is documented to belong to the warp slot**, not the CTA or launch: a kernel that changes `frm`
  restores it, one that reads `fflags` clears them first. See `vx_intrinsics.h` and the FPU doc §2.1.
- **Global barrier ids are documented to share the CTA-slot-0 local barrier ids.** `gbarrier(id)` uses the state of `barrier(id)`
  in CTA slot 0, so a kernel uses distinct ids for the two (ids from 1 with `__syncthreads()`). See `vx_barrier.h`.
- **RTU reciprocals (ray `1/dir`, triangle `1/dir[kz]` and `1/det`) run on the TFU's table datapath `VX_fp_rcp`** (8 cycles,
  0.834 ULP); `VX_CFG_RTU_RECIP_DSP_SEED` and `VX_CFG_RTU_FDIV_LATENCY` are removed. *Why:* RTU −6.5% FF, triangle PE
  92→74 cycles (Beacon `rtu`, 2026-12-16). See [floating_point_unit.md](docs/designs/floating_point_unit.md) §7.9.
- **GEOM triangle setup divides on `VX_fp_rcp`** instead of an IEEE divider, so its records can differ from the SIMT front
  end's in the last bits. *Why:* setup 383→369 cycles, FF −4.2%, ASIC cells −0.4%, for +5 DSPs (Beacon `geom`, 2026-12-17).
  See [geometry_pipeline_architecture.md](docs/designs/geometry_pipeline_architecture.md) §3.
- **The raster packer closes a partial fragment warp only when the draw drains**, not after 32 idle cycles. *Why:* the warp
  count, so the instruction count, depended on timing and split SimX from rtlsim; draw3d NT=16 now launches 2 fewer warps,
  −0.3% cycles (rtlsim). See [rasterizer_architecture.md](docs/designs/rasterizer_architecture.md) §3.8.
- **A CTA relaunches into a warp slot its own exited warp freed**, instead of waiting for the next CTA to take it. *Why:* with
  whole-core CTAs at 16 warps per slice, freed slots sat empty: vecadd −24%, sgemm −5% cycles (SimX, 2026-12-11).
  See [cta_dispatch_architecture.md](docs/designs/cta_dispatch_architecture.md) §5.2.
- **`sgemmx` is a pipelined SIMT GEMM tiled per configuration.** A generated main loop (two shared-memory stages, double-
  buffered fragments, quad loads with wide loads) sized from the build's threads, warps and local memory; any M, N, K.
  *Why:* 2.0x fewer cycles at the default config, 2.5x on `a100` (SimX, 256x256x1024, 1 core, 2026-12-11).
- **Profiles model their part's L1/L2 cache geometry (`VX_CFG_L1_SECTOR_SIZE`, `VX_CFG_L2_WORD_SIZE`, new).** NVIDIA profiles
  take 128 B L1 lines of 32 B sectors (Fermi 64 B), every profile a 128 B L2 line on a 64 B bank word; the L1 sector, L2 word
  and memory block are now set apart. *Why:* the parts' geometry (Nsight, GPGPU-Sim); defaults unchanged. See cache_subsystem.md.
- **The Kria display engine is optional (`VX_CFG_DISPLAY_ENABLE`, off by default).** A Kria image without it is compute-only:
  no scanout port, video link or display interrupt, and an overlay that leaves the DisplayPort alone. The `kv260` card now
  declares a video output (`[display] output`) instead of forcing the engine on; graphics images add `-DVX_CFG_DISPLAY_ENABLE`.
  *Why:* the engine and its interconnect cost 2,766 LUTs and 7.5 block RAMs of a compute image (`tx8`, routed).
  See [fpga_setup.md](docs/fpga_setup.md), "Synthesis for AMD Kria".
- **`perf_gate` fingerprints the configuration in effect.** A feature added off, its knobs, a comment or a flag order no longer
  stale all 53 baselines; a changed fingerprint fails only if instructions or cycles move. See
  [continuous_integration.md](docs/designs/continuous_integration.md) §3.4.
- **Descriptor-mode TEX is part of every TEX build** (misa bit 32+22 follows TEX; XLEN 32 and 64, with or without TEX_FMT).
  One texture-state store now holds the DCR stages and the descriptors. *Why:* tex DUT 76,018 -> 71,141 LUTs (Beacon), cycles
  within 0.4 %. See [texture_sampler_architecture.md](docs/designs/texture_sampler_architecture.md).
- **`VX_CFG_RTU_TLAS_ENABLE` removed.** The flat walker (`VX_CFG_RTU_BVH_WIDTH=0`) always walks a TLAS; drop the define from
  `CONFIGS`. The default walker (BVH4) is unchanged.
- **Toolchain pinned to v3.0.4** (`TOOLCHAIN_REV`): LLVM f44a6bb2af4c (wide loads/stores and 64-bit atomics only behind
  `+xvortexldstwide`, `+xvortexamod`), CIRCT, Foldsim, Beacon and SLASH from [orcaslab](https://github.com/orcaslab) `main`, and
  Mesa `vortexpipe` for Vulkan graphics.
- **Shallower TFU datapath: 9 stages.** EX2/SINPI/COSPI range reduction shares one shift in its own stage and the LG2 sum gets its
  own stage; results stay bit-identical, `VX_TFU_LATENCY` 7 -> 9 (SimX reads it). *Why:* the TFU's deepest register 14 -> 11
  levels on a 16-warp, 8-thread core; ASIC `tfu` +349 FF.
- **FPU tag store covers the FMA pipeline.** `VX_CFG_FPU_QUEUE_SIZE` defaults to `VX_CFG_FMA_LATENCY + 2` (10 in simulation
  and ASIC, 14 with D, 18 on Vivado) instead of `2 * SIMD_WIDTH / NUM_FPU_LANES`: a request holds its tag from issue until its
  result commits, `FMA_LATENCY + 2` cycles, so two tags let each FPU block keep only two operations in its 8-16 stage pipeline.
- **Machine-mode trap CSRs.** `mtvec` is one per core, held by the core scheduler and shared by every warp; `mcause` holds the
  4-bit exception codes the core raises; `mtval` reads as zero. `mstatus` (its `MIE`, `MPIE` and `FS` fields), `mepc` and `mcause`
  stay per warp. Per-warp trap state drops from 160 to at most 39 bits at XLEN 32.
- **ALU and FPU dispatch credits past the queue (`VX_CFG_DISPATCH_ALU_CREDITS`, `VX_CFG_DISPATCH_FPU_CREDITS`):** 8 with 8
  or more warps per issue slice. *Why:* at 16 warps, 6.7% fewer cycles on geomean over 18 kernels (madmax -41%, worst
  sgemv +5.3%, rtlsim); ASIC `core` area +0.004%, same clock.
- **The KMU binds a grid's last CTAs late.** The last CTAs, one per warp slot of the device, go only to a core that can start one
  now, not to a busy core's launch queue. *Why:* one waited 1,322 cycles behind a busy core, and timing changes elsewhere swung
  the case several percent (`fp16-mc-nt16` -0.4%). See [cta_dispatch_architecture.md](docs/designs/cta_dispatch_architecture.md).
- **One operand collector per issue slice (`VX_CFG_NUM_OPCS`, default 1),** not one per 4 warps. *Why:* at 64 warps x 32
  threads, 2.1% faster on geomean (worst +0.8%); Beacon `core` LUTs -12.1%, flip-flops -13.3%, block RAM -70%, same depth.
- **V80 image reuse across runs.** SLASH skips writing a design the card already holds (by UUID); `VRT_FORCE_PROGRAM=1`
  overrides. Needs SLASH f23273d5 or later; rebuild runtimes linked against an earlier SLASH.
  See [aved_driver_architecture.md](docs/designs/aved_driver_architecture.md#31-opening-the-device).
- **Beacon is its own project, [orcaslab/beacon](https://github.com/orcaslab/beacon).** Its driver, summary, U55C calibration and
  design doc moved there; Vortex keeps the DUT catalog, baselines and gate, which run the installed `beacon` (`BEACON_PATH`).
  The CIRCT, Foldsim, FireSim and SLASH forks moved to [orcaslab](https://github.com/orcaslab).
- **Toolchain pinned to v3.0.5** (`TOOLCHAIN_REV`): v3.0.4 with the Foldsim 6505fb20e bundle (shell drain-then-reset registers),
  Beacon f28fec7c9 and SLASH 7362fa0d.
- **Toolchain pinned to v3.0.6** (`TOOLCHAIN_REV`): v3.0.5 with the Foldsim ee63782b bundles (ubuntu/focal, rhel/9) in 50 MB
  parts; `foldsim-lift` is the flow's lift.
- **Dcache read-merge pairs realign.** A same-word merge pair whose parts a bank served a cycle apart waits for its partner, so its
  later uniform reads merge again. *Why:* vecadd on 4 LSU blocks -11.3% in rtlsim; SimX/RTL gap over 7 sizes 3.9% -> 1.8%.
- **Foldsim's shell lives in the Foldsim repository** (`FOLDSIM_SHELL`): endpoints, DRAM bank model, register map, in-process host
  and `foldsim-lift` moved out; Vortex keeps the target wrapper, image flow, runtime driver and parity case.
- **Small CI suites share a cell.** A category can be a directory of files run as one cell per driver and XLEN (`isa`, `sw`,
  `integration`, `tensor_sp`); each file stays selectable (`-m tfu`). *Why:* a pull request plans 82 cells instead of 108, a
  push 35 instead of 49.
- **RV64 portability.** Device index math, DXA/OM addresses, pack-load strides, RTU scene/payload pointers and the ray log carry
  full width on RV64 (`size_t`/`uintptr_t`, identical RV32 code); RTU slot reads into FP registers are NaN-boxed.
- **Zero warnings restored.** Every C/C++ build (simulators, runtime, kernel library, tests, OpenCL/HIP/Vulkan apps) is `-Werror`
  and Verilator warnings are fatal again, with the RTL and host code fixed to build clean.
- **DRAM model redesign.** Every simulator models one Ramulator controller per memory bank (HBM2/HBM3/GDDR6 timing from
  data-sheet values, `VX_CFG_PLATFORM_MEMORY_{TYPE,DATA_RATE,LATENCY,QUEUE_SIZE}`); the default machine keeps its idle latency
  and peak.
- **Cache flushes and fences.** Core flushes overlap (one broadcast DCR); every write path carries a flush token; a shared LLC
  answers device-scope (`ACQ|REL`) and `IO` fence tokens without a walk. *Why:* per-launch flush at 4 cores + L2 2,750 -> 180
  cycles; printf 13.6x faster on rtlsim.
- **LMEM DMA arbitration.** DXA writes into shared memory and the TCU's WGMMA operand reads share the local-memory DMA port
  round-robin; DXA's fixed priority starved the TCU. *Why:* rtlsim WGMMA with DXA -10.2%, sparse WGMMA with DXA -11.6%.
- **SimX timing model follows the RTL's structure.** Buffer capacities and registered ready at every pipeline boundary, per-slice
  cache arbiters, flush and fence tokens, and CTA launch with two credits per core; `mcycle` advances only while a core has work.
- **The TFU returns subnormal results instead of zero.** rcp of |x| > 2^126 and ex2 of x in [−150, −126) were flushed to zero;
  they now round at 2^−149 (subnormal inputs still read as zero). Case: `isa:tfu-nt16` (simx, rtlsim).

- **[asic_gate packs its builds into six shards](docs/designs/continuous_integration.md#45-asic_gateyml) by the last report's
  build times.** *Why:* 18 one-build jobs queued behind `max-parallel: 6`; now ≤6 start together, short builds in ~65 min shards.

- **The ASIC gate reports a build that never started as `NOT-RUN`** and re-arms the nightly. *Why:* a run whose 3 h
  budget expired in the hosted queue lost those builds silently or read red; a busy CI day is not an RTL failure.

- **The ASIC gate reports Yosys and OpenSTA peak memory** (`yosys_peak_mb`, `sta_peak_mb`) for every design. *Why:* a
  hosted runner has 16 GB and an over-budget build is killed with no report; the margin is now on every run.

### Removed

- **The local memory's tensor read port (`VX_CFG_LMEM_TCU_RDPORT_ENABLE`, added earlier in this release).** No replacement.
  *Why:* its two-port banks add an estimated 90% to the `h200s` RAM macros. *Cost:* `h200s` UMMA GEMMs take 19% to 25% more
  cycles, WGMMA with A in registers 8.5% to 8.9%; see [LMEM](docs/designs/lsu_pipeline_design.md#52-local-path).
- **Vivado component synthesis (`ci/fpga_gate.py`, the `vivado` platform of `logic_gate.yaml`, its baselines in
  `ci/baselines/synthesis/xilinx`) and the `u55c` profile, replaced by `u55c_gate`.** *Why:* the fpga_gate is the two
  images; the component builds stay measured by `asic_gate` (Yosys) and `logic_gate` (Beacon).
- **The F and D extensions: f registers, FP loads and stores (`FLW` to `FSH`) and FP-integer moves (`FMV.*`).** They raise
  illegal instruction; Zfinx and Zdinx replace them: `LW`/`SW` move FP values. *Why:* One register file for integer and FP
  values, so register windows extend a single file; the F/D ISA tests run on x registers.
- **Double precision at XLEN 32 (`VX_CFG_EXT_D_ENABLE`).** Zdinx keeps a double in one x register, so D needs XLEN 64; a config
  check rejects it at XLEN 32. *Why:* Neither model builds the RV32 register pairs: D at XLEN 32 computed in 32-bit registers.
- **Fetch groups (`VX_CFG_ICACHE_L0_FETCH_GROUP`, added earlier in this release)** and their paths are gone. *Why:* Windows
  fetch an 8-byte word that fuses a window write with the next instruction; group pairs cannot share it; no profile used it.

### Fixed

- **SimX releases a barrier a cycle earlier with several SFU blocks, as the RTL does.** The cycle for the block's request
  register is the warp-control queue's grant; the barrier unit counted it again. *Why:* a warp came back 5 cycles after its
  barrier, the RTL's 4; cases `regression: bar-latency-*`; sim_gate mean gap 0.78 → 0.70 %.
- **SimX: a warp waiting on a DXA transfer leaves its stall three cycles after the last row's LMEM bank write, as in the
  RTL.** *Why:* the completion queue's cycle was counted twice, in LocalMem's release link and in the barrier unit's apply
  lag, so every DXA consumer woke a cycle late. Case `dxa-ooo` (its completion-wake check).
- **SimX: a DXA worker's read takes a freed request-buffer slot the cycle after** (registered ready, as VX_dxa_gmem_req's
  VX_stream_buffer). *Why:* the worker arbiters tick before the workers, so behind a stalled memory a staged transfer
  started, and freed its setup slot, a cycle early. Cases `dxa-ooo` (stalled handover) and `hw-dxa-core-handover` (RTL).
- **The configuration refuses fewer TCU blocks than issue slots** (`VX_CFG_NUM_TCU_BLOCKS == VX_CFG_ISSUE_WIDTH`), which
  VX_tcu_unit and SimX assert. *Why:* the block-count check accepted any divisor, so a Verilator lint of fullgpu64 at one
  block elaborated a TCU LSU tag one bit too wide (WIDTHTRUNC); the RTL assert fires only in a run. Case `ci-gen-config`.
- **gen_sources.sh lists every package after the packages it imports** (`hw/scripts/package_order.py`), and fails on a
  cycle. *Why:* it listed them in directory (hash) order, so an importer came first when the disk's order said so: the RTL
  tree's list put `VX_raster_pkg` before `VX_om_pkg`, and firesim reordered `VX_trace_pkg` by hand. Case `ci-gen-sources`.
- **A push run of an older commit no longer deletes master's toolchain cache** (`ci/cache_store.py prune`): only the head's
  run prunes, and never the toolchain the head's VERSION pins. *Why:* on 12-31 #1137's push run deleted the v3.0.17 entry
  #1141 had just saved, and every cell of that night's simx-64 leg failed at setup.
- **The u55c images pass the module-interface check again** (V-IF-2): the cache cluster widens before its arbiter register,
  VX_mem_wrsp, the TEX core and Vortex_gpu's display DCR split register their requests. *Why:* image B's gen_xo stopped on
  1310 unregistered boundary nets. Case `fpga_gate: interface`.
- **Functional SimX counts an admission-joined write in the write-back bound at the pipe exit the kernel applies**
  (`sim_latency()`). *Why:* `tex_aniso_ff` on rtx5080 at 4 SMs asserted "write-back bound count below zero": the
  one-cycle functional pipe released the write at join+4, before its count at join+10. Timed SimX is unchanged.
- **A waiting LMEM DMA request no longer holds off every LSU pass** (`VX_lmem_unit`, SimX in lockstep): a ready pass goes first,
  at most 4 turns in a row (`PASS_BOUND`). *Why:* tensor refills starved the loads: fullgpu64 RTL `wgmma-fp16` 31,146 -> 26,916,
  WGMMA RS -4.9%; DXA writes now wait, `sgemm2_dxa -n64` +2.6% ([LSU](docs/designs/lsu_pipeline_design.md#52-local-path)).
- **Vulkan placement checks follow the core's CTA size** (`cta_fits` in `tests/vulkan/common.mk`): `hostcoherent`,
  `fallback_mix` and rqmulti `BARRIER` expect their 128- or 1024-wide workgroups on the device when one CTA holds them.
  *Why:* on the rtx5080 profile all three failed their 4x4-core pins (`launches=12/12` vs `9/12`) with correct results.
- **`make clean` removes the SimX runtime's objects** (`sw/runtime/obj`), and CI's build job checks that it leaves no
  `.o`; `dram_sim.o` waits for the Ramulator build. *Why:* a `dram_sim.o` compiled before third_party fetched spdlog held
  the host's fmt, survived `make clean`, and `libsimx.so` failed to link on an undefined `fmt::v9` symbol.
- **The NVIDIA and AMD part profiles hold their part's register-file bytes** (`profiles/`): NUM_RV_REGS=256 (64 on gtx480),
  GPR_ROWS = register bytes per SM / (threads x XLEN/8) / collectors; a100, h100, h200 stay count-matched until #1098. *Why:*
  every warp held a full 64-register set, 2 to 6 times the part's bytes (v100: 2x its register count, 4x its bytes).
- **Beacon ASIC builds `gpu_full32/64` and `gpu_rtx5080` again**: hw/syn/yosys keeps modports (`gen_sources.sh -K`) for
  `YOSYS_HIER=1` and `make estimate` only, and regenerates its copies when that changes. *Why:* since #1132 the beacon recipe
  read modport-qualified copies, on which CIRCT left `llhd.sig` ops (BUILD-FAIL). Nightly `unittest: ci-yosys-gen-sources`.
- **A local `fpga_gate` run builds an uncommitted edit of its images' RTL or configuration** (`ci/fpga_image_gate.py`): the
  images' profile chain and `ci/gen_config.py` count as local edits, and a lone edited file is no longer missed (the status
  line lost its first column). *Why:* the run built HEAD's design from its pinned clone, silently.
- **The SLR floorplan (`USE_SLR_PBLOCKS`) holds whole sockets and the graphics block, and stops the build when it cannot
  apply** (`hw/scripts/xilinx_slr_pblocks.tcl`): LUT ceiling 67 % of the pre-`opt_design` netlist (about 60 % placed), a
  DSP48E2 counted once rather than as its 9 internal primitives, crossing flip-flops in Laguna flops spread over the
  columns, SLLs budgeted, combinational and two-boundary crossings listed. *Why:* the geometry unit had no atom; the
  floorplan stood down and image B failed routing 9 h on, one SLR at 97 % CLB, 4 of 18,993 SLLs registered.
- **A U55C image build that fails with implementation checkpoints resumes from its last Vivado step**, at most twice; a
  third failure moves `prj.runs` to `<tree>.failed.<date>`. Only a finished image's tree is deleted. *Why:* a failed build
  read as done, so the next run rebuilt it from scratch and the one after deleted its 4 h placed checkpoint.
- **A U55C image build that fails after `init_design` resumes from `vpl.impl.opt_design`**, though `init_design` writes no
  checkpoint; the same cap applies. *Why:* a floorplan hook that stopped before placement marked the tree done, and its
  synthesis checkpoints would have been rebuilt.
- **The planner sizes rtlsim shards for the 130-minute cell interrupt** (`SHARD_BUDGET_S` 72 min, was 90 for 170), weighs an
  unmeasured case's sim build, and records a cold run's builds as cold. *Why:* nightly-rtlsim-64's first run lost 3 cells to
  their interrupt: unrecorded cases planned at 120 s with free 10-57 min builds. Runtimes re-recorded from both rtlsim legs.
- **The RTU no longer livelocks when cores share a socket's RTU** (#1089): without the pool each slot group has its own SELECT
  rotation. *Why:* one shared rotation fell into step with the group pick, so walks retrying on a full box collector took every
  turn from its entries' holders; rt_raycast hung at 4 cores a socket on SimX and RTL. Case `raytracing: rt_raycast_mc_s4`.
- **SimX emulates ADD(W), SUB(W), SLL and MUL(W) without signed overflow, word shifts by their low 5 bits, graphics
  fixed-point shifts without shifting negative values, and unit ports without a downcast to an unbuilt class**. New nightly
  case `isa:riscv-1-ubsan` runs riscv-1 on an `-O1` UBSan SimX. *Why:* undefined behaviour makes results optimizer-dependent.
- **`amo`'s contended counters hold a word to 2048 updates** (`tests/regression/amo`). *Why:* an LR/SC or CAS retry loop
  costs a round of every contending hart per update (c² · iters); at 1024 harts and the Makefile's `-n32`,
  `lrsc_counter_aqrl` ran ~330 M cycles and looked hung on SimX (#1081). Both models progress; no CI case changes.
- **The ASIC area estimates charge a RAM for its second port** (`sram_cost.py`, `sram_area.tcl`): 1.9× the single-port RAM, in
  Yosys, Synopsys and Beacon, whose ASIC run now reports `sram_area_um2`; Yosys prices `SIZE` words, not the next power of
  two. *Why:* both kinds had one price, so the `lmem` DUT's tensor read port read as free; it adds 90% to its macros.
- **A Xilinx image keeps the memory bank count its profile sets** (`gen_platform.py`). *Why:* the card's count was
  appended too, and the tools disagreed on which one won. `u55c_gate`, at 2 banks, failed elaboration with 8 AXI ports
  against the GPU's 2.
- **SimX's cycle counter runs until the RTL's busy falls, four cycles after the core drains.** *Why:* the RTL's busy
  sees the last commit through four registers, so every launch counted 4 cycles more on rtlsim than on SimX.
- **rtlsim starts the host only after the caches' post-reset initialization.** *Why:* the first launch waited 6 cycles
  on the caches' tag sweep, which no host sees (default configuration: demo 4,567 → 4,561 on rtlsim); the `fullgpu64`
  sim_gate image starts after the sweep and does not move.
- **SimX's cluster TLB drains a fill one requester a cycle, as `VX_tlb_l2`'s miss station.** The entry stays joinable
  while it drains; each port's response arbiter takes a hit or a drained response into a 2-entry buffer. *Why:* SimX
  answered every requester at the fill and freed the entry: sgemm −0.79 % → +0.22 % from rtlsim, vecadd −2.31 % → −0.97 %.
- **SimX's page-table walker keeps the RTL's walker cycles.** A PTE response, the walker's next state and its result
  are registered as in `VX_ptw`, a freed walker takes a walk a cycle later, one cluster skips the device mux. *Why:* walks
  ran 3 cycles short per level; vm tlb-concurrent −12.69 % → −0.16 % from rtlsim.
- **SimX's L1 MMU drain waits for the lane, as the RTL's `drain_ready`.** A replay pops when the lane's output stage takes
  it, a kill when its 2-entry kill buffer has room; until then the pointer holds, and one token drains a cycle. *Why:* the
  unbounded replay and kill queues freed entries early; sim_gate r256-sgemm −1.61 % → −1.21 % from rtlsim.
- **SimX times a fence's flush-token round at the L1 data cache as the RTL does** (`cache.cpp`). *Why:* SimX started the round
  a cycle before the registered hold, saw the arbiters drain and the banks quiesce early, and answered the forward and the tokens
  early. `cache_port_replay`'s new `fence` pattern now matches the RTL cycle for cycle (#967).
- **The RTL load counters leave out fence tokens** (`VX_lsu_mem_path.sv`, `PERF_ENABLE` only). *Why:* a fence's flush
  token goes out as a read on every lane, so rtlsim counted 32 loads per fence and their round trip in `load_lat`; SimX
  counts neither (#967).
- **SimX's cache request crossbar offers a freed tree-buffer slot one cycle later, as the RTL's stream buffers do**
  (`cache.cpp`). *Why:* SimX refilled a slot the cycle it drained and took core requests a cycle early under bank
  conflicts. `cache_port_replay` now matches the RTL L1 data cache cycle for cycle (#1085).
- **`tests/regression/wsync` no longer fails on code layout** (#1087). *Why:* a cold instruction-cache line between the loads
  and the first CSRR let the loads finish first, so pass 0 saw no drain; an untimed warm-up pass, a per-pass baseline and
  load values hidden until after the WSYNC keep the check on WSYNC alone, whatever the compiler's order or layout.
- **`lmem_access`, `ldst_wide` and `lazy_fetch` run on register files too small for a whole-core block** (#1088). *Why:*
  they stopped with `VX_ERR_OUT_OF_RESOURCES`; they now size the block with `vx_kernel_get_max_block_size` only then and
  print it, and the default runs are unchanged. One `*-regfit` catalog cell each (16 warps, 512 rows).
- **The ASIC gate's late schedule run stops on a night the 04:00 dispatch gated** (`asic_gate.yml`). *Why:* GitHub
  decides the schedule run while the workflow is still armed and creates it 6-8 h later. Every armed night it
  synthesized the same master again on 6 hosted slots, and could disarm a workflow that a later push had re-armed.
- **The fsim stores legs delete their superseded entries again** (`ci.yml` stores, `--tag=`). *Why:* the leg's tag
  `-x86-64-v3-<xlen>-` begins with a dash, so passed as its own word argparse took it for an option. The step failed
  after the save, the stores job went red, and nothing was deleted.
- **A catalog edit that adds no RTL build plans no `rtl-lint` job** (`ci/testcase.py lint_adds_builds`). *Why:* every change to
  `ci/testcases/` planned one lint job per XLEN for the builds new since its base. With none new, each still took a
  runner for about 2.5 min (PR #1033's run: "0 builds new since").
- **A change to a test's own app runs its cases under path-scaling** (`ci/testcase.py own_paths`). *Why:* 408 cases
  declared `touches` without their app or make directory: an edit to `tests/regression/dxa_copy/` alone, say, planned
  none of the 24 cases that build it.
- **The CI planner splits a cell into no more shards than it has pieces** (`ci/testcase.py shard_plan`). *Why:* the
  one vulkan/xrtsim/64 case, over the shard budget, was planned as 2 shards; the second ran nothing.
- **A push plans each cell from its last pass again** (`ci/last_green.py`). It reads the commit's `JOB_NAMES` with
  `git show`. *Why:* `git grep` has no `-x`; it rejected the check, so no run counted and every push ran in full.
- **A CI fsim stores leg deletes only its own XLEN's entries of other tools** (`cache_store.py entries --tag`). *Why:*
  run 52655911876's x64 leg deleted the x32 base before the x32 leg restored it, which saved 355 MB of 2.7 GB.
- **The simulators' own `.vxbin` loader checks the image's FP register model** (simx, rtlsim, gem5 and SST running an
  image without the runtime). *Why:* only the runtime refused a Zfinx image on a no-FP device or an F/D image on a Zfinx
  one; run directly, such an image decoded against the wrong registers.
- **A 64-bit kernel compiled for 32 registers builds with the wide loads** (`KERNEL_MAX_REGS=32`, e.g. on `h100`).
  `vx_intrinsics.h` moves the words with plain loads there; the matrix forms stop the build. *Why:* the pinned `x32`-up
  groups do not exist at 32 registers, so sgemm failed to compile. Code at 64 registers and up is unchanged.
- **A CI plan checks the smoke budget on the committed runtimes** (`ci.yml`, step "Lint the catalog"). *Why:* the
  times a cold-store master run recorded failed `smoke_budget.py` in every plan after it, so no push could run.
- **An L1 line under 8 bytes builds with register windows.** The fetch word is one line at most: with a 4-byte line it
  stays 4 bytes and every window write is consumed alone, as with C. *Why:* the 8-byte fused word gave the L1 icache a
  word wider than its line, and 4-byte-line configs (`mstress-2`, `io_addr-1/2`, `sgemm-5`) failed to build at XLEN 32.
- **The legacy `vx_dev_close` prints the performance report again when `VORTEX_PROFILING` is set**, after the pending
  launch drains, unless the host printed it with `vx_dump_perf` after its last launch completed. *Why:* a host that left
  the report to close, as the 2.x runtime did, printed no `PERF:` line; `runtime-1` checks the report count.
- **A case env's make flags no longer split an RTL build's lint.** `rtl-lint` keys a build without `MAKEFLAGS`, `MFLAGS` and
  `MAKELEVEL`. *Why:* cases with `MAKEFLAGS: -k` linted three `sim/rtlsim` and `sim/xrtsim` builds twice at each XLEN.
- **SimX's L1 MMUs drain the miss station on the RTL's registered schedule.** Drain pick, pointer, entry free and lane
  state lag a cycle, as in `VX_tlb_mshr`. *Why:* hot-page hits parked behind the drain: SimX sgemmx 1.40 % → 0.95 % from
  rtlsim (sim_gate); a 256-register softmax parked 1,878 vs the RTL's 210, 8.3 % → 0.04 %.
- **fsim store limits fit one run's classes: 3 GB (xlen 32), 3.5 GB (xlen 64).** The first merged store needed 2.5 GB and
  3.4 GB; 2.5 GB trimmed 868 MB of 64-bit classes. *Why:* each run rebuilt what the trim dropped; ~0.4 GB more cache.
- **`regression:ldst-wide-order-fullgpu64:rtlsim` lints on the self-hosted runner.** Its lint peaks over 40 GB.
  *Why:* on a 16 GB hosted runner it took `rtl-lint (64, 1/2)` down with it.
- **The stores merge takes an fsim entry whole from one build.** Two builds of one key may number its unit apart.
  *Why:* a `meta.json` from one build beside another's objects broke every RTL cell's link (`undefined symbol: fscpu_*`).
- **`setup-vortex` installs the Vulkan group again.** `make tests` builds `unittest/gfx_tex_fmt`, which needs
  Vulkan's headers. *Why:* without them every build job failed.
- **A grid's last wave binds only to a core that can start it.** Idle ready also needs free warps for the last CTA, and
  the tail is the grid's last wave, not the device's warp slots (RTL and SimX). *Why:* a core whose warps were taken
  kept taking tail CTAs while another idled (a100 4-core: 61,621 -> 48,868 cycles).
- **A closed pull request's CI run is cancelled on the close.** `cancel-closed-pr.yml` joins the run's concurrency group, and
  force-cancels the rest on the close too. *Why:* The sweep ran hours late; merged PRs' queued runs starved master.
- **The change-impact classifier sees flow-style test cases and defaults moves.** It parses each catalog file as YAML
  and compares every case with its file's defaults overlaid. *Why:* `- {id: ...}` cases had no tier or removal detection.
- **A wide load (`vx_flw.d`/`.q`) keeps every word of a thread on the thread's own D-cache channel.** *Why:* its
  words rode other channels' ports, which a same-thread store could pass at a bank, so a store then a wide load of the
  same word read the old value (ldst_wide on one fullgpu64 core, SimX and RTL). A fixed lane map: no logic, no stall.
- **SimX: a write-back cache admits core requests as the RTL does.** A parked chain keeps its fill's writeback reservation, and
  the push bound and the queue's almost-full flag see the RTL's register delays. *Why:* SimX admitted requests the RTL holds:
  demo at 256 registers in a packed file ran 4.6 % fast (24,098 vs 25,260 rtlsim cycles), now 25,257.
- **A CI cell runs only the tiers its run plans, and small cells share a job.** A push no longer runs `full` and
  `nightly` cases. Cells under 30 minutes of one driver and XLEN pack into jobs of up to 90 (`debug+scope+stress`).
  *Why:* the tier filter only chose which cells to plan; a full run drops from 149 to 90 jobs.
- **CI build stores: one fsim class store per XLEN and a shared SimX ccache.** Cells pack what they compiled as
  artifacts; a master-only `stores` job merges, trims (2.5 GB, 1 GB) and saves them. *Why:* ~77 per-cell stores of 480 MB a
  run overflowed the 10 GB cache, so 21 cold fsim builds cost 11.3 runner-h and SimX rebuilt 856 times from empty.
- **CI shards are planned on cold sim builds.** Each case reports its sim build time (junit `build_s`), and
  `record_runtimes.py` records it apart at the most any run took. *Why:* a warm class cache made a run's builds 3x
  faster, so the next plan merged `tensor_wg` rtlsim-64 from 3 shards into 1; it then ran cold and hit the job timeout.
- **Aggregate test targets under `make -j`.** An app with its own `CONFIGS` builds its runtime and kernel library in a
  directory of that configuration, under a lock. *Why:* siblings relinked the shared libraries while one loaded them,
  and could load another configuration's simulator (`regression:isa-1:simx`, `sw:hip-1:simx`, ...).
- **A device open no longer finds the registers of the session before it.** After reset each operand collector zeroes its GPR
  banks, 64 cycles in the default configuration, before it takes an instruction. *Why:* reset does not clear a RAM, so on a
  powered device the next session's kernels could read the last one's registers (`reopen_regs`).
- **rtlsim: closing a device or exiting ends its running launch.** *Why:* A host that gave up on a hung kernel
  (CP poll timeout) and then released its handles or exited hung forever, waiting for the kernel.
- **Devices released after legacy calls.** The legacy default queue no longer holds a reference on its device.
  *Why:* An app that made any `vx_*` legacy call (e.g. `vx_dcr_write` from `dxa.h`) never destroyed its device or SimX model.
- **A SimX MMU lane's client buffer and input stage are two registered 2-entry stages, as in the RTL.** *Why:* one
  4-entry queue returned a freed slot a cycle early, so lanes reached the D-cache more aligned than in the RTL;
  `sim_tensor:wmma-sparse` SimX-RTL gap -5.73% to -1.91%.
- **[Trap CSR reads ahead of a trap](docs/designs/trap_and_exception_foundation.md#32--issue).** A `csrr mcause` or `mepc`
  reads the value from before a younger trap or MRET; without C, misaligned jumps wait too. *Why:* the trap's ALU write
  overtook a read queued in the SFU (`trap_war`), on SimX and rtlsim.
- **SimX: closing a device ends its running launch.** *Why:* A host that released its handles after a hung kernel
  (CP poll timeout) hung forever in `vx_device_release`, waiting for the kernel.
- **SimX DCR cache flush.** As in the RTL, each core's flush injector sends a token into its dcache, which forwards it to
  the L2, L3 and memory; only the caches that forward nothing are walked. *Why:* SimX walked every level on each core's
  read and memory missed the tokens' reads: `cache_ways`, 2 cores: 126 to 154 reads (RTL 154).
- **CI jobs that miss the third_party cache build it.** Only the prepare job still saves it. *Why:* master's matrix jobs
  started six hours after `setup` saved the entry, GitHub had evicted it under the 10 GB budget, and 44 jobs ran on the
  bare checkout: no `softfloat_types.h` for SimX, no cvfpu sources for lint.
- **SimX uncached requests at a cache with one bank per memory port.** The memory arbiter's bypass input holds 2 requests,
  the output buffer `VX_cache_bypass` passes them to. *Why:* SimX gave it the 16-entry bank request FIFO, so OM exports
  queued past the D-cache and the core retired its last stores early; `sim_graphics:om` SimX-RTL gap -4.03% to -1.39%.
- **`VX_CSR_FRAG_MASK` is the sample coverage again; early-Z survivors are `VX_CSR_FRAG_ZMASK` (0xCE5, `vx_frag_zmask()`).**
  *Why:* as bits [7:4] of `FRAG_MASK` they made a covered 4x pixel read 0xff, which vortexpipe takes as its coverage, so
  centroid inputs, `gl_SampleMaskIn` and sample-rate shading went wrong under MSAA (`isa-1-s7`, `isa-1-s11`).
- **SimX state across launches.** As in the RTL, TLBs and walk cache survive a launch, each satp commit flushes them, and
  CTA round-robin carries over. *Why:* SimX flushed them and restarted dispatch at core 0 every launch. `cache_ways`, 2 cores,
  VM: walks 44 to 34 (RTL 34), cycles gap 30% to 0.6%.
- **CI shards and the cache budget.** A sharded cell downloads the runtimes table its plan split on from the run's artifacts,
  not the cache, and only the default branch saves fsim class stores; the `fsim-cache` job keeps the newest store of each
  cell within 4 GB. *Why:* pull requests saved about 200 MB per cell per push, so the repository's caches passed GitHub's
  10 GB budget and an evicted runtimes entry failed all 34 sharded cells of a master run after a 3-hour queue.
- **CI cache poisoning.** `setup-vortex` only restores the toolchain and third_party caches; the prepare job saves each tree
  after it builds. *Why:* a job that missed the third_party cache and built nothing (an asic_gate synth job) saved its unbuilt
  tree under master's key, so every later CI cell restored a third_party without Ramulator's spdlog and failed to build SimX.
- **SimX staged response network in every cache.** Caches without read merging and with more than two ports on a side use it,
  as `VX_cache.sv` builds it, with two-entry stream buffers on its links where the cache has no uncached path (`CORE_OUT_BUF` 3).
  *Why:* only caches with an uncached path did. `sgemm -n32`, 4-port I-cache without read merging, SimX against the RTL:
  one core -1.11% to -0.20% (RV32), -1.21% to -0.01% (RV64); two cores on one I-cache -1.00% to -0.02%, -5.85% to -0.03%.
- **Platform beat rule.** `PLATFORM_MEMORY_DATA_SIZE` must hold a memory block too, so SimX and the RTL refuse the same builds.
- **Mixed interleave on per-port DRAM models.** xrtsim, opaesim and the rtlsim AXI bank model refuse it. *Why:* they ignored it.
- **[An atomic to the I/O window faults](docs/designs/atomic_memory_operations.md).** In both models it traps with a store/AMO
  access fault (`mcause` 7) and performs nothing. *Why:* SimX hung and the RTL dropped it silently (case: `isa:amo-io`).
- **`--merge-configs` turns an off boolean (`-DX=0`) off for `ifdef`:** `X_DISABLE` for an `X_ENABLE` knob, no flag for one
  off by default, a refusal for one on by default or in the profile with no `_DISABLE` form (`VX_CFG_TCU_FEDP2K` under
  `fullgpu64`, `h100`, `h200*`, where a later merge would restore it). *Why:* `logic_gate.py --configs
  -DVX_CFG_TCU_FEDP2K=0` built FEDP2K.
- **A raw off boolean (`-DX=0`, `-DX_DISABLE=0`) is refused** by the flows that resolve CONFIGS without merging them
  (`sim/rtlsim`, direct SimX, the Altera, XRT and OPAE flows, ...). *Why:* `make -C sim/rtlsim
  CONFIGS=-DVX_CFG_EXT_F_ENABLE=0` still built F in the RTL.
- **`PACKAGE_ASSERT` stops the build on a false condition** under Verilator (even with `-Wno-fatal`) and circt-verilog
  (fsim). *Why:* its packed `[-1:0]` range is a legal two-bit type, so the package checks in `VX_gpu_pkg` checked
  nothing under fsim, and Verilator caught one only through a warning.
- **SimX UMMA scalar port.** As in the RTL, the port's response register is shared by the blocks: while one block's core
  has not taken its response, the port serves no block and that block starts no TMEM transfer. *Why:* SimX passed the port
  to another block and let the block's transfers start.
- **SimX stall watchdog.** The barrier unit drives its activity of the cycle on a latency-0 port, as the RTL's `bar_active`.
  *Why:* the scheduler read the unit's last-active cycle across units and counted the cycle before as active too.
- **RTU restore starvation.** While a spilled trace is asked back, its core launches no fresh trace (RTL and SimX).
  *Why:* fresh traces took every freed slot first, so a held CONTINUE stalled its SFU block past the issue watchdog
  (`rt_evict_race -c -t2`, fullgpu64, two slots; new case `rt_evict_race_two_slots_fullgpu64`).
- **SimX RTU walk timing.** As in the RTL: passes after a PE park run once its result wakes the context, a result waits for
  the four-entry commit queue and a node for the 16-entry box collector, the spill walk paces its rows, and each SFU block has its
  own CONTINUE. *Why:* SimX ran every pass before the park, delaying commits under contention. `rt_evict` gap +4.13% to -1.60%.
- **SimX RTU request arbitration.** As in the RTL, each SFU block offers its spill acknowledgement, RESTORE, flush, CONTINUE
  replay, then its op's beat, and the blocks share the request channel round-robin. *Why:* SimX sent every block's side beats
  ahead of any op, in a fixed block order, and left WAITs out of the round-robin. `rt_evict` gap -1.60% to -1.95%.
- **SimX raster scissor width.** The draw and primitive scissor fields keep `VX_RASTER_DIM_BITS` bits, as in `VX_raster_dcr`
  and `VX_raster_mem`. *Why:* SimX kept 16, so a coordinate of 32768 or more clipped differently from the RTL.
- **SimX ALU/FPU dispatch queue.** A full-bandwidth unit's input holds the queue's head, one of its `VX_CFG_DISPATCH_QUEUE_SIZE`
  entries, as in `VX_dispatcher`. *Why:* SimX gave it an extra entry, so ops waiting behind a busy divider queued deeper than in the RTL.
- **SimX L1 MMU lane timing.** Hits and misses are looked up at the port's head after the input stage, and see a TLB install from the
  cycle after its fill, as in `VX_mmu`. *Why:* hits were looked up a cycle early. With the entry above, `sim_gate` SimX-RTL gap:
  mean 1.06% to 1.01%, worst 4.13% to 4.13% (`rt_evict`); `mixfu-div` 3.56% to 0.00%.
- **[OM colour/depth pairing across warps](docs/designs/output_merger_architecture.md#34--ingress).** Keyed by pixel and warp.
  *Why:* Two warps holding one pixel open could pair a depth word with the other's colour (`two open colour records share index`).
- **[No decode stall on an `mstatus` access](docs/designs/trap_and_exception_foundation.md#32--issue).** `XREG_2` orders it
  against a younger trap or MRET, as it orders the other trap CSRs. *Why:* with Zfinx `mstatus` holds only MIE/MPIE, and the
  stall served only that ordering.
- **Regression apps rebuild when only compiler flags change.** An app's config stamp now includes `LLVM_CFLAGS`. *Why:* A changed
  `-mllvm` option, such as the register count, reused a kernel built with the old flags.
- **Resolved data cache shape (`VX_CFG_DCACHE_NUM_REQS`).** The toml derives the request ports SimX and the RTL build.
  *Why:* Resolved as 0, it gave 1 bank and 1 L1 port, so fullgpu64 with 1 core rejected `VX_CFG_DXA_MEM_PORTS=2`.
- **SimX cluster L2 inputs (`VX_CFG_L2_NUM_REQS`, `VX_CFG_L2_BANK_REQS`).** The graphics caches and the walker take their own
  L2 inputs, as in the RTL. *Why:* SimX merged them into socket port 0, so its L2 shape differed;
  `sim_gate` SimX-RTL gap: mean 1.18% to 1.17%, worst 4.66% to 4.13%, with the two entries below.
- **SimX warp-control requests from several SFU blocks.** Each block queues them in a 2-entry buffer; the shared unit grants
  one per cycle, round-robin, as in the RTL. *Why:* contending blocks were never held back.
- **SimX memory-side network with one cache bank per memory port.** Its deeper levels add their latency.
  *Why:* with as many banks as ports the bank arbiter was a wire, so those levels cost nothing.
- **`rtl-lint` of the `sim_gate` images runs self-hosted.** `ci.yml` lints every other build; `sim_parts.yml` lints the images.
  *Why:* Each image's lint takes 25-81 GB, so `rtl-lint (64)` ran out of a hosted runner's 16 GB on every full run.
- **[Barrier ordering at a shared D-cache](docs/designs/barrier_unit.md).**
  *Why:* A load on another port could read an old value while the store was still waiting in the input arbiter.
- **[Barrier ordering past a D-cache port's request stage](docs/designs/barrier_unit.md).**
  *Why:* With more than four ports, a load on another port could read an old value while the store waited in a port's stage.
- **[A barrier without VM waits only for its warp's LSU blocks at a link or a shared D-cache](docs/designs/barrier_unit.md).**
  *Why:* Another workgroup reading without a pause on other blocks held the barrier for as long as it read
  (case: `regression:bar-vis-block-stream`).
- **Regression test selection (`amo`, `dogfood`).** A `-t`/`-x` name the build does not run exits nonzero and lists the tests.
  *Why:* An unknown name was skipped silently; `sim_simt:amo64` asked for `amo64_misaligned`, which exists only at XLEN 32.
- **RVC fetch in `--debug` RTL builds.** The decompressor takes its halfword bit and PC steps from the PC encoding.
  *Why:* A debug build keeps the byte PC, so every upper-halfword instruction was fetched as the lower one (case: `isa:rvc-debug`).
- **FPGA TFR latency below 16 threads.** Vivado and Quartus take the second normalize cycle at every FEDP width: 6, not 5.
  *Why:* The rule gave it from `TC_K` = 4 only; `tcu_fedp` FP16 has 19-20 levels at 5 for 1 to 4 words, 10-11 at 6.
- **DXA tile edges.** Split a cache line at the innermost array bound and fill the remaining elements in RTL and SimX.
  *Why:* A tile wider than the rest of its source row could copy values from the next row.
- **Write-back cache reservations.** Keep a negative request queue limit signed.
  *Why:* A small queue could disable the conservative bound when the cache latency was derived from the configuration.
- **LMEM block arbitration.** The round-robin order moves only when the engine takes a request.
  *Why:* An engine busy for a multiple of the LSU block count starved the other blocks (`sim_simt:amo64` timed out).
- **DXA counters.** The runtime sums the hardware counters across all sockets.
  *Why:* Reading only the first socket undercounted transfers, global reads and local writes on multi-socket RTL runs.
- **Device printf on a full console ring.** The dropped byte is counted with a load, an add and a store.
  *Why:* `amoadd.w` is illegal without the A extension (1,024 harts on 4 cores aborted SimX, trapped RTL) and, with it, uncached
  and never applied, so the host's lost count stayed 0.
- **`rtlsim --debug` memory timing.** A debug build no longer caps each memory port at 32 reads in flight.
  *Why:* The cap made `sgemm_tcu_wg` with DXA run 22,943 cycles in debug instead of the release build's 26,617 (RV32).
- **UMMA barrier arrival counts.** Both counts, `arrive.expect_tx`'s too, hold one `tc.commit` beside every warp.
  *Why:* Four warps and a commit wrapped to one arrival (case: `tensor_wg:async_barrier-umma-arrive-tx`).
- **DRAM reset.** Drain accepted commands without delivering stale responses and report a timeout if the controller stalls.
  *Why:* Ramulator retains queued commands across a simulator reset.
- **LMEM store ordering.** Wait for the warp's outstanding row writes before releasing a barrier.
  *Why:* Another warp could otherwise read a stale value after the barrier.
- **[Barrier and fence ordering in shared local memory](docs/designs/lsu_pipeline_design.md#52-local-path).** With TCU tile reads
  or DXA writes, a barrier or release fence waits for the last bank pass of its LSU block's earlier stores. With more than
  one LSU block, a release fence also waits until its block's local-memory request buffer is empty. *Why:* A WGMMA after a
  barrier read stale operands while a bank-conflicting store was still writing (`sgemm_tcu_wg -s1`), a DXA reload after a
  release fence could be overwritten by such a store's last passes, and another block's read could reach the shared engine
  ahead of a store still in the buffer.
- **Grouped DXA timing.** Charge the socket crossing once in SimX.
  *Why:* A duplicate delay overstated the latency of copies through grouped links.

- **SimX waits for every packet of a split load before it retires the instruction.** With fewer LSU lanes than threads,
  the packet marked last could return first, so a program could end with a load still in flight. Gated as `lsu-tail-1`.
- **The FP8 dot product no longer shifts by a negative amount (`sw/common/fedp.h`).** A zero product could carry the larger
  exponent; it now contributes exactly zero. Gated by the `fedp_f8` unit test, built with `-fsanitize=undefined`.
- **SimX reads WGMMA B from B's tile buffer when A and B share an address.** It told them apart by descriptor base, so B was
  read from A's buffer. Gated as `sgemm_tcu_wg-ab-alias`.
- **DSP and FPNEW tensor cores start with `VX_CFG_TCU_FEDP2K`.** Their latencies count the doubled dot-product width.
  *Why:* One adder level short, they stopped at the latency check at time 0 (8 threads: 42 and 28 cycles for 53 and 35).
- **Tree PLRU fills a free way first and picks real leaves (RTL and SimX).** With a hole in the set, policy 2 could evict a
  live way; a five-way tree mapped a padded leaf into the wrong subtree; and a hit in the same cycle as a victim read used
  stale state. FIFO stays the default. Gated as `cache-plru` (`hw/unittest/cache`) and `parity-chase-l2-plru`.
- **A device reset releases the DRAM reads in flight (SimX).** The DRAM model and the SimX memory model now drop the
  callbacks of reads accepted before the reset and free the data they kept, so nothing from the previous launch stays alive.
  Gated as `simx-memory-reset` and the `dram_sim` unit test.
- **A DXA engine's worker count follows its socket.** `VX_CFG_NUM_DXA_CORES` counted the cluster's cores (2 per one-core
  socket at 16 cores, 17 in `h100`); it is now `max(1, ⌈SOCKET_SIZE/8⌉)` in every profile, and the unread `VX_CFG_DXA_MEM_PORTS`
  is removed. No gated case or synthesis build changes count. See [DXA doc](docs/designs/dxa_async_copy_multicast.md) §3.
- **SimX completes a DXA transfer when its last row reaches the LMEM banks, as the RTL does.** It released the barrier when
  the DXA sent the row (`sgemm_tcu_wg_dxa`, 2 cores: SimX 17,839 cycles, rtlsim 23,870; now 23,937). Gated as
  `model_parity-wgmma-dxa-c2`. See [DXA doc](docs/designs/dxa_async_copy_multicast.md) §5.
- **A SimX MMU lane forwards one request a cycle, as the RTL's.** A hit spent its input-stage cycle in the output register, so
  a lane took two requests every three cycles and DXA reads under VM fell behind (`h100` `sgemm_tcu_wg_dxa`, 1 core: SimX
  28,413, rtlsim 27,917; now 28,097). Gated by `simx-tlb-issue-order`. See [VM doc](docs/designs/virtual_memory_subsystem.md).
- **A SimX cache fill waits only for requests to its own sector.** Chains are per {line, sector}, as in the RTL's MSHR, but a
  fill waited for any request to its line still in the pipe, and so did new requests to the line. Gated by
  `simx-cache-sector-fill-hold`, which fails with the line-wide hold.
- **SimX sends each WGMMA linear-read line on the LMEM port of its part of the bank row.** Under `VX_CFG_TCU_SWIZZLE_ENABLE`
  a port reads only its own banks, but lines went out in order, so a bank row wider than a line (`h100`) stopped SimX on an
  assertion (`sgemm_tcu_wg_dxa`, 1 core, `WGMMA_NRC=32`). Gated as `sgemm_tcu_wg_dxa-swizzle-a-bankrow128`.
- **A barrier waits only on its warp's own LSU blocks (RTL and SimX).** Waiting on every block held its SFU block's queue, so
  at one SFU block per slot (`h100`) `lmem_access`'s LR/SC phase hit the issue watchdog (1 core, `-n16`, `-n4`); now 12,998,636
  and 11,997,273 cycles (SimX). Gated as `lmem-access-amo-sfu4`. See [barrier unit](docs/designs/barrier_unit.md) §2.1.
- **SimX shares the DXA workers' LMEM write port as the RTL does.** With several workers each wrote a row a cycle while
  the core's write queue had room, lowest worker first; `lmem_arb` grants one row a cycle round-robin (`sgemm_tcu_wg_sp_dxa`, 4
  workers: SimX 45,866 cycles, rtlsim 41,862; now 41,622). Gated as `model_parity-wgmma-sp-dxa-w4`.
- **SimX runs VM profiles on `SIMX_MT` threads.** They fell back to one thread: the socket MMUs' L2 TLB links crossed domains
  with a combinational ready. They are boundary outputs now (`SimPortOut::set_boundary()`), credit-gated like the RTL's OUT_BUF=3
  arbiters; MT matches serial. *Why:* fullgpu32 sgemm 256: 47.3 s -> 9.4 s on 12 threads. See [SimObject](docs/simobject.md) §5.
- **SimX drains DXA lines at the RTL's LMEM row rate.** It wrote up to a 64-byte block per cycle where the RTL writes one bank
  row, so SimX overstated DXA bandwidth when the row is narrower than a line (`dxa_copy -d2 -s1 64`, 4 threads: 8,193 cycles,
  rtlsim 13,182; now 13,188). Gated as `perf_gate-copy-bench`. See [DXA doc](docs/designs/dxa_async_copy_multicast.md) §5.
- **WGMMA MX tiles must fit one scale-metadata load.** The load carries 4 scales per thread, so at 4 threads a `WGMMA_NRC=32`
  B tile (32 scales) did not fit: the host packer dropped half and SimX threw `out_of_range`. The host and kernel WGMMA configs
  now reject such a tile at compile time.
- **`psum` checks each group's sum exactly, in the kernel's tree order.** It compared a serial CPU sum with the sum of the
  group sums within 6 ULPs, which some inputs exceed (`h100` at `-n1024`, `a100` and `h100` at `-n4096`, SimX).
- **WGMMA row-major A where an A block is narrower than an LMEM bank row.** The tile buffer stored a row at its packed place,
  not the padded M-block place its output select reads: half of `sgemmx_tcu_wg`'s output was wrong in RTL with 8 threads and a
  128-byte bank row. Rows now land in the padded place.
- **Design Compiler synthesis keeps interface modports, and `VX_tcu_unit_top` measures the WGMMA tile buffers.** Stripped
  modports made every interface port inout (multiply-driven nets, a false 800 ns path); the wrapper's tied-off LMEM tag and
  WGMMA uop fields let DC delete the tile buffers (+111 um2 for WGMMA, now +2,938 um2; ASAP7, 1 GHz, NT=32).
- **CI cases set only knobs `VX_config.toml` defines.** Ten `sgemm2_dxa` cases set the renamed `VX_CFG_NUM_DXA_UNITS=4` and
  built one DXA worker; they now set `VX_CFG_NUM_DXA_CORES=4`. `ci/testcase.py lint` rejects a `-DVX_CFG_*` the toml lacks;
  `isa-6..10` (`vm`) set the dead `VX_CFG_VM_ADDR_MODE=BARE`, so they repeated `isa-1..5`: removed (BARE is not selectable).
- **Multicast clusters that share a core rendezvous on their own barrier.** `vortex::group_barrier` takes a CTA slot (default 0);
  `sgemm_tcu_wg_dxa_mcast` and `cta_cluster` pass their rank-0 slot. On one barrier per core, one group's arrivals released
  another's issuer early: wrong results at four groups of 2 per core. Case: `sgemm_tcu_wg_dxa_mcast-nw32` (`dxa`).
- **`sgemm2_dxa_mcast` caps its multicast group at 32 CTAs.** It made all of a core's warps one group (64 on `h100`), but a
  multicast reaches 32 CTAs: the rest never got B and the kernel hung. Each group a core holds rendezvous on its own barrier
  slot, which the host passes as a mask. Case: `sgemm2_dxa_mcast-nw64` (`dxa`).
- **The near/far triangle clip makes at most 3 subtriangles.** A vertex the near plane cut could round onto the other side of
  the far plane than both ends of its edge: SIMT and SimX setup then wrote past their buffers, GEOM dropped a subtriangle. The
  vertex now takes its edge's side. Cases: `gfx_clip` (`unittest:sw`), `raster_geom_core` (`unittest:hw-raster-geom`).
- **SimX and the RTL check every barrier arrival count.** A local or `tc.commit` count above the RTL's field (`2^BAR_SIZE_W`,
  `2^BAR_LOCAL_W` for `arrive.expect_tx`) and a global count above the device's cores stop both models. *Why:* such a count
  completed a barrier early on the RTL and hung it on SimX, without a word.
- **A hart's own store or atomic into its reserved LLC line breaks its LR/SC reservation in SimX, as in the RTL.** SimX's LLC
  spared the writer's own reservation, so its `SC` succeeded after it wrote the line itself. Case: `amo` test `lrsc_own_line`.
- **`sgemm_tcu_wg_sp_dxa` packs its sparse metadata under `VX_CFG_TCU_FEDP2K` (the `h100` profile).** The host packed none,
  so every output was 0. `wgmma_config_t::sparse_k_steps` (`sw/common/tensor_cfg.h`) now gives the sparse K steps to both
  sparse WGMMA tests. Case: `sgemm_tcu_wg_sp_dxa-fedp2k` (`dxa`).
- **A write to any byte of a reserved local-memory bank word breaks the reservation in SimX, as in the RTL.** SimX keyed
  LR/SC reservations by byte address and spared the writer's own, so another hart's `sb` into the word let the `SC` succeed.
  DMA row writes leave reservations in place in both models (documented). Case: `amo` test `lrsc_word_lmem` (`isa:base`).
- **An LSU request split between local and global memory is sent once per part.** `VX_lmem_switch` resent the accepted part
  every cycle the other part stalled (duplicate atomics, LSU assertion); both parts now enter their buffers in one cycle, as
  SimX models it. Cases: `amo` test `amoadd_mixed` (`isa:base`), `isa:parity-amo-mixed`.
- **RTL builds at XLEN 64 with C on and D off.** Verilator stopped on the unused compressed FP load/store opcodes in
  `VX_decompressor`; they are marked unused in that configuration.
- **A NUM_THREADS that is not a power of two is rejected, as its comment says.** At 6 threads the toml's TC_K was 2 and the
  RTL's 1. *Why:* Such a build failed later: SimX did not compile, and RTL lint stopped in the ALU's warp-group ops.
- **An ISSUE_WIDTH that is not a power of two is rejected, as its comment says.** A warp's issue slice is the low bits of its
  id. *Why:* Such a build failed later: SimX did not compile, and rtlsim stopped at the CTA dispatch's parameter check.
- **WGMMA blocks on different K-major B tiles no longer share a B buffer row.** With several TCU blocks, blocks of consecutive
  WGMMAs at the same `(k, n)` were served the other tile's row (SimX aborted on a buffer miss). Case:
  `tensor_wg:sgemm_tcu_wg-kmajor-ntiles`. See [tensor_core_wgmma_engine.md](docs/designs/tensor_core_wgmma_engine.md) §3.5.
- **Shuffles reach the whole warp when the ALU is narrower.** SHFL stopped at the `NUM_ALU_LANES` lanes of its packet, so
  `vx_shfl_*` and the Vulkan subgroup shuffles, reductions and scans were wrong (a100, h100, v100, rtx2060 profiles).
  Cases: `regression:shfl-*`, `vulkan:subgroup-alu2`. See [microarchitecture.md](docs/designs/microarchitecture.md).
- **A warp may exit after arriving at a global barrier without waiting.** The RTL then never released the barrier, and SimX could
  release it before the last warp arrived. Case: `regression:gbar-retire`.
- **SimX counts a cache eviction once per line written back, as the RTL does.** It counted every dirty sector it wrote.
  *Why:* An L2 with two sectors per line reported twice the RTL's evictions (10,196 against 5,106 on a 4-core DXA run).
- **Socket grouping keeps the DRAM front end.** `VX_CFG_NOC_GROUP_SIZE` no longer selects the SimX and rtlsim DRAM adapter.
  *Why:* A grouping on/off comparison also swapped the memory model. The grouping CI cases move by at most one cycle.
- **SimX models three more parts of the RTL's memory system.** A write-back bank holds core requests and flushes while its
  write-back reservation and its push bound are both over their limits (`g_mreq_resv`); the D-cache, L2 and L3 use the
  staged core-response network whenever the RTL stages it (the SimX-only `model_rsp_omega` switch is gone); the DXA read
  arbiter registers its winner from two workers and never its response. *Why:* SimX admitted on the MSHR alone and had
  no such stages or register. `dxa_copy -d2` (4 cores, two DXA ports) goes from -5.2% to -0.3% of the RTL at RV32, and
  no `sim_gate` case moves past 5% (`wmma-sparse`, -5.7%, is unchanged). The admission flag is registered as in the RTL,
  so `unittest:cache-queue-boundaries` takes the RTL's 16 / 32 stores. See
  [cache_subsystem.md](docs/designs/cache_subsystem.md) §7.
- **`CACHE_LAZY_FAIR` states the progress bound it gives.** At 0 (the default) a data-less fill of a lazy-fetch cache
  waits as long as memory responses arrive back to back. Case: `unittest:cache-lazy-fair` (stream mode).
- **A core's wait for its L1 cache is bounded where a socket has two or more caches; it could stop a program on the RTL.**
  Every 1,024 cycles a cache first serves the cores that waited through all of them (up to 12 cores per cache). SimX places
  cores as the RTL, so its cycles move on every build with two caches or more. Case: `regression:bar-vis-shared-two-dcaches-fair`.
- **Unknown custom-opcode encodings trap as illegal instructions.** A custom-0..3 encoding its extension does not define (a
  TFU function past tanh, a misaligned `vx_flw.q` register) ran in the RTL and aborted SimX; both now raise mcause 2. Cases:
  `trap-illegal{,-tfu,-ext}`. See [trap_and_exception_foundation.md](docs/designs/trap_and_exception_foundation.md) §3.1.
- **Quartus divide and square root round correctly, in step with their tags.** The cores were faithful (1 ULP) and the RTL
  padded 15 / 10 cycles for cores of 14 / 9 (Arria 10) and 20 / 13 (Stratix 10); now correctly rounded, 19 / 14 and 27 / 20,
  set once in `VX_CFG_*_ACL_LATENCY`, which the RTL reads and `altera_ip_gen.sh` checks each generated core against.
- **Serialized divide and square root no longer lengthen the core's deepest path.** Above ratio 1 the batch select fed the
  dividers unregistered (ASIC core 31 stages, 1026 MHz at ratio 8, against 29 and 1079); it is now registered, one cycle
  more divide latency in RTL and SimX. Cases: `regression:dogfood-divsqrt-pe-std`, `regression:dogfood-divsqrt-pe-dsp`.
- **A socket with more TEX cores than cores no longer hangs.** Its arbiter granted a request only to a TEX core already
  ready, and a TEX core is ready only after its state store has compared the request; the arbiter now grants into its
  request buffers. Cases: `graphics:gfx_tex-15`, `graphics:gfx_tex-17` (rtlsim).
- **`vx_display_get_status` reads its ten registers in one queue command.** It queued one command and event per register,
  so a status poll cost the host ten worker hand-offs; the gem5 display test spent 149 M simulated host instructions on
  them, past its 120 s budget, and now spends 70 M. Same reads, same order. Case: `integration:gem5`.
- **SimX no longer drops a grid's last CTA on a multi-core device.** A core stopped stepping in the cycle its last warp
  retired, with the KMU still holding the low idle ready it reported in that cycle, so the late-bound tail CTA never
  launched, and the launch ended because nothing asked the KMU. A core now steps until the KMU holds its current idle
  ready, and a launch ends only once the KMU has handed out its grid. Cases: `graphics:gfx_om-10`,
  `graphics:gfx_om-occ-cores`, `graphics:gfx_tex-14` (simx).
- **A unit narrower than its SIMD slice takes an instruction's packets back to back.** Above 12 lanes per slice, lane dispatch
  held each instruction's last packet a cycle: 2 packets took 3 cycles of the unit, now 2, with no added latency. *Why:* mixfu
  −22.9% cycles on the a100 profile (SimX). Case: `parity-mixfu-lanes`.
- **Cores that share a socket's dcache keep its paired reads merged.** One arbiter per dcache port could pass two cores' parts
  of a 2-port read-merge pair in opposite orders, and the pair's uniform reads then missed the merge; the pair now shares one
  arbiter that gives a core a turn on both ports. *Why:* −4.3% cycles (rtlsim). Case: `parity-vm-vecadd-wide-socket2`.
- **The `decode:` traces name the warp.** The decoder printed as `wid` the warp's index within its fetch slice, and the uop
  sequencer its index within its issue slice; both now print the warp id, as dispatch and commit do.
- **SimX's L1 MMUs are per socket under VM, as in the RTL.** SimX built a dMMU and an iMMU per core, so with `SOCKET_SIZE > 1`
  each core had a TLB and a miss station of its own; a socket's cores now share one pair. Case: `parity-vm-vecadd-wide-socket2`.
- **TFR dot products below the FP32 normal range come out subnormal.** They were flushed to zero; they now round onto the
  subnormal grid in the configured mode. Normal results are unchanged.
- **Profile enums reach RTL.** `--merge-configs` passed a profile's enum as `-D<ENUM>=<value>` only, which defines no
  `<ENUM>_<value>` for RTL `` `ifdef``s; it now passes both forms.
- **`tcu_fedp` tests a real C addend.** The testbench took the FP32 C's bit pattern as a number, so every test's C was about
  1e9 and no result could be small; it now covers C fully, with an `underflow` case for results near FP32's subnormal range.
- **`tcu_fedp` drives all of a K=8 FEDP's lanes.** The testbench built the valid mask in 32 bits, so 8-register runs dropped
  lanes 8-15.
- **The Kria runtime reports the image's kernel clock.** `VX_CAPS_CLOCK_RATE` returned the configured
  `VX_CFG_PLATFORM_CLOCK_RATE` (400 MHz) on the KV260, whose images run at `KERNEL_FREQ` (200 MHz). The image's overlay now
  carries the kernel clock (`clock-frequency`), `vortex-kria.ko` returns it in `VXK_IOC_INFO` (UAPI version 2) and the
  runtime reports it; simulators keep the configured clock. Reload the driver and runtime together.
- **CP event slots off the bus word's first lane.** `CMD_EVENT_WAIT` compared, and `CMD_EVENT_SIGNAL` wrote, the low 8 bytes of
  the 512-bit bus word whatever the slot's address, but AXI carries a narrow transfer on the byte lanes of its address: a wait on a
  slot at offset 8 of a line compared another word and never matched, and a signal there overwrote the line's first word. The
  runtime's own event slots were line-aligned, so nothing hit it until swap chains waited on the second word of the display's
  vblank record (FIFO present hung on kriasim). `VX_cp_event_unit` now selects and strobes the slot's lane, with the polled word
  registered before the compare. The xrtsim/kriasim AXI memory models, which slid such data down to lane 0, keep byte lanes too.
  Covered by `hw/unittest/cp_event`.
- **TEX with fewer lanes than threads.** `VX_lane_gather` rebuilds an instruction from its per-lane packets in issue order, but the
  texture core completes requests out of order (a cache hit overtakes a miss), so with `VX_CFG_NUM_SFU_LANES` below the thread count
  some threads received other threads' texels (`gfx_draw3d` rendered black texels on rtlsim). `VX_tex_unit` now restores issue order
  with a small reorder buffer when its lanes are narrower than the warp; at full width it is unchanged and cycle-identical. Covered by
  the `box-1core-tex1lane` parity case.
- **simx under gem5: back-to-back launches.** An event-driven host clocks SimX through `cycle()`, which started only the first launch
  in full; later launches skipped the per-launch reset (with the last-level cache's launch fence), so every `gfx_draw3d` frame
  after the first rendered nothing. `Processor::start_launch()` now does what `run()` does.
- **Cross-built regression programs.** The regression Makefiles linked the host's softfloat archive whatever `HOST_ARCH` was, so an
  AArch64 build failed to link; each architecture now gets its own archive (`third_party/softfloat_cross/<arch>`).
- **DUT flow: AFU port probe with extension packages.** The `top` DUT's AFU memory-port probe read `VX_tcu_pkg` (and other
  extension packages) before `VX_gpu_pkg`, whose types they import, so every TCU build of `top` failed before synthesis. The
  catalog now lists `VX_gpu_pkg` first.
- **`vx_wspawn` with a count above the warp count spawns every warp in RTL.** The count's upper bits were dropped, so a count of
  `2 * NUM_WARPS` or more spawned fewer warps, or none; it now clamps to all warps, as SimX does (whose 64-bit clamp is fixed
  too).
- **A CSR read-modify-write is one access for the whole warp.** On an SFU narrower than the warp, later packets read the CSR after
  the first packet wrote it (`csrrwi frm, 3`); the read now happens once, in RTL and SimX. Test: `trap-sfu-packets`.
- **64-bit signed division in FPGA and ASIC builds.** The serial divider took the operand signs from bit 31, so signed `DIV`/`REM`
  on the 64-bit core were wrong when the two differed. Test: `hw-serial-div`.
- **rtlsim reports a divergence-stack overflow.** An IPDOM pop to the else-path cleared the full flag, so the next push
  overwrote a live entry with no assertion. Test: `hw-ipdom-stack`.
- **Yosys SAIF power reads the SAIF the flow writes.** `read_saif` now defaults its scope to the top module and the declared bit
  indices are restored (`saif_filter.py --ranges`): a test MAC went from 0 to 1,610/1,610 annotated gate pins.
- **Vivado SAIF power annotates the whole netlist.** `--saif` also records the `Vortex` ports, and `make vortex-power` replays
  them into the post-route netlist, checked each cycle: 96.7% of nets get activity, not 1.8% (`demo`: 0.92 W, not 3.24 W).
  See [synthesis_analysis.md](docs/synthesis_analysis.md#netlist-level-saif).
- **Trap CSR writes before ECALL, EBREAK and MRET.** A pending `csrw mepc` could be read by the next `mret`; traps and MRET now
  wait for pending `mstatus`, `mtvec` and `mepc` writes, in SimX and RTL. Tests: `trap`, `core:parity-trap-*`.
- **ASIC core and top at 800 MHz.** The FDIV/FSQRT result stage, the FMA's accumulate and rounding, and the integer multiplier are
  retimed with no latency change: ASAP7 core 655 -> 1020 MHz, top 654 -> 1029 MHz, cell area +0.1%.
- **FPU clock enable on the U55C core.** Each FPU core's skid register drove one clock-enable net to every unit of the core, and
  the FPGA core build reached 286 MHz against 300. `VX_pe_serializer` now computes the enable a cycle ahead and registers one copy
  per unit (`PE_ENABLES`), so each unit's enable starts at its own flop; the core reaches 296.6 MHz with no cycle change.
- **ASIC cache area.** The 2-stage cache bank kept its dirty-byte mask in an asynchronously read RAM, which the ASIC flow builds
  from flops, and the cache was 16% over its area budget. Every bank now reads the mask one stage ahead from block RAM, and the
  lazy-fetch loopback reads a per-sector "every byte dirty" bit kept beside it instead of reducing a sector of the mask.
- **Exact square roots on the FLEN-64 divide/sqrt unit.** The remainder's sign came from bit 58, not the full 60-bit width, so
  exact squares raised NX and rounded up under RUP. New lanes `isa-{32f,64f,64d}-std` run the F and D suites on `VX_fpu_std`.
- **Stale softfloat archive.** `third_party/Makefile` rebuilds softfloat when `SOFTFLOAT_OPTS` changes. Before this, a tree built
  before `-DTHREAD_LOCAL=_Thread_local` was added kept its non-TLS archive, and the simx runtime failed to link with
  `TLS reference ... mismatches non-TLS definition` for `softfloat_exceptionFlags`.
- **fcvt NaN boxing on RV64.** The half-precision operand check covered the register up to XLEN instead of FLEN, so an RV64 build
  without the D extension read a boxed half as a NaN.
- **TCU_LD response assertion.** With the LSU narrower than the warp, a TCU_LD goes out in passes and an earlier pass's response
  can return while a later pass's request is held; the assertion fired on that correct order. It now expects a response from the
  first request on.
- **ASAP7 download in CI.** A transient HTTP 504 from GitHub on the Liberty files failed the whole synthesis cell. The synthesis
  cells now cache the checksummed downloads, keyed on the manifest, and the installer retries six times, 20 s apart.
- **TCU B-buffer descriptor race.** The B buffer re-latched its descriptor on every first uop, even while a fetch was in flight,
  so a back-to-back WGMMA could fetch with the next instruction's row base. It now latches at fetch allocation.
- **Pipe buffer combinational loop at `-O0`.** `VX_pipe_buffer` kept its input in the same vector as its stage registers, which an
  unoptimized Verilator build reads as a loop through any outer path (the `debug` CI cells).
- **Global barriers across clusters.** Each cluster's barrier unit saw only its own cores while `vortex::gbarrier` counts the
  device, so multi-cluster global barriers hung (SimX) or released early (RTL). One device-level unit now counts every core.
- **Dirty sectors dropped on a sector refill.** Installing a sector into a resident line cleared the whole line's byte mask, so a
  dirty sibling sector lost its data (mstress, 4 cores, write-back sectored L2).
- **Local-memory LR/SC livelock at 16 threads.** One warp's per-lane LR burst used up a reservation's fixed hold budget of 7
  refusals, so contended LR/SC loops on shared memory stopped making progress. The budget now scales with the core's harts.
- **`VX_stream_arb` trees with a partial last slice.** When the request count was not a whole number of slices, the last slice's
  select was sized and placed as if it were full: the build failed lint, and with several outputs requests went to the wrong
  output.
- **`-DSCOPE` builds.** The scope buses of fetch, issue, LSU, TCU, TEX, RASTER and OM were declared only under their `DBG_SCOPE_*`
  taps, left unbound, or did not parse, so debug-scope builds failed to elaborate.
- **mstress checked no data.** Its host reference was always 0, so the test passed with corrupted loads; it now checks every
  loaded value exactly.
- **RTL that only lenient front ends accepted.** slang, now the Yosys front end, rejects use-before-declaration, `SEXT` of an
  interface member, a negative-width cast and `$bits` of an interface member; each is rewritten with no logic change (Beacon
  depths identical on core, tcu, rtu and top).
- **FPGA run instructions.** The docs exported `TARGET=hw`, which `blackbox.sh` ignores, so runs fell back to xrtsim; they now
  pass `--target=hw`.
- **Block RAM for asynchronous-read RAMs is a source patch.** `gen_sources.sh -F` folds block-RAM-sized combinational-read
  `VX_dp_ram`s in the sources every synthesis tool reads, replacing the Vivado-only netlist patch (`ASYNC_BRAM_PATCH` is gone),
  which failed late on large builds.
- **CIRCT preprocesses the synthesis sources; Yosys reads them with slang.** `gen_sources.sh -P` uses `circt-verilog -E`, and the
  Yosys flow reads the RAM-folded sources with `read_slang` (Yosys 0.67+); sv2v is gone. CIRCT installs with
  `toolchain_install.sh --circt`.
- **UMMA scalar port arbitration.** The TCU blocks take the port for `tc.mma`, `tc.cp`, `tc.commit` and TMEM allocation in turn.
  *Why:* A block that kept the op queue full held the port, so another block's `tc.mma` waited for its whole stream
  (behind 1,024 ops both models stopped on the stall watchdog; now 1,219 RV32 RTL cycles; `tensor_wg:umma_ops-contend`).
- **SimX warp MMAs beside a `tc.mma` stream.** A waiting warp MMA takes its core in the cycle an op starts, as in the RTL.
  *Why:* SimX gave the stream every cycle, so the warp MMA waited for all of it: the stall watchdog stopped it behind
  1,024 ops. It now waits 7,140 cycles (RTL 7,145).

## [3.0] — 2026-10-07

The 3.0 release introduces a fixed-function graphics stack (rasterizer, texture units, and output mergers), tensor core structured sparsity (2:4), warpgroup-level matrix multiplication (WGMMA), global-to-local data transfer acceleration (DXA), a new hardware kernel scheduler (KMU) and Command Processor (CP) architecture, a new asynchronous runtime API (`vortex2.h`), asynchronous barriers with arrive/wait/event semantics, compressed instruction set (RVC) support, hardware atomics, an MMU/SV32 virtual memory stack, a Mesa/lavapipe Vulkan backend (`vortexpipe`), HIP via chipStar, gem5 integration, a SimX v3 TLM architecture with fixed-size handshake channels, productized Synopsys and Yosys ASIC synthesis flows, and a refreshed toolchain (LLVM 20, POCL 7.0). Build and configuration infrastructure was reworked: TOML-driven HW configuration ([VX_config.toml](VX_config.toml) + [VX_types.toml](VX_types.toml)) decoupling SimX/runtime from the RTL source tree, a `VX_CFG_` macro namespace that resolves toolchain preprocessor collisions, retirement of the global `toolchain_env.sh` to enable parallel multi-version Vortex worktrees on the same shell, consolidation of `kernel/`/`runtime/` under a shared `sw/` root, a single-source [VERSION](VERSION) file driving CI toolchain pinning, Perfetto trace export ([ci/perfetto.py](ci/perfetto.py)), and new top-level [AGENTS.md](AGENTS.md) + [CONTRIBUTING.md](CONTRIBUTING.md) for AI-agent and contributor workflows.

### Added

- **FireSim FPGA-accelerated simulation (Alveo U55C).** Vortex runs as a host-decoupled FireSim target — Chisel BlackBox + FASED memory timing model ([hw/syn/firesim/src/main/scala/VortexTarget.scala](hw/syn/firesim/src/main/scala/VortexTarget.scala)), AFU wrapper ([hw/rtl/afu/firesim/VX_firesim_wrap.sv](hw/rtl/afu/firesim/VX_firesim_wrap.sv)), transport ([sim/firesim/firesim_sim.cpp](sim/firesim/firesim_sim.cpp)) and runtime HAL ([sw/runtime/firesim/vortex.cpp](sw/runtime/firesim/vortex.cpp)) — selected by `--driver=firesim`, built from [orcaslab/firesim](https://github.com/orcaslab/firesim) `vortex_3.x` consumed as `$(FIRESIM_PATH)` and packaged by `ci/toolchain_{install,prebuilt}.sh --firesim`; the image is `$(FPGA_BIN_DIR)/firesim.xclbin`, and `XCLBIN_PATH` now names the image for both the xrt and firesim drivers, replacing `XRT_XCLBIN_PATH`.
  *Why:* every target clock edge is scheduled by the host and target DRAM is served by a timing model, so cycle counts are reproducible run to run and the modelled memory system can be varied independently of the card — `sgemm -n1024` (1.19 B instructions) runs in ~85 s with instruction counts matching rtlsim exactly, at 10.09 % LUT / 5.41 % BRAM / 0.27 % DSP and WNS +5.283 ns.
  *Limits:* U55C only — the host-memory base address, the `HBM[0:7]` binding and the single memory bank are fixed to that card, and on any other platform the target DRAM path fails silently. See [docs/designs/firesim_integration.md](docs/designs/firesim_integration.md).
- **AMD Alveo V80 support (`aved` backend).** New AFU, runtime, Verilator model and synthesis flow targeting the V80 through the SLASH platform (VRT runtime, `slashkit` linker, IP-XACT packaging) — the board is not an XDMA shell, so XRT does not apply. `TARGET=hw|sim|avedsim` selects what executes the RTL; `avedsim` is the iteration loop and matches the `xrt` backend cycle-for-cycle.
- **Host-resident Command Processor ring on V80.** The CP pulls commands from coherent host memory over the QDMA slave bridge, as mainstream GPU command processors do, backed by a new host-buffer allocator spanning the SLASH kernel module, `libslash`, `vrtd` and VRT.
- **TCU `tfr` arithmetic backend.** New in-house, fully-synthesizable fused dot-product running integer and floating-point through one **shared** 4-cycle pipeline; gated by `VX_CFG_TCU_TYPE_TFR`. ** Adds **FP8 (e4m3)**, **BF8 (e5m2)**, and **TF32** on top of the v2.x set (fp32 / fp16 / bf16 / i32 / i8 / u8 / i4 / u4). Each is gated by its own `VX_CFG_TCU_{FP8,BF16,TF32}_ENABLE`; format dispatch is unified across all four FEDP backends.
- **Tensor-core structured sparsity (2:4).** `VX_tcu_sp_mux` + `VX_tcu_sp_meta` datapath plus host `compress_2to4_matrix` / `prune_2to4_matrix` helpers; gated by `VX_CFG_TCU_SPARSE_ENABLE`.
- **Warpgroup-level MMA (WGMMA).** Per-warp `NRA=4` / variable-`NRC` fragment layout, S/R source modes, smem descriptor path; gated by `VX_CFG_TCU_WGMMA_ENABLE`.
- **Data-transfer Acceleration (DXA).** Async global→local DMA engine for tile staging (`hw/rtl/dxa/` + `sim/simx/dxa/`).
- **Hardware Kernel Management Unit (KMU).** New scheduler block (`hw/rtl/VX_kmu.sv` + `sim/simx/kmu/`) that owns CTA dispatch from the CP launch path.
- **Launch-level CTA clustering.** `vx_launch_info_t::cluster_dim[3]` ([sw/runtime/include/vortex2.h:202](sw/runtime/include/vortex2.h#L202)) guarantees every K-CTA group is co-resident on one core; KMU iterates intra-cluster offsets first ([sim/simx/kmu/kmu.cpp:63](sim/simx/kmu/kmu.cpp#L63)) and the CTA dispatcher reserves K contiguous LMEM slots so DXA Path A multicast can target `issuer + r*stride`.
- **Command Processor (CP) v3.** New `hw/rtl/cp/` block + host-resident command ring (`CMD_LAUNCH`, `CMD_MEM_*`, `CMD_DCR_*`, `CMD_CACHE_FLUSH`, `CMD_EVENT_*`); integrated end-to-end across xrt, opae, simx, rtlsim behind `VORTEX_USE_CP`.
- **Asynchronous `vortex2.h` runtime API.** Queues, events, modules, kernels, UVA raw-pointer kernel args, per-queue worker thread; legacy `vortex.h` retained as a thin wrapper.
- **C++ software CP model** (`sim/common/cmd_processor.cpp`) shared by simx and rtlsim.
- **Graphics stack (RASTER / TEX / OM / RTU).** Fixed-function 3D pipeline: `hw/rtl/{raster,tex,om,rtu}/` + `VX_graphics.sv` + matching SimX models; `--graphics` regression group.
- **Public host-side graphics API.** `sw/runtime/include/graphics.h` exposes `vortex::graphics::Binning()` (triangle setup + tile binning producing the on-wire `rast_prim_t` stream the RASTER unit reads) plus self-contained `vertex_t` / `primitive_t` input types and DCR address helpers for external Vulkan/HIP/OpenGL drivers.
- **Canonical on-wire graphics ABI in `sw/kernel/include/vx_graphics.h`.** Templated POD `vortex::graphics::fixed_t<F>` (Q15.16 / Q?.24 with full arithmetic, all members public + trivially copyable) plus the on-wire structs (`vec3e_t`, `rast_prim_t`, `rast_attribs_t`, `rast_tile_header_t`, etc.) and 8888 pixel helpers.
- **Vortex SDK install layout.** `make install` produces `$VORTEX_PATH/{kernel,runtime}/{include,lib<XLEN>}` plus `lib/pkgconfig/vortex-{runtime,kernel}.pc` (auto-generated from [sw/runtime/vortex-runtime.pc.in](sw/runtime/vortex-runtime.pc.in) and [sw/runtime/vortex-kernel.pc.in](sw/runtime/vortex-kernel.pc.in) at configure time). Default prefix is `<build>/install`. *Why:* gives downstream tools (mesa-vortex, pocl-vortex, chipStar) a single `$VORTEX_PATH` env var + `pkg-config` integration shape.
- **Vulkan support** via a new Mesa Gallium driver `vortexpipe` selected through the `lavapipe` ICD; `tests/vulkan/` suite (compute, draw3d, depth, textured, raytrace); Mesa shipped via the prebuilt toolchain; rv64 path enabled.
- **HIP support on rv32 + rv64** via chipStar. chipStar's `hipcc` now accepts `--offload-pointer-width={32,64}` and emits SPIR-V with the matching `OpMemoryModel Physical{32,64}`; a single `libCHIP.so` ships both widths' rtdevlib modules and selects at runtime via `CL_DEVICE_ADDRESS_BITS`. POCL on rv32 Vortex accepts the resulting `Physical32` SPIR-V cleanly. See [docs/designs/hip_on_vortex_chipstar.md](docs/designs/hip_on_vortex_chipstar.md).
- **OpenCL image support on PoCL-Vortex.** `clCreateImage`, `read_image{f,i,ui}` / `write_image{f,i,ui}`, `get_image_*`, and samplers on the Vortex PoCL device (`CL_DEVICE_IMAGE_SUPPORT`). Sampling is classified per read into two tiers: a **fixed-function TEX fast path** (Tier A) that routes an FF-representable `read_imagef` (2D, power-of-two, 8-bit UNORM RGBA/BGRA, nearest/bilinear, clamp/repeat/mirror) through the existing `vx_tex4` hardware sampler on a host-bound TEX stage — **zero new silicon, ~46 % fewer instructions for nearest and ~4.7× for bilinear** — and a permanent **scalar software sampler** (Tier C) for every other format/mode, chosen by a gated fallback (never a silent wrong result). The TEX-stage binds and the kernel launch are submitted as **one CP command batch** (`vx_enqueue_commands`, a single doorbell), the compute-path analog of `CMD_DRAW`. Image builtins are Vortex-specific scalar (the no-vector backend cannot select the generic vector image builtins). Tier equivalence (hardware vs software across both TEX stages, the software fallback, and every wrap/filter mode) is asserted by [tests/opencl/image_hwsw](tests/opencl/image_hwsw/); see also `tests/opencl/image_{ff,ff_linear,ff_bgra,copy,linear,int,get}`. *Why:* completes the OpenCL 1.2 feature set and moves the compute path onto the FF-reuse + CP-batch posture the graphics stack already holds. The image builtins + driver live in the PoCL-Vortex tree (`vortex_3.x`); the runtime ships in the prebuilt toolchain.
- **Fix: FF TEX clamp-to-edge for negative coordinates.** `hw/rtl/tex/VX_tex_sat.sv` mis-saturated a negative texture coordinate to the *high* edge (its sign-extension bits falsely tripped the overflow path); the overflow term is now sign-gated, so negatives clamp to texel 0, matching the SimX `TextureWrap` model. Surfaced by OpenCL `read_imagef` with clamp + out-of-range coordinates (ordinary texture mapping stays in range, so the graphics TEX tests are unaffected).
- **Hardware atomics.** RISC-V `A`-extension (`LR`/`SC` reservation table + cache-resident `AMO*` RMW), gated by `VX_CFG_EXT_A_ENABLE`. AMOs complete at the LLC while non-LLC banks invalidate the line on passthrough, so atomics are correct across the full L1/L2/L3 cache hierarchy.
- **In-house IEEE-754 FPU (`VX_fpu_std`), now F32 *and* F64.** Fully RV-compliant scalar FPU built from Vortex-owned blocks, covering both single (`F`) and double (`D`) precision natively — `VX_fma_unit` (separate F32/F64 fused multiply-add cores), merged-format `VX_fdivsqrt_unit` (radix-2 non-restoring FDIV + FSQRT; one carry-save datapath sized for the widest format — 17-cycle F32-only, 32-cycle when `D` is enabled), merged-format `VX_fcvt_unit` (I2F/F2I/F2F incl. `FCVT.S.D` subnormal/overflow), and merged `VX_fncp_unit` (sign-inject/min-max/compare/class/move with F32 NaN-box checking) — selected via `VX_CFG_FPU_TYPE_STD`. Validated against the full `rv64u[fd]-p` riscv-tests ISA suite on the RTL FPU. *Why:* removes the FPNEW dependency entirely — FPNEW is no longer required for `D` support on any flow (ASIC/Yosys/Synopsys and FPGA), only optionally selectable; the native units deliver higher fmax, lower latency, and smaller area, and the in-tree source unblocks block-level tuning that vendoring made impractical.
- **RISC-V `Zicond` (conditional ops).** `CZERO.EQZ` / `CZERO.NEZ` integrated end-to-end (decode in `VX_decode.sv`, ALU in `VX_alu_int.sv`); gated by `VX_CFG_EXT_ZICOND_ENABLE`. Adds an ISA-level branchless-select primitive used by LLVM 20's codegen.
- **Pack-load intrinsics (`vx_packlb_f` / `vx_packlh_f`).** Single-instruction strided loads that fold 4×byte (`PACKLB`) or 2×halfword (`PACKLH`) loads into one front-end issue, expanded by `VX_uop_packld` into N back-to-back LSU uops with `eff_rs1 = rs1 + rs2 × uop_idx`. Used heavily by [sw/kernel/include/vx_tensor.h](sw/kernel/include/vx_tensor.h) for TCU tile-row packing.
- **Wallace-tree + folded-radix multipliers (`VX_wallace_mul`, `VX_fold_mul`).** New `hw/rtl/libs/` multiplier blocks. *Why:* used by `VX_fma_unit` (mantissa multiply) and the TFR TCU backend (per-format integer / fp multiply); shared structural multiplier lets both blocks pick the area/latency trade-off via a single point of change.
- **Kogge-Stone parallel-prefix adder (`VX_ks_adder`).** Logarithmic-depth carry-propagate adder under [hw/rtl/libs/](hw/rtl/libs/). *Why:* drives the long carry chains in `VX_fma_unit` (exponent/mantissa alignment + final add) and the TFR TCU's FEDP final accumulator without the ripple-carry timing penalty Verilator's default `+` emits.
- **Stream split/join primitives (`VX_stream_dispatch`, `VX_stream_fork`, `VX_stream_join`).** New `hw/rtl/libs/` modules consumed by `VX_dcr_arb`, `VX_dxa_dispatch`, and `VX_gbar_arb`. *Why:* replaces ad-hoc 1→N and N→1 ready/valid plumbing duplicated across the DCR, DXA, and global-barrier paths with one tested, parameterizable primitive; cuts ~3 copies of the same handshake state machine.
- **Inference-based integrated clock gating (`VX_clockgate`).** Synthesizable ICG cell at [hw/rtl/libs/VX_clockgate.sv](hw/rtl/libs/VX_clockgate.sv); instantiated for per-core gating in [VX_socket.sv:407](hw/rtl/VX_socket.sv#L407). *Why:* gives the synthesis tools a single recognizable ICG inference pattern so ASIC flows (Synopsys/Yosys) generate proper latch-based gates instead of glitching AND-based gating; per-core gating is the first power-domain leverage point.
- **Cache fill-forwarding (`FILL_FORWARD`).** The read-prefix of a fill's MSHR pending chain completes directly from the staged fill sector instead of replaying through the bank pipeline ([hw/rtl/cache/VX_cache_bank.sv](hw/rtl/cache/VX_cache_bank.sv), SimX mirror in [sim/simx/mem/cache.cpp](sim/simx/mem/cache.cpp)); the first write/AMO entry falls back to the replay path so coalesced same-line accesses keep program order. *Why:* standard GPU L1 practice (fill-buffer forwarding) — pending misses stop paying the replay round-trip and the input arbiter stays open to demand requests while a chain drains (sgemm −2.7%, sgemv −5.0%, sgemm-mc −2.2% cycles); also hardens the tag-store read-first bypass and MSHR chain linking against the request-after-fill races the old replay serialization masked.
- **Compressed instruction set (RVC).** New `VX_decompressor` block in the fetch stage ([hw/rtl/core/VX_decompressor.sv](hw/rtl/core/VX_decompressor.sv) + [sim/simx/decompressor.cpp](sim/simx/decompressor.cpp)); gated by `VX_CFG_EXT_C_ENABLE`. v2.x shipped the test binaries but had no decompressor.
- **Asynchronous barriers** with `arrive` / `wait` / `expect_tx` semantics. `VX_bar_unit` + `vortex::barrier` host API; `expect_tx` is the hook DXA multicast uses to declare expected bytes.
- **MMU / virtual memory** (SV32, rv32-only). Host-shadow page table + `DeviceMemIO` refactor + `--vm` regression group.
- **GEM5 integration.** `VortexGPGPU` SimObject + x86/aarch64 host runtimes; `ci/regression.sh --gem5` + `VORTEX_GEM5_ARM=1`.
- **SimX v3 TLM architecture.** Transaction-level memory packets (`MemReq`/`MemRsp` with `shared_ptr<mem_block_t>` payloads) and reusable TLM cache / switch / coalescer modules across the L1/L2/L3 hierarchy, tcache/ocache/rcache, DXA, and CP DMA paths.
- **ASIC synthesis flows.** `hw/syn/{synopsys,yosys}/` productized: shared `hw/syn/common.mk`, bundled `NanGate_15nm_OCL.db` standard cells, standardized `OPT_LEVEL`; legacy `hw/syn/modelsim` flow retired.
- **Synopsys multi-PDK support.** [hw/syn/synopsys/Makefile](hw/syn/synopsys/Makefile) now exposes three target PDKs via `LIB_TGT` selection: **ASAP7 (7nm)**, **SAED14 (14nm SLVT)**, and **NanGate 15nm OCL** (default). Per-PDK SRAM mappings, pin polarity, and address packing handled in [hw/syn/synopsys/project.tcl](hw/syn/synopsys/project.tcl) (`SRAM_PINS` + family dispatch). *Why:* lets users compare PPA on a real foundry-style 7nm/14nm flow without rewriting the synthesis scripts per technology node.
- **Yosys + OpenSTA end-to-end ASIC pipeline.** [hw/syn/yosys/run_synth.sh](hw/syn/yosys/run_synth.sh) runs synthesis → tech-map → area (`stat -liberty`) → SRAM-cost estimation ([sram_cost.py](hw/syn/yosys/sram_cost.py)) → OpenSTA timing + power ([run_sta.tcl](hw/syn/yosys/run_sta.tcl), gated by `RUN_STA=1`). Makefile targets: `synth`, `techmap`, `timing`. *Why:* gives the open-source flow the same area/timing/power deliverables as the Synopsys flow — no commercial-tool license needed for first-pass PPA exploration.
- **SAIF switching-activity workflow for power analysis.** `ci/blackbox.sh --saif [--saif_file=...]` captures gate-level activity from rtlsim runs; both the Synopsys ([project.tcl:489-922](hw/syn/synopsys/project.tcl#L489) — `read_saif -auto_map_names` + `report_saif`) and Xilinx ([hw/syn/xilinx/dut/common.mk:31](hw/syn/xilinx/dut/common.mk#L31)) power flows consume the resulting SAIF for vector-driven power estimation. A matching `--vcd [--vcd_file=...]` switch gates waveform output independently of `--debug`, so trace, waveform, and activity capture compose freely. *Why:* replaces vectorless power estimation with activity-annotated numbers tied to a real workload, dropping the order-of-magnitude error band that purely static analysis carries.
- **OpenSTA tool packaged with the toolchain.** New `sta()` function in [ci/toolchain_install.sh.in](ci/toolchain_install.sh.in) + [ci/toolchain_prebuilt.sh.in](ci/toolchain_prebuilt.sh.in); installed under `$TOOLDIR/sta/` and consumed by both the Yosys flow (`run_sta.tcl`) and `hw/syn/common.mk` as `$(STA)`. *Why:* makes OpenSTA a first-class peer of Verilator/sv2v/Yosys in the prebuilt toolchain so the ASIC flow's timing/power story works out-of-the-box from a fresh `toolchain_install.sh --all`.
- **Trap / exception foundation (preemption groundwork).** Synchronous machine-mode trap path: `ECALL` / `EBREAK` / `MRET` with per-warp M-mode CSRs (`mstatus`, `mtvec`, `mscratch`, `mepc`, `mcause`, `mtval`). The branch unit is the trap producer (cause rides the existing branch-control interface); the scheduler snapshots `mepc`/`mcause` and redirects the warp PC to `mtvec`, with `mret` returning through `mepc` — mirrored one-for-one in the SimX scheduler (per-warp `raise_trap` / `mret`, replacing the old kill-all-warps trap behavior). Host-side ELF loading + HTIF `tohost` monitoring ([sim/common/elf_loader.cpp](sim/common/elf_loader.cpp), [sim/common/host_monitor.cpp](sim/common/host_monitor.cpp)) are wired into both simulators, which is what lets the upstream `riscv-tests` suite run natively on Vortex. Asynchronous preemption itself (preempt-from-CP, interrupts, supervisor mode, register-file/IPDOM save-restore) builds on this and is future work. See [docs/designs/trap_and_exception_foundation.md](docs/designs/trap_and_exception_foundation.md).
- **Toolchain refresh.** LLVM 20, POCL 7.0, chipStar.
- **Kernel-entry calling convention (no callee-saved spills).** `vortex.kernel` entries (`__kernel` macro, [vx_spawn2.h](sw/kernel/include/vx_spawn2.h)) skip `s0–s11`/`fs0–fs11` spills via an empty LLVM-20 callee-saved set (`ra` still saved); the KMU/`__vx_cta_entry` trampoline runs each once then `vx_tmc zero`. *Why:* generic-ABI per-CTA spills thrash the 16 KB L1 (`sgemm2` +27% cycles).
- **Versioned toolchain pipeline for CI.** [VERSION](VERSION) is the single source of truth (`VORTEX_VERSION`, `TOOLCHAIN_REV`, `GEM5_REV`); CI cache keys + installer scripts both honour it; bumping a pin rolls the CI cache.
- **Perfetto trace integration.** [ci/perfetto.py](ci/perfetto.py) renders RTL and SimX traces into Chrome Trace JSON (auto-detects flavour); see [docs/perfetto_analysis.md](docs/perfetto_analysis.md).
- **AI-agent integration via [AGENTS.md](AGENTS.md).** Canonical entry point for AI agents and human contributors — foundation rules, documentation map, build/test/design invariants.
- **Test groups.** New `--vulkan`, `--gem5`, `--hip`, `--amo`, `--tensor_sp`, `--tensor_wg`, `--dtm`, `--mpi`, `--rvc`, `--vm`, `--graphics` runners in `ci/regression.sh`; matrix expanded to `rv32` + `rv64`.
- **Performance-regression gate (`perf_gate`).** Catalog cases marked `check: perf_gate` run on rtlsim and gate against goldens in [ci/baselines/perf/](ci/baselines/perf/): retired instructions must match the baseline **exactly** (a mismatch means the workload changed, not performance), cycles must stay within ±2%, and a config hash invalidates a baseline whose run configuration drifted. The ratchet is two-sided — an improvement beyond 2% also fails until a human locks it in with `pytest ci --update-baselines` — so the goldens always state the real number. Coverage spans core, dxa, graphics, raytracing, and the tensor/tensor_sp/tensor_wg/tensor_mx families. *Why:* cycle regressions surface at the change that caused them instead of in a later benchmark sweep.
- **SimX↔RTL model-parity gate (`model_parity`).** Catalog cases marked `check: model_parity` run the same app/args/configs on **both** drivers and assert (1) identical retired-instruction counts — a mismatch is functional divergence, not a timing gap — and (2) a cycle gap within the case's tolerance. SimX is the RTL's timing model; this check keeps the two in lockstep. Known modelling gaps carry an explicit `known_issue:` reason in the catalog rather than silently passing.
- **FPGA synthesis-regression gate (`fpga_gate`).** [ci/fpga_gate.py](ci/fpga_gate.py) puts nine DUTs (cache, core, top, dxa, tcu, rtu, raster, om, tex) through Vivado synthesis + place-and-route at their target clocks and gates post-implementation Fmax and area (LUT/FF/LUTRAM/BRAM/URAM/DSP) against goldens in [ci/baselines/synthesis/xilinx/](ci/baselines/synthesis/xilinx/) (default ±5%, per-build/per-metric overrides in [ci/testcases/fpga_gate.yaml](ci/testcases/fpga_gate.yaml)). Longest-first 2-up scheduling, per-build resume-from-checkpoint stamps, and an RTL-elaboration watch that fails a config typo in minutes instead of hours. The `fpga` tier is opt-in: it runs only on the self-hosted Vivado runner (`.github/workflows/fpga_gate.yml`) or by hand, never on hosted CI; goldens are re-recorded only by a human via `--update-baseline`. *Why:* the same golden/threshold/ratchet discipline as `perf_gate`, applied to what synthesis costs (timing closure, area) rather than what execution costs (cycles).
- **ASIC synthesis-regression gate (`asic_gate`).** The open-source counterpart of the FPGA gate: [ci/asic_gate.py](ci/asic_gate.py) puts the same `hw/unittest` DUT wrappers through sv2v → Yosys → ABC → OpenSTA on ASAP7 (RVT, TT) at their target clocks and gates post-synthesis **Fmax** and **standard-cell area** against goldens in [ci/baselines/synthesis/yosys/](ci/baselines/synthesis/yosys/), recording WNS/TNS, sequential and SRAM area, cell count and power alongside. The gating machinery is now shared: [ci/synth_gate.py](ci/synth_gate.py) holds the catalog, `config_hash`, thresholds, `known_issue`, resumable sessions, scheduler and report, and `fpga_gate.py`/`asic_gate.py` are entry points that pin a tool adapter — `fpga_gate` behaviour is unchanged, config hashes included. DUTs are declared once per flow in `hw/syn/{xilinx,yosys}/dut/catalog.mk`, so `make -C hw/syn/yosys/dut om` and the gate run the same thing. The `asic` tier is opt-in and the gate runs from [.github/workflows/asic_gate.yml](.github/workflows/asic_gate.yml) — nightly, skipped when master has not moved, and **fanned out to one hosted job per DUT** because each takes 1-2 hours. *Why:* the flow needs no licence and no dedicated machine, so the discipline the `fpga_gate` applies on a self-hosted Vivado box can cover every contributor's changes. Two flows over the same modules also make a divergence between them a finding rather than noise.
  Three flow fixes fell out of building it. `run_sta.tcl` now reports `report_worst_slack` (signed) instead of deriving Fmax from `report_wns`, which clamps at zero and made every design that closed report exactly its target clock. `configure` now copies **every** `*.mk` fragment into a build tree, not just `common.mk`, so an included `catalog.mk`/`build.mk` resolves from `build/` as well as from the source tree. And each synthesis flow's mandatory defines are now `override CONFIGS +=`: a `CONFIGS=` on a **make command line** silently defeats every `CONFIGS +=` in a makefile, so the DUT dispatcher was dropping `-DSYNTHESIS -DASIC -DYOSYS` — the cache DUT synthesized to 1.08 M cells of flip-flop-inferred RAM with zero SRAM area. The Xilinx and Altera DUT flows carried the same trap (their gate passes `CONFIGS` through the environment, which appends rather than overrides, which is why it never fired there) and are hardened the same way; a command-line `CONFIGS` is now extra defines on top of the flow's, which is how it reads.
- **tests/opencl: full Rodinia suite + atomics benchmarks.** The OpenCL test tree now carries the Rodinia benchmark suite wired into CI — backprop, bfs, b+tree, cfd, dwt2d, gaussian, heartwall, hotspot, hotspot3D, hybridsort, kmeans, lavaMD, lud, myocyte, nn (nearn), nw, pathfinder, srad, and streamcluster — plus atomics benchmarks (`atomicreduce`, `histogram`, in both `tests/opencl/` and `tests/hip/`) that exercise the `A`-extension end-to-end across the L1/L2/L3 hierarchy, and the OpenCL image benchmark set (`image_*`; see the OpenCL image-support entry above). *Why:* moves OpenCL coverage from a handful of kernels to a standard, externally comparable workload suite that stresses the caches, atomics, and the image path together.
- **Hardware virtual memory (MMU v2).** RTL translation hierarchy ([hw/rtl/vm/](hw/rtl/vm/)): per-L1-cache socket TLB stage (non-blocking dTLB/iTLB + miss station), shared cluster L2 TLB (512e 4-way + megapage array), 2-walker PTW with walk cache; DCR-sourced satp, kill+report faults, page-granular allocation; `vm` CI on simx+rtlsim at XLEN 32/64. See [docs/designs/virtual_memory_subsystem.md](docs/designs/virtual_memory_subsystem.md).
- **Multi-threaded SimX.** Per-socket execution domains on lockstep worker threads (`-DSIMX_MT=<T>` via build `CONFIGS`), with cycles bit-identical across every thread count. New port-only communication API: `SimEventLink` control-plane links, KMU push dispatch matching the RTL launch bus, and framework-owned quiescence via `SimPlatform::idle()`.
- **SimX functional emulation mode.** `-DSIMX_FUNCTIONAL` (via build `CONFIGS`) selects a functional-only simulation kernel (unit latency, no backpressure, MT executor retained) behind the unchanged component API for full-speed architectural runs such as CTS conformance sweeps. Functional cycle counts are non-physical and excluded from `perf_gate`/`model_parity`.
- **[CONTRIBUTING.md](CONTRIBUTING.md)** and this changelog at the repo root.

### Changed

- **ALU, LSU and FPU scale with the issue width.** `VX_CFG_NUM_{ALU,LSU,FPU}_BLOCKS` now default to `VX_CFG_ISSUE_WIDTH` ([VX_config.toml](VX_config.toml)); `VX_CFG_NUM_SFU_BLOCKS` stays at 1.
- **Shared memory scales with the lane count.** `VX_CFG_LMEM_LOG_SIZE` is derived as `VX_CFG_LMEM_NUM_BANKS x 2KB` instead of a fixed 16KB, giving 8/16/32/64KB at NT=4/8/16/32 with bank depth constant.
- **DXA LMEM writes are counted and committed per banked row.** The SimX drain counted one write per port request instead of one per row beat, and could leave a row half-written when the second port was full; `lmem_writes` now matches rtlsim exactly.
- **LMEM window decode no longer forms an end address.** `VX_lsu_slice.sv` and `VX_tcu_agu.sv` test membership by comparing the address bits above the window, which stays correct when the window ends at the top of the address space.
- **TCU register-file bank-conflict-free mapping.** TCU micro-op generation in `TcuUopGen` (and the SimX [sim/simx/tcu/tcu_unit.cpp:1332](sim/simx/tcu/tcu_unit.cpp#L1332) bank-conflict-free formulas) permutes A / B / C operand offsets so every uop's three RF reads land in different GPR banks; separate formula classes cover sparse, dense `NT∈{4,16,64}`, and dense `NT∈{8,32}`. *Why:* drops issue-stage stall cycles to zero on the TCU MMA loop — v2.x used a naive `(step % sub_blocks) * block_size` offset that incurred bank collisions on every other uop.
- **Profiling counters are host-driven via DCR (device-side dump removed).** Kernel startup ([vx_start.S](sw/kernel/src/vx_start.S)) no longer dumps perf counters at exit; the host reads them on demand via `vx_mpm_query` → `vx_dcr_read`, gated by `VORTEX_PROFILING`. *Why:* drops perf-dump code from every kernel binary.
- **Source-tree consolidation.** `kernel/` + `runtime/` → `sw/{kernel,runtime,common}`; new `sw/common/` holds code shared by device and host (rvfloats, softfloat_ext, mem_alloc, plus the h/w-internal `gfx_render.{h,cpp}` host hardware model used only by simx). *Why:* removes include-path duplication and mirrors the `sim/{simx,common,...}` layout. Note: ABI types and downstream-visible config (`tensor_cfg.h`, the graphics on-wire types) live in `sw/kernel/include/` so they ship through the install tree; `sw/common/` is vortex-internal and never installed.
- **Downstream tools consume vortex via `$VORTEX_PATH` + pkg-config.** mesa-vortex, pocl-vortex and chipStar no longer reach into the vortex source tree (`$VORTEX_HOME`) or build tree (`$VORTEX_BUILD_DIR`) for headers or libraries. They link against the install tree produced by `make install` through `vortex-runtime.pc` / `vortex-kernel.pc`. Mesa's `vortex-runtime` option is now `vortex-path`; pocl's `-DVORTEX_PREFIX=` / `-DVORTEX_BUILD_DIR=` are replaced by `pkg_check_modules(VORTEX REQUIRED vortex-runtime)` + `-DVORTEX_PATH_{32,64}` for per-XLEN device-side bitcode builds.
- **`gfxutil.{h,cpp}` removed.** `Binning()` moved into `graphics.h` + `graphics.cpp` (now part of `libvortex.so`); the `toVX{Format,Compare,StencilOp,BlendFunc}` helpers (CGLTrace-specific test-input translators) inlined into `tests/regression/gfx_draw3d/main.cpp`, the only consumer; `ResolveFilePath` (test-asset filesystem resolver) inlined per-test, matching the `resolve_path` pattern raycast already used. *Why:* `gfxutil.h` was leaking cocogfx (`CGLTrace`, `ePixelFormat`) into what should have been vortex's public surface; eliminating it lets `graphics.h` be self-contained as the install tree requires.
- **riscv-tests `.bin` blobs removed from the source tree.** Pre-built `tests/riscv/isa/*.bin` (`c56562fe`) and `tests/riscv/benchmarks_{32,64}/*.bin` (`cd1656cf`) collapsed into a single on-demand build under [tests/riscv/common.mk](tests/riscv/common.mk) that clones upstream `riscv-tests` at a pinned commit and builds per-XLEN behind a stamp file. *Why:* drops binary blobs from version control and pins behaviour to a single upstream commit instead of stale checked-in artifacts.
- **Configuration moved to TOML.** [VX_config.toml](VX_config.toml) + [VX_types.toml](VX_types.toml) replace `hw/rtl/VX_config.vh`; [ci/gen_config.py](ci/gen_config.py) emits per-target headers (`build/hw/VX_config.vh`, `build/sw/VX_config.h`) and `-D` overrides from one source, with `expr:` / `[[enum]]` / `[[builtin]]` / `[[param]]` semantics. *Why:* gives the config typed scalars / cross-key expressions / typed enums the flat `\`define` block could not express, and decouples SimX/runtime from the RTL source tree (no more `-I$(ROOT_DIR)/hw`).
- **Configuration namespace.** All HW config macros now carry the `VX_CFG_` prefix; HW/SW layering split — `VX_config.h` is HW/sim-private. *Why:* resolves preprocessor collisions with LLVM/Clang and Verilator/SV `\`define`s, and stops HW config from leaking into kernel-side toolchain invocations.
- **No more global `toolchain_env.sh`.** Each `build/` carries its own resolved tool paths. *Why:* enables parallel multi-version Vortex worktrees on the same shell (the old `source ci/toolchain_env.sh` hijacked `$PATH`).
- **Build system.** Tool-path env vars unified on the `_PATH` suffix; shared `hw/syn/common.mk`; standardized `OPT_LEVEL` across synthesis backends; LLVM default target fixed; dead `hw/config` call dropped. *Why:* normalizes the build/synthesis surface so cross-backend changes touch one place.
- **Verilator pinned to 5.028** (was tracking the latest 5.046 release in the prebuilt). *Why:* 5.046 removed the `--xml-only` flag that `sim/opaesim/Makefile` needs for `--scope`, tightened `DEFOVERRIDE` into a hard error breaking `DEBUG=3 + -DGPR_RESET` debug builds, and rejected cvfpu's `C_PC` / `C_EXP_*` macros under `DPI_DISABLE + FPU_FPNEW` (`--config2`). 5.028 keeps all three working (commit [`f00bb142`](https://github.com/vortexgpgpu/vortex/commit/f00bb142)).
- **SimObject channels — explicit fixed-size handshaking.** Unbounded `std::queue` + blocking `push`/`pop` replaced by fixed-capacity channels + non-blocking `try_send` / `try_pop` (RTL ready/valid analog); `[[nodiscard]]` forces producers to handle backpressure at the call site. *Why:* makes SimX model true RTL backpressure (1:1 with ready/valid) so buffering bugs surface in C++ instead of only at RTL bring-up.
- **Scoreboard issue arbiter — GTO (Greedy-Then-Oldest).** `VX_scoreboard` now drives a dedicated [VX_gto_arbiter](hw/rtl/libs/VX_gto_arbiter.sv) with a `suppress` mask for warps whose target functional unit is full (they keep aging but are skipped for selection until the FU drains). v2.x used `VX_stream_arb` (round-robin). *Why:* GTO matches mainstream GPU warp-issue policy — finish the currently-running warp before switching — yielding better ILP/cache locality than naive RR.
- **Scoreboard — XREGS dependency tracking + per-FU lock for multi-uop macros.** Scoreboard gains a second plane (`inuse_xregs`) tracking FPU special registers (`fflags`, `frm`); every instruction declares `rd_xregs` / `wr_xregs` masks in decode ([VX_decode.sv:377-380](hw/rtl/core/VX_decode.sv#L377)). New `fu_lock` / `fu_unlock` instruction flags let a uop sequencer hold a functional unit across a multi-uop macro — set by [VX_tcu_uops.sv:422](hw/rtl/tcu/VX_tcu_uops.sv#L422) for WGMMA (`fu_lock=first_uop`, `fu_unlock=last_uop`) — and the scoreboard refuses to issue any other warp's uop to the locked FU until it retires. *Why:* eliminates v2.x's coarse FPU-boundary stall for `fflags`/`frm` WAW/RAW hazards, and keeps multi-uop macros atomic on one FU instance — without `fu_lock`, interleaving warps would corrupt shared FU state (WGMMA's per-block A registers + accumulator).
- **Warp scheduler — per-warp ibuffer-capacity gate.** `VX_scheduler` tracks per-warp `ibuf_full` and computes `schedule_warps = ready_warps & ~ibuf_full`, with an `all_ibuf_full ? ready_warps : preferred_warps` fallback to keep pipelines absorbing transient stalls. v2.x scheduled solely on `active_warps & ~stalled_warps`. *Why:* prevents the scheduler from issuing a warp whose decoded uops will only block on a full ibuffer downstream — wasting fetch/decode bandwidth and pushing back-pressure into the front end.
- **`__syncthreads()` (BAR opcode) now drains LSU before suspending warps** so SMEM writes commit before any post-barrier reads. Gated on `lsu_sched_drained` in [VX_wctl_unit.sv](hw/rtl/core/VX_wctl_unit.sv) and `lsu_drained()` in [sim/simx/sfu_unit.cpp](sim/simx/sfu_unit.cpp).
- BUG FIX: **SimX cache-flush parity with RTL `VX_dcr_flush`** — `ProcessorImpl::flush_caches()` ([sim/simx/processor.cpp](sim/simx/processor.cpp)) now fans out to icache + dcache + {tcache, rcache, ocache} L1 surfaces in parallel (was dcache-only), matching the RTL shared-`req`/AND-of-`done` topology in [VX_core.sv](hw/rtl/core/VX_core.sv) + [VX_graphics.sv](hw/rtl/VX_graphics.sv).
- **Sectored L2/L3 + word-size dcache banking.** L2/L3 lines doubled to `2*MEM_BLOCK` with a `MEM_BLOCK` sector (`VX_CFG_{L2,L3}_SECTOR_SIZE`) — one tag spans the line while fills/evictions transact at the bus granule, halving LLC tags. Dcache banks now derive from a reduced coalescer `WORD_SIZE` (`NUM_BANKS = NUM_REQS = footprint/word`), scaling with thread count. *Why:* cuts LLC tag area and lets dcache memory-level parallelism track `NT` without shrinking the line.

### Fixed

- **SimX arbiter input grouping.** `TxArbiter`/`TxRxArbiter` grouped inputs by `log2ceil(inputs / outputs)` where `VX_stream_arb` uses ceiling division, so a request count that is not a multiple of the output count left the trailing inputs unserved (3 cores over 2 shared icaches hangs at boot). Covered by the `cache: demo-shared-icache-odd` catalog case.