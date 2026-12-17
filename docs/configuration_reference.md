<!-- Generated from VX_config.toml by ci/gen_config_doc.py. Do not edit by hand: -->
<!-- change VX_config.toml, then run `python3 ci/gen_config_doc.py`. -->

# Configuration reference

Every hardware build knob (`VX_CFG_*`) and debug knob (`VX_DBG_*`) a user can set in
[`VX_config.toml`](../VX_config.toml), with its default and description. The TOML
is the single source of truth ([X-CFG-1](guidelines/shared/configuration.md));
this page is generated from it, and CI fails when the two differ. How the
generator resolves defaults and overrides is described in
[Build configuration system](designs/build_configuration_system.md).

**Adding or changing a knob:** edit `VX_config.toml`, with a comment line directly
above the key describing it, then regenerate this page with
`python3 ci/gen_config_doc.py` and commit both together.

Conventions:
- A default written as an expression (`$NAME` refers to another key) is computed
  when the configuration is generated; override any knob with `-D<NAME>=<value>`
  through `CONFIGS`.
- Every `VX_CFG_X_ENABLE` boolean also generates the 0/1 integer `VX_CFG_X_ENABLED`,
  except the knobs marked *no `_ENABLED` mirror* (`[[no_mirror]]` in the TOML);
  a default-true knob is turned off with `-DVX_CFG_X_DISABLE`.
- An enum knob also generates one companion per value (`VX_CFG_FPU_TYPE_DSP`).
- A knob named after a feature (`VX_CFG_X_*` for `VX_CFG_X_ENABLE`, and `VX_CFG_Y_*` for
  `VX_CFG_EXT_Y_ENABLE`) has no effect while the feature is off; one whose name does not
  say so is listed in `VX_config.toml` as `[[part_of]] KNOB = "FEATURE_ENABLE"`. The perf
  baselines' fingerprint leaves such knobs out
  ([continuous_integration.md](designs/continuous_integration.md) §3.4).
- Lowercase keys are private helpers and are not listed.
- A key whose TOML comment starts with `Derived:` is computed from other knobs and
  must not be overridden; it is not listed. Change the knobs it is derived from.

## `[platform]`

| knob | default | description |
|---|---|---|
| `VX_CFG_NUM_CLUSTERS` | `1` | Number of clusters in the device; each cluster holds NUM_CORES cores and its own L2 cache. |
| `VX_CFG_NUM_CORES` | `1` | Cores per cluster; must be a multiple of SOCKET_SIZE. |
| `VX_CFG_SOCKET_SIZE` | `1` | Cores per socket; the socket's cores share its L1 instruction and data caches, one of each per four cores. |
| `VX_CFG_RESET_DELAY` | `8` | Cycles the platform wrappers hold the GPU in reset after a host reset; rtlsim also holds and settles reset for this many cycles. |
| `VX_CFG_ICACHE_ENABLE` | `true` | Builds the L1 instruction caches; when false, NUM_ICACHES is 0 and fetches pass through uncached to the next level. |
| `VX_CFG_DCACHE_ENABLE` | `true` | Builds the L1 data caches; when false, NUM_DCACHES is 0 and LSU requests pass through uncached to the next level. |
| `VX_CFG_LMEM_ENABLE` | `true` | Builds the per-core local (shared) memory that the LSU routes local-address accesses to; DXA requires it. |
| `VX_CFG_L2_ENABLE` | `false` | Builds the per-cluster L2 cache shared by the cluster's sockets; when false the L2 is a passthrough. |
| `VX_CFG_L3_ENABLE` | `false` | Builds the device-wide L3 cache shared by all clusters; when false the L3 is a passthrough. |
| `VX_CFG_DISPLAY_ENABLE` | `false` | Display engine: a scanout CRTC beside the CP for platforms with a video output. |
| `VX_CFG_CLOCK_GATING_ENABLE` | `false` | Gates the clock of idle cores and caches through integrated clock-gating cells; ASIC flows only, every other flow refuses it. |

## `[isa]`

| knob | default | description |
|---|---|---|
| `VX_CFG_VM_ENABLE` | `false` | Builds virtual memory: the per-socket MMUs and L1 TLBs, the cluster L2 TLB and page-table walkers for Sv32/Sv39 translation. |
| `VX_CFG_EXT_D_ENABLE` | `$VX_CFG_XLEN_64` | Enables the RISC-V D extension (double-precision floating point) by setting FLEN to 64; on by default at XLEN 64. |
| `VX_CFG_EXT_M_ENABLE` | `true` | Enables the RISC-V M extension: integer multiply and divide instructions. |
| `VX_CFG_EXT_F_ENABLE` | `true` | Enables the RISC-V F extension: single-precision floating-point instructions, the FP register file and the FPU. |
| `VX_CFG_EXT_C_ENABLE` | `false` | Enables the RISC-V C extension: 16-bit compressed instructions, expanded by a decompressor in the fetch stage. |
| `VX_CFG_EXT_A_ENABLE` | `false` | Enables the RISC-V A extension: LR/SC and AMO read-modify-write atomics, executed at the last-level cache or local-memory bank. |
| `VX_CFG_EXT_ZACAS_ENABLE` | `false` | Zacas: native compare-and-swap (amocas). Requires the A extension -- it adds an atomic, it does not replace the set. Off by default because it widens the memory request with a comparand operand. |
| `VX_CFG_EXT_AMO64_ENABLE` | `false` | 64-bit atomics on a 32-bit hart. The .D encodings of the read-modify-write atomics, and of Zacas amocas.d, operate on even-aligned register pairs (rd/rd+1, rs2/rs2+1), the pairing Zacas defines for amocas.d on RV32. LR.D and SC.D stay illegal. Requires the A extension and XLEN=32 (a 64-bit hart has the .D forms natively). Without it, a .D atomic on a 32-bit hart traps as illegal. |
| `VX_CFG_EXT_ZICOND_ENABLE` | `true` | Enables the Zicond extension: the czero.eqz and czero.nez integer conditional-zero instructions in the ALU. |
| `VX_CFG_EXT_ZFHMIN_ENABLE` | `false` | Zfhmin: half-precision load/store, move and fp16<->fp32/fp64 conversion (no half arithmetic). Requires F. |
| `VX_CFG_EXT_TCU_ENABLE` | `false` | Builds the tensor core unit, which executes warp matrix multiply-accumulate (WMMA) instructions on an FEDP array. |
| `VX_CFG_EXT_DMA_ENABLE` | `false` | Reserved for a DMA extension: no RTL, SimX or software source reads it yet. |
| `VX_CFG_EXT_DXA_ENABLE` | `false` | Builds the DXA engine: asynchronous tiled global-to-shared memory copies with multicast, issued through the SFU; requires LMEM_ENABLE. |
| `VX_CFG_EXT_TEX_ENABLE` | `false` | Builds the texture sampler units (vx_tex instructions) with their texture caches, attached to the cores through the SFU. The unit always has descriptor-mode TEX (misa bit 32+22): a vx_tex may name a texture by the address of its in-memory descriptor (VX_CSR_TEX_DESC) instead of a DCR stage, so compute, ray-tracing and bindless shaders reach the unit; descriptors come through the tcache into the unit's texture-state store, which also holds the DCR stages. |
| `VX_CFG_EXT_TEX_FMT_ENABLE` | `$VX_CFG_EXT_TEX_ENABLE` | TEX format extension (ff_tex): the TEX unit decodes the block-compressed formats BC1-7, the half-float and packed-float formats (R16F, RG16F, RGBA16F, R11G11B10F, RGB9E5), sRGB and snorm 8-bit, and the 8-bit and 16-bit packed colour formats in the canonical (llvmpipe) layout, so they sample in place instead of through the software sampler or an A8R8G8B8 pack. On with TEX (-DVX_CFG_EXT_TEX_FMT_DISABLE builds the unit without it). A descriptor's FORMAT and LAYOUT use this extension's encodings: without it a descriptor samples the fixed-function formats from a packed mip chain. |
| `VX_CFG_TEX_FMT_BPTC_ENABLE` | `true` | With TEX_FMT, the BC6H and BC7 (BPTC) decoders, the format extension's largest blocks; off, those formats sample in software (misa bit 20 clear). |
| `VX_CFG_EXT_RASTER_ENABLE` | `false` | Builds the cluster-level rasterizer units that generate fragments and launch them on the cores, with their raster caches. |
| `VX_CFG_EXT_GEOM_ENABLE` | `false` | Fixed-function geometry front end in the RASTER unit: the engine reads a draw's pipe_arg_t (VX_DCR_GEOM_ARG), assembles, clips, culls and sets up its primitives itself and walks them in API order, in place of the SIMT setup and binning launches. A build option independent of RASTER being on (RASTER without it keeps the SIMT setup path), but it requires RASTER (a [[require]] rule: GEOM without RASTER stops at the generated config header). The driver uses it only when the device reports VX_ISA_EXT_GEOM (misa 32+21) and RASTER. Off by default. |
| `VX_CFG_EXT_OM_ENABLE` | `false` | Builds the cluster-level output merger units: depth, stencil and blend for exported fragments, with their framebuffer caches. |
| `VX_CFG_EXT_OM_SRGB_ENABLE` | `$VX_CFG_EXT_OM_ENABLE` | OM_SRGB (misa ext bit 18): the output merger converts an SRGB8A8 attachment itself (decode before the blend, encode after). On with the OM by default; -DVX_CFG_EXT_OM_SRGB_DISABLE builds a merger without it. |
| `VX_CFG_EXT_RTU_ENABLE` | `false` | Builds the ray-tracing units: asynchronous BVH traversal and ray-geometry tests (vx_rt instructions) with their BVH caches. |
| `VX_CFG_EXT_TFU_ENABLE` | `false` | Builds the TFU inside the SFU: approximate rcp, rsqrt, exp2, log2, sinpi, cospi and tanh instructions on custom-2; requires F. |
| `VX_CFG_EXT_LDST_WIDE_ENABLE` | `false` | Wide loads and stores (vx_flw.d/.q, vx_fsw.d/.q): 2 or 4 consecutive words to or from an aligned FP register group, one flw/fsw uop per word. Requires F with FLEN 32 (no D). |
| `VX_CFG_EXT_LDST_MATRIX_ENABLE` | `false` | Matrix loads and stores (vx_ldm, vx_stm): a warp's matrix fragment, one flw/fsw uop per register, in the fragment register layout the TCU reads. Requires F; does not require the TCU. |
| `VX_CFG_VLEN` | `$VX_CFG_XLEN * 4` | Vector register length in bits (4 x XLEN), reserved for the vector unit: no RTL, SimX or software source reads it yet. |

## `[pipeline]`

| knob | default | description |
|---|---|---|
| `VX_CFG_NUM_WARPS` | `4` | Warps per core; also bounds the CTAs a core holds at once. |
| `VX_CFG_NUM_THREADS` | `4` | Threads per warp; a power of two. |
| `VX_CFG_NUM_BARRIERS` | `8` | Barrier IDs per CTA in each core's barrier unit; also the number of device-wide global barriers. |
| `VX_CFG_MAX_BAR_EVENTS` | `32` | Largest pending transaction-event count a barrier tracks (expect_tx and async-copy completions); sets the event counter width. |
| `VX_CFG_BAR_ARRIVE_TX` | `0` | 1 = an expect_tx (rs2[31]) with rs2[30] set also arrives once on its barrier after adding rs2[29:0] transactions, as mbarrier.arrive.expect_tx in one instruction, on a one-arrival barrier (the RTL asserts it); 0 = rs2[30] is part of the count. |
| `VX_CFG_IBUF_SIZE` | `4` | Instruction buffer entries per warp between decode and issue. |
| `VX_CFG_DISPATCH_QUEUE_SIZE` | `4` | Dispatch queue depth per execution unit; the scoreboard issues to a unit only while it holds one of its dispatch credits: one per entry, except the ALU and FPU (VX_CFG_DISPATCH_ALU_CREDITS, VX_CFG_DISPATCH_FPU_CREDITS). |
| `VX_CFG_ISSUE_WIDTH` | `pow(2, clog2(up($VX_CFG_NUM_WARPS / 16)))` | A power of two: a warp's issue slice is the low bits of its id. |
| `VX_CFG_FETCH_WIDTH` | `$VX_CFG_ISSUE_WIDTH & -$VX_CFG_ISSUE_WIDTH` | Fetch slices, each scheduling and fetching its own warps through its own fetch L0, or its own icache port with the L0 off: a power of two that divides ISSUE_WIDTH. One per issue slice by default (the largest power of two dividing ISSUE_WIDTH). |
| `VX_CFG_DISPATCH_ALU_CREDITS` | `max($VX_CFG_DISPATCH_QUEUE_SIZE, min(8, ($VX_CFG_NUM_WARPS // $VX_CFG_ISSUE_WIDTH) & -8))` | Dispatch credits of the ALU per issue slice, at least DISPATCH_QUEUE_SIZE: ops in flight from issue until the unit takes them, through the operand read as well as the queue. More credits than queue entries keep the unit fed through the operand read; an op that then finds its queue full waits at the operand collector's output. With 8 or more warps per issue slice the default is 8; with fewer it is the queue depth. Units without their own knob keep one per entry. |
| `VX_CFG_DISPATCH_FPU_CREDITS` | `max($VX_CFG_DISPATCH_QUEUE_SIZE, min(8, ($VX_CFG_NUM_WARPS // $VX_CFG_ISSUE_WIDTH) & -8))` | Dispatch credits of the FPU per issue slice (with the F extension), as VX_CFG_DISPATCH_ALU_CREDITS for the ALU. |
| `VX_CFG_SIMD_WIDTH` | `$VX_CFG_NUM_THREADS` | Lanes of an issue slice's datapath; a warp issues in NUM_THREADS / SIMD_WIDTH SIMD slices. |
| `VX_CFG_NUM_OPCS` | `1` | Operand collectors per issue slice (ISSUE_WIDTH x NUM_OPCS in the core). The scoreboard issues only while the target unit holds a dispatch credit, so a collector waits on a busy unit only for the ALU and FPU credits beyond their queue depth; more collectors only hide register bank conflicts. |
| `VX_CFG_NUM_GPR_BANKS` | `4` | Register-file banks per operand collector; operands in the same bank are read in different cycles. |
| `VX_CFG_NUM_VGPR_BANKS` | `2` | Vector register-file banks, reserved for the vector unit: no RTL, SimX or software source reads it yet. |

## `[memory]`

| knob | default | description |
|---|---|---|
| `VX_CFG_MEM_BLOCK_SIZE` | `64` | Memory block size in bytes: the L1 line size and the L2/L3 sector (fill) size. |
| `VX_CFG_MEM_ADDR_WIDTH` | `48 if $VX_CFG_XLEN_64 else 32` | Device memory byte-address width in bits: 48 at XLEN 64, else 32. |
| `VX_CFG_L1_LINE_SIZE` | `$VX_CFG_MEM_BLOCK_SIZE` | L1 block = memory bus (MEM_BLOCK), shared by icache/dcache/gfx + L2 input word. L2/L3 are sectored: a doubled line halves tags while the sector (= MEM_BLOCK) stays the fill/transaction granule. When a level is disabled it is a passthrough and forwards the upstream granule unchanged. |
| `VX_CFG_L2_LINE_SIZE` | `(2 * $VX_CFG_MEM_BLOCK_SIZE) if $VX_CFG_L2_ENABLE else $VX_CFG_L1_LINE_SIZE` | L2 cache line size in bytes: two memory blocks (two sectors) when the L2 is enabled, else the L1 line size. |
| `VX_CFG_L2_SECTOR_SIZE` | `$VX_CFG_MEM_BLOCK_SIZE if $VX_CFG_L2_ENABLE else $VX_CFG_L1_LINE_SIZE` | L2 sector size in bytes, the L2 fill and memory-transaction granule: one memory block when enabled, else the L1 line size. |
| `VX_CFG_L3_LINE_SIZE` | `(2 * $VX_CFG_MEM_BLOCK_SIZE) if $VX_CFG_L3_ENABLE else $VX_CFG_L2_SECTOR_SIZE` | L3 cache line size in bytes: two memory blocks (two sectors) when the L3 is enabled, else the L2 sector size. |
| `VX_CFG_L3_SECTOR_SIZE` | `$VX_CFG_MEM_BLOCK_SIZE if $VX_CFG_L3_ENABLE else $VX_CFG_L2_SECTOR_SIZE` | L3 sector size in bytes, the L3 fill and memory-transaction granule: one memory block when enabled, else the L2 sector size. |

## `[platform_memory]`

| knob | default | description |
|---|---|---|
| `VX_CFG_PLATFORM_MEMORY_NUM_BANKS` | `2` | External memory banks (AXI memory ports) of the platform; the simulators model one DRAM channel per bank. |
| `VX_CFG_PLATFORM_MEMORY_ADDR_WIDTH` | `48 if $VX_CFG_XLEN_64 else 32` | Byte-address width in bits of the platform memory across all banks: 48 at XLEN 64, else 32. |
| `VX_CFG_PLATFORM_MEMORY_DATA_SIZE` | `64` | Data width in bytes of each platform memory bank's port. |
| `VX_CFG_PLATFORM_MEMORY_INTERLEAVE` | `1` | 1 selects the memory bank from the low block-address bits (block interleaving); 0 from the top bits, one contiguous range per bank. |
| `VX_CFG_PLATFORM_MEMORY_PEAK_BW` | `460000` | 460 GB/s |
| `VX_CFG_PLATFORM_CLOCK_RATE` | `400` | Core clock in MHz, reported to software as the device clock rate and used by the DRAM model and the miss-tracking depth sizing. |
| `VX_CFG_PLATFORM_MEMORY_TYPE` | `"HBM2"` | DRAM the simulators model behind each memory bank (one channel per bank), as a data sheet gives it: the JEDEC standard, its data rate (MT/s per pin), the fixed read latency added for the PHY, controller and interconnect (core cycles), and the requests a channel holds in flight (0 = unbounded). Simulation-only: the RTL never reads them. The default clocks the DRAM with the core: 14 cycles for an idle open-row read, 26 for a row conflict, one 64 B block per cycle at peak; profiles set their own. Values: `"HBM2", "HBM3", "GDDR6"`. |
| `VX_CFG_PLATFORM_MEMORY_DATA_RATE` | `2 * $VX_CFG_PLATFORM_CLOCK_RATE` | Simulated DRAM data rate in MT/s per pin; simulation only, default twice the core clock. |
| `VX_CFG_PLATFORM_MEMORY_LATENCY` | `0` | Fixed read latency in core cycles the simulated DRAM adds for PHY, controller and interconnect; also sizes the miss-tracking depths. |
| `VX_CFG_PLATFORM_MEMORY_QUEUE_SIZE` | `0` | Requests each simulated DRAM channel holds in flight; 0 means unbounded. Simulation only. |

## `[alu]`

| knob | default | description |
|---|---|---|
| `VX_CFG_NUM_ALU_LANES` | `$VX_CFG_SIMD_WIDTH` | Lanes per ALU block; must divide SIMD_WIDTH, and a narrower ALU runs each SIMD slice in several passes. |
| `VX_CFG_NUM_ALU_BLOCKS` | `$VX_CFG_ISSUE_WIDTH` | ALU blocks per core; warp wid uses block wid mod NUM_ALU_BLOCKS. Defaults to ISSUE_WIDTH. |
| `VX_CFG_IMUL_DPI_ENABLE` | `false` | Simulation only (SV_DPI, not SYNTHESIS; ignored by synthesis): integer multiply computed by a DPI C model behind a LATENCY_IMUL pipeline, instead of the hardware's 32-bit multiplier (in passes at XLEN 64). Faster to simulate, but its cycles are not the hardware's, so off by default: rtlsim simulates the RTL that ships, and SimX times what each setting builds. |
| `VX_CFG_IDIV_DPI_ENABLE` | `false` | Simulation only, as IMUL_DPI: integer divide computed by a DPI C model behind a LATENCY_IMUL pipeline, instead of the hardware's iterative divider; off by default. |

## `[sfu]`

| knob | default | description |
|---|---|---|
| `VX_CFG_NUM_SFU_LANES` | `$VX_CFG_SIMD_WIDTH` | Lanes per SFU block; must divide SIMD_WIDTH, and a narrower SFU runs each SIMD slice in several passes. |
| `VX_CFG_NUM_SFU_BLOCKS` | `1` | SFU blocks per core; warp wid uses block wid mod NUM_SFU_BLOCKS. Defaults to 1. |

## `[lsu]`

The mem-side queue depth is not a knob: it sets the dcache-facing tag-id width and must cover the outstanding pool, so each implementation derives it internally from the pool size.

| knob | default | description |
|---|---|---|
| `VX_CFG_NUM_LSU_LANES` | `$VX_CFG_SIMD_WIDTH` | Lanes per LSU block, and the number of local-memory banks; must divide SIMD_WIDTH. |
| `VX_CFG_NUM_LSU_BLOCKS` | `$VX_CFG_ISSUE_WIDTH` | LSU blocks per core; warp wid uses block wid mod NUM_LSU_BLOCKS. Defaults to ISSUE_WIDTH. |
| `VX_CFG_LSU_STACK_INTERLEAVE_ENABLE` | `true` | Interleave the per-thread stacks by word, so a warp-wide access to one frame slot fills a single line instead of one same-bank line per thread. |
| `VX_CFG_LSU_LINE_SIZE` | `min($VX_CFG_NUM_LSU_LANES * ($VX_CFG_XLEN / 8), $VX_CFG_L1_LINE_SIZE)` | LSU packet size in bytes, min(lanes x XLEN/8, L1 line); sizes the LSU memory-side queue and the outstanding-load pool limit. |
| `VX_CFG_LSU_QUEUE_IN_SIZE` | `max(4, 2 * ($VX_CFG_SIMD_WIDTH // $VX_CFG_NUM_LSU_LANES))` | Depth of each LSU block's input staging queue, in whole requests with every lane's address and data. |
| `VX_CFG_LSU_PENDING_SIZE` | `min($VX_CFG_LSU_PENDING_LIMIT, max(8, 2 * $VX_CFG_NUM_WARPS * ($VX_CFG_SIMD_WIDTH // $VX_CFG_NUM_LSU_LANES)))` | Outstanding-load pool (MLP depth): decoupled from the input staging queue and provisioned for miss-latency hiding (~2 in-flight loads per warp), bounded by LSU_PENDING_LIMIT. |

## `[fpu]`

| knob | default | description |
|---|---|---|
| `VX_CFG_FPU_TYPE` | `('STD' if $ASIC else 'DSP') if $SYNTHESIS else ('DPI' if $dpi_is_enabled else 'STD')` | string enum: 'DPI'\|'DSP'\|'FPNEW'\|'STD'; synth ASIC=>STD FPGA=>DSP, sim DPI/STD Values: `"DPI", "DSP", "FPNEW", "STD"`. |
| `VX_CFG_NUM_FPU_LANES` | `$VX_CFG_SIMD_WIDTH` | Lanes per FPU block; must divide SIMD_WIDTH, and a narrower FPU runs each SIMD slice in several passes. |
| `VX_CFG_NUM_FP64_LANES` | `$VX_CFG_NUM_FPU_LANES` | FP64 lanes per FPU block. A GPU builds few FP64 units per SM, so FP64 runs at a fraction of the FP32 rate. Below NUM_FPU_LANES (FLEN 64 only), FP64 operations serialize onto a narrow FP64 datapath of this many lanes beside an FP32-only datapath of NUM_FPU_LANES lanes; equal keeps one shared FP32/FP64 datapath. |
| `VX_CFG_NUM_FPU_BLOCKS` | `$VX_CFG_ISSUE_WIDTH` | FPU blocks per core; warp wid uses block wid mod NUM_FPU_BLOCKS. Defaults to ISSUE_WIDTH. |
| `VX_CFG_FPU_QUEUE_SIZE` | `$VX_CFG_FMA_LATENCY + 2` | FPU requests each FPU block keeps in flight: the depth of its tag store. A request holds its tag for FMA_LATENCY + 2 cycles, from issue until its result commits, so this keeps the FMA pipeline full at one request per cycle. |
| `VX_CFG_FPU_USE_DSP` | `1 if ($SYNTHESIS and not $ASIC) else 0` | Map the soft FPU (STD) mantissa multipliers onto DSP48: on for FPGA synth, off for ASIC/sim (mirrors VX_CFG_TCU_USE_DSP). Single source of truth. |
| `VX_CFG_FMA_LATENCY` | `$fma_latency_xil if $fpu_dsp_vivado else (4 if ($fpu_dsp_quartus and $fpu_acl_f32) else (12 if $VX_CFG_EXT_D_ENABLE else 8))` | FP fused multiply-add pipeline latency in cycles, derived per FPU backend: the vendor core's on DSP builds (the Altera core is F32 only), the soft unit's otherwise. |
| `VX_CFG_FDIV_LATENCY` | `16 if $VX_CFG_FPU_TYPE_FPNEW else ($fdiv_latency_dsp if $VX_CFG_FPU_TYPE_DSP else $fdiv_latency_std)` | FP divide pipeline latency in cycles, derived per FPU backend; the STD backend's shared divide/square-root unit also uses it for square root. |
| `VX_CFG_FSQRT_LATENCY` | `16 if $VX_CFG_FPU_TYPE_FPNEW else ($fsqrt_latency_dsp if $VX_CFG_FPU_TYPE_DSP else $fsqrt_latency_std)` | FP square-root pipeline latency in cycles, derived per FPU backend; read by the DSP, DPI and FPNEW backends and SimX. |
| `VX_CFG_FNCP_LATENCY` | `2` | Latency in cycles of the FP non-computational unit: sign injection, min/max, compare, classify and moves. |
| `VX_CFG_FCVT_LATENCY` | `5` | Latency in cycles of FP conversions, plus one cycle at XLEN 64. |
| `VX_CFG_FMA_F32_LATENCY` | `$VX_CFG_FMA_LATENCY if $VX_CFG_FPU_TYPE_FPNEW else (16 if $fpu_dsp_vivado else (4 if $fpu_dsp_quartus else 8))` | FMA latency in cycles of the FP32-only datapath beside a narrow FP64 one (NUM_FP64_LANES < NUM_FPU_LANES): it has no FP64 hardware, so it runs at FP32's own depth, FMA_LATENCY at FLEN 32. FPNEW stays one multi-format core, at FMA_LATENCY. |
| `VX_CFG_FDIV_F32_LATENCY` | `16 if $VX_CFG_FPU_TYPE_FPNEW else ((15 if $QUARTUS else (28 if $VIVADO else 17)) if $VX_CFG_FPU_TYPE_DSP else 17)` | Divide latency in cycles of that FP32-only datapath: FDIV_LATENCY at FLEN 32. |
| `VX_CFG_FSQRT_F32_LATENCY` | `16 if $VX_CFG_FPU_TYPE_FPNEW else ((10 if $QUARTUS else (28 if $VIVADO else 17)) if $VX_CFG_FPU_TYPE_DSP else 17)` | Square-root latency in cycles of that FP32-only datapath: FSQRT_LATENCY at FLEN 32. |
| `VX_CFG_FPU_FMA64_SPLIT` | `1 if ($VX_CFG_EXT_D_ENABLE and ($fpu_dsp_vivado or $fpu_dsp_quartus)) else 0` | DSP backend at FLEN 64, 1 or 0: F64 FMAs run on a pool of F64-only cores at FMA_LATENCY beside F32-only cores at FMA_F32_LATENCY, instead of every FMA core holding both and padding F32 to the F64 depth. On by default where the F32 core is a fixed-latency vendor core, which the pad would otherwise waste: the split moves the same cores apart. |
| `VX_CFG_FPU_FDIVSQRT64_SPLIT` | `1 if ($VX_CFG_EXT_D_ENABLE and $fpu_dsp_vivado) else 0` | DSP backend at FLEN 64, 1 or 0: the same for divide and square root, F32 at FDIV/FSQRT_F32_LATENCY and F64 at FDIV/FSQRT_LATENCY; on by default with the Xilinx cores, the only vendor F64 divide and square root. |
| `VX_CFG_FMA_PE_RATIO` | `1` | Lanes per processing element of each FPU class: a class serves its lanes on NUM_FPU_LANES / ratio PEs (at least one), so an instruction holds the FPU's input for that many cycles. FMA64 sets the F64 FMA rate on its own; when it differs from FMA, the F64 FMAs get a separate pool of F64-only PEs. |
| `VX_CFG_FMA64_PE_RATIO` | `1` | FPU lanes per F64 FMA processing element; when its element count differs from FMA_PE_RATIO's, F64 FMAs get a separate pool. |
| `VX_CFG_FDIV_PE_RATIO` | `1` | FPU lanes per FP divide processing element; a request holds the FPU input for that many cycles. The STD backend requires FSQRT_PE_RATIO equal. |
| `VX_CFG_FSQRT_PE_RATIO` | `1` | FPU lanes per FP square-root processing element; the STD backend requires it to equal FDIV_PE_RATIO. |
| `VX_CFG_FCVT_PE_RATIO` | `1` | FPU lanes per FP conversion processing element; a request holds the FPU input for that many cycles. |
| `VX_CFG_FNCP_PE_RATIO` | `1` | FPU lanes per FP non-computational processing element; a request holds the FPU input for that many cycles. |

## `[tfu]`

| knob | default | description |
|---|---|---|
| `VX_CFG_NUM_TFU_LANES` | `1` | TFU datapath lanes inside the SFU; the SFU's lanes are serialized onto them. |

## `[amo]`

| knob | default | description |
|---|---|---|
| `VX_CFG_AMO_RS_SIZE` | `max($VX_CFG_NUM_WARPS, up($VX_CFG_NUM_CORES * $VX_CFG_NUM_WARPS / $VX_CFG_L2_NUM_BANKS))` | LR/SC reservation stations per LLC bank; line-indexed in BRAM, eviction yields legal spurious SC failures |

## `[vpu]`

| knob | default | description |
|---|---|---|
| `VX_CFG_NUM_VPU_LANES` | `$VX_CFG_SIMD_WIDTH` | Lanes per vector-unit block, reserved for the vector unit: no RTL, SimX or software source reads it yet. |
| `VX_CFG_NUM_VPU_BLOCKS` | `1` | Vector-unit blocks per core, reserved for the vector unit: no RTL, SimX or software source reads it yet. |

## `[vm]`

| knob | default | description |
|---|---|---|
| `VX_CFG_TLB_SIZE` | `32` | VM page-table format is a HW<->SW contract, moved to VX_types.toml [vm]; TLB depth stays here. |
| `VX_CFG_DTLB_SIZE` | `16` | L1 TLB stage (per core): D-side / I-side entries and the per-instance miss station depth (distinct outstanding VPN misses). |
| `VX_CFG_ITLB_SIZE` | `8` | Entries in each socket's instruction-side L1 TLB (iMMU), fully associative. |
| `VX_CFG_L1_TLB_MSHR_SIZE` | `4` | Miss-station entries per L1 TLB: distinct virtual page numbers that can miss at once. |
| `VX_CFG_UTLB_SIZE` | `8` | Socket unit MMU: one TLB per socket for the socket-resident units' memory ports (TEX tcache misses, RTU rtcache misses, DXA gmem reads), kept apart from the dTLB so texture and BVH traffic cannot evict the cores' translations. |
| `VX_CFG_CTLB_SIZE` | `8` | Cluster unit MMU: one TLB per cluster for the rcache and ocache memory ports (raster and OM), a client of the cluster TLB like a socket. |
| `VX_CFG_L2_TLB_SIZE` | `512` | Shared cluster TLB and page-table walker complex. |
| `VX_CFG_L2_TLB_NUM_WAYS` | `4` | Associativity of the cluster L2 TLB's set array of L2_TLB_SIZE entries. |
| `VX_CFG_L2_TLB_MEGA_SIZE` | `8` | Entries in the cluster L2 TLB's fully associative superpage array, probed beside the set array. |
| `VX_CFG_L2_TLB_MSHR_SIZE` | `8` | Miss-station entries of the cluster L2 TLB: distinct page misses walked at once, each shared by all requesters of that page. |
| `VX_CFG_L2_TLB_LATENCY` | `4` | Lookup pipeline depth of the cluster L2 TLB, in cycles. |
| `VX_CFG_PTW_NUM_WALKERS` | `2` | Independent page-table walkers per cluster. |
| `VX_CFG_PTW_WALK_CACHE_SIZE` | `16` | Entries of the direct-mapped page-walk cache of last-level page-table pointers, which lets a walk skip to the leaf fetch. |
| `VX_CFG_VM_PINNED_REGION_SIZE` | `0x10000000` | 256 MB |

## `[cache]`

| knob | default | description |
|---|---|---|
| `VX_CFG_CP_LLC_CLIENT` | `1` | The command processor's DMA becomes a client of the last-level cache, which is then the point of coherence for host transfers: they need no cache flush. Only a last-level cache that alone serves every core can take it (an L2 with one cluster, or an L3); VX_CFG_CP_ON_LLC is set where it took effect. |

## `[l1cache]`

| knob | default | description |
|---|---|---|
| `VX_CFG_ICACHE_SIZE` | `16384` | Instruction cache: total capacity in bytes. |
| `VX_CFG_ICACHE_NUM_WAYS` | `4` | Instruction cache: set associativity, in ways. |
| `VX_CFG_ICACHE_REPL_POLICY` | `$__cache_repl_fifo` | Instruction cache: replacement policy; 0 = random, 1 = FIFO, 2 = pseudo-LRU. |
| `VX_CFG_ICACHE_MSHR_SIZE` | `16` | Instruction cache: MSHR entries per bank, the missed requests a bank can keep outstanding. |
| `VX_CFG_ICACHE_MRSQ_SIZE` | `0` | Instruction cache: memory response queue depth, in entries, between each memory port and the bank fill path; 0 = no queue. |
| `VX_CFG_ICACHE_MREQ_SIZE` | `0` | mem-request queue depth override; 0 = bank-derived minimum, raise to add slots |
| `VX_CFG_ICACHE_CRSQ_SIZE` | `0` | Instruction cache: extra core response queue slots per bank above the two-entry minimum; the depth rounds up to a power of two. |
| `VX_CFG_ICACHE_MEM_PORTS` | `1` | Instruction cache: memory-side ports in the SimX model; the RTL icache always has one. |
| `VX_CFG_ICACHE_LAUNCH_KEEP` | `0` | Instruction cache: a kernel-boundary cache flush leaves the instruction caches (and fetch L0s) valid when no code can have changed since their last invalidation (no transfer into device memory, no remap, no imported page), as a launch without INVALIDATE_INSTRUCTION_CACHE; 0 = every flush invalidates them. |
| `VX_CFG_ICACHE_L0_ENABLE` | `true` | Fetch L0: each fetch slice keeps icache lines, filled in 8-byte beats, and answers a fetch that hits there the cycle after fetch sends it. A warp fetches again only after its instruction is decoded, so with few warps per slice the icache's round trip bounds issue. The slices' L0s share one icache port. |
| `VX_CFG_ICACHE_L0_LINES` | `32` | Fetch L0 lines per fetch slice, in two-way sets: a power of two, at least 4. |
| `VX_CFG_ICACHE_L0_FETCH_GROUP` | `1` | Instructions a fetch L0 hit returns, the aligned group around the fetched one: 1, or 2 (one beat of the L0's data RAM) with the L0 and without the C extension. Decode takes the warp's following words of the group, one a cycle, before it releases the warp, until a stalling instruction, the group's end or the room in the warp's instruction buffer. |
| `VX_CFG_ICACHE_NUM_BANKS` | `1 if $VX_CFG_ICACHE_L0_ENABLE else pow(2, clog2($VX_CFG_FETCH_WIDTH))` | banks behind the fetch-slice request ports; with the fetch L0 the slices share one port, which a bank serves |
| `VX_CFG_ICACHE_READ_MERGE` | `1` | Merge same-line fetches from the core's slices in the same cycle into one bank access; the response goes to every merged slice, each with its word. It acts only with the fetch L0 off and more than one fetch slice: with the L0 the slices share one icache port. |
| `VX_CFG_ICACHE_LATENCY` | `2 + int($VX_CFG_ICACHE_NUM_BANKS > 8) + max(0, clog2($VX_CFG_ICACHE_SIZE) - clog2(16384))` | Instruction cache: bank pipeline depth in cycles, at least 2; 2 at 16 KB, plus one per doubling of size above that, plus one with more than eight banks, whose data-array enables and address spread too far to follow the tag compare in one cycle, so a third stage defers the array (as the D-cache's). |
| `VX_CFG_ICACHE_LAUNCH_PREFETCH` | `0` | Instruction cache: lines read from the startup PC, within its 4 KB page, when the first CTA reaches a core after a cache flush (a launch program prefetch); 0 = none. |
| `VX_CFG_DCACHE_SIZE` | `16384` | Data cache: total capacity in bytes. |
| `VX_CFG_DCACHE_NUM_WAYS` | `4` | Data cache: set associativity, in ways. |
| `VX_CFG_DCACHE_WORD_SIZE` | `min($VX_CFG_L1_LINE_SIZE, min($VX_CFG_MEM_BLOCK_SIZE, ($VX_CFG_XLEN / 8) * pow(2, (clog2($VX_CFG_NUM_LSU_LANES) + 1) / 2)))` | Coalescer/bank granule (banks = footprint/word, NUM_BANKS = NUM_REQS). Word is reduced ~sqrt(lanes) below the block so banks scale for MLP while the word/bus stays moderate: NT 1/2/4/8/16/32/64 -> word 4/8/8/16/16/32/32, banks 1/1/2/2/4/4/8. |
| `VX_CFG_DCACHE_WRITEBACK` | `int($dcache_is_llc and $single_core)` | Data cache: 1 = write-back, 0 = write-through; derived on only when the dcache is the last-level cache of a single-core build. |
| `VX_CFG_DCACHE_DIRTYBYTES` | `$VX_CFG_DCACHE_LAZY_FETCH` | LAZY_FETCH: a store miss allocates its line without a fill and a later read fetches and merges under the dirty bytes (write-validate, as GPU L2s do). It is on wherever the cache is a write-back LLC, the only place it is legal. It needs the per-byte dirty masks, so it turns DIRTYBYTES on; DIRTYBYTES alone keeps fetch-on-write. The same pair exists for L2 and L3. |
| `VX_CFG_DCACHE_LAZY_FETCH` | `int($VX_CFG_DCACHE_WRITEBACK and $dcache_is_llc)` | Data cache: a store miss allocates its line without a fill and a later read merges memory data under the dirty bytes; needs a write-back LLC. |
| `VX_CFG_DCACHE_REPL_POLICY` | `$__cache_repl_fifo` | Data cache: replacement policy; 0 = random, 1 = FIFO, 2 = pseudo-LRU. |
| `VX_CFG_DCACHE_MSHR_SIZE` | `clamp(pow(2, clog2(($l1_mem_bytes_in_flight + $dcache_inflight_bytes - 1) // $dcache_inflight_bytes)), 16, 64) if $VX_CFG_DCACHE_ENABLE else 16` | Misses per bank: the bank's share of the memory bytes in flight, in sectors, rounded up to a power of two, here and at the L2 and L3. The floor is the depth a platform without a memory latency, or a disabled level, gets. |
| `VX_CFG_DCACHE_SECTOR_SIZE` | `$VX_CFG_L1_LINE_SIZE` | Data cache: sector size in bytes, the fill and memory-request granule; defaults to the L1 line size, so the dcache is unsectored. |
| `VX_CFG_DCACHE_LATENCY` | `2 + int($VX_CFG_DCACHE_NUM_BANKS > 8) + max(0, clog2($VX_CFG_DCACHE_SIZE) - clog2(16384))` | Data cache: bank pipeline depth in cycles, at least 2; 2 at 16 KB, plus one per doubling of size above that, plus one with more than eight banks (as the instruction cache's). |
| `VX_CFG_L1_LINK_LATENCY` | `0` | The link between a core's memory port and the dcache, in cycles each way: a request reaches the dcache, and its response the core, this many cycles later, at full throughput, so every global access (an L1 hit, and every miss) grows by twice it, and shared memory, inside the core, does not. It stands for a GPU whose global loads go through its L1/texture pipeline, which DCACHE_LATENCY (the bank pipeline) is not. The dcache MSHRs do not wait on it; the LSU's pending pool does. |
| `VX_CFG_DCACHE_MRSQ_SIZE` | `4` | Data cache: memory response queue depth, in entries, between each memory port and the bank fill path; 0 = no queue. |
| `VX_CFG_DCACHE_MREQ_SIZE` | `0` | Data cache: extra memory request queue slots per bank above the derived minimum depth; 0 = minimum only. |
| `VX_CFG_DCACHE_CRSQ_SIZE` | `0` | Data cache: extra core response queue slots per bank above the two-entry minimum; the depth rounds up to a power of two. |
| `VX_CFG_NUM_ICACHES` | `up($VX_CFG_SOCKET_SIZE / 4) if $VX_CFG_ICACHE_ENABLE else 0` | Instruction cache instances per socket, shared by its cores; 0 when the icache is disabled. |
| `VX_CFG_NUM_DCACHES` | `up($VX_CFG_SOCKET_SIZE / 4) if $VX_CFG_DCACHE_ENABLE else 0` | Data cache instances per socket, shared by its cores; 0 when the dcache is disabled. |
| `VX_CFG_DCACHE_NUM_BANKS` | `pow(2, clog2(min($VX_CFG_DCACHE_NUM_REQS, 16)))` | Data cache: number of banks, a power of two up to 16, derived from the coalesced request count. |
| `VX_CFG_DCACHE_BANK_HASH` | `int($VX_CFG_DCACHE_NUM_BANKS >= 4)` | XOR/IPOLY bank-select hash, so power-of-two strides spread over the banks. With two banks it can only swap a line on parity, and the extra parallel misses cost more in memory queuing than the spreading saves. |
| `VX_CFG_DCACHE_SET_HASH` | `1` | XOR-fold set-index hash, so power-of-two strides walk the sets instead of piling into the few sets their raw index bits select. |
| `VX_CFG_DCACHE_READ_MERGE` | `1` | One bank access serves a warp's same-word reads arriving together on its coalescer channels (uniform loads), and the response returns to all of them in the same cycle. |
| `VX_CFG_L1_MEM_PORTS` | `min($VX_CFG_DCACHE_NUM_BANKS, $VX_CFG_PLATFORM_MEMORY_NUM_BANKS) if ($VX_CFG_ICACHE_ENABLE or $VX_CFG_DCACHE_ENABLE) else min($VX_CFG_DCACHE_NUM_REQS, $VX_CFG_PLATFORM_MEMORY_NUM_BANKS)` | Socket memory ports to the next level, used by the dcache and shared with the icache; at most the dcache banks and platform memory banks. |

## `[l2cache]`

| knob | default | description |
|---|---|---|
| `VX_CFG_L2_SIZE` | `1048576` | L2 cache: total capacity in bytes. |
| `VX_CFG_L2_NUM_WAYS` | `8` | L2 cache: set associativity, in ways. |
| `VX_CFG_L2_WRITEBACK` | `int($l2_is_llc and $single_cluster)` | L2 cache: 1 = write-back, 0 = write-through; derived on only when the L2 is the last-level cache of a single-cluster build. |
| `VX_CFG_L2_DIRTYBYTES` | `$VX_CFG_L2_LAZY_FETCH` | L2 cache: keep per-byte dirty masks so evictions write back only the modified bytes; requires write-back and is on with LAZY_FETCH. |
| `VX_CFG_L2_LAZY_FETCH` | `int($VX_CFG_L2_WRITEBACK and $l2_is_llc)` | L2 cache: a store miss allocates its line without a fill and a later read merges memory data under the dirty bytes; needs a write-back LLC. |
| `VX_CFG_L2_REPL_POLICY` | `$__cache_repl_fifo` | L2 cache: replacement policy; 0 = random, 1 = FIFO, 2 = pseudo-LRU. |
| `VX_CFG_L2_MSHR_SIZE` | `clamp(pow(2, clog2(($mem_bytes_in_flight + $l2_inflight_bytes - 1) // $l2_inflight_bytes)), 16, 256) if $VX_CFG_L2_ENABLE else 16` | L2 cache: MSHR entries per bank, the missed requests a bank can keep outstanding; derived from the memory bytes in flight, 16 to 256. |
| `VX_CFG_L2_LATENCY` | `4 + max(0, clog2($VX_CFG_L2_SIZE) - clog2(1048576))` | L2 cache: bank pipeline depth in cycles; 4 at 1 MB, plus one per doubling of size above that. |
| `VX_CFG_L2_LINK_LATENCY` | `0` | The link between the sockets and the L2, in cycles each way: a request reaches the L2, and its response the socket, this many cycles later, at full throughput, so an L2 hit's round trip grows by twice it. It stands for a large GPU's SM-to-L2 network, which L2_LATENCY (the bank pipeline) is not. |
| `VX_CFG_L2_MRSQ_SIZE` | `4` | L2 cache: memory response queue depth, in entries, between each memory port and the bank fill path; 0 = no queue. |
| `VX_CFG_L2_MREQ_SIZE` | `0` | L2 cache: extra memory request queue slots per bank above the derived minimum depth; 0 = minimum only. |
| `VX_CFG_L2_CRSQ_SIZE` | `0` | L2 cache: extra core response queue slots per bank above the two-entry minimum; the depth rounds up to a power of two. |
| `VX_CFG_L2_NUM_BANKS` | `pow(2, clog2(min($VX_CFG_L2_NUM_REQS, 16)))` | L2 cache: number of banks, a power of two up to 16, derived from the upstream request ports. |
| `VX_CFG_L2_BANK_HASH` | `1` | On at every bank count: unlike the dcache, a 2-bank L2 measured neutral (sgemm-mc-nt4 -0.6%, fp16-mc-nt4 +0.1%), and it gains from 4 banks up. |
| `VX_CFG_L2_MEM_PORTS` | `min($VX_CFG_L2_NUM_BANKS, $VX_CFG_PLATFORM_MEMORY_NUM_BANKS) if $VX_CFG_L2_ENABLE else min($VX_CFG_L2_NUM_REQS, $VX_CFG_PLATFORM_MEMORY_NUM_BANKS)` | L2 cache: memory-side ports to the next level, at most the L2 banks and the platform memory banks. |

## `[l3cache]`

| knob | default | description |
|---|---|---|
| `VX_CFG_L3_SIZE` | `2097152` | L3 cache: total capacity in bytes. |
| `VX_CFG_L3_NUM_WAYS` | `8` | L3 cache: set associativity, in ways. |
| `VX_CFG_L3_WRITEBACK` | `int($l3_is_llc)` | L3 cache: 1 = write-back, 0 = write-through; derived on whenever the L3 is enabled, as the global last-level cache. |
| `VX_CFG_L3_DIRTYBYTES` | `$VX_CFG_L3_LAZY_FETCH` | L3 cache: keep per-byte dirty masks so evictions write back only the modified bytes; requires write-back and is on with LAZY_FETCH. |
| `VX_CFG_L3_LAZY_FETCH` | `int($VX_CFG_L3_WRITEBACK and $l3_is_llc)` | L3 cache: a store miss allocates its line without a fill and a later read merges memory data under the dirty bytes; needs a write-back LLC. |
| `VX_CFG_L3_REPL_POLICY` | `$__cache_repl_fifo` | L3 cache: replacement policy; 0 = random, 1 = FIFO, 2 = pseudo-LRU. |
| `VX_CFG_L3_MSHR_SIZE` | `clamp(pow(2, clog2(($mem_bytes_in_flight + $l3_inflight_bytes - 1) // $l3_inflight_bytes)), 16, 256) if $VX_CFG_L3_ENABLE else 16` | L3 cache: MSHR entries per bank, the missed requests a bank can keep outstanding; derived from the memory bytes in flight, 16 to 256. |
| `VX_CFG_L3_LATENCY` | `4 + max(0, clog2($VX_CFG_L3_SIZE) - clog2(2097152))` | L3 cache: bank pipeline depth in cycles; 4 at 2 MB, plus one per doubling of size above that. |
| `VX_CFG_L3_MRSQ_SIZE` | `4` | L3 cache: memory response queue depth, in entries, between each memory port and the bank fill path; 0 = no queue. |
| `VX_CFG_L3_MREQ_SIZE` | `0` | L3 cache: extra memory request queue slots per bank above the derived minimum depth; 0 = minimum only. |
| `VX_CFG_L3_CRSQ_SIZE` | `0` | L3 cache: extra core response queue slots per bank above the two-entry minimum; the depth rounds up to a power of two. |
| `VX_CFG_L3_NUM_BANKS` | `pow(2, clog2(min($VX_CFG_L3_NUM_REQS, 16)))` | L3 cache: number of banks, a power of two up to 16, derived from the upstream request ports. |
| `VX_CFG_L3_MEM_PORTS` | `min($VX_CFG_L3_NUM_BANKS, $VX_CFG_PLATFORM_MEMORY_NUM_BANKS) if $VX_CFG_L3_ENABLE else min($VX_CFG_L3_NUM_REQS, $VX_CFG_PLATFORM_MEMORY_NUM_BANKS)` | L3 cache: memory-side ports to device memory, at most the L3 banks and the platform memory banks. |

## `[lmem]`

| knob | default | description |
|---|---|---|
| `VX_CFG_LMEM_NUM_BANKS` | `$VX_CFG_NUM_LSU_LANES` | Local (shared) memory: number of banks per core; defaults to the LSU lane count. |
| `VX_CFG_LMEM_WAVEFRONT_ENABLE` | `false` | Local (shared) memory wavefronts: two packets of a plain read or store from one LSU block go as one request, whose words fill a bank row in one pass; takes effect only with more than one LSU block, NUM_LSU_LANES below NUM_THREADS and at least twice as many banks as LSU lanes. |
| `VX_CFG_LMEM_STORE_MERGE_ENABLE` | `false` | Local (shared) memory store merging: lanes of one plain store that write different 4-byte units of one bank word share its bank access in one pass, as the part's 4-byte banks serve them; lanes writing one unit still land in lane order. No effect at XLEN 32 (4-byte bank words). |
| `VX_CFG_LMEM_FILL_PORT_ENABLE` | `false` | Local (shared) memory fill port: DXA row writes take no part in the turns that LSU passes and TCU row reads share. Each bank is two single-port SRAMs of half depth (its even and odd rows), and a row write goes to a fill buffer from which each bank writes its word in a cycle the read side leaves that word's sub-bank free; reads of a buffered word take its bytes. Needs EXT_DXA_ENABLE. |
| `VX_CFG_LMEM_FILL_BUF` | `4` | Local (shared) memory fill port: fill buffer entries per bank group (one DMA port's 64-byte half row each). |
| `VX_CFG_LMEM_LOG_SIZE` | `clog2(max($lmem_min_bytes, $VX_CFG_LMEM_NUM_BANKS * $lmem_bytes_per_bank))` | Local (shared) memory: log2 of the per-core capacity in bytes; LMEM_SIZE is 2 to this power. |
| `VX_CFG_LMEM_SIZE` | `pow(2, $VX_CFG_LMEM_LOG_SIZE)` | Capacity in bytes; LMEM_LOG_SIZE is its power-of-two address window, so a capacity like 96 KB or 228 KB sets both (LMEM_LOG_SIZE = clog2(LMEM_SIZE)). |

## `[tcu]`

| knob | default | description |
|---|---|---|
| `VX_CFG_TCU_TYPE` | `"TFR"` | string enum: 'DPI'\|'DSP'\|'BHF'\|'TFR'\|'FPNEW'; TFR is the universal default. On FPGA its FEDP multipliers map onto DSP48 via VX_CFG_TCU_USE_DSP below. Values: `"DPI", "DSP", "BHF", "TFR", "FPNEW"`. |
| `VX_CFG_NUM_TCU_BLOCKS` | `$VX_CFG_ISSUE_WIDTH` | Tensor core: TCU blocks per core, one per issue slot; defaults to the issue width. |
| `VX_CFG_TCU_USE_DSP` | `1 if ($SYNTHESIS and not $ASIC) else 0` | Map FEDP multipliers onto DSP48: on for FPGA synth, off for ASIC/sim. |
| `VX_CFG_TCU_LATENCY` | `$tcu_latency_dsp if $VX_CFG_TCU_TYPE_DSP else ($tcu_latency_bhf if $VX_CFG_TCU_TYPE_BHF else ($tcu_latency_fpnew if $VX_CFG_TCU_TYPE_FPNEW else ($tcu_latency_dpi if $VX_CFG_TCU_TYPE_DPI else $tcu_latency_tfr)))` | Tensor core: dot-product (FEDP) pipeline latency in cycles, derived from TCU_TYPE; each backend checks it at elaboration. |
| `VX_CFG_TCU_PE_RATIO` | `1` | Tensor throughput divider: the FEDP array holds TC_M x TC_N / ratio dot products and a micro-op occupies it for `ratio` cycles. A power of two that divides TC_M x TC_N (= NUM_THREADS); VX_tcu_core and SimX reject any other. |
| `VX_CFG_TCU_TF32_ENABLE` | `false` | Tensor core: TF32 input format. |
| `VX_CFG_TCU_FP16_ENABLE` | `true` | Tensor core: FP16 and BF16 input formats. |
| `VX_CFG_TCU_FP8_ENABLE` | `false` | Tensor core: FP8 input formats, E4M3 (fp8) and E5M2 (bf8), plus their MX variants when MX is on. |
| `VX_CFG_TCU_FP4_ENABLE` | `false` | Tensor core: FP4 (E2M1) multiplier datapath behind the MXFP4 and NVFP4 formats; takes effect only with MX. |
| `VX_CFG_TCU_INT8_ENABLE` | `false` | Tensor core: signed and unsigned 8-bit integer input formats. |
| `VX_CFG_TCU_INT4_ENABLE` | `false` | Tensor core: signed and unsigned 4-bit integer input formats. |
| `VX_CFG_TCU_MX_ENABLE` | `false` | Tensor core: block-scaled (MX) formats with per-block scale factors and the metadata path that loads them. |
| `VX_CFG_TCU_MXFP4_ENABLE` | `false` | Tensor core: MXFP4 format, FP4 elements in 32-element blocks with E8M0 scales; needs MX and FP4. |
| `VX_CFG_TCU_NVFP4_ENABLE` | `false` | Tensor core: NVFP4 format, FP4 elements in 16-element blocks with UE4M3 scales; needs MX and FP4. |
| `VX_CFG_TCU_LNSF4_ENABLE` | `false` | Tensor core: LNSF4 format, FP4 elements in 16-element blocks with LNS8 (Q4.3 log2) scales; needs MX and FP4. |
| `VX_CFG_TCU_LNSF4_ANTILOG_BITS` | `5` | Tensor core: fraction bits of the LNSF4 antilog table (2^(k/8) stored as [1.AL] fixed point), the width of its scale multiply; 2..8. At 5 the worst-case antilog error is about 1%; more bits add area for little accuracy. |
| `VX_CFG_TCU_SPARSE_ENABLE` | `false` | Tensor core: 2:4 structured sparsity, with metadata selecting which B elements meet each compressed A element. |
| `VX_CFG_TCU_DSM_ENABLE` | `false` | Tensor core: dynamic sparsity mask that disables dot-product terms whose A or B element is zero (TFR backend). |
| `VX_CFG_TCU_WGMMA_ENABLE` | `false` | Tensor core: warpgroup MMA (WGMMA) instructions, with the tile buffers that read operands from shared memory and the warpgroup lockstep gate. |
| `VX_CFG_TCU_FEDP2K` | `false` | Tensor core: a dense WGMMA dot product spans 2 x TC_K elements, covering a K step in one micro-op. |
| `VX_CFG_TCU_ROUND_MODE` | `"RNE"` | Tensor core: TFR dot-product rounding, 'RNE'\|'RTZ'. RNE rounds the final FP32 result to nearest-even, with a sticky bit over every bit that alignment or truncation of the window drops. RTZ is the truncating datapath that NVIDIA tensor cores use: aligned products drop their shifted-out bits and the sum is truncated (no sticky bit, no round-up; overflow saturates to the largest finite). Values: `"RNE", "RTZ"`. |
| `VX_CFG_TCU_ALIGN_BITS_TF32` | `24` | Tensor core: fraction bits the TFR aligned window keeps below the largest term's exponent (2 integer bits above them), per input format class. Each term, the C addend included, is truncated there. 24 is the multipliers' own width, so 24 adds no hardware; a wider value widens the align and accumulate stages (up to 48, the reference model's 64-bit limit), a narrower one (at least 1) masks off low bits. The accumulator width follows: align bits + 2 + clog2(terms + 1), plus a sign bit. |
| `VX_CFG_TCU_ALIGN_BITS_FP16` | `24` | FP16 and BF16 inputs. |
| `VX_CFG_TCU_ALIGN_BITS_FP8` | `24` | FP8 (E4M3) and BF8 (E5M2) inputs. Other formats (MX, FP4, integer) keep the full window. |
| `VX_CFG_TCU_ASYNC_ENABLE` | `false` | Asynchronous WGMMA (needs TCU_WGMMA): WG_ARRIVE, async WGMMA with its group commit bit, WG_COMMIT and WG_WAIT N, as wgmma.fence / mma_async / commit_group / wait_group, and the async WGMMA step form, which takes the warp's previous async WGMMA's descriptors one K step on from the TCU. The TCU releases WG_ARRIVE and WG_WAIT through the warp-release hook. No `_ENABLED` mirror. |
| `VX_CFG_TCU_SWIZZLE_ENABLE` | `false` | 128-byte shared-memory swizzle (needs TCU_WGMMA and a 128-byte LMEM bank row): a WGMMA descriptor names the swizzle mode in its top bits, DXA writes a row-major tile with each row's 16 B chunks XOR-permuted (Hopper's 128B swizzle), and the TCU tile buffers read 8 swizzled rows' K-slices in one LMEM access through per-bank row addresses on the TCU's LMEM read port. CTA LMEM slots become 1 KB aligned. Sync and async WGMMA both use it. No `_ENABLED` mirror. |
| `VX_CFG_TCU_STREAM_ENABLE` | `false` | Streaming tile buffers (needs TCU_ASYNC and TCU_SWIZZLE): an async WGMMA operand in the 128-byte swizzle with a 128-byte row stride is read into slots that keep all their gather reads in flight: per block, two A k-stripes; shared, a ring of two units of 8 K-major B rows. While a uop is served, the WGMMA's next units are read, and then the next WGMMA's first units (its descriptors guessed from the last stride within a batch, or the next turn's WG_ARRIVE descriptors). Sync WGMMA and other operands keep the abuf/bbuf, which stay beside them. No `_ENABLED` mirror. |

## `[dxa]`

| knob | default | description |
|---|---|---|
| `VX_CFG_NUM_DXA_CORES` | `max(1, up($VX_CFG_NUM_CORES / 8))` | DXA workers in each socket's DXA engine, decoupled from cores/socket size. |
| `VX_CFG_DXA_MEM_PORTS` | `min($VX_CFG_NUM_DXA_CORES, up($VX_CFG_NUM_CORES / $VX_CFG_SOCKET_SIZE) * $VX_CFG_L1_MEM_PORTS)` | DXA: memory ports of the cluster's DXA engines, at most one per engine; reserved, no RTL, SimX or software source reads it yet. |
| `VX_CFG_DXA_QUEUE_SIZE` | `16` | DXA: depth of each engine's request queue, in copy requests waiting for the engine. |
| `VX_CFG_DXA_IDLE_FIRST` | `0` | DXA: 1 = a copy goes to an idle worker before it is staged behind a busy one; 0 = to the first worker whose set-up stage is free. |
| `VX_CFG_DXA_CONTEXTS` | `1` | DXA: transfers a worker keeps in flight, 1, 2 or 4; with more than 1 a row-major unicast copy issues its reads while the previous ones' lines drain, and the drain stages two captured lines. |
| `VX_CFG_EXT_DXA_S2G_ENABLE` | `false` | DXA: builds the tensor store (funct3 1): a worker reads a tile from local memory by rows and writes it to global memory as masked cache-line writes, read completion on the issuer's barrier; requires EXT_DXA_ENABLE. No `_ENABLED` mirror. |
| `VX_CFG_DXA_MCAST_XSM` | `0` | DXA: 1 = a multicast's receivers are the cores of the issuer's socket (rank r on core issuer + r - q, one CTA per core), at the issuer's LMEM offset and barrier; 0 = CTA slots of the issuer's core. |
| `VX_CFG_DXA_MAX_INFLIGHT` | `8` | DXA: global-memory line reads each worker keeps outstanding (with TAGLESS a counter of the lines in flight); a power of two, at least 2. |
| `VX_CFG_DXA_TAGLESS` | `0` | DXA: 1 = a line read of a dense row-major copy (64-byte aligned rows and LMEM base, whole lines) is tagged {context, line index} and its LMEM destination is recomputed on return from the context's base, so no per-line read table holds it and MAX_INFLIGHT is a counter of the lines in flight; other copies use a DXA_TL_TABLE-entry table. |
| `VX_CFG_DXA_TL_TABLE` | `4` | DXA, TAGLESS: read-table entries per worker, a power of two from 2 to 256: the line reads in flight of a copy that is not dense (a K-major, flat or block-major destination, or a base, row length or step that is not whole 64-byte lines). |
| `VX_CFG_DXA_ISSUE_WIDTH` | `1` | DXA: 64-byte channels per worker, 1 or 2. With 2 (needs TAGLESS, DXA_CONTEXTS > 1, L1_MEM_PORTS >= 2 and a 128-byte LMEM row of two 64-byte lines) a dense line and its 128-byte LMEM row's other half issue in one cycle, back to back on one channel's port, the rows alternating between the channels; channel 1 shares socket memory port 1 behind the dcache bank on it (the dcache first); under VM the channels share one unit-MMU port, one read a cycle; each line is written as a half-row write, two a cycle on disjoint LMEM bank halves (the row write's high half takes its own row): up to 128 bytes a cycle per worker. |
| `VX_CFG_DXA_COMPACT` | `0` | DXA, XLEN 64: 1 = funct3 2, 3 and 4 of the DXA opcode issue a 2D unicast copy from one lane's two registers, rs1 = {meta, LMEM address} and rs2 = {coord1, coord0}; 3 also adds one transaction to the copy's barrier (expect_tx 1) and 4 also arrives on it once, through the warp-control barrier port; 0 = the 4-lane gather issue only. |

## `[rtu]`

| knob | default | description |
|---|---|---|
| `VX_CFG_NUM_RTU_CORES` | `up($VX_CFG_SOCKET_SIZE / 4)` | RTU (Ray-Tracing Unit) |
| `VX_CFG_RTU_BVH_WIDTH` | `4` | CW-BVH4 |
| `VX_CFG_RTU_STACK_DEPTH` | `16` | short-stack depth per context |
| `VX_CFG_RTU_RECIP_DSP_SEED` | `1 if $VIVADO else 0` | inv_d reciprocal backend: 0 = LUT Newton-Raphson, 1 = BRAM seed + DSP Newton-Raphson (9 cycles), set by the target like the FPU latencies: 1 on every Vivado build, 0 elsewhere; SimX times either. |
| `VX_CFG_RTU_USE_DSP` | `1 if ($SYNTHESIS and not $ASIC) else 0` | Map the geometry-PE F32 FMAs/FDIVs onto the hardened vendor FP IP: on for FPGA synth, off for ASIC/sim (mirrors VX_CFG_FPU_USE_DSP). |
| `VX_CFG_RTU_FDIV_LATENCY` | `28 if $VIVADO else (15 if $QUARTUS else 17)` | RTU divide latency. Unlike the flexible-latency soft FMA, VX_fdiv_unit has a FIXED depth per backend, so this is BACKEND-keyed like VX_CFG_FMA_LATENCY — NOT FPU-type keyed like VX_CFG_FDIV_LATENCY (which would hand the RTL divider the DPI/FPNEW model's 15/16 that the RTU never uses). Vendor xil_fdiv=28 on Vivado, altera=15 on Quartus, soft VX_fdiv_unit_rtl F32=17 in sim/ASIC. Matches VX_fdiv_unit's own USE_VENDOR_IP = USE_DSP(=RTU_USE_DSP) && (VIVADO\|\|QUARTUS). |
| `VX_CFG_RTU_NUM_SLOTS` | `$VX_CFG_SOCKET_SIZE / $VX_CFG_NUM_RTU_CORES` | Slot pool: traversals in flight. The fill engine claims a slot for a staged trace (staging holds one per warp of every core the RTU serves), and the slot frees when the trace's terminal record is written. Every core the RTU serves (CORES_PER_RTU = SOCKET_SIZE / NUM_RTU_CORES) shares the pool; the expression below is one slot per such core. |
| `VX_CFG_RTU_TRACE_DEPTH` | `4` | Open traces a warp may hold at once, each in a staging entry of the warp's own. |
| `VX_CFG_RTU_MERGE_DEPTH` | `0` | RTU MSHR file: distinct node fetches the traversal front end may keep in flight, and the table that merges duplicate ones. Near the BVH root every context wants the same node, so one entry can serve many. 0 disables merging (per-context tags — one request per context per fetch). |
| `VX_CFG_NUM_RTU_BLOCKS` | `2` | parallel memory request ports per RtuCore |

## `[tex]`

| knob | default | description |
|---|---|---|
| `VX_CFG_NUM_TEX_CORES` | `max(1, up($VX_CFG_NUM_CORES / 8))` | Texture sampler units per socket. |
| `VX_CFG_TEX_REQ_QUEUE_SIZE` | `max(8, 2 * up($VX_CFG_NUM_THREADS / $VX_CFG_NUM_SFU_LANES))` | Texture memory-level parallelism: the request queue is the hard limit on how many texture instructions a core can have in flight, so it must be sized by the latency to hide, not by the SIMD-group count (which was 1 in every graphics config, capping the unit at 2 outstanding requests). |
| `VX_CFG_TEX_MEM_QUEUE_SIZE` | `$VX_CFG_TEX_REQ_QUEUE_SIZE` | Texture unit: memory scheduler queue depth, the texture-cache requests each unit keeps outstanding; defaults to TEX_REQ_QUEUE_SIZE. |
| `VX_CFG_TEX_FILTER_LANES` | `4` | The sampler's width: lanes it filters per cycle (a pass takes NUM_THREADS / FILTER_LANES cycles). 4 (one quad) while the tcache has one or two banks; 8 suits four banks. |
| `VX_CFG_TEX_TRI_PAIRS` | `$VX_CFG_TEX_MEM_QUEUE_SIZE` | Mip-linear pairs in flight: each holds its first pass's filtered lanes in the sampler's hold RAM until the second pass arrives. |
| `VX_CFG_TEX_DEC_STAGES` | `7` | TEX format extension, per target: the registers of the texel decoder at the tcache response (VX_tex_decode, 1..; the block decoders take the cuts among them) and of the shared wide filter (VX_tex_wide, 5..10). SimX's timing model reads the same values. The defaults close the ASAP7 1 GHz gate (every path at most 32 Beacon levels); at 3 / 7 the BC6H / BC7 decoders and the wide filter's steps were 44-61 levels deep. |
| `VX_CFG_TEX_WIDE_STAGES` | `10` | Register stages of the shared wide filter (VX_tex_wide, 5..10). |
| `VX_CFG_TEX_XCUTS` | `43 if $VIVADO else 0` | FPGA registers (U55C 300 MHz), a mask of cut groups (VX_tex_define.vh), set by the target like the FPU latencies: 43 on every Vivado build (hw/syn/xilinx defines VIVADO for the xrt and aved products and for the fpga_gate and logic_gate DUTs), and SimX times whichever mask it is built with: 1 the cuts an FPGA needs and an ASIC does not (a registered stage-1 hold in VX_tex_addr, the deduplicated request registered ahead of the tcache scheduler, the BC6H product registered in the DSP); 2 the sampler's stage after the compare; 4 the compare reference's fraction kept with the reference; 8 the tex_core request buffer ahead of the layer multiply (32: one entry deep); 16 the narrow hold RAM in distributed RAM. 0 on ASIC, Yosys and simulation leaves the netlist without them. |

## `[raster]`

Geometry front end (VX_CFG_EXT_GEOM_ENABLE). The generated engines' timing is the generator's (hw/scripts/geom_setup_gen.py writes it beside each module). LINE_BUF: vertex line buffer entries; small-primitive cull (a primitive whose rectangle holds at most 4 pixels is dropped when it covers no sample of them -- exact, the walk would emit nothing for it); records written and not yet walked (at least the release window, three); line writes queued for the unit's L2 port.

| knob | default | description |
|---|---|---|
| `VX_CFG_NUM_RASTER_CORES` | `max(1, up($VX_CFG_NUM_CORES / 16))` | Rasterizer engines per cluster. |
| `VX_CFG_RASTER_NUM_SLICES` | `1` | Rasterizer: walker slices per engine; primitives are distributed across them round-robin. |
| `VX_CFG_RASTER_TILE_LOG_SIZE` | `5` | Rasterizer: log2 of the software rasterizer's tile edge in pixels; the hardware engine tiles at RASTER_BIN_LOG_SIZE instead. |
| `VX_CFG_RASTER_BIN_LOG_SIZE` | `7` | Coarse bin: on-device binning groups prims into 128 px bins and the RASTER front end descends bin -> block -> quad, re-evaluating edges. Far fewer coverage entries than 32 px tiles; identical pixel coverage. |
| `VX_CFG_RASTER_BLOCK_LOG_SIZE` | `2` | Rasterizer: log2 of the block edge in pixels (2 = 4 px), the tile walker's recursion floor and the block evaluator's unit. |
| `VX_CFG_RASTER_MEM_FIFO_DEPTH` | `8` | Rasterizer: primitive fetch output FIFO depth, in entries; it also bounds the primitive-id credits. |
| `VX_CFG_RASTER_QUAD_FIFO_DEPTH` | `32` | Rasterizer: block evaluator's covered-quad FIFO depth, in quads. |
| `VX_CFG_RASTER_MEM_QUEUE_SIZE` | `4` | Rasterizer: memory scheduler queue depth, the requests each engine keeps outstanding to the rcache and, for early-Z, the ocache. |
| `VX_CFG_RASTER_EARLYZ_ENABLE` | `$VX_CFG_EXT_RASTER_ENABLE and $VX_CFG_EXT_OM_ENABLE` | Early-Z occlusion cull: on wherever it is legal. It reads committed depth through the OM's ocache, so it needs both units (VX_define.vh enforces it). |
| `VX_CFG_GEOM_LINE_BUF` | `8` | Vertex line buffer entries. |
| `VX_CFG_GEOM_SMALL_CULL` | `1` | Small-primitive cull: drop a primitive whose rectangle holds at most 4 pixels and covers no sample of them (exact). |
| `VX_CFG_GEOM_OUT_FIFO` | `4` | Records written and not yet walked (at least the release window, three). |
| `VX_CFG_GEOM_STORE_QUEUE` | `4` | Line writes queued for the unit's L2 port. |

## `[om]`

| knob | default | description |
|---|---|---|
| `VX_CFG_NUM_OM_CORES` | `max(1, up($VX_CFG_NUM_CORES / 8))` | Output-merger units per cluster. |
| `VX_CFG_OM_MEM_QUEUE_SIZE` | `4` | Output merger: memory scheduler queue depth, the ocache reads each unit keeps outstanding. |

## `[tcache]`

| knob | default | description |
|---|---|---|
| `VX_CFG_TCACHE_SIZE` | `8192` | Texture cache: total capacity in bytes. |
| `VX_CFG_TCACHE_NUM_BANKS` | `1` | Texture cache: number of banks (a power of two). |
| `VX_CFG_TCACHE_NUM_WAYS` | `2` | Texture cache: set associativity, in ways. |
| `VX_CFG_TCACHE_CRSQ_SIZE` | `0` | Texture cache: extra core response queue slots per bank above the two-entry minimum; the depth rounds up to a power of two. |
| `VX_CFG_TCACHE_MSHR_SIZE` | `16` | Texture cache: MSHR entries per bank, the missed requests a bank can keep outstanding. |
| `VX_CFG_TCACHE_MRSQ_SIZE` | `0` | Texture cache: memory response queue depth, in entries, between each memory port and the bank fill path; 0 = no queue. |
| `VX_CFG_TCACHE_MREQ_SIZE` | `0` | Texture cache: extra memory request queue slots per bank above the derived minimum depth; 0 = minimum only. |
| `VX_CFG_NUM_TCACHES` | `max(1, up($VX_CFG_NUM_TEX_CORES / 4))` | Texture cache instances per socket, shared by its texture units. |

## `[rcache]`

| knob | default | description |
|---|---|---|
| `VX_CFG_RCACHE_SIZE` | `4096` | Rasterizer cache: total capacity in bytes. |
| `VX_CFG_RCACHE_NUM_BANKS` | `1` | Rasterizer cache: number of banks (a power of two). |
| `VX_CFG_RCACHE_NUM_WAYS` | `2` | Rasterizer cache: set associativity, in ways. |
| `VX_CFG_RCACHE_CRSQ_SIZE` | `0` | Rasterizer cache: extra core response queue slots per bank above the two-entry minimum; the depth rounds up to a power of two. |
| `VX_CFG_RCACHE_MSHR_SIZE` | `16` | Rasterizer cache: MSHR entries per bank, the missed requests a bank can keep outstanding. |
| `VX_CFG_RCACHE_MRSQ_SIZE` | `0` | Rasterizer cache: memory response queue depth, in entries, between each memory port and the bank fill path; 0 = no queue. |
| `VX_CFG_RCACHE_MREQ_SIZE` | `0` | Rasterizer cache: extra memory request queue slots per bank above the derived minimum depth; 0 = minimum only. |
| `VX_CFG_NUM_RCACHES` | `max(1, up($VX_CFG_NUM_RASTER_CORES / 4))` | Rasterizer cache instances per cluster, shared by its raster engines. |

## `[rtcache]`

| knob | default | description |
|---|---|---|
| `VX_CFG_RTCACHE_SIZE` | `8192` | RTU-private L1 BVH/scene cache. Mirrors the rcache shape (raster cache) — RtuCore goes direct to L2 today; this cache sits between them so cross-ray reuse of the same BVH nodes (root, upper-level internals) hits in L1 instead of thrashing L2. Sized larger than rcache because BVH walks touch many more lines per ray (root + a couple internals + leaf + tri data ≈ 5-8 lines per primary ray; secondary rays reuse the upper-level set). |
| `VX_CFG_RTCACHE_NUM_BANKS` | `1` | Ray-tracing cache: number of banks (a power of two). |
| `VX_CFG_RTCACHE_NUM_WAYS` | `2` | Ray-tracing cache: set associativity, in ways. |
| `VX_CFG_RTCACHE_CRSQ_SIZE` | `2` | Ray-tracing cache: extra core response queue slots per bank above the two-entry minimum; the depth rounds up to a power of two. |
| `VX_CFG_RTCACHE_MSHR_SIZE` | `16` | Ray-tracing cache: MSHR entries per bank, the missed requests a bank can keep outstanding. |
| `VX_CFG_RTCACHE_MREQ_SIZE` | `4` | Ray-tracing cache: extra memory request queue slots per bank above the derived minimum depth; 0 = minimum only. |
| `VX_CFG_RTCACHE_MRSQ_SIZE` | `0` | Ray-tracing cache: memory response queue depth, in entries, between each memory port and the bank fill path; 0 = no queue. |
| `VX_CFG_NUM_RTCACHES` | `max(1, up($VX_CFG_NUM_RTU_CORES / 4))` | Ray-tracing cache instances per socket, shared by its ray-tracing units. |

## `[ocache]`

| knob | default | description |
|---|---|---|
| `VX_CFG_OCACHE_SIZE` | `16384` | Output-merger cache: total capacity in bytes. |
| `VX_CFG_OCACHE_NUM_BANKS` | `1` | Output-merger cache: number of banks (a power of two). |
| `VX_CFG_OCACHE_NUM_WAYS` | `2` | Output-merger cache: set associativity, in ways. |
| `VX_CFG_OCACHE_CRSQ_SIZE` | `0` | Output-merger cache: extra core response queue slots per bank above the two-entry minimum; the depth rounds up to a power of two. |
| `VX_CFG_OCACHE_MSHR_SIZE` | `16` | Output-merger cache: MSHR entries per bank, the missed requests a bank can keep outstanding. |
| `VX_CFG_OCACHE_MRSQ_SIZE` | `0` | Output-merger cache: memory response queue depth, in entries, between each memory port and the bank fill path; 0 = no queue. |
| `VX_CFG_OCACHE_MREQ_SIZE` | `0` | Output-merger cache: extra memory request queue slots per bank above the derived minimum depth; 0 = minimum only. |
| `VX_CFG_NUM_OCACHES` | `max(1, up($VX_CFG_NUM_OM_CORES / 4))` | Output-merger cache instances per cluster, shared by its output-merger units. |

## `[debug]`

| knob | default | description |
|---|---|---|
| `VX_DBG_STALL_TIMEOUT` | `(100000 * (1 << ($VX_CFG_L2_ENABLED + $VX_CFG_L3_ENABLED)) * max(1, $VX_CFG_NUM_CLUSTERS * $VX_CFG_NUM_CORES * $VX_CFG_NUM_WARPS // 64))` | A fair turn at a shared memory system takes longer the more warps contend for it, so the deadlock watchdog scales with the machine past 64 warps. |
| `VX_DBG_DEBUG_LEVEL` | `3` | Trace verbosity of debug builds: RTL and SimX trace messages at or below this level are printed. |

## Declared without a default

| knob | kind |
|---|---|
| `VX_CFG_XLEN` | enum, values `32, 64`; set by `configure --xlen` |
