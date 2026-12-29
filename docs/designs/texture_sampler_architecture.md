# Texture Sampler (TEX)

**Scope:** the fixed-function texture sampler: the `vx_tex` and `vx_tex_cmp`
instructions, the texture state (DCRs or in-memory descriptors), the sampler
pipeline, its texture cache (tcache), the format extension (TEX_FMT, TEX_BPTC)
and its descriptor mode (every TEX build). Sources: RTL
[`hw/rtl/tex/`](../../hw/rtl/tex/) and its hookup in [`VX_sfu_unit.sv`](../../hw/rtl/core/VX_sfu_unit.sv),
[`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv) and
[`VX_socket.sv`](../../hw/rtl/VX_socket.sv); SimX
[`sim/simx/tex/`](../../sim/simx/tex/); software contract
[`vx_graphics.h`](../../sw/kernel/include/vx_graphics.h),
[`vx_tex_lod.h`](../../sw/common/vx_tex_lod.h),
[`gfx_tex_fmt.h`](../../sw/common/gfx_tex_fmt.h),
[`gfx_tex_desc.h`](../../sw/common/gfx_tex_desc.h).
Hub: [`graphics_hardware_stack.md`](graphics_hardware_stack.md). Siblings:
[geometry](geometry_pipeline_architecture.md),
[rasterizer](rasterizer_architecture.md),
[output merger](output_merger_architecture.md),
[ray tracing](ray_tracing_architecture.md). Software:
[`graphics_software_stack.md`](graphics_software_stack.md).

![TEX in its socket: one vx_tex request](../assets/img/tex_microarchitecture.svg)

---

## 1. What does it do, and why does it exist?

TEX turns a texture coordinate into a filtered texel. A shader thread issues
`vx_tex` with `(u, v, lod)` in registers; the texel returns in `rd` through the
scoreboard, like any other SFU result. The wrap, the 2×2 tap fetch, the format
decode and the bilinear and mip blends run in fixed-function hardware instead of
as SIMT instructions; the software sampler (`gfx_tex_sample_sw`) remains for
what the unit cannot do (§5).

TEX sits in the **socket** (a group of `SOCKET_SIZE` cores): each core has a
thin front end in its SFU, and the socket holds
`NUM_TEX_CORES` sampler pipelines and their **tcache**, a read-only cache.

Terms used below:

- **Stage**: one of `VX_TEX_STAGE_COUNT` = 2 sets of texture state; a `vx_tex`
  names one in `funct2[0]`.
- **Descriptor mode** (every TEX build): the request names a texture by the
  address of its in-memory descriptor instead of a stage.
- **Tap**: one texel the filter reads; bilinear reads 4 per lane.
- **Pass**: one trip of a request through the pipeline that reads one mip level.
  A mip-linear sample is 2 passes.
- **Narrow / wide format**: a narrow format filters as 8-bit channels and returns
  A8R8G8B8; a wide format (TEX_FMT) filters as half floats and returns two IEEE
  halves per op.

---

## 2. How do you use it?

### 2.1 Instructions

Both are `custom1` (opcode 0x2B), R4-type, decoded to the SFU
([`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv)). Intrinsics:
`vx_tex`, `vx_tex_cmp`, `vx_tex_cmp_uv`
([`vx_graphics.h`](../../sw/kernel/include/vx_graphics.h)).

| op | funct3 | `rs1` | `rs2` | `rs3` | `rd` |
|---|---|---|---|---|---|
| `vx_tex` | 5 | `u`, Q9.23 | `v`, Q9.23 | lod operand (§2.2) | A8R8G8B8 texel; or two IEEE halves (wide format); or four 8-bit gather taps |
| `vx_tex_cmp` | 1 | `u` S.23 in `[25:0]`, layer `[31:26]` | `v` S.23 in `[25:0]`, level `[29:26]`, `BILINEAR` `[30]`, `LANE_FILTER` `[31]` | f32 depth reference | filtered compare result (percentage-closer), f32 |

`funct2[0]` is the stage. `funct2[1]` (`VX_TEX_FUNCT2_DESC`) on a `vx_tex`
selects descriptor mode: the texture is the one whose descriptor address the
warp last wrote to `VX_CSR_TEX_DESC` (0x800, XLEN bits; the unit reads the low
`VX_CFG_MEM_ADDR_WIDTH`). The core captures
that address with the operands when the request issues, so a following `csrw`
cannot change an issued sample. With `VX_CFG_TEX_DESC_CMP_ENABLE` (default on)
a `vx_tex_cmp` may name the descriptor the same way: the descriptor's texstate
filter word carries the compare function in three free bits (`[1:0]` at 31:30,
`[2]` at 15; `gfx_sw_tex_filter_hw_cmp_pack`), which the unit loads into the
slot's compare field, and 0 there is ALWAYS. The device reports it as misa
ext bit 29 (`VX_ISA_EXT_TEX_DESC_CMP`), so a driver enables the descriptor
form from the device. Off, `vx_tex_cmp` ignores `funct2[1]`.

Coordinates are normalized: 1.0 is `1 << 23` (23 = `VX_TEX_DIM_BITS` 15 +
`VX_TEX_SUBPIXEL_BITS` 8). The low 8 fraction bits below the texel become the
bilinear weights.

### 2.2 The lod operand (`rs3` of `vx_tex`)

Fields from [`VX_types.toml`](../../VX_types.toml) `VX_TEX_ARG_*`:

| bits | field | meaning |
|---|---|---|
| `[3:0]` | level | integer mip level, without mip-linear |
| `[11:8]`, `[7:0]` | level, weight | with mip-linear: the lower level, and the blend weight to the next (`VX_TEX_LOD_FRAC_BITS` = 8) |
| `[13:12]` | `GATHER_COMP` | channel (R, G, B, A) a gather returns |
| `[14]` | `GATHER` | return the 2×2 footprint's 4 taps of one channel, 8 bits each, GL gather order |
| `[16]` | `LANE_FILTER` | this lane's `[17]`/`[18]` replace the stage's filter |
| `[17]`, `[18]` | `BILINEAR`, `MIP_LINEAR` | the lane's filter under `LANE_FILTER` |
| `[19]` | `PAIR` | TEX_FMT, four-channel wide format: return (B, A) instead of (R, G) |
| `[31:20]` | layer | array layer; a cube face is `6·cube + face` |

There is no hardware level-of-detail (LOD) computation: the operand names the
level. A fragment shader computes it with `vx_tex_auto_lod()`
([`vx_tex_lod.h`](../../sw/common/vx_tex_lod.h)) from the gradients of its 2×2
quad, which needs every lane of the quad active (the rasterizer launches helper
lanes for this).

### 2.3 Texture state (DCRs 0x040–0x058)

Written by the command processor into a per-stage shadow,
[`VX_tex_dcr.sv`](../../hw/rtl/tex/VX_tex_dcr.sv). `TEX_STAGE` picks the stage
later writes go to; the request's `funct2[0]` picks the stage it reads, from
that stage's row of the state store (§3.3), which is copied from the shadow
on the first request after a write.

| addr | name | contents |
|---|---|---|
| 0x040 | `TEX_STAGE` | stage that subsequent writes program |
| 0x041 | `TEX_ADDR` | base address in 64-byte blocks |
| 0x042 | `TEX_DIM` | `{height[31:16], width[15:0]}` of level 0 |
| 0x043 | `TEX_FORMAT` | `VX_TEX_FORMAT_*` (§2.4); a format this build cannot read is stored as A8R8G8B8 |
| 0x044 | `TEX_FILTER` | `[0]` bilinear, `[1]` mip-linear, `[9:8]` reduction (`AVG`, `MIN`, `MAX`), `[12:10]` compare function (`VX_OM_DEPTH_FUNC_*`) |
| 0x045 | `TEX_WRAP` | `{v_wrap[31:16], u_wrap[15:0]}`: `CLAMP` 0, `REPEAT` 1, `MIRROR` 2, `BORDER` 3, `MIRROR_CLAMP` 4 |
| 0x046–0x055 | `TEX_MIPOFF(l)` | byte offset of level `l` from the base, `l` ≤ `VX_TEX_LOD_MAX` = 15 |
| 0x056 | `TEX_BORDER` | ARGB8888 colour of a `BORDER` tap; for `vx_tex_cmp`, the border depth as f32 |
| 0x057 | `TEX_LAYER_STRIDE` | bytes between array layers (packed chain) |
| 0x058 | `TEX_LAYOUT` | TEX_FMT: `ROW_ALIGN[3:0]` (log2 bytes), `ALIGN_X` (16), `ALIGN_Y` (32), `CANONICAL` (256); resets to 0 |

**Memory layout.** Level `l` is `max(1, w >> l)` × `max(1, h >> l)` texels.

- *Packed chain* (`TEX_LAYOUT` = 0, the only layout without TEX_FMT): a texel is
  at `(TEX_ADDR << 6) + layer·LAYER_STRIDE + MIPOFF[l] + y·(w_l << log2stride) + (x << log2stride)`.
- *Canonical layout* (TEX_FMT, `CANONICAL` set): the level-major layout the
  driver already holds (llvmpipe's), sampled in place. Rows pad to
  `2^ROW_ALIGN` bytes, `ALIGN_X`/`ALIGN_Y` round a level's width/height up to 4
  (a block format counts 4×4 blocks), and layer `L` of level `l` starts
  `L · rows_l · pitch_l` bytes into the level.

**Descriptor mode** reads the same state from the first 100 bytes of the
texture's `gfx_sw_texstate_t` descriptor (defined in
[`gfx_sw_abi.h`](../../sw/common/gfx_sw_abi.h); the fields the unit reads and
how they map to the DCR values are in
[`gfx_tex_desc.h`](../../sw/common/gfx_tex_desc.h)). The driver marks a
descriptor the unit may read with `GFX_SW_TEX_FILTER_HW_DESC`. Its FORMAT and
LAYOUT use TEX_FMT's encodings; without TEX_FMT a descriptor names a base
format (§2.4) in a packed chain.

### 2.4 Formats

The base unit reads 7 formats, expanded to A8R8G8B8 by replicating each
channel's high bits into its low bits, plus 3 depth formats that only
`vx_tex_cmp` compares:

| format | bytes | |
|---|---|---|
| `A8R8G8B8` | 4 | |
| `R5G6B5`, `A1R5G5B5`, `A4R4G4B4`, `A8L8` | 2 | |
| `L8`, `A8` | 1 | |
| `D16`, `D24`, `D32F` | 2, 4, 4 | `vx_tex_cmp` only |

TEX_FMT widens the format field to 7 bits and adds a decoder. Its formats fall
in three classes (`TexFmtClass` in [`gfx_tex_fmt.h`](../../sw/common/gfx_tex_fmt.h)):

| class | formats | result per op |
|---|---|---|
| narrow | 8-bit R, RG, RGBA, BGRA, RGBX, BGRX; the packed 16-bit 565, 5551, 1555, 4444 orders; `A8_UNORM`; BC1, BC1A, BC2, BC3, BC7 | A8R8G8B8; 1 op |
| wide, 2 channels | `R16F`, `RG16F`, BC4, BC4SN, BC5, BC5SN, `R8SN`, `RG8SN` | R in `[15:0]`, G in `[31:16]`, IEEE half; 1 op |
| wide, 4 channels | `RGBA16F`, `R11G11B10F`, `RGB9E5`, BC6UF, BC6SF, `RGBA8SN`, every sRGB format (`SRGB8`, `SRGB8A8`, `SRGBA8`, `SBGRA8`, `SRGBX8`, `SBGRX8`, BC1/BC1A/BC2/BC3/BC7 sRGB) | (R, G), then (B, A) with `PAIR`; 2 ops |

BC6H and BC7 also need TEX_BPTC. sRGB formats are wide because the decoder
linearizes them before filtering, and linear values need more than 8 bits.

---

## 3. How does it work?

The figure at the top shows TEX in its socket; the steps below walk one
`vx_tex` request through it. Every stage is valid/ready elastic, so
back-pressure from the tcache or the filter stalls the stages behind it. Completion is matched by tag end to end,
so nothing depends on response order.

### 3.1 ① Issue

[`VX_tex_unit.sv`](../../hw/rtl/tex/VX_tex_unit.sv) is a processing element of
the core's SFU, `NUM_SFU_LANES` lanes wide. Each request takes an entry of a
tag store (`VX_CFG_TEX_REQ_QUEUE_SIZE` entries) that holds its write-back header
(warp, thread mask, PC, `rd`); only `{uuid, tag}` travels with the operands.
The tag store depth is the number of texture ops a core can have in flight; a
full tag store stalls issue. Requests and responses pass 2-entry elastic
buffers.

*Decision:* park the header in the core and send a tag, rather than carry the
header through the sampler. The sampler's queues then scale with the operands
only, and out-of-order completion needs no reorder buffer.

### 3.2 ② Arbitrate

[`VX_tex_bus_arb`](../../hw/rtl/tex/VX_tex_bus_arb.sv) routes the
`SOCKET_SIZE` cores' requests round-robin onto the `NUM_TEX_CORES` sampler
pipelines, with registered request and response paths when the two counts
differ. With more pipelines than cores, the arbiter grants into its request
buffers, not across them: a pipeline is ready only once its state store has
compared the head (③), so its ready waits on its valid. There is no ordering
contract between requests: a sample has no side effect.

### 3.3 ③ Select state · replay

At the input of [`VX_tex_core.sv`](../../hw/rtl/tex/VX_tex_core.sv):

- **State store** ([`VX_tex_desc.sv`](../../hw/rtl/tex/VX_tex_desc.sv)): the
  unit's one copy of texture state, `VX_TEX_DESC_SLOTS` = 8 descriptor rows and
  one row per stage. Every request at the head of the input takes 1 compare
  cycle and, on a hit, enters the next cycle with its row's state, so requests
  enter at most every 2 cycles.
  - A descriptor request compares its address against the 8 descriptor tags
    (fully associative). A miss holds the head of the input while the victim
    row (an invalid one, else the least recently used) is filled from the
    tcache, ahead of tap reads on the same port: 7 reads of 16 bytes, or 25 of
    4 bytes without TEX_FMT. One more cycle converts them as a DCR write would.
    Only reset and the tcache flush empty the descriptor rows.
  - A stage request hits unless a DCR write changed its stage since the row was
    last copied. A miss refreshes the row from the shadow in 4 cycles, one group
    of 4 level offsets per cycle; a write to that stage during the refresh
    makes it refresh again.

  A request carries its state from entry on, so a row may be rewritten while
  its samples are in flight. Each lane's lod operand gives its filter, its
  layer and the two levels a sample can read (at `VX_TEX_LOD_MAX` both are that
  level); the compare registers each lane's bank addresses for both levels,
  and the store reads the offsets in the entry cycle, so the tag compare never
  drives a bank address.
- **Pass replay**: the request register replays the request once per level:
  level 0, then, under mip-linear, the next level for the lanes with a nonzero
  weight. The two passes share a **pair id** (`VX_CFG_TEX_TRI_PAIRS` in flight),
  freed once the filter has blended them.
- A `vx_tex_cmp`'s references wait in a slot (`VX_CFG_TEX_REQ_QUEUE_SIZE` slots)
  until its taps reach the filter; a compare stalls while all slots are taken.

*Decision:* one single-level datapath run twice per mip-linear sample, rather
than a two-level datapath. A two-level datapath doubles the address, fetch and
decode hardware for the minority of samples that blend levels.

*Decision:* one state store for DCR stages and descriptors, rather than a DCR
bank beside a descriptor cache. Two stores meant two copies of the level-offset
tables and a multiplexer between them on every state bit; one store costs a
stage request the compare cycle and a refresh after each state change (§4.3).

### 3.4 ④ Address

[`VX_tex_addr.sv`](../../hw/rtl/tex/VX_tex_addr.sv), 6 registers, works in
texel space for any texture size. The software sampler and SimX run the same
computation (`tex_axis_taps` in
[`gfx_frag_tex.h`](../../sw/common/gfx_frag_tex.h)).

| stage | work |
|---|---|
| F | fold the coordinate by its wrap mode in normalized space (repeat keeps the fraction, mirror reflects into `[0, 1)`, the clamping modes clamp to `[-1, 2)`); the level's dimensions, stride, base and pitch |
| 0 | coordinate × level dimension, one multiplier per lane and axis |
| 1 | subtract half a texel under bilinear; taps `floor(x)` and `floor(x) + 1`, each wrapped back into `[0, dim)`: repeat adds or subtracts the dimension, mirror-clamp reflects, the others clamp; `BORDER` flags a tap outside the texture; the fraction is the blend weight |
| 2 (3 registers) | first row's offset `y0 · pitch` (one multiplier per lane); the second row reuses it; add each tap's column → 4 byte offsets per lane |

A `BORDER` tap still reads a clamped address inside the texture; the filter
replaces its value (§3.7). Under the canonical layout, 4 lanes (a quad) share
one layer-offset multiplier; a group whose lanes differ in layer or level holds
stage 1 one extra cycle per extra pair.

### 3.5 ⑤ Fetch

[`VX_tex_mem.sv`](../../hw/rtl/tex/VX_tex_mem.sv) issues up to
`4 × NUM_SFU_LANES` word reads per pass through a `VX_mem_scheduler` with one
entry per pass (`VX_CFG_TEX_MEM_QUEUE_SIZE`). It drops reads that cannot change
the result:

- point sampling reads tap 0 only;
- a tap whose blend weight is 0 is not read (a gather reads all 4);
- a lane with no level fraction skips the upper-level pass;
- when every lane that needs a tap reads the same texel of the same level as
  lane 0, the tap is read once and the response is broadcast.

The scheduler gathers each lane's 4 tap words before the pass moves on.

### 3.6 ⑥ Decode

Without TEX_FMT the tcache word is 4 bytes, and a texel narrower than 4 bytes is
selected by byte rotation. With TEX_FMT the word is 16 bytes:
[`VX_tex_fetch.sv`](../../hw/rtl/tex/VX_tex_fetch.sv) turns each tap read into
a read of the 16-byte word holding the texel or its 4×4 block, and
[`VX_tex_decode.sv`](../../hw/rtl/tex/VX_tex_decode.sv) decodes one tap per
cycle into a 32-bit word: A8R8G8B8 for narrow formats, the raw value for depth,
two halves of the requested channel pair for wide formats. It matches the
software decoder (`TexFmtDecodeNarrow`, `TexFmtDecodeWide`) bit for bit. The BC6H
and BC7 decoders run beside it and are delayed to the same output register. The
decoder has `VX_CFG_TEX_DEC_STAGES` registers plus an input register.

### 3.7 ⑦ Filter

![8-bit filter, one lane](../assets/img/tex_sampler_dataflow.svg)

**⑦a 8-bit path**
([`VX_tex_sampler.sv`](../../hw/rtl/tex/VX_tex_sampler.sv)): narrow formats,
compare, gather and min/max. It filters `W = min(VX_CFG_TEX_FILTER_LANES, NUM_SFU_LANES)`
lanes per cycle (default 4, one quad), so a pass occupies it
`NUM_SFU_LANES / W` cycles.

1. Select the lane group; read the compare reference.
2. Replace a `BORDER` tap with `TEX_BORDER`. Compare taps for `vx_tex_cmp`
   (`ref <func> texel`, exact: a unorm texel against the reference as a 0.48
   fraction, a float texel as an ordered f32 key).
3. U lerps, then V lerps, 4 channels each, 3 cycles each:
   `(a·(256−f) + b·f + 0x80) >> 8`, with `f` the 8-bit sub-texel fraction (Vulkan
   `subTexelPrecisionBits` = 8). Min/max and compare results join here with zero
   weights.
4. Level stage: the first pass of a mip-linear pair writes its result to the
   **hold RAM** and sends no response; the second reads it back and blends the
   two levels by the lod weight (truncated, as the software sampler does), or
   takes their min/max.

A lane group leaves this path 11 cycles after it enters: the stage-A register,
the compare stage's register and the three lerps of 3 registers each (U, V,
level). SimX times it the same (`kNarrowSamplerLatency`,
[`tex_core.cpp`](../../sim/simx/tex/tex_core.cpp)).

**⑦b Wide path** ([`VX_tex_wide.sv`](../../hw/rtl/tex/VX_tex_wide.sv), TEX_FMT):
one unit shared by all lanes with `max(1, NUM_SFU_LANES / 8)` lane slots,
one lane per slot per cycle. Each tap with a nonzero weight contributes its
11-bit significand times its 17-bit weight, aligned to the largest exponent and
summed; one level rounds to a half (nearest even), two levels round each to a
16-bit significand and blend by the lod weight. It matches
`gfx_tex::tex_wide_apply` bit for bit, NaN and infinity included. It has
`VX_CFG_TEX_WIDE_STAGES` registers; a wide pass holds one of 2 output slots
until it leaves.

*Decision:* no floating-point unit in the sampler. The wide filter is integer
arithmetic on half-float fields, which costs less area than an FP datapath and
is exact against the software model.

### 3.8 ⑧ Write back

The filter's lane groups assemble into one response, registered onto the
socket bus. At the core, `VX_tex_unit` looks up the header by tag and retires
the texel to `rd` through the scoreboard.

---

## 4. How is it made fast and efficient?

NT is `NUM_THREADS`; `NUM_SFU_LANES` = NT by default. No gate toggles these
optimizations, so their gains are design numbers unless a gate entry is named.
The single-level datapath run twice per mip-linear sample is a decision of
[§3.3](#3-how-does-it-work).

### 4.1 Read dropping and broadcast

- **Problem:** a bilinear pass reads 4 tap words per lane, `4 × NUM_SFU_LANES`
  per pass, and a tcache bank returns one word per cycle.
- **Mechanism:** ⑤ masks reads that cannot change the result: taps 1–3 under
  point sampling, a tap whose weight is 0, the upper-level pass of a lane with
  no level fraction, and, when every lane that needs a tap reads lane 0's
  texel, every copy but lane 0's (§3.5).
- **Gain:** point sampling reads 1 word per lane instead of 4 (−75 %); a warp
  whose lanes all read one texel per tap (magnified or constant coordinates)
  reads 4 words instead of `4 × NUM_SFU_LANES`. Hit rates not measured.
- **Cost:** per tap, `NUM_SFU_LANES − 1` address comparators against lane 0;
  lanes that share a texel with each other but not with lane 0 still read it
  each.

### 4.2 Texture cache

- **Problem:** neighbouring lanes' 2×2 footprints share texels, and a draw reads
  the same texture again and again.
- **Mechanism:** ⑤ reads through the socket's read-only tcache (8 KB, 2 ways,
  16 MSHRs by default), shared by the socket's sampler pipelines.
- **Gain:** not measured by a gate; `TEX_READS` and `TEX_LAT` count its reads
  and latency.
- **Cost:** 8 KB per tcache; no coherence, so software flushes it after a
  texture changes (§5).

### 4.3 Texture-state store

- **Problem:** descriptor mode reads 100 bytes of state per texture, and the
  DCR stages and the descriptors each need per-lane level-offset reads.
- **Mechanism:** ③ keeps 8 decoded descriptors in fully associative rows
  (`VX_TEX_DESC_SLOTS`) and the stages in pinned rows of the same store; the DCR
  side keeps only a write-only shadow, copied into a stage's row on first use
  after a write. A request carries its row's state from entry, so a row can be
  rewritten under in-flight samples.
- **Gain:** a descriptor hit costs 1 cycle; a miss costs 7 tcache reads (25
  without TEX_FMT) and 1 convert cycle. One store instead of a DCR bank plus a
  descriptor cache: Beacon, tex DUT (NT = 16, U55C profile), 76,018 → 71,141
  LUTs and 61,211 → 60,228 FFs, no deeper path; Vivado OOC (3.333 ns), 67,902 →
  67,044 LUTs and 5,209 → 5,689 LUTRAM, 3 BRAM and 190 DSP unchanged.
- **Cost:** every request takes the compare cycle (at most one every 2
  cycles); the first stage request after a state write waits 5 more cycles for
  the refresh. On the rtlsim `gfx_tex` cases these change cycles by −0.2 % to
  +0.3 %.

### 4.4 Narrow filter at quad width

- **Problem:** a filter as wide as the SFU (`NUM_SFU_LANES` = 16 at NT = 16)
  idles most cycles, since the tcache supplies 0.25 bilinear lane-samples per
  cycle per bank ([§4.9](#49-performance-model)).
- **Mechanism:** ⑦a filters `W = min(VX_CFG_TEX_FILTER_LANES, NUM_SFU_LANES)`
  = 4 lanes per cycle and takes a pass in `NUM_SFU_LANES / W` cycles.
- **Gain:** 4 lanes of lerps instead of 16 at NT = 16 (−75 %).
- **Cost:** 4 cycles per pass at NT = 16; set `FILTER_LANES` = 8 for a
  4-bank tcache.

### 4.5 Lerp in pre-adder form

- **Problem:** `a·(256 − f) + b·f` takes two products. A lane's filter has 16
  lerps (8 in U, 4 in V, 4 between levels): 128 products at W = 4.
- **Mechanism:** ⑦a computes `a·256 + (b − a)·f`, one product; on FPGA the
  difference, product and sum fit one DSP48E2 (pre-adder, M and P registers).
- **Gain:** 64 products instead of 128 at W = 4 (one DSP48E2 each on FPGA);
  bit-identical results.
- **Cost:** none in cycles (3-cycle lerp either way).

### 4.6 Shared units

| unit | shared by | gain | cost |
|---|---|---|---|
| ④ canonical layer-offset multiplier | 4 lanes (a quad) | `NUM_SFU_LANES / 4` multipliers instead of `NUM_SFU_LANES` | one extra address cycle per extra (layer, level) pair in a group |
| ⑦b wide filter | all lanes, `max(1, NUM_SFU_LANES / 8)` lane slots | 2 slots at NT = 16 instead of 16 lanes | one lane per slot per cycle: 8 cycles per wide pass at NT = 16 |
| sampler pipelines | the socket's cores, round-robin (②) | `max(1, ⌈NUM_CORES / 8⌉)` pipelines per socket | cores contend for a pipeline |

### 4.7 Storage and arithmetic mapping

| structure | FPGA | why |
|---|---|---|
| ③ DCR shadow's level offsets | 4 LUTRAM banks (level mod 4) | the refresh reads one group of 4 levels per cycle |
| ③ state store's level offsets | per-lane LUTRAM banks (level mod 4), addressed by the compare, read in the entry cycle | both levels a lane reads come from one read per bank, with no 16:1 multiplexer per bit |
| ⑤ scheduler queue | LUTRAM, no write payload | the queue is control only |
| ⑦a lerps | DSP48E2, one per lerp | §4.5 |
| ⑦a hold RAM | BRAM, or LUTRAM with `TEX_XCUTS` bit 16 | 64 × 128 b at NT = 16 |

**Gain:** at c4a8d1956 (key `tex`, NT = 16): Vivado 3 BRAM, 5,211 LUTRAM,
190 DSP; Yosys ASAP7 (NT = 8) 471 µm² of SRAM in 52,432 µm².
**Cost:** on ASIC the tables are flops.

### 4.8 Timing closure

| where | technique | cost |
|---|---|---|
| ⑥ decoder, ⑦b wide filter | `VX_CFG_TEX_DEC_STAGES` = 7 and `VX_CFG_TEX_WIDE_STAGES` = 10 registers: every path at most 32 Beacon levels for ASAP7 at 1 GHz; at 3 and 7 stages the BC6H and BC7 decoders and the wide filter's steps are 44–61 levels deep | latency: decode `1 + DEC_STAGES`, wide filter `2 + WIDE_STAGES` cycles after a pass's last lane group |
| ⑤ duplicate test | compares the pre-adder operands (offset and level base), not the full address | none |
| ⑤ scheduler's lane walk | `VX_mem_scheduler` `BATCH_REG`: each queue entry's last batch is stored beside it, and the walk's degenerate and last-batch tests come from registers, so the queue's dequeue (which loads its whole output register) waits on neither the batch mask multiplexer nor the last-batch search | a side queue of `2 + log2(4 × NUM_SFU_LANES)` bits per entry |
| ④ stage-1 hold | the group's lane pairs that share a pass are formed in stage F and registered: another pass is needed exactly when two pending lanes of a group are not peers, so the hold takes neither the leader encode nor the layer/level compares; the stall enable has one copy per register group | 6 flops per lane group |
| ⑦a hold RAM | read address issued a cycle ahead; a bypass register covers a read right behind its write | none |
| FPGA only | `VX_CFG_TEX_XCUTS` register cuts for U55C 300 MHz (table below) | up to 1 cycle per cut |

`VX_CFG_TEX_XCUTS` is a mask of register groups
([`VX_tex_define.vh`](../../hw/rtl/tex/VX_tex_define.vh)); the toml sets 43
(bits 1, 2, 8, 32) on every Vivado build and 0 elsewhere. SimX times whichever
mask it is built with.

| bit | cut |
|---|---|
| 1 | a registered stage-1 hold in `VX_tex_addr`; the deduplicated request registered before the tcache scheduler; the BC6H product registered in the DSP |
| 2 | a register after the compare stage (1 more cycle on the 8-bit path) |
| 4 | the compare reference's 0.48 fraction stored with the reference |
| 8 | a request buffer before the layer multiply (1 cycle on every request) |
| 16 | the 8-bit hold RAM in distributed RAM |
| 32 | with 8: that buffer 1 entry deep instead of 2 |

**Gain:** Vivado 294.3 MHz (NT = 16), Yosys ASAP7 1,198 MHz (NT = 8) at
c4a8d1956 (key `tex`); the gain of each cut is not measured.

### 4.9 Performance model

**Throughput.** A bilinear pass reads 4 tap words per lane, and a tcache bank
returns 1 word per cycle, so 1 bank sustains 0.25 bilinear lane-samples per
cycle; a mip-linear sample is 2 passes. Read dropping
([§4.1](#41-read-dropping-and-broadcast)) raises the rate. The filter accepts
`FILTER_LANES` = 4 lanes per cycle, so the tcache, not the filter, bounds a
bilinear pass at 1 or 2 banks.

**Latency** (the RTL's registers; SimX times each stage the same): the SFU's
request buffer 2 cycles (`VX_tex_unit`), the pipe register 1, the address stage
6 (`VX_tex_addr`), the memory scheduler 2 and the tcache port's register 1, then
the tcache (a hit returns 4 cycles after its read enters it), decode
`1 + TEX_DEC_STAGES` (TEX_FMT), the scheduler's response registers 2, the 8-bit
filter 11 plus one per further lane group, or the wide filter
`2 + TEX_WIDE_STAGES` after a pass's last lane group, and the response buffer 2.
The state store adds 1 cycle per request, a fill per descriptor miss and a
4-cycle refresh per stage after a state write.

| scaling axis | knob |
|---|---|
| texture ops in flight per core | `VX_CFG_TEX_REQ_QUEUE_SIZE` |
| sampler pipelines per socket | `VX_CFG_NUM_TEX_CORES` |
| passes in flight per pipeline | `VX_CFG_TEX_MEM_QUEUE_SIZE` |
| mip-linear pairs in flight | `VX_CFG_TEX_TRI_PAIRS` |
| lanes filtered per cycle | `VX_CFG_TEX_FILTER_LANES` |
| tap bandwidth | `VX_CFG_TCACHE_NUM_BANKS`, `VX_CFG_NUM_TCACHES` |

**Counters:** MPM class `TEX` (13): `TEX_READS` (tcache reads), `TEX_LAT`
(summed read latency), `TEX_ST` (request stall cycles), summed over the socket's
pipelines.

**Gate entries** (measured numbers live there):

- area, depth, Fmax: key `tex` in
  `ci/baselines/synthesis/{beacon,beacon_asic,xilinx,yosys}/graphics.json`; the
  whole graphics cluster in keys `gfx` and `gfxvm` (`xilinx` and `yosys` only);
- cycles: `sim_graphics:tex:rtlsim` in `ci/baselines/sim_gate/sim_graphics.json`
  (`ci/testcases/sim_graphics.yaml`).

---

## 5. What are its limits?

- **Formats.** Integer, 32-bit float, 16-bit unorm/snorm, 10-bit and 4:2:2
  formats are not decoded, nor any TEX_FMT format in a build without it. The DCR
  stores such a format as A8R8G8B8, so the unit returns wrong texels rather than
  an error; the driver samples these textures in software
  (`gfx_tex_sample_sw`).
- **Filtering.** Point, bilinear and mip-linear only: no anisotropic filtering, no
  3D textures, no hardware LOD or bias.
- **Capacity.** Dimensions ≤ 2^15 texels; 16 mip levels; 2 DCR stages;
  layers ≤ 4096 for `vx_tex` and ≤ 64 for `vx_tex_cmp`; `vx_tex_cmp` reads one
  level (the shader blends two).
- **Descriptor mode.** No depth compare; with TEX_FMT only the canonical
  layouts (`HW_LAYOUT` index 1–3), without it the packed chain.
  `VX_CSR_TEX_DESC` is undefined until written.
- **Banked tcache.** The RTL builds a TEX unit on a 1-bank tcache only: a
  descriptor fill uses the one tcache port (SimX models any bank count).
- **State.** In DCR mode texture state is per device, not per warp: draws with
  different textures do not overlap in the unit. Descriptor mode lifts this.
- **Coherence.** The tcache and descriptor rows never see writes; software must
  flush the tcache (the DCR flush; a `satp` change also flushes it) after
  changing a texture or descriptor.

---

## 6. How is it checked and configured?

**SimX model** ([`sim/simx/tex/`](../../sim/simx/tex/)): `TexUnit` models the
SFU front end and `TexCore` the sampler, with the same address arithmetic, read
dropping, decode and filter as the RTL (shared fixed-point helpers from
`sw/common/`), real tcache `MemReq`/`MemRsp` traffic, and the descriptor cache
([`tex_desc.h`](../../sim/simx/tex/tex_desc.h)). Its timing is per pass, not
per register: a pass enters the filter when its taps are in, holds it
`NUM_THREADS / FILTER_LANES` cycles, and leaves after the fixed latencies of [§4.9](#49-performance-model).

**Checks:**

- results: `gfx_tex-*` cases of
  [`ci/testcases/graphics.yaml`](../../ci/testcases/graphics.yaml) on
  [`tests/graphics/gfx_tex`](../../tests/graphics/gfx_tex) (formats, filters,
  gather, compare, layouts, descriptor mode, FPGA cuts), against reference
  images;
- SimX/RTL timing: the `tex` case of the `sim_graphics` gate suite
  ([`ci/testcases/sim_graphics.yaml`](../../ci/testcases/sim_graphics.yaml)), and
  the cross-unit [`graphics_parity.yaml`](../../ci/testcases/graphics_parity.yaml)
  matrix (image match on both drivers).

| knob | default | meaning |
|---|---|---|
| `VX_CFG_EXT_TEX_ENABLE` | false | the unit (misa extension bit 6), with descriptor mode (bit 22) |
| `VX_CFG_EXT_TEX_FMT_ENABLE` | TEX | format extension, on with TEX (bit 19) |
| `VX_CFG_TEX_FMT_BPTC_ENABLE` | true | BC6H/BC7 decoders under TEX_FMT (bit 20) |
| `VX_CFG_NUM_TEX_CORES` | `max(1, ⌈NUM_CORES/8⌉)` | sampler pipelines per socket |
| `VX_CFG_TEX_REQ_QUEUE_SIZE` | `max(8, 2·⌈NUM_THREADS/NUM_SFU_LANES⌉)` | ops in flight per core; compare reference slots |
| `VX_CFG_TEX_MEM_QUEUE_SIZE` | `TEX_REQ_QUEUE_SIZE` | passes in flight per pipeline |
| `VX_CFG_TEX_TRI_PAIRS` | `TEX_MEM_QUEUE_SIZE` | mip-linear pairs in flight |
| `VX_CFG_TEX_FILTER_LANES` | 4 | lanes filtered per cycle |
| `VX_CFG_TEX_DEC_STAGES` | 7 | decoder registers (TEX_FMT) |
| `VX_CFG_TEX_WIDE_STAGES` | 10 | wide-filter registers, 5..10 (TEX_FMT) |
| `VX_CFG_TEX_XCUTS` | 43 on Vivado, else 0 | FPGA register cuts ([§4.8](#48-timing-closure)) |
| `VX_CFG_TCACHE_SIZE`, `_NUM_BANKS`, `_NUM_WAYS`, `_MSHR_SIZE` | 8 KB, 1, 2, 16 | tcache geometry |
| `VX_CFG_NUM_TCACHES` | `max(1, ⌈NUM_TEX_CORES/4⌉)` | tcaches per socket |
| `VX_TEX_STAGE_COUNT`, `VX_TEX_DESC_SLOTS` | 2, 8 | stages; descriptor rows (`VX_types.toml`) |

The base address is 25 bits of 64-byte blocks on XLEN 32, 26 under Sv32 VM, 32
on XLEN 64.

---

## Appendix

### A.1 Implementation detail

- A descriptor row stores `base >> 6` as the base and adds `base & 63` through
  the layer-offset path, so the level offsets stay raw.
- A stage row is copied from the shadow in its refresh's first cycle, its level
  offsets over the 4 cycles; the row is marked valid at the end unless a write
  to the stage arrived meanwhile.
- `VX_tex_fetch` tracks reads in a table sized by the reads the tcache can
  hold, with a registered free list.

### A.2 Rejected alternatives

- **Hardware LOD on a quad op** (one thread holds a 2×2 quad, the unit computes
  the LOD and samples 4 times): rejected for software LOD from quad shuffles,
  which keeps the request per-lane, costs no LOD tree, and is bit-identical to
  the host model.
- **Per-request texture state**: every request would carry ~100 bytes of state.
  The state store keeps the request to its operands.
- **A DCR bank beside the descriptor cache** (removed with the
  `EXT_TEX_DESC_ENABLE` knob): the stages kept their own registers and
  level-offset tables, read by a multiplexer against the descriptor rows. It
  cost a second store for state the descriptor rows already hold (§4.3).
- **Pair buffer** (formerly `VX_CFG_TEX_PAIR_BUF`, removed): kept a
  four-channel wide sample's (B, A), filtered by an extra pass of its first
  op, for its `PAIR` op. The single-level datapath refetches every tap for that
  pass anyway, and a `PAIR` op waits behind its first op's passes: +3.2 %
  cycles (geomean) with it on (rtlsim `gfx_tex -F`, 32 threads, 25 cases;
  snapshot taken before its removal on 2026-12-06). It was off by default and no
  target built it, so it was removed with its knobs and its debug controls.
