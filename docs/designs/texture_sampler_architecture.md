# Texture Sampler (TEX) Microarchitecture — Design

**Scope:** the complete texture-sampler subsystem — the `vx_tex` / `vx_tex_cmp`
ISA surface and its SIMT-pipeline integration, the texture memory ABI
(coordinates, formats, layers, mip chain, DCR state), the sampler pipeline
microarchitecture (address generation → texel fetch → decode → filtering), the
tcache memory interface, the TEX format extension, and the parallelism/scaling
model. Covers the RTL ([`hw/rtl/tex/`](../../hw/rtl/tex/)), the SIMT-side hookup
([`VX_sfu_unit.sv`](../../hw/rtl/core/VX_sfu_unit.sv),
[`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv)), the socket integration
([`VX_socket.sv`](../../hw/rtl/VX_socket.sv)), the SimX model
([`sim/simx/tex/`](../../sim/simx/tex/)), and the software contract
([`vx_graphics.h`](../../sw/kernel/include/vx_graphics.h),
[`sw/common/vx_tex_lod.h`](../../sw/common/vx_tex_lod.h),
[`sw/common/gfx_tex_fmt.h`](../../sw/common/gfx_tex_fmt.h)).

The wider graphics stack is in
[`graphics_hardware_stack.md`](graphics_hardware_stack.md); the companion
deep-dives are [`rasterizer_architecture.md`](rasterizer_architecture.md),
[`geometry_pipeline_architecture.md`](geometry_pipeline_architecture.md) and
[`output_merger_architecture.md`](output_merger_architecture.md).

![Texture sampler microarchitecture](../assets/img/tex_microarchitecture.svg)

---

## 1. Overview

TEX is a **socket-resident fixed-function sampler**: each SIMT core carries a
thin per-core front end (`VX_tex_unit`, an SFU processing element), and the
socket hosts the shared sampler back ends (`VX_tex_core`) plus a private,
read-only texture cache (**tcache**). A texture sample is a scoreboarded
register-to-register operation:

1. The shader issues `vx_tex` with `(u, v, lod)` in registers (or `vx_tex_cmp`
   with `(u, v, ref)`); the result returns in `rd`.
2. The per-core unit tags the request and forwards it over the socket's
   texture bus; a round-robin arbiter funnels the socket's cores onto the
   sampler cores.
3. The sampler selects the stage's DCR bank, then runs the request as one
   **pass** per mip level it reads (a mip-linear sample is two passes of the one
   single-level datapath). Each pass generates the 2×2 tap addresses, fetches
   texels through the tcache, decodes the format, substitutes the border colour
   on taps that left the texture, and filters; the second pass of a mip-linear
   pair blends with the first pass's held result. All fixed-point, fully
   pipelined, out-of-order-completion-safe via tags.

Everything per-texture (base address, dimensions, format, filter, wrap, mip
offsets, layer stride, layout) is **DCR state**, programmed per draw; the
per-request operands are the coordinates, the lod operand (level plus per-lane
filter, gather, channel-pair and layer fields), and the stage index. In
descriptor mode (TEX_DESC) the same state comes instead from the texstate in
memory at the warp's descriptor address, through a small descriptor cache at
the sampler's input (§4.0).

Feature gating (misa extension bits, `VX_CAPS_ISA_FLAGS` bits 32+n):

| misa bit | build knob | adds |
|---|---|---|
| 6 `TEX` | `VX_CFG_EXT_TEX_ENABLE` | the unit: 7 fixed-function formats (+ the 3 depth formats `vx_tex_cmp` reads), point/bilinear/mip-linear, gather, min/max reduction, depth compare, layers |
| 19 `TEX_FMT` | `VX_CFG_EXT_TEX_FMT_ENABLE` (requires TEX) | the format extension (§3.2): narrow 8/16-bit colour formats, BC1–BC5, half/packed float, sRGB, snorm8, the canonical layout, the decoder and the wide filter |
| 20 `TEX_BPTC` | `VX_CFG_TEX_FMT_BPTC_ENABLE` (with TEX_FMT; default on) | the BC6H and BC7 decoders |
| 22 `TEX_DESC` | `VX_CFG_EXT_TEX_DESC_ENABLE` (with TEX and TEX_FMT, XLEN 32 only) | descriptor mode: `vx_tex` funct2 bit 1, `VX_CSR_TEX_DESC`, the descriptor stage `VX_tex_desc` (§2.1, §4.0) |

A format the build does not decode is latched as `A8R8G8B8` by
`VX_tex_dcr`; the driver samples such formats in software
(`gfx_tex_sample_sw`) when the capability bit is clear.

---

## 2. ISA surface and SIMT integration

### 2.1 `vx_tex` and `vx_tex_cmp`

`custom1` (0x2B), R4-type, decoded to `EX_SFU` / `INST_SFU_TEX`
([`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv)); `funct2` bit 0 is the
`stage` (which of the `VX_TEX_STAGE_COUNT` = 2 texture stages to sample), and
under TEX_DESC bit 1 (`VX_TEX_FUNCT2_DESC`) of a `vx_tex` selects descriptor
mode instead.

| op | funct3 | `rs1` | `rs2` | `rs3` | `rd` |
|---|---|---|---|---|---|
| `vx_tex` | 5 | `u` (Q9.23) | `v` (Q9.23) | lod operand (§2.3) | texel: A8R8G8B8, or two IEEE halves for a wide format (§3.2), or a gather's four bytes |
| `vx_tex_cmp` | 1 | `u` S.23 in `[25:0]`, layer in `[31:26]` | `v` S.23 in `[25:0]`, level `[29:26]`, BILINEAR `[30]`, LANE_FILTER `[31]` | f32 depth reference | the compare's PCF value, f32 |

Both write `rd` through the scoreboard; there is no window op and no memory
side effect.

Descriptor mode (`VX_CFG_EXT_TEX_DESC_ENABLE`, with TEX_FMT, XLEN 32, misa bit
22): `VX_CSR_TEX_DESC` (0x800) holds one 32-bit descriptor address per
warp, in a LUTRAM per SFU block (ceil(NUM_WARPS / NUM_SFU_BLOCKS) entries,
undefined until written). `VX_tex_unit` latches `{desc, handle}` with the
operands in the cycle the request fires, so a `csrw 0x800` followed by
`vx_tex` names that trip's descriptor even when the next trip's `csrw` lands
before the sample enters the TEX core. `vx_tex_cmp` ignores funct2 bit 1.

### 2.2 The per-core SFU PE — `VX_tex_unit`

[`VX_tex_unit.sv`](../../hw/rtl/tex/VX_tex_unit.sv) occupies the
`PE_IDX_TEX` slot of [`VX_sfu_unit`](../../hw/rtl/core/VX_sfu_unit.sv)
(`NUM_LANES = VX_CFG_NUM_SFU_LANES` wide, one request per SIMD block):

- **Tag store** (`VX_index_buffer`, `VX_CFG_TEX_REQ_QUEUE_SIZE` entries):
  each issued request acquires an index and parks its writeback header (wid,
  tmask, PC, rd, …) locally; only `{uuid, index}` travels on the bus. The
  queue size is therefore the core's **texture memory-level parallelism** —
  how many texture ops the core can have in flight — and is sized by
  latency-to-hide (`max(8, 2·⌈NT/SFU_LANES⌉)`), not by SIMD group count.
- Requests and responses pass through 2-entry elastic buffers (the socket bus
  is registered at both ends). Responses reassemble the `sfu_result_t` from the
  tag store and retire straight to `result_if`.
- Because completion is tag-matched, the unit tolerates out-of-order
  responses, and the scoreboard pipelines back-to-back texture ops from the
  same or different warps up to the tag-store depth.

### 2.3 The lod operand

`rs3` of `vx_tex` carries the level and the per-lane sample controls
([`VX_types.toml`](../../VX_types.toml) `VX_TEX_ARG_*`):

| bits | field | meaning |
|---|---|---|
| `[3:0]`, or `[11:8]` + weight `[7:0]` | level | integer level; under mip-linear the level in `[11:8]` and the blend weight to the next level in the low `VX_TEX_LOD_FRAC_BITS` (8) |
| `[13:12]` | `GATHER_COMP` | channel (R, G, B, A) a gather returns |
| `[14]` | `GATHER` | textureGather: the bilinear footprint's four taps of one channel, 8 bits each in GL gather order |
| `[16]` | `LANE_FILTER` | the lane's `BILINEAR` / `MIP_LINEAR` bits replace the stage's `FILTER` (the shader's per-fragment min/mag decision) |
| `[17]`, `[18]` | `BILINEAR`, `MIP_LINEAR` | the lane's filter under `LANE_FILTER` |
| `[19]` | `PAIR` | TEX_FMT: a four-channel wide format's second op, returning (B, A) instead of (R, G) |
| `[31:20]` | layer | array layer (a cube face is `6·cube + face`) |

A caller that never asks for a mip blend therefore never sees the fractional
form. `vx_tex_cmp` reads one level (the shader blends two for mip-linear) and
packs the same fields above its coordinates (`vx_tex_cmp_uv`).

### 2.4 LOD is software, derivatives are the quad's

There is no hardware LOD calculation: the lod operand names the level. A
fragment shader derives it with
`vx_tex_auto_lod()` ([`sw/common/vx_tex_lod.h`](../../sw/common/vx_tex_lod.h)):
cross-lane `vx_quad_ddx/ddy` shuffles produce the four gradients, and
`floor(log2(max_gradient))` selects the level — bit-identical to the
host/SimX `vx_tex_quad_lod()` form by construction. This is why helper lanes
run in the fragment model: every lane of the quad must be active or the
derivative collapses.

The earlier `vx_tex4` windowed quad form (one thread holding a whole 2×2
quad, hardware LOD tree, four serialized samples per op) is **retired**;
`VX_tex_csr` survives only as an uninstantiated stub.

---

## 3. ABI — coordinates, formats, memory layout

### 3.1 Coordinates and wrap

`vx_tex` coordinates are 32-bit two's-complement fixed-point with
`TEX_FXD_FRAC = VX_TEX_DIM_BITS + VX_TEX_SUBPIXEL_BITS = 15 + 8 = 23`
fractional bits — **Q9.23 normalized** (1.0 = `1 << 23`). `vx_tex_cmp`
coordinates are the same fraction in 26 bits (S.23, `[-4, 4)`), sign-extended
by the unit. The 8 sub-texel bits (`TEX_BLEND_FRAC`) become the bilinear blend
weights. Addressing modes per axis (`TEX_WRAP`): `CLAMP` (0), `REPEAT` (1),
`MIRROR` (2, mirrored repeat), `BORDER` (3) and `MIRROR_CLAMP` (4, mirror once
about 0, then clamp to the edge).

Under `BORDER` a tap whose texel index leaves `[0, dim)` returns `TEX_BORDER`
instead of a texel. The flag comes out of the integer tap wrap (§4.2). The
address itself still clamps: the tap is fetched and then discarded, so it only
has to be one the texture owns. The substitution happens in `VX_tex_sampler`
after the format decode and before the blend, because the border colour is
already in the sampler's working format while a fetched texel is still in the
texture's. A `vx_tex_cmp` of a depth format compares a border tap against the
register's value read as an f32 depth.

### 3.2 Texel formats

**Base unit (TEX).** Seven fixed-function formats, expanded to A8R8G8B8
(low-bit replication for the narrow channels), plus the three depth formats a
`vx_tex_cmp` compares (`D16`, `D24`, `D32F`; mapped by `VX_tex_dcr` to the
three codes above `VX_TEX_FORMAT_FF_MAX`, so the code stays 4 bits):

| format | stride | expansion |
|---|---|---|
| `A8R8G8B8` | 4 B | identity |
| `R5G6B5`, `A1R5G5B5`, `A4R4G4B4`, `A8L8` | 2 B | replicate high bits into low |
| `L8`, `A8` | 1 B | luminance/alpha splat |

**Format extension (TEX_FMT).** The format code becomes 7 bits (the register's
own `VX_TEX_FORMAT_*` value) and a texel decoder sits at the tcache response
(§4.4). Formats fall in the classes of
[`gfx_tex_fmt.h`](../../sw/common/gfx_tex_fmt.h) `TexFmtClass`:

| class | formats | result per op |
|---|---|---|
| NARROW | 8-bit R/RG/RGBA/BGRA/RGBX/BGRX, the packed 16-bit formats (565, 5551, 1555, 4444 in every order), `A8_UNORM`, BC1, BC1A, BC2, BC3, BC7 | A8R8G8B8, through the 8-bit lerps; one op |
| WIDE2 | `R16F`, `RG16F`, BC4, BC4SN, BC5, BC5SN, `R8SN`, `RG8SN` | two IEEE halves (R in `[15:0]`, G in `[31:16]`); one op |
| WIDE4 | `RGBA16F`, `R11G11B10F`, `RGB9E5`, BC6UF, BC6SF, the sRGB formats (`SRGB8`, `SRGB8A8`, `SRGBA8`, `SBGRA8`, `SRGBX8`, `SBGRX8` and BC1/BC1A/BC2/BC3/BC7 sRGB), `RGBA8SN` | two halves per op: (R, G), then the `PAIR` op (B, A) |

BC6H and BC7 need `VX_CFG_TEX_FMT_BPTC_ENABLE`. Wide formats filter in
half-float through the shared wide filter (§4.5); sRGB bytes are linearised by
table on decode, so sRGB formats filter linear values and are wide.

### 3.3 Texture memory layout

Any dimensions (`TEX_DIM` holds the mip-0 width and height;
`VX_TEX_DIM_BITS = 15` caps a dimension at 32K). Level `lod` is
`w_lod = max(1, w >> lod)` wide, and the mip chain is a table of byte offsets
(`VX_TEX_LOD_MAX = 15`, 16 entries per stage).

- **Packed chain** (`TEX_LAYOUT` = 0, the only layout without TEX_FMT): texel
  address = `(baseaddr << 6) + layer · LAYER_STRIDE + mipoff[lod] + y · (w_lod << log2stride) + (x << log2stride)`
  — `baseaddr` is a 64-byte-block address.
- **Canonical layout** (TEX_FMT, `TEX_LAYOUT.CANONICAL`): the texture is
  addressed where the driver keeps it (llvmpipe's level-major layout) with no
  packed copy. `ROW_ALIGN` (log2 bytes, 0..15) pads each row, `ALIGN_X` /
  `ALIGN_Y` round a level's texel width/height up to 4 (a block format counts
  4×4 blocks), and layer `L` of level `l` starts `L · rows_l · pitch_l` bytes
  into the level. `VX_tex_addr` computes the pitch as `⌈w / 2^Q⌉ << R`
  (quotient in its stage 0, shift in stage 1).

### 3.4 DCR state (0x040–0x05F)

Latched in [`VX_tex_dcr.sv`](../../hw/rtl/tex/VX_tex_dcr.sv), broadcast; the
unit keeps `VX_TEX_STAGE_COUNT = 2` independent register banks
(multi-texturing):

| addr | name | semantics |
|---|---|---|
| 0x040 | `TEX_STAGE` | selects which stage bank subsequent DCR writes program |
| 0x041 | `TEX_ADDR` | texture base, 64-byte-block address (`TEX_ADDR_BITS` = 25, 26 under Sv32 VM, 32 on XLEN 64) |
| 0x042 | `TEX_DIM` | `{h[16+], w[0+]}`, mip-0 texels |
| 0x043 | `TEX_FORMAT` | `VX_TEX_FORMAT_*` (§3.2); a format the build does not read latches as A8R8G8B8 |
| 0x044 | `TEX_FILTER` | bit 0 point/bilinear; bit 1 mip-linear (§2.3); `[9:8]` reduction (`AVG`, `MIN`, `MAX`); `[12:10]` compare function (`VX_OM_DEPTH_FUNC_*`) for `vx_tex_cmp` |
| 0x045 | `TEX_WRAP` | `{v_wrap[16+], u_wrap[0+]}` (§3.1) |
| 0x046+lod | `TEX_MIPOFF(lod)` | byte offset of mip level *lod* from base, `lod <= VX_TEX_LOD_MAX` — the table is `VX_TEX_LOD_MAX + 1` entries and ends at 0x055, because a sampler's lod clamp is independent of the chain length and the top level is a reachable request |
| 0x056 | `TEX_BORDER` | colour a `BORDER` tap returns, ARGB8888; the border depth (f32) for `vx_tex_cmp` |
| 0x057 | `TEX_LAYER_STRIDE` | bytes between array layers (or cube faces) under the packed chain |
| 0x058 | `TEX_LAYOUT` | TEX_FMT: `ROW_ALIGN[3:0]`, `ALIGN_X` (16), `ALIGN_Y` (32), `CANONICAL` (256); resets to 0 (packed chain) |

At request time the **instruction's** `stage` field muxes the bank
combinationally — programming-time and sample-time stage selection are
independent.

---

## 4. The sampler pipeline — `VX_tex_core`

One `VX_tex_core` instance per socket sampler
([`VX_tex_core.sv`](../../hw/rtl/tex/VX_tex_core.sv)), `NUM_SFU_LANES` wide,
every stage valid/ready-elastic:

![Texture sampling dataflow](../assets/img/tex_sampler_dataflow.svg)

### 4.0 Descriptor stage — `VX_tex_desc` (descriptor mode)

At the head of the core's input, a request that names a descriptor takes one
cycle of tag compare against `VX_TEX_DESC_SLOTS` (8) fully associative tags
(`handle[31:3]`). A hit registers the slot and its state (the slot RAM's
registered read) and the head enters the next cycle, its stage state the
slot's (`tex_desc_slot_dcrs`) instead of a DCR stage's: one descriptor-mode
request per two cycles at most. A miss holds the head, and everything behind
it, while the victim (the lowest invalid slot, else the least recently used:
the ages are a permutation) is filled: 7 reads of 16-byte tcache words
(bytes [0,100) of the texstate, the LAYOUT form) from the cycle after the
compare, ahead of `VX_tex_mem` on the one tcache port, tagged with the top
tag-id bit and the word index; responses in any order write a staging
register (`handle[3]` picks each word's lane); the cycle after the last,
finalize decodes it as a DCR write of the same values would store (DIM from
logdim where a dimension is 0, FORMAT clamped, LAYOUT from the 2-bit HW_LAYOUT
index) and the head compares again. ADDR keeps `base >> 6`; `base & 63` rides
as the slot's LAYER_STRIDE with a layer operand of 1, so the existing layer
product (or arm, without `TEX_XCUT_IN`) adds it back and the level offsets
stay raw. On FPGA the slots' level offsets sit in per-lane LUTRAM banks
(level mod 4), written from the fill responses and read in the compare cycle
at each lane's levels; on ASIC they ride in the slot row. A slot refill also
clears the pair buffer, which keys descriptor heads by slot. A request whose
stage state is read at entry carries it from then on, so a slot may be
refilled while its samples are still in flight. Only the head resolves,
and never during a fill, so no slot is pinned while a victim is chosen; reset
and the tcache flush (§5) are the only things that empty the slots. On FPGA
the four banks' words are registered in the compare cycle and each lane's two
levels are picked from them at entry, so the 4:1 select stays off the compare
path; the read addresses are formed beside the compare for both values of the
slot's mip-linear bit, from copies of the hit slot's index and mip-linear bit
kept per two lanes.

### 4.1 Stage select, the pass replay, compare slots

The request's `stage` selects the DCR bank; each lane's lod operand gives its
filter (the stage's, or its own under `LANE_FILTER`), its layer, and both
levels a sample can read: under mip-linear the lower level and the next entry,
except at `VX_TEX_LOD_MAX`, where the pair repeats the same level (the weight
then blends a value with itself rather than wrapping to entry zero). Under the
packed chain the lane's layer offset `layer · LAYER_STRIDE` is multiplied here
and added to the base behind the request register.

The mip-offset table is read here, two levels per lane. On ASIC it is the DCR
flops; on FPGA `VX_tex_dcr` keeps it in distributed RAM instead, two copies per
lane (the upper copy holds each entry's next level, so both are read at the
lane's own level and no increment precedes the read; at `VX_TEX_LOD_MAX` the
lower copy answers both), which removes a 16:1 multiplexer per read bit. A
descriptor head's offsets come from `VX_tex_desc` (§4.0) instead.

The request register (`pipe_reg`, an elastic buffer) then **replays** the
request once per pass: level 0, then under mip-linear level 1 (only the lanes
with a level fraction; the others take level 0's value). A mip-linear sample's
two passes take a **pair id** (`VX_CFG_TEX_TRI_PAIRS` in flight, default
`= TEX_MEM_QUEUE_SIZE`), which the sampler frees once it has blended the pair.

A `vx_tex_cmp`'s per-lane f32 references wait in a **reference slot**
(`VX_CFG_TEX_REQ_QUEUE_SIZE` slots, an index buffer) off the request path until
its taps reach the sampler; a compare is held while every slot is taken.

With TEX_FMT and `VX_CFG_TEX_PAIR_BUF` (default 0), a **pair buffer**
(`VX_CFG_TEX_PAIR_ENTRIES` = 4) keeps a four-channel wide sample's filtered
(B, A) from an extra pass of its first op, so the matching `PAIR` op is
answered with no fetch; off by default because the one-level datapath refetches
every tap for that pass anyway.

### 4.2 Address generation — `VX_tex_addr` (6 registers)

[`VX_tex_addr.sv`](../../hw/rtl/tex/VX_tex_addr.sv) addresses one pass's level
in texel space, for any texture size. The software sampler and the SimX model
run the same computation (`gfx_tex::tex_axis_taps`,
[`gfx_frag_tex.h`](../../sw/common/gfx_frag_tex.h)):

- **Stage F**: fold each axis's coordinate by its wrap in normalized space —
  repeat keeps the fraction, mirror XOR-folds it into `[0, 1)`, clamp, border
  and mirror-clamp clamp it to `[-1, 2)`, which keeps every out-of-range tap
  out of range — and form the level's dimension `max(1, dim >> lod)`, the
  per-format `log2(stride)` (`VX_tex_stride`), the mip base and (canonical
  layout) the pitch's quotient. Registered (`pipe_regf`).
- **Stage 0**: the product of the folded coordinate and the level's dimension
  (one multiplier per lane and axis), alone in the stage so its output is
  registered (`pipe_reg0`).
- **Stage 1**: less half a texel under bilinear; the taps are `floor(x)` and
  `floor(x) + 1` (the half texel is a borrow that picks between the tap
  increments, not a subtract), each wrapped back into `[0, dim)` as an integer —
  repeat adds or subtracts the dimension, mirror-clamp reflects a tap below 0
  (`-1-i`), the other modes clamp, and border flags the tap (§3.1). The fraction is the second tap's **blend
  weight**; point sampling emits one tap and zero blends. A mirrored fold that
  reflected the coordinate records a per-axis flip so gather returns taps in
  footprint order. Registered (`pipe_reg1`). Under the canonical layout, lanes
  share one layer-offset product per `VX_CFG_TEX_LOFF_GROUP` (default 4) lanes;
  a group whose lanes differ in (layer, level) holds stage 1 one extra cycle
  per further pair.
- **Stage 2** (three registers, `pipe_reg1b`, `pipe_reg1c`, `pipe_reg2`): the
  first row's byte offset `y0 · pitch` (one multiplier per lane); the second
  row is that plus a pitch, the same row (an edge clamped both taps onto it) or
  row 0 (repeat wrapped it), so it needs no multiplier. The four taps' offsets
  add the column `x << log2stride` (for a block format, the block column and
  the texel's index in the 4×4 block, `rsp_sub`).

A tap whose blend weight is zero cannot change the result, so `VX_tex_core`
masks it off the fetch (the high-u taps when the u weight is 0, the high-v
taps when the v weight is 0); a gather fetches all four.

### 4.3 Texel fetch — `VX_tex_mem`

[`VX_tex_mem.sv`](../../hw/rtl/tex/VX_tex_mem.sv) issues
`TEX_MEM_REQS = 4 × TEX_NUM_LEVELS × NUM_SFU_LANES` word reads per pass
(`TEX_NUM_LEVELS = 1`: a pass reads one level) through a `VX_mem_scheduler`
(`CORE_QUEUE_SIZE = VX_CFG_TEX_MEM_QUEUE_SIZE` = `TEX_REQ_QUEUE_SIZE`, one
entry per pass; full gather; `MEM_OUT_BUF = 3`, a fully registered
cache-request output) into the tcache. Demand reducers:

- **Point-sample masking**: only tap 0 is fetched when filtering is off.
- **Zero-weight masking** (above) and **level masking** (a lane with no level
  fraction is masked off its sample's upper-level pass).
- **Duplicate elimination**: per tap, lanes that address the same texel fetch
  it once and the response broadcasts. The level base is compared alongside
  the offset — lanes carry their own lod, so two lanes reading the same corner
  of different levels can share an offset without sharing a texel.

The staging is sized by its width, not its depth: the queue lives in
**distributed RAM** (`LUTRAM` + `REQQ_LUTRAM`), carries **no write payload**
(`RW_ENABLE = 0`), its free-slot encoder reads registers (`IBUF_FREE_REG = 1`),
and the response bus, which never leaves the unit, gets one registered stage
(`CORE_OUT_BUF = 1`).

Without TEX_FMT the tcache word is 4 bytes: a sub-word format's word is
byte-rotated by the address alignment and truncated by the format stride on
the response.

### 4.4 The decoder slot — `VX_tex_fetch` + `VX_tex_decode` (TEX_FMT)

With the format extension the tcache word is 16 bytes (`TCACHE_WORD_SIZE`), and
[`VX_tex_fetch.sv`](../../hw/rtl/tex/VX_tex_fetch.sv) sits between the
scheduler and the tcache: each 4-byte scheduler word becomes a read of the
16-byte word that holds the tap's texel or block, and each response is decoded
back into the 32-bit tap word before the scheduler gathers it. The format and
the tap's position ride a small table indexed by a read id (sized by the reads
the tcache can hold, not one per scheduler slot), whose free ids recycle
through a registered free list (`VX_index_buffer` `FREE_REG`).

[`VX_tex_decode.sv`](../../hw/rtl/tex/VX_tex_decode.sv) decodes one tap a
cycle, bit for bit as the golden model (`gfx_tex` `TexFmtDecodeNarrow` /
`TexFmtDecodeWide`): FF colour, narrow and BC1/BC1A/BC2/BC3 formats to
A8R8G8B8 (`VX_tex_fmt_narrow`, `VX_tex_bc15_dec`); depth formats raw for the
compare; wide formats to the two halves of the requested channel pair (halves
pass through with NaNs quieted; packed floats unpack exactly; sRGB bytes
linearise by table; snorm8 and BC4/BC5 ramps by the exact ratio). BC7
(`VX_tex_bc7_dec`, up to 4 registers) and BC6H (`VX_tex_bc6_dec`, up to 6)
decode beside it and are delayed to the same cut so every format reaches the
final step together. The decoder has `VX_CFG_TEX_DEC_STAGES` registers
(default 7, which closes the ASAP7 1 GHz gate), plus the slot's input register.

### 4.5 Filtering — `VX_tex_sampler`

[`VX_tex_sampler.sv`](../../hw/rtl/tex/VX_tex_sampler.sv) filters one pass:
one level of a request's lanes, `W = min(VX_CFG_TEX_FILTER_LANES, NUM_LANES)`
lanes a cycle (default 4, one quad), so a pass holds its input for
`NUM_LANES / W` cycles, one lane group each; the groups leave in order and
assemble into the response.

**The 8-bit path** (narrow formats, compare, gather, min/max):

1. **Stage A** (`pipe_rega`): the group's lanes are selected, the compare
   reference is read from its slot and prepared (`tex_cmp_ref_prep`).
2. **Compare and select** (`pipe_reg0`): the decoded taps; a tap that left the
   texture takes the border colour (§3.1). `vx_tex_cmp` taps run through
   `VX_tex_compare` (`ref <func> texel`, exact over the reals: a unorm texel
   against the reference as a 0.48 fraction, a D32F texel or border tap as
   ordered f32 keys). A gather lane's four bytes enter as corner 0 with zero
   weights.
3. **U lerps → V lerps**: per lane, 4 channels × {low, high} `VX_tex_lerp`
   instances then 4 more, each a 3-cycle fixed-point datapath computing
   `(a·(256−f) + b·f + 0x80) >> 8` — the weight is `f/256`, the 8-bit
   subtexel fraction Vulkan's texel filtering defines
   (`subTexelPrecisionBits = 8`), rounded to nearest. With
   `VX_CFG_TEX_LERP_PREADD = 1` (default) the lerp is the one-product
   pre-adder form `a·256 + (b − a)·f`, one DSP48E2 on an FPGA. A min/max or
   compare result (the compare's taps blended by the bilinear weights in Q16,
   then converted to f32) joins at the V lerp with zero weights.
4. **Level stage**: the first pass of a mip-linear pair writes its lanes'
   values into the **hold RAM** (`TRI_PAIRS × groups` entries) and leaves no
   response; the second reads them back and blends the two levels with 4 more
   lerps by the lod fraction — truncated rather than rounded, the form the
   software sampler blends levels in — or takes the level min/max under a
   reduction, then frees the pair id. A single-level sample passes through.

SimX times the 8-bit path at 14 cycles from the sampler's input to its output
(`kNarrowSamplerLatency`, [`tex_core.cpp`](../../sim/simx/tex/tex_core.cpp)).
Point samples ride the same path with zero blend weights.

**The wide filter** ([`VX_tex_wide.sv`](../../hw/rtl/tex/VX_tex_wide.sv),
TEX_FMT): one shared unit of `WSLOTS = max(1, NUM_LANES / 8)` lane slots serves
every wide pass, one lane per slot per cycle (both channels of the op), bit for
bit the golden `gfx_tex::tex_wide_apply`: each tap with a nonzero bilinear
weight contributes its 11-bit significand times its 17-bit weight, aligned to
the largest tap exponent and summed; one level rounds to a half (nearest even),
two round each level to a 16-bit significand and blend by the level fraction.
NaN and infinity follow the model's rules. It has `VX_CFG_TEX_WIDE_STAGES`
registers (5..10; default 10, which the ASAP7 and U55C gate entries also set)
after its input register. A wide pass owns one of **two output slots** until it
leaves; its pair's level words go through a wide hold RAM, so a pair's second
pass may start as soon as its read at the blend comes strictly after the
first's write (`WMINSEP`).

No floating-point arithmetic unit exists anywhere in the sampler (the FF
invariant): the wide filter is integer significand arithmetic on half-float
fields.

---

## 5. Memory interface — the tcache

Per socket, a **read-only** `VX_cache_cluster`
(`WRITE_ENABLE = 0`, no writeback — textures are immutable within a draw):
8 KB, 1 bank, 2 ways, 16 MSHRs by default (`VX_CFG_TCACHE_*`);
`VX_CFG_NUM_TCACHES = max(1, ⌈NUM_TEX_CORES/4⌉)` instances; word size 4 B, or
16 B with TEX_FMT. Port 0 carries the DCR-triggered **flush** path
(`VX_dcr_flush`) so the host can invalidate after texture uploads; the same flush (also raised by a SATP commit) empties
the descriptor slots, and nothing else does (the command processor flushes
between launches). tcache miss
traffic merges into the socket's memory arbiter alongside icache/dcache/rtcache
traffic (through the socket unit MMU under VM) — TEX has no dedicated path to
L2, which is fine because the tcache's job is precisely to keep tap traffic
on-socket.

Demand arithmetic: a bilinear pass is 4 word taps per lane and a bank serves
one word per cycle, so one bank sustains **0.25 bilinear lane-samples per
cycle**; a mip-linear sample is two passes. Duplicate elimination, zero-weight
masking and point sampling raise it; bank count is the structural lever (same
shape as the OM's ocache argument). The default `TEX_FILTER_LANES = 4` matches
a one- or two-bank tcache.

---

## 6. Parallelism and scaling

| axis | mechanism | knob |
|---|---|---|
| per-core MLP | tag store: outstanding texture ops per core | `VX_CFG_TEX_REQ_QUEUE_SIZE` (≥8) |
| cores per socket | RR `VX_tex_bus_arb` fan-in (registered when `SOCKET_SIZE ≠ NUM_TEX_CORES`) | `VX_CFG_SOCKET_SIZE` |
| sampler cores | independent `VX_tex_core` pipelines per socket | `VX_CFG_NUM_TEX_CORES` |
| passes in flight | memory-scheduler entries, one per pass | `VX_CFG_TEX_MEM_QUEUE_SIZE` |
| mip-linear pairs | pair ids and hold-RAM entries | `VX_CFG_TEX_TRI_PAIRS` |
| filter width | lanes filtered per cycle | `VX_CFG_TEX_FILTER_LANES` |
| tap bandwidth | tcache banks × instances | `VX_CFG_TCACHE_NUM_BANKS`, `NUM_TCACHES` |

Structural properties worth naming: the pipeline is **stateless per
request** (all texture state is DCR-resident, all request state rides the
tag), so sampler cores scale with zero cross-unit coupling; completion is
tag-matched end to end, so nothing anywhere depends on response order; and
requests from different cores interleave freely at the socket arb — there is
no inter-request ordering contract at all, because sampling has no side
effects. TEX is the *easiest* of the FF units to scale for exactly that reason:
every serialization point is a knob, none is a protocol.

In DCR mode texture state is **draw-global, not per-warp**: two draws with
different textures cannot overlap in the engine (DCR reprogramming is the
fence), which is the standard mobile-class FF trade. Descriptor mode lifts
that: each warp names its texture through `VX_CSR_TEX_DESC`, and samples of
different descriptors interleave, at the cost of the descriptor stage's
compare cycle and its fills.

## 7. SimX model and performance counters

[`sim/simx/tex/`](../../sim/simx/tex/): `TexUnit` mirrors the per-core PE
(operand decode, stage select, tag round-trip) and `TexCore` the socket
sampler — same address math, dup-elimination and lerp arithmetic, the pass
replay, the border-colour substitution, compare, gather, reduction and the
format decode (shared fixed-point helpers with the host reference), driving
real `MemReq`/`MemRsp` tcache traffic. Its timing is per pass: a pass enters
the sampler when its taps are in (plus `1 + VX_CFG_TEX_DEC_STAGES` cycles with
TEX_FMT), holds it `NUM_THREADS / FILTER_LANES` cycles on the 8-bit path, and a
wide pass holds one of the two wide output slots until its last group leaves
the filter (input register plus `VX_CFG_TEX_WIDE_STAGES`). The descriptor
cache ([`tex_desc.h`](../../sim/simx/tex/tex_desc.h), the D stage at the head of
`TexCore`'s input) follows `VX_tex_desc`: one compare cycle, a hit entering the
cycle after, a miss holding the head while 7 tcache words are read one a cycle
from the cycle after the compare (ahead of the texel walk on that port), then
a finalize cycle. A HW_LAYOUT index of 0 loads the packed chain (LAYOUT 0);
the tcache flush, which a SATP write also raises, empties the
slots; `VX_CSR_TEX_DESC` is not reset. The `model_parity` graphics cases keep
it within tolerance of rtlsim.

Perf: MPM class `TEX` (13) — memory reads, accumulated outstanding-read
latency, and request stall cycles per sampler core, summed per socket.

## 8. Configuration

| knob | default | meaning |
|---|---|---|
| `VX_CFG_EXT_TEX_ENABLE` | false | the unit (misa 6) |
| `VX_CFG_EXT_TEX_FMT_ENABLE` | false | format extension (misa 19) |
| `VX_CFG_TEX_FMT_BPTC_ENABLE` | true | BC6H/BC7 decoders under TEX_FMT (misa 20) |
| `VX_CFG_EXT_TEX_DESC_ENABLE` | false | descriptor mode (misa 22; with TEX_FMT, XLEN 32) |
| `VX_TEX_DESC_SLOTS` | 8 | descriptor slots in `VX_tex_desc` (`VX_types.toml`) |
| `VX_CFG_NUM_TEX_CORES` | `max(1, ⌈cores/8⌉)` | sampler cores per socket |
| `VX_CFG_TEX_REQ_QUEUE_SIZE` | `max(8, 2·⌈NT/SFU_LANES⌉)` | per-core outstanding ops (MLP); compare reference slots |
| `VX_CFG_TEX_MEM_QUEUE_SIZE` | `REQ_QUEUE_SIZE` | sampler mem-scheduler entries (one per pass) |
| `VX_CFG_TEX_FILTER_LANES` | 4 | lanes the sampler filters per cycle |
| `VX_CFG_TEX_TRI_PAIRS` | `= MEM_QUEUE_SIZE` | mip-linear pairs in flight |
| `VX_CFG_TEX_LERP_PREADD` | 1 | one-product (pre-adder) 8-bit lerp |
| `VX_CFG_TEX_LOFF_GROUP` | 4 | lanes per canonical layer-offset product |
| `VX_CFG_TEX_DEC_STAGES` | 7 | decoder registers (TEX_FMT) |
| `VX_CFG_TEX_WIDE_STAGES` | 10 | wide-filter registers (TEX_FMT; 5..10) |
| `VX_CFG_TEX_PAIR_BUF` / `_ENTRIES` | 0 / 4 | pair buffer (TEX_FMT) |
| `VX_CFG_TEX_XCUTS` | Vivado 43, else 0 | FPGA cut mask (§8.1) |
| `VX_CFG_TCACHE_SIZE / NUM_BANKS / NUM_WAYS / MSHR_SIZE` | 8 KB / 1 / 2 / 16 | tcache geometry (banks = tap-rate lever) |
| `VX_CFG_NUM_TCACHES` | `max(1, ⌈NUM_TEX_CORES/4⌉)` | tcache instances per socket |
| `VX_TEX_STAGE_COUNT` | 2 | texture stages (DCR banks) |

The RTL is XLEN-clean (`TEX_ADDR_BITS` = 25/32 for 32/64-bit builds, 26 under
32-bit VM).

### 8.1 FPGA cuts — `VX_CFG_TEX_XCUTS`

A mask of register groups ([`VX_tex_define.vh`](../../hw/rtl/tex/VX_tex_define.vh))
an FPGA needs for 300 MHz on the U55C and an ASIC does not. The toml derives it
from the target, as it does the FPU latencies: 43 (= 1 + 2 + 8 + 32) on every
Vivado build (the xrt and aved products, the `fpga_gate` and `logic_gate` DUTs),
0 on ASIC, Yosys and simulation, which leaves the netlist unchanged. SimX times
the mask it is built with. The U55C TEX gate entries add `TEX_DEC_STAGES = 7`
and `TEX_WIDE_STAGES = 10`:

| bit | cut |
|---|---|
| 1 | a registered stage-1 hold in `VX_tex_addr`, the deduplicated request registered ahead of the tcache scheduler, the BC6H product registered in the DSP |
| 2 | the sampler's stage after the compare (`pipe_regb`; one more cycle on the 8-bit path) |
| 4 | the compare reference's 0.48 fraction stored with the reference |
| 8 | the `VX_tex_core` request buffer ahead of the layer multiply (`xin_buf`; one cycle on every request) |
| 16 | the narrow hold RAM in distributed RAM |
| 32 | with 8: that request buffer one entry deep instead of two |
