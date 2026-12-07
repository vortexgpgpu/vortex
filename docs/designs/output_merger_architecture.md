# Output Merger (OM)

**Scope:** the fixed-function output merger (raster operations): the
`vx_om_export` instruction and the aperture it stores to, the transport from the
store to the merger, the depth/stencil/blend pipeline, the framebuffer formats,
the ocache and the sRGB conversion (OM_SRGB). Sources: RTL
[`hw/rtl/om/`](../../hw/rtl/om/), its SIMT-side hookup in
[`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv),
[`VX_gfx_uops.sv`](../../hw/rtl/core/VX_gfx_uops.sv) and
[`VX_lsu_block.sv`](../../hw/rtl/core/VX_lsu_block.sv), and the cluster
integration in [`VX_graphics.sv`](../../hw/rtl/VX_graphics.sv); SimX
[`sim/simx/om/`](../../sim/simx/om/); software contract
[`vx_graphics.h`](../../sw/kernel/include/vx_graphics.h) and
[`graphics.h`](../../sw/runtime/include/graphics.h).
Hub: [`graphics_hardware_stack.md`](graphics_hardware_stack.md). Siblings:
[geometry](geometry_pipeline_architecture.md),
[rasterizer](rasterizer_architecture.md),
[texture sampler](texture_sampler_architecture.md),
[ray tracing](ray_tracing_architecture.md). Software:
[`graphics_software_stack.md`](graphics_software_stack.md).

![OM in the system](../assets/img/om_export_pipeline.svg)

---

## 1. What does it do, and why does it exist?

The OM merges shaded fragments into the framebuffer: it runs the depth and
stencil tests, blends the colour with the stored one, and writes the result.
These read-modify-writes (RMW) of the same pixels must happen in primitive
order and must not race; a fixed-function unit with a per-pixel interlock does
that without SIMT atomics.

The shader hands a fragment over by **export-as-store**: `vx_om_export` is an
ordinary posted store to a reserved, virtual address range, the **aperture**.
The address encodes the pixel, so the OM needs no operand bus and the LSU and
caches need no OM-specific behaviour. One attribute bit, set by the LSU, lets
the cluster pull these stores off the path to L2.

Terms used below:

- **Record**: the one or two words one export writes (colour, depth, or both).
- **Trunk**: one socket→L2 request port of the cluster. A **steer** on each
  trunk separates aperture stores from other traffic.
- **ocache**: the OM's cluster cache for colour and depth/stencil words.
- **Write bypass**: a draw with depth, stencil and blend all off; the OM writes
  without reading.

One export, as numbered in the [§3 diagram](#3-how-does-it-work):

1. **Expand**: the decoder turns the export into 1–2 store uops.
2. **Tag**: the LSU marks aperture stores; they bypass the L1.
3. **Steer**: the trunk's steer moves them to the OM.
4. **Ingress**: store words become a fragment `{rt, x, y, face, sample, colour, depth}`.
5. **Route**: the fragment goes to the one OM core that owns its pixel.
6. **Admit**: the OM core picks write bypass or RMW and holds the pixel.
7. **Read**: read the stored depth/stencil and colour words.
8. **Depth/stencil** (8a) and **blend** (8b), in parallel.
9. **Write**: write the merged words; release the pixel.

---

## 2. How do you use it?

### 2.1 `vx_om_export`

`custom1` (0x2B), funct3 3, R4-type, `rd = x0`. Intrinsics:
`vx_om_export_color`, `vx_om_export_depth`, `vx_om_export_both`
([`vx_graphics.h`](../../sw/kernel/include/vx_graphics.h)).

| field | meaning |
|---|---|
| `rs1` | aperture record address (§2.2) |
| `rs2` | colour, A8R8G8B8, stored at `record + 0` |
| `rs3` | depth word, stored at `record + 4` (or `+ 0` for depth only): depth `[23:0]`; for a colour + depth pair also attachment `[26:24]`, face `[27]`, sample `[29:28]` (`VX_OM_DEPTH_WORD_*`); on a float depth target the whole word is the f32 depth |
| `funct7[1:0]` | `{has_depth, has_colour}` |

Record shapes, chosen per draw:

| `funct7[1:0]` | record | use |
|---|---|---|
| `01` | colour | the common case; early-Z owns the depth test and write |
| `10` | depth | depth prepass, shadow map |
| `11` | colour + depth pair | shaders that write depth (`gl_FragDepth`) |

The export is posted: the shader gets no completion. The OM's `busy` output
keeps the device busy until every exported fragment is written, and a flush or
fence issued after an export orders it (§3.3).

### 2.2 The aperture

The range `VX_MEM_OM_BASE_ADDR` (0xE0000000) up to `VX_MEM_OM_END_ADDR` (the
page-table base, 0xF0000000): 2^28 bytes. Nothing is stored there.

![Aperture address encoding](../assets/img/om_aperture_encoding.svg)

`address = VX_MEM_OM_BASE_ADDR + offset`, with `XBITS = ⌈log2(width)⌉`,
`YBITS = ⌈log2(height)⌉`, and `RECORD_SHIFT` 2 (one word) or 3 (pair):

| record | offset | attachment, face, sample |
|---|---|---|
| one word | `((face << YBITS \| y) << XBITS \| x) << RECORD_SHIFT` | attachment 0; face in the address |
| colour + depth pair | `(y << XBITS \| x) << RECORD_SHIFT` | in the depth word |
| pair, float depth | `(((rt << 1 \| face) << YBITS \| y) << XBITS \| x) << RECORD_SHIFT` | in the address |

Under 4× MSAA an address that carries the face carries the sample `k` just
below it (`face` becomes `face << 2 | k`). The encoding must fit the window:
`XBITS + YBITS + (pair ? 0 : 1) + RECORD_SHIFT ≤ 28`, so a pair reaches
8192×4096. The shader forms addresses with the `VX_OM_APERTURE_ADDR*` macros
and depth words with `VX_OM_DEPTH_WORD*`
([`vx_graphics.h`](../../sw/kernel/include/vx_graphics.h)); the runtime
programs the same parameters with `om_state_t::set_aperture()`
([`graphics.h`](../../sw/runtime/include/graphics.h)) and checks the bound.

### 2.3 Attachments and samples

- **Colour attachments**: `VX_OM_MAX_RT` = 8, each with its own buffer, format,
  writemask and blend state, and one shared depth/stencil attachment. A fragment
  exports once per attachment; the attachment index rides its record.
- **Attachment ≠ 0** requires the depth and stencil writemasks clear: the N
  exports of one fragment each run the shared depth/stencil test, and they agree
  only if none of them writes. A draw that writes depth late or writes stencil
  with several attachments merges in software.
- **Samples**: `SAMPLES` = 1 or 4. Under 4× each attachment holds one image per
  sample, `SAMPLE_STRIDE` bytes apart; an export names one sample, and the shader
  exports once per covered sample.
- The OM has no CSRs: per-export state rides the address or the depth word.

### 2.4 Framebuffer formats

Pixel `(x, y)` of sample `k` is at `base + k·SAMPLE_STRIDE + y·pitch + x·texel`,
with the real pitch (not the aperture's power of two).

| attachment | format | texel |
|---|---|---|
| colour (`CBUF_FORMAT`) | `A8R8G8B8` (reset) | 4 B |
| | `SRGB8A8` | 4 B; decoded to linear after the read, encoded before the write, alpha linear (OM_SRGB; without it, read as A8R8G8B8) |
| | `R8`, `RG8` | 1 B, 2 B |
| | `R5G6B5`, `A1R5G5B5` | 2 B, rounded from 8-bit channels; written whole |
| depth/stencil (`DEPTH_FORMAT`) | `D24S8` (reset) | `{stencil[31:24], depth[23:0]}` |
| | `D16` | top 16 bits of the 24-bit depth; rows 4-byte aligned |
| | `S8` | stencil only; rows 4-byte aligned |
| | `D32F` | f32, compared as an ordered key (−0 = +0); no stencil |
| | `D32FS8` | 8 B: f32, then stencil in the next word's low byte |

### 2.5 DCRs (0x080–0x09E)

[`VX_types.toml`](../../VX_types.toml) `[dcr_om]`, latched in
[`VX_om_dcr.sv`](../../hw/rtl/om/VX_om_dcr.sv) and broadcast to every OM core.
Registers marked *per attachment* write the copy `RT_SELECT` names.

| addr | name | contents |
|---|---|---|
| 0x080 | `CBUF_ADDR` | colour base, 64-byte blocks — per attachment |
| 0x081 | `CBUF_PITCH` | colour row pitch, bytes — per attachment |
| 0x082 | `CBUF_WRITEMASK` | colour channel write mask — per attachment |
| 0x083 | `ZBUF_ADDR` | depth/stencil base, 64-byte blocks |
| 0x084 | `ZBUF_PITCH` | depth/stencil row pitch, bytes |
| 0x085 | `DEPTH_FUNC` | 8 compare functions |
| 0x086 | `DEPTH_WRITEMASK` | depth write enable |
| 0x087–0x08D | `STENCIL_FUNC`, `_ZPASS`, `_ZFAIL`, `_FAIL`, `_REF`, `_MASK`, `_WRITEMASK` | `{back, front}` per register |
| 0x08E | `BLEND_MODE` | `{alpha, rgb}`: ADD, SUB, REV_SUB, MIN, MAX, LOGICOP — per attachment |
| 0x08F | `BLEND_FUNC` | `{dst_a, src_a, dst_rgb, src_rgb}` factors — per attachment |
| 0x090 | `BLEND_CONST` | constant colour — per attachment |
| 0x091 | `LOGIC_OP` | one of 16 logic ops — per attachment |
| 0x092 | `EARLYZ_SAFE` | arms RASTER early-Z for the draw (read by the raster engines) |
| 0x093–0x096 | `APERTURE_XBITS`, `_YBITS`, `_RECORD_SHIFT`, `_DEPTH_ONLY` | aperture encoding (§2.2) |
| 0x097 | `RT_SELECT` | attachment the per-attachment registers write |
| 0x098 | `DEPTH_FORMAT` | §2.4 |
| 0x099 | `CBUF_FORMAT` | §2.4 — per attachment |
| 0x09A | `OCC_CTRL` | bit 0 enables occlusion counting |
| 0x09B | `OCC_COUNT` | read only: fragments that passed depth/stencil, summed over the cluster's OM cores |
| 0x09C | `SAMPLES` | 1 or 4 |
| 0x09D, 0x09E | `ZBUF_SAMPLE_STRIDE`, `CBUF_SAMPLE_STRIDE` | bytes between sample images (colour: per attachment) |

Reset values: the registers that decide whether the OM touches memory (functions,
ops, writemasks, blend modes and factors), `RT_SELECT`, `OCC_CTRL`, the formats
and `SAMPLES`. Addresses, pitches, references, the blend constant, the logic op
and the aperture fields do not reset, so a draw must program the ones it uses.

**Occlusion counting:** while `OCC_CTRL[0]` is set, each OM core adds the
fragments that pass depth/stencil (all of them with the test off) to a 32-bit
counter, once per fragment (only the attachment-0 export counts). A query is
the difference of two `OCC_COUNT` reads, modulo 2^32.

---

## 3. How does it work?

![OM export walk](../assets/img/om_microarchitecture.svg)

### 3.1 ① Expand

[`VX_gfx_uops.sv`](../../hw/rtl/core/VX_gfx_uops.sv) expands the export into
one store uop per set bit of `funct7[1:0]`: colour stores `rs2` at `[rs1]`,
depth stores `rs3` at `[rs1 + 4]` (or `[rs1]` alone). A pair's first uop carries
`fu_lock` and its last `fu_unlock`, so the scoreboard keeps the LSU on that warp
and no other warp's store lands between colour and depth. This bounds the
ingress to one open record per lane (§3.4).

### 3.2 ② Tag

[`VX_lsu_block.sv`](../../hw/rtl/core/VX_lsu_block.sv) range-checks each lane
address against the aperture and sets `is_addr_om` and `is_addr_io`. As IO
stores they are uncached and posted, and every cache passes the attribute
through unchanged.

### 3.3 ③ Steer

One [`VX_om_steer`](../../hw/rtl/om/VX_om_steer.sv) per trunk
(`L2_SOCKET_REQS = NUM_SOCKETS × L1_MEM_PORTS`) sends `is_addr_om` writes to
the OM and everything else to L2; both outputs are registered.

- **Flush order:** a flush token (kernel-boundary flush or fence) bound for L2 is
  held at the steer. A controller in `VX_graphics` waits until no complete
  fragment is left in the OM (steers, ingresses, OM cores), flushes the ocache,
  then releases the held tokens. Every aperture store issued before the token is
  therefore written before the flush completes.
- *Decision — placement:* the steer sits at the socket→L2 join, the last point
  before a request holds any L2 resource. A full OM stalls the trunk holding
  nothing in L2, and the OM drains through the ocache's own L2 port, so the two
  paths cannot form a cycle. A steer inside L2 could deadlock.

### 3.4 ④ Ingress

One [`VX_om_ingress`](../../hw/rtl/om/VX_om_ingress.sv) per steer.

- **Beats:** the LSU merges lanes that share a cache line, so one beat can hold
  several record words. The ingress drains a beat one word per cycle, low to
  high, which also puts colour before depth.
- **Decode:** address bit fields (§2.2) and the depth word give
  `{rt, x, y, face, sample}`; under 4× the fragment's column is `x·4 + k`, so
  later stages order each sample separately.
- **Pairing:** a colour word opens a record in a hold table, its depth word
  closes it and emits the fragment. The table holds
  `MAX_OPEN = SOCKET_SIZE × ISSUE_WIDTH × NUM_THREADS` records: `fu_lock` allows
  one export burst per issue slice, and program order closes a lane's record
  before its next opens. So an opening word is never refused, and a closing word
  can never wait behind one: the pairing cannot deadlock. Both bounds are
  runtime-asserted.
- **Output:** one fragment per cycle (`OM_CORE_LANES` = 1).

*Decision — power-of-two aperture pitch:* the ingress recovers `x` and `y` by
bit slicing. A packed `y·width + x` encoding would need a divider; the padding
costs only virtual address space.

### 3.5 ⑤ Route

[`VX_om_bus_arb`](../../hw/rtl/om/VX_om_bus_arb.sv) arbitrates the
`L2_SOCKET_REQS` ingresses round-robin onto the `NUM_OM_CORES` OM cores. With
more inputs than outputs the map is static: input `i` reaches core
`i mod NUM_OM_CORES`. A pixel's aperture address fixes its trunk, so each pixel
has exactly one OM core, and same-pixel fragments never race across cores. The
rest of the ordering chain, from RASTER to here, is in the
[hub](graphics_hardware_stack.md).

### 3.6 ⑥ Admit

[`VX_om_core.sv`](../../hw/rtl/om/VX_om_core.sv), one fragment wide. A
fragment enters through a skid buffer. The draw mode, derived from the DCRs one
cycle after they are written, picks the path:

- **write bypass** (depth, stencil, blend off; colour writes on): straight to ⑨,
  no read, no interlock;
- **RMW**: read, merge, write. A depth/stencil-only draw still reads colour,
  because the test result gates the colour write.

An RMW fragment is admitted only when:

- **its pixel is free.** Pixels hash to 64 buckets by `{y[2:0], x[2:0]}`. A
  bucket counts admitted fragments: +1 at the read, −1 when the write leaves; a
  read whose bucket is non-zero stalls. An alias between pixels costs a stall,
  never a wrong result. *Decision:* a counter table instead of an address CAM:
  64 small counters, no comparators.
- **a read credit is free.** At most `OM_MEM_QUEUE_SIZE` reads are outstanding,
  and the request buffer holds twice that, so every read has a slot for its
  write. Read responses therefore always drain: the cache can stall requests
  while its responses are blocked, and this breaks that cycle.

### 3.7 ⑦ Read

[`VX_om_mem.sv`](../../hw/rtl/om/VX_om_mem.sv) issues up to 3 word accesses
per fragment (`OM_MEM_REQS`): depth/stencil, colour, and a D32FS8 texel's
stencil word. Two pipelined multipliers form `y·pitch` for the depth and colour
buffers; base, column and sample offset are added alongside. A request enters
this fixed-latency address pipe only with a reserved slot in a landing queue
(`2^⌈log2(LATENCY_IMUL + 2)⌉` entries), so the pipe never stalls. A
`VX_mem_scheduler` (`OM_MEM_QUEUE_SIZE` entries, full gather) sends the words to
the ocache banks. The colour response is shifted to its byte offset and unpacked
from its format (sRGB decoded through a 256-entry table).

### 3.8 ⑧ Depth/stencil and blend

Both run on the same read response.

**⑧a Depth/stencil** ([`VX_om_ds.sv`](../../hw/rtl/om/VX_om_ds.sv), 3 cycles):
compare depth (8 functions on the 32-bit key) and stencil (the face's function
on masked reference and stored value); pick the stencil op for
fail / depth-fail / pass and apply it (8 ops, KEEP … DECR_WRAP); form the new
depth (the fragment's if it passed and depth writes are on) and the new stencil
(merged under the face's writemask). `pass = depth pass ∧ stencil pass`. All
stencil state is two-sided, indexed by the fragment's face.

**⑧b Blend** ([`VX_om_blend.sv`](../../hw/rtl/om/VX_om_blend.sv), 6 cycles):
factor select (15 factors, including the constant colour and `ALPHA_SAT`;
one-minus factors are the 8-bit complement), then ADD / SUB / REV_SUB, MIN / MAX
or one of 16 logic ops, with separate RGB and alpha modes. 8 bits per channel,
fixed point. The attachment index travels with the fragment and selects that
attachment's state at each stage. An `SRGB8A8` attachment blends in linear
space.

### 3.9 ⑨ Write

When both ⑧a and ⑧b run, the write waits for both results; no read issues while
a write is half-formed. The colour write is gated by `pass`, so an occluded
fragment can still update stencil but never colour. The colour is packed to the
attachment format (sRGB encoded) and written with byte enables from the colour
writemask; depth and stencil bytes come from their writemasks (a D24S8 texel is
one word, `byteen[2:0]` depth and `byteen[3]` stencil). A write with every byte
masked off retires without a memory request. The write releases the pixel's
bucket.

---

## 4. How fast and how big is it?

**Fill rate.** An ocache bank serves 1 word per cycle. A depth-tested, blended
fragment needs 2 reads and 2 writes, so one OM core on a 1-bank ocache merges at
most 1 such fragment per 4 cycles; a write-bypass fragment needs 1 write. The ocache
drains at bank rate whatever the request width, which is why the OM core is one
fragment wide. Fill rate scales with `NUM_OM_CORES × OCACHE_NUM_BANKS`, not with
shader width.

**Latency** (design values): depth/stencil 3 cycles, blend 6, plus the address
pipe (`LATENCY_IMUL`) and the ocache.

| scaling axis | knob |
|---|---|
| OM cores per cluster | `VX_CFG_NUM_OM_CORES` |
| reads in flight per OM core | `VX_CFG_OM_MEM_QUEUE_SIZE` |
| framebuffer bandwidth | `VX_CFG_OCACHE_NUM_BANKS`, `VX_CFG_NUM_OCACHES` |

**Counters:** MPM class `OM` (14): `OM_READS`, `OM_WRITES` (framebuffer words),
`OM_LAT` (summed read latency), `OM_ST` (cycles the OM core stalled its input),
per OM core.

**Gate entries** (measured numbers live there):

- area, depth, Fmax: key `om` in
  `ci/baselines/synthesis/{beacon,beacon_asic,xilinx,yosys}/graphics.json`; the
  whole graphics cluster in keys `gfx` and `gfxvm`;
- cycles: `graphics:perf_gate-om-nt4:rtlsim` and
  `graphics:perf_gate-om-nt16:rtlsim` in `ci/baselines/perf/graphics.json`.

---

## 5. What are its limits?

- **Formats.** Colour: the 6 formats of §2.4; depth: the 5. Any other
  attachment is merged by the on-device software merger (`gfx_om_fragment_sw`
  and its variants). `CBUF_FORMAT` keeps the code's low 4 bits without a check:
  codes 4–11 and 14–15 act as A8R8G8B8, and a code of 16 or more aliases one
  of the handled formats, so software must not program one.
- **Blend.** 8 bits per channel: no float or wide attachments, no dual-source
  factors (software merger). `R5G6B5`/`A1R5G5B5` with a writemask that opens
  only some channels are unsupported.
- **Attachments ≠ 0** need the depth and stencil writemasks clear (§2.3);
  runtime-asserted in RTL and SimX.
- **Samples.** 1 or 4. The MSAA resolve is a SIMT kernel (`msaa_resolve_k`).
- **Size.** The aperture bound of §2.2 (pair: 8192×4096); dimensions
  < 2^15 (`VX_OM_DIM_BITS`); row pitch < 2^18 bytes (`VX_OM_PITCH_BITS`).
- **Aperture loads** get no response; RTL simulation asserts.
- **Ordering.** The OM does not reorder across warps: two same-pixel fragments
  from different warps rely on the upstream ordering chain
  ([hub](graphics_hardware_stack.md)) plus the interlock.
- **Occlusion counter** wraps modulo 2^32 and clears only on reset.

---

## 6. How is it checked and configured?

**SimX model** ([`sim/simx/om/`](../../sim/simx/om/)): the export runs through
the modelled LSU, coalescer and L1 bypass as real IO stores. `OmSteer` separates
aperture stores per trunk and holds flush tokens like `VX_om_steer`; `OmCore`
rebuilds fragments a word per cycle (`VX_om_ingress`) and runs the same
read → depth/stencil/blend → write flow against real ocache traffic, each access
batch one cycle per word. Depth/stencil and blend use the shared reference
models (`DepthTencil`, `Blender` in
[`gfx_ff_model.h`](../../sw/common/gfx_ff_model.h)), so SimX and RTL write the
same bytes.

**Checks:**

- results: `gfx_om-*` cases of
  [`ci/testcases/graphics.yaml`](../../ci/testcases/graphics.yaml) on
  [`tests/graphics/gfx_om`](../../tests/graphics/gfx_om) (formats, sRGB, blend
  modes, stencil, attachments, samples) against reference images;
- SimX/RTL timing: `model_parity-om` and `perf_gate-om`; byte-exact images on
  both drivers in the [`graphics_parity.yaml`](../../ci/testcases/graphics_parity.yaml)
  matrix.

| knob | default | meaning |
|---|---|---|
| `VX_CFG_EXT_OM_ENABLE` | false | the unit (misa extension bit 8) |
| `VX_CFG_EXT_OM_SRGB_ENABLE` | `EXT_OM_ENABLE` | sRGB conversion (bit 18); `-DVX_CFG_EXT_OM_SRGB_DISABLE` drops it |
| `VX_CFG_NUM_OM_CORES` | `max(1, ⌈NUM_CORES/8⌉)` | OM cores per cluster |
| `VX_CFG_OM_MEM_QUEUE_SIZE` | 4 | outstanding reads per OM core |
| `VX_CFG_OCACHE_SIZE`, `_NUM_BANKS`, `_NUM_WAYS`, `_MSHR_SIZE` | 16 KB, 1, 2, 16 | ocache geometry |
| `VX_CFG_NUM_OCACHES` | `max(1, ⌈NUM_OM_CORES/4⌉)` | ocaches per cluster |
| `VX_MEM_OM_BASE_ADDR` | 0xE0000000 | aperture base (`VX_types.toml`) |
| `VX_OM_MAX_RT` | 8 | colour attachments (`VX_types.toml`) |

Buffer addresses are 25 bits of 64-byte blocks on XLEN 32, 26 under Sv32 VM, 32
on XLEN 64.

---

## Appendix

### A.1 Implementation detail

- The ingress handshake does not wait for the record match: an opening word
  leaves when valid (its table write is its valid), and a closing word fires on
  its own; the match (an AND-OR over the hold entries) only selects the colour
  and the entry to clear.
- `OCACHE_TAG` carries `{uuid, queue index, batch select}`; the batch select lets
  a request of more words than banks drain over several cycles.
- On the colour side of `VX_om_mem`, attachment select and texel size take their
  own register, and the address add waits one stage less of the multiplier's
  latency. `MEM_OUT_BUF` = 3 registers the request for an SLR crossing.

### A.2 Rejected alternatives

- **A dedicated OM operand bus or register window** from the core: extra ports
  in every core and an LSU-like path in the OM. The aperture store reuses the
  LSU and the trunk.
- **A wider OM core** (several fragments per cycle): the ocache drains at bank
  rate, so it buys no fill rate.
- **An address CAM for the interlock**: comparators per in-flight fragment; the
  bucket counters are cheaper and only lose throughput on aliases.
