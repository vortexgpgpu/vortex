# Output Merger (OM) Microarchitecture — Design

**Scope:** the complete output-merger / ROP subsystem — the fragment-export
ISA and aperture ABI, the transport path from the shader's store to the OM
core (LSU attr tagging → trunk steer → ingress), the depth/stencil/blend
pipeline, the framebuffer memory interface through the ocache, the ordering
and deadlock arguments, and the parallelism/scaling model. Covers the RTL
([`hw/rtl/om/`](../../hw/rtl/om/)), the SIMT-side plumbing
([`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv),
[`VX_gfx_uops.sv`](../../hw/rtl/core/VX_gfx_uops.sv),
[`VX_lsu_block.sv`](../../hw/rtl/core/VX_lsu_block.sv)), the cluster
integration ([`VX_graphics.sv`](../../hw/rtl/VX_graphics.sv)), the SimX model
([`sim/simx/om/`](../../sim/simx/om/)), and the software contract
([`sw/kernel/include/vx_graphics.h`](../../sw/kernel/include/vx_graphics.h),
[`sw/runtime/include/graphics.h`](../../sw/runtime/include/graphics.h)).

The wider graphics stack (TEX, RASTER, the interface law, early-Z
correctness) is in [`graphics_hardware_stack.md`](graphics_hardware_stack.md);
the rasterizer deep-dive is
[`rasterizer_architecture.md`](rasterizer_architecture.md).

![Output-merger microarchitecture](../assets/img/om_microarchitecture.svg)

---

## 1. Overview

The OM is a **cluster-shared fixed-function ROP**: it receives fragment
exports from the fragment shader, performs depth/stencil test-and-update and
colour blending against the framebuffer, and commits the results through a
dedicated cluster cache (the **ocache**). Its defining design decision is the
**export-as-store** model:

> The shader exports a fragment by **storing to a virtual aperture** — an
> ordinary posted memory write. There is no dedicated OM operand bus, no
> register-window staging, and no OM-specific LSU behaviour: the cluster's
> `VX_om_steer` peels the write off the socket→L2 trunk by one attribute bit,
> and `VX_om_ingress` decodes the address back into `{x, y, face}` and the
> data back into `{colour, depth}`.

The OM is **fire-and-forget** from the shader's point of view (the export
store is posted, `rd = x0`); the only completion signal is the OM's `busy`
output, which holds the device busy until every in-flight fragment has
committed.

Gating: `VX_CFG_EXT_OM_ENABLE` (misa extension bit 8); `VX_CFG_EXT_OM_SRGB_ENABLE`
(misa bit 18, on with the OM by default, `-DVX_CFG_EXT_OM_SRGB_DISABLE` drops it)
adds the merger's own sRGB conversion of an `SRGB8A8` attachment (§5.3).
Attachment formats the merger does not handle are merged by the on-device
software output merger (`gfx_om_fragment_sw` and its wide/MRT variants).

Pipeline shape, per fragment:

![Fragment export pipeline](../assets/img/om_export_pipeline.svg)

---

## 2. ISA surface

### 2.1 `vx_om_export` — the fragment export

One instruction, `custom1` (0x2B) funct3=3, R4-type, `rd = x0` (posted).
Decoded in [`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv) as an **LSU op**
(`EX_LSU` / `INST_LSU_SW`), never an SFU op:

| field | meaning |
|---|---|
| `rs1` | aperture record address (the shader computes it — §3.2) |
| `rs2` | colour word (A8R8G8B8) → `record + 0` |
| `rs3` | depth word → `record + 4`: depth in `[23:0]`, then for a colour+depth pair the attachment in `[26:24]`, the face in `[27]` and under 4× MSAA the sample in `[29:28]` (`VX_OM_DEPTH_WORD_*`); on a float depth target the whole word is the f32 depth |
| `funct7[1:0]` | `export_mask` = `{has_depth, has_colour}` |

The three record shapes, selected per draw:

- **colour only** (`01`) — the common case: early-Z owns both the depth test
  and the depth write.
- **depth only** (`10`) — z-prepass / shadow map; no colour target exists.
- **colour + depth** (`11`) — `gl_FragDepth`-class shaders.

Kernel wrappers: `vx_om_export_color/_depth/_both`
([`vx_graphics.h`](../../sw/kernel/include/vx_graphics.h)).

### 2.2 Uop expansion and the pairing lock

[`VX_gfx_uops.sv`](../../hw/rtl/core/VX_gfx_uops.sv) expands the export into
**one ordinary store uop per set `export_mask` bit**: the colour uop stores
`rs2` at `[rs1]`; the depth uop renames its source (`rs2 := rs3`) and stores
at `[rs1 + 4]`. The expander clears `export_mask` on the emitted uops, so
**the LSU never learns that OM exists** — it executes plain word stores.

A two-uop burst carries `fu_lock` on its first uop and `fu_unlock` on its
last: the scoreboard latches the LSU to the granted warp so no other warp can
interleave between the colour and depth beats. This lock is what bounds the
ingress pairing table (§4.3) to **one open record per lane** — the deadlock
argument depends on it.

### 2.3 Several colour attachments, one sample

The OM keeps colour state for `VX_OM_MAX_RT` attachments and one shared
depth/stencil attachment. A fragment covering several attachments exports once
per attachment; the aperture address names which one (§3.2), so the index is
per-export state that cannot go stale the way a CSR written on the wrong side of
a branch can. One blend datapath serves them all, time-multiplexed — exports are
already serialized per fragment, so only the state multiplies.

Because the attachments share one depth attachment, the N exports of one fragment
each run the depth/stencil stage. They agree with one another only if that stage
writes nothing back, so **an export to an attachment other than 0 requires the
depth and stencil writemasks to be clear** (`VX_om_core` runtime-asserts it, as
does the SimX model). The two shapes that matter both satisfy it: an opaque draw
arms early-Z, which owns the depth test and the depth write and leaves the OM's
own depth off; a blended draw normally tests depth without writing it. A draw
that writes depth late, or writes stencil, keeps merging in software.

Under 4× multisampling (`OM_SAMPLES` = 4) every attachment holds one image per
sample, `SAMPLE_STRIDE` bytes apart, and an export names **one sample** `k` and
merges that sample alone; the shader exports once per covered sample. The unit
carries no CSRs: all per-draw state is DCR-resident (§8), and everything
per-export — the attachment index, the face, the sample — rides the aperture
address or the pair's depth word, so there is no register a shader could write
on the wrong side of a branch and leave stale.

---

## 3. ABI — the aperture and the framebuffer

### 3.1 The virtual aperture

A reserved address range, `VX_MEM_OM_BASE_ADDR` = `0xE0000000` up to
`VX_MEM_OM_END_ADDR` ([`VX_types.toml`](../../VX_types.toml)). It is
**virtual — nothing is stored there**; a store into it is consumed by the
steer, and a *load* from it is illegal (nothing can answer — the steer traps
it with a runtime assert).

### 3.2 Aperture address encoding — shift-only

![Aperture address encoding](../assets/img/om_aperture_encoding.svg)

`addr = VX_MEM_OM_BASE_ADDR + offset`, with `XBITS = ⌈log2(width)⌉`,
`YBITS = ⌈log2(height)⌉`, and `RECORD_SHIFT` = 2 (one-word record) or 3
(colour+depth pair):

| record | offset | attachment, face, sample |
|---|---|---|
| one word (colour only or depth only) | `((face << YBITS \| y) << XBITS \| x) << RECORD_SHIFT` | attachment 0; face in the address |
| colour + depth pair | `(y << XBITS \| x) << RECORD_SHIFT` | in the depth word (§2.1) |
| pair on a float depth target | `(((rt << 1 \| face) << YBITS \| y) << XBITS \| x) << RECORD_SHIFT` | in the address (the depth fills its word) |

Under 4× MSAA a record whose face rides the address carries the sample `k`
directly above `y`, below the face (`face` becomes `face << 2 | k`); a pair
carries `k` in its depth word. The virtual pitch is padded to a power of two
**deliberately**: the ingress recovers the fields by pure bit-slicing — a packed
`y·width + x` encoding would force a divider into the ingress. The padding
wastes only virtual address space, which is free.

The window (`0xE0000000` up to the page-table base `0xF0000000`, 2^28 bytes on
a 32-bit build) is bounded by `VX_MEM_OM_END_ADDR` and cannot grow. The encoding
must therefore satisfy `XBITS + YBITS + (pair ? 0 : 1) + RECORD_SHIFT ≤
log2(window)` — a pair meets it up to 8192×4096, and a float pair adds the face
and, with more than one attachment, the attachment bits. The runtime and the
driver check it when they program the aperture: a framebuffer past that bound
would silently wrap two pixels onto one record.

The shader computes the address with the `VX_OM_APERTURE_ADDR*` macros of
[`vx_graphics.h`](../../sw/kernel/include/vx_graphics.h) (`_PAIR`,
`_FLOAT_PAIR`, `_SAMPLE`) and the depth word with `VX_OM_DEPTH_WORD*`; the
runtime derives and programs the same parameters via
`om_state_t::set_aperture()` ([`graphics.h`](../../sw/runtime/include/graphics.h))
and passes them to the kernel, so both sides agree by construction.

### 3.3 Framebuffer layout

Real (non-virtual) buffers, addressed by the OM core with the actual
byte pitches — the aperture's power-of-two padding does **not** apply here.
Pixel `(x, y)` of sample `k` is at `base + k·SAMPLE_STRIDE + y·pitch + x·texel`.

| attachment | `FORMAT` DCR value | texel |
|---|---|---|
| colour (`CBUF_FORMAT`, per attachment) | `A8R8G8B8` (reset) | 4 B |
| | `SRGB8A8` | 4 B; sRGB decode before the blend and encode after (OM_SRGB) — without OM_SRGB the bytes are taken as A8R8G8B8 |
| | `R8`, `RG8` | 1 B / 2 B: the working colour's R (then G) |
| | `R5G6B5`, `A1R5G5B5` | 2 B, rounded from the 8-bit channels and written whole (a writemask opening only some channels is unsupported) |
| depth/stencil (`DEPTH_FORMAT`) | `D24S8` (reset) | `{stencil[31:24], depth[23:0]}`, one word |
| | `D16` | the top 16 bits of the 24-bit key, 2 B; rows on 4-byte boundaries |
| | `S8` | stencil only, 1 B; rows on 4-byte boundaries |
| | `D32F` | the f32, compared as its ordered key (−0 folded onto +0); no stencil |
| | `D32FS8` | 8 B: the f32, then the stencil in the low byte of the next word |

The merger blends in ARGB8888 between the unpack of the read and the pack of
the write. Depth runs on a 32-bit bus (`VX_OM_DEPTH_BUS_BITS`): the 24-bit
key zero-extended, or the float target's whole word. A D24S8 RMW is one
ocache word with byte-enables splitting the write (`byteen[2:0]` = depth
writemask, `byteen[3]` = the face's stencil writemask); a D32FS8 texel takes a
second word for its stencil.

---

## 4. Transport — from the store to the OM

### 4.1 LSU attribute tagging

[`VX_lsu_block.sv`](../../hw/rtl/core/VX_lsu_block.sv) range-checks every
lane address against the aperture and sets **two** attribute bits:
`is_addr_om` (the steer's select) and `is_addr_io` (alongside it). The
IO bit is not a hack — *uncached, bypassed, posted* is exactly the behaviour
an export wants, and it means **no cache level needs to know the aperture
exists**: caches carry `req_data.attr` through verbatim, so the `is_addr_om`
bit arrives at the cluster untouched.

### 4.2 `VX_om_steer` — peel at the socket→L2 join

One steer per socket→L2 trunk input (`L2_SOCKET_REQS = NUM_SOCKETS ×
L1_MEM_PORTS` of them, in [`VX_graphics.sv`](../../hw/rtl/VX_graphics.sv)).
The steer demuxes on the single `is_addr_om` bit: aperture writes go to the
OM leg, everything else to L2; each leg presents a registered master
interface (`OUT_BUF`).

**Flush ordering: the steer is a fork.** A flush token from the socket (a
dcache's kernel-boundary flush or a fence) bound for L2 is held at the steer
until the OM side has been flushed. When the token reaches the steer, every
aperture store its trunk carried before it is already on the OM leg. A
controller in `VX_graphics` serves the requests present when a round starts
(the held tokens and the cluster flush), waits until no complete fragment is
left in the OM (steer OM legs, ingress record stages and OM cores idle),
flushes the ocache, and then releases those tokens to L2. A half-received
two-word record is not waited for: its depth beat can be queued behind a held
token, and the store it belongs to is not one the token orders. So a flush covers the OM writes of the aperture stores
issued before it, whatever `busy` reports while those stores are in transit
between the dcache and the ingress (a span no busy signal counts).

**Placement is the deadlock argument.** The join is the last point where a
request has left the socket but has not touched anything L2-owned. A full OM
ingress back-pressures the trunk input *while holding no L2 resource*; the
OM drains through the ocache, which owns its own disjoint L2 input port. The
two paths never contend, so there is no cycle.

### 4.3 `VX_om_ingress` — store → fragment

One per steer ([`VX_om_ingress.sv`](../../hw/rtl/om/VX_om_ingress.sv)).
Reconstructs `{pos_x, pos_y, colour, depth, face}` from the write:

- **Multi-word beats.** The LSU merges lanes sharing a cache line into one
  write, so a beat can carry several export words (and both words of a
  pair). The ingress drains the beat one word per cycle, low-to-high — which
  is also colour-before-depth within a pair — and releases it on the last
  word.
- **Pairing (two-word mode).** A colour word *allocates* an entry in a hold
  table; its depth word *completes* it and fires one fragment. The table is
  sized `MAX_OPEN = SOCKET_SIZE × ISSUE_WIDTH × NUM_THREADS` — one open
  record per lane per issue slice that can reach this trunk — because
  `fu_lock` (held in each slice's scoreboard) guarantees an issue slice has
  at most one export burst in flight and per-lane program order closes each
  record before that slice's next one opens; a core's `ISSUE_WIDTH` slices
  issue their bursts independently. An allocating beat can therefore **never be
  refused**, which is what makes the pairing deadlock-free (a completing
  beat can never be stuck behind one). Both invariants are runtime-asserted.
  The handshake does not wait on the record match: an allocating word leaves
  as soon as it is valid (its table write is its valid), and a depth word
  fires on its own, since `fu_lock` keeps a pair together and a valid depth
  word always matches its open colour record (asserted on every valid word);
  the match, an AND-OR over the hold entries, only selects the colour and the
  entry to clear.
- **Multisampling.** A 4× export's fragment carries column `x·4 + k`, so the
  merger's interlock orders same-pixel fragments per sample; the memory stage
  splits the column back into the pixel and the sample image it addresses.
- **Output**: one fragment per request onto the `VX_om_bus_if`
  (`OM_CORE_LANES` = 1). This is deliberately narrow: the ocache drains at bank
  rate, so a wider transport buys no fill rate; the fill-rate lever is
  `NUM_OM_CORES × OCACHE_NUM_BANKS` (§7).

### 4.4 `VX_om_bus_arb` — trunk → OM core

A round-robin `VX_stream_arb` from the `L2_SOCKET_REQS` ingresses onto the
`NUM_OM_CORES` OM cores. With more inputs than outputs the arb's mapping is
**static**: input `i` can only reach output `i mod NUM_OM_CORES`. Combined
with the fact that a given pixel's aperture address is fixed (→ fixed L1
port → fixed trunk → fixed ingress, per core) and that RASTER's bin→core
affinity puts a pixel on exactly one FS core, **every pixel deterministically
maps to one OM core** — same-pixel fragments can never race across OM cores.

---

## 5. The OM core pipeline

[`VX_om_core.sv`](../../hw/rtl/om/VX_om_core.sv), one fragment wide
(`NUM_LANES = OM_CORE_LANES = 1`, [`VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv)).
Fragments land in a skid buffer, so the om_bus ready is a registered occupancy
flag; draw modes are derived a cycle after the DCRs. Per-draw DCR decode selects
one of two paths:

- **Write bypass** — depth, stencil and blend all disabled, colour writes
  enabled: the fragment goes straight to a framebuffer write. No read, no
  interlock.
- **Read-modify-write** — any of depth/stencil/blend enabled: read the
  destination word(s), run DS and/or blend, write back the merged result.

### 5.1 Memory unit — `VX_om_mem`

[`VX_om_mem.sv`](../../hw/rtl/om/VX_om_mem.sv) issues up to
`OM_MEM_REQS = 3 × OM_CORE_LANES` word accesses per request — the
depth/stencil word, the colour word, and a D32FS8 texel's stencil word. Two
pipelined multipliers (`LATENCY_IMUL`) compute `y × zbuf_pitch` and
`y × cbuf_pitch`; shift registers carry the base, the texel's column (and under
4× the sample image offset) alongside. On the colour side the attachment
select and the texel size take a cycle of their own, registered with the
column and sample, and the address add waits out one stage less of the
multiplier's latency. A request enters this fixed-latency address pipe only
with a reserved slot in a landing queue (`2^⌈log2(LATENCY_IMUL + 2)⌉` entries),
so the pipe free-runs with no enable network. A `VX_mem_scheduler`
(`CORE_QUEUE_SIZE = VX_CFG_OM_MEM_QUEUE_SIZE`, `RSP_PARTIAL = 0` — full gather,
`MEM_OUT_BUF = 3` for the SLR crossing) funnels the accesses onto the
`OCACHE_NUM_REQS` ocache banks through a `VX_lsu_adapter`. Reads use full
byte-enables; writes use the DCR writemasks (the colour writemask mapped to the
format's bytes, depth writemask, the face's stencil writemask), and a write
whose every slot is masked off retires without a request. The colour response
is shifted down by its byte offset and unpacked from its format (and decoded
from sRGB under OM_SRGB, by a 256-entry generated ROM per direction).

### 5.2 Depth/stencil unit — `VX_om_ds`

[`VX_om_ds.sv`](../../hw/rtl/om/VX_om_ds.sv), a fixed 3-cycle pipeline
(compare, two registers, op select and write formation, one register):

1. **Compare**: `VX_om_compare` on depth (`depth_func(ref, stored)`, 8
   functions, on the 32-bit depth bus) and stencil (`stencil_func[face]` over
   masked `ref`/`stored`). Stencil state is fully **two-sided** — func, ref, mask,
   writemask and the three ops are per-face arrays indexed by the fragment's
   `face` bit.
2. **Stencil op select**: `zpass`/`zfail`/`fail` per the two test results;
   `VX_om_stencil_op` applies one of 8 ops (KEEP…DECR_WRAP).
3. **Write value formation**: new depth = fragment depth if it passed and
   depth writes are enabled, else the stored value; new stencil bits merge
   under the face's bit-granular writemask. `pass = dpass & spass` gates the
   colour write downstream.

### 5.3 Blend unit — `VX_om_blend`

[`VX_om_blend.sv`](../../hw/rtl/om/VX_om_blend.sv): a factor-select stage
(`VX_om_blend_func`: 15 blend factors incl. constant-colour from the
`BLEND_CONST` DCR and `ALPHA_SAT`; the one-minus factors are the 8-bit
complements `~x`, equal to `255 − x`), two registers, then a 3-cycle datapath
and an output register (6 cycles in all) — `VX_om_blend_multadd`
(ADD/SUB/REV_SUB), `VX_om_blend_minmax` (MIN/MAX), and `VX_om_logic_op`
(the 16 GL logic ops) — with **separate mode/func selects for RGB and
alpha**. The blend state is per colour attachment, and consecutive fragments
need not share an attachment, so the attachment index travels the pipeline
alongside the data and selects the state again at each stage that consumes it —
the factor select at the input, the mode at the multiply-add, and the mode again
at the output mux. Modes: ADD, SUB, REV_SUB, MIN, MAX, LOGICOP
([`VX_types.toml`](../../VX_types.toml) `VX_OM_BLEND_*`). All fixed-point
8-bit-per-channel — no floating-point datapath, per the FF invariant. An
`SRGB8A8` attachment (OM_SRGB) blends in linear space: the destination is
decoded after the read and the result encoded before the write, alpha linear.
Dual-source factors are software-merger only.

### 5.4 Writeback synchronization

DS and blend run in parallel off the same read response and re-join at the
write port. When **both** are enabled, the writeback fires only when both
results are valid (`ds_blend_write_sync`) — and, critically, a *read* may not
issue while any write is half-ready, because the write-side field muxes are
driven by that pending state and a concurrent read would issue as a phantom
write. The blend-colour write lanes are additionally gated by the DS `pass`
bit, so an occluded fragment updates stencil (per the stencil ops) but never
colour. Requests whose masks all resolve to zero are dropped as degenerate.

### 5.5 The same-pixel RMW interlock

A second fragment landing on a pixel whose first RMW has not written back
would read stale data and lose the earlier fragment. The core therefore
**holds a pixel from read-admission until its write leaves**:

- Pixels hash to a 64-bucket table by position-in-8×8-tile
  (`{y[2:0], x[2:0]}`) — a counter per bucket, not an address CAM. An alias
  across tiles costs a stall, never a wrong result.
- Every admitted lane increments exactly one bucket; its writeback (with the
  admission mask, not the depth-test survivors) decrements the same one, so
  the counters stay balanced. Max count per bucket is `NUM_LANES` (1) — only
  one request is admitted per cycle.
- An incoming RMW request that hashes onto a held bucket stalls
  (`pxh_stall`) until the bucket drains.

Under 4× MSAA the column is `x·4 + k` (§4.3), so the hash separates a
pixel's samples. Combined with §4.4's deterministic pixel→OM-core map, the
packer's same-pixel flush rule and the per-core primitive-order merge
upstream, this is the hardware end of the graphics stack's blend-order chain.

### 5.6 Read-credit deadlock avoidance

Read responses must always drain: the cache can stall new requests while its
response queue is blocked, so response consumption must never depend on
request-side progress. A `VX_pending_size` credit counter caps outstanding
reads at `OM_MEM_QUEUE_SIZE`; the request buffer is sized `2×` that, so
every admitted read has a reserved slot for its writeback — the circular
wait cannot form.

### 5.7 Occlusion counting

While `OCC_CTRL` bit 0 is set, every OM core adds the fragments that pass the
depth/stencil test (all of them when the test is off) to a free-running 32-bit
counter — once per fragment however many colour attachments it exports to
(only the attachment-0 arrival counts). Counting keeps the depth/stencil
read-back alive even for a draw that writes nothing. `OCC_COUNT` is read-only:
a DCR read tagged with a cluster index returns the sum of that cluster's
counters. The counters clear only on reset, so a query is the difference of
two reads modulo 2^32.

---

## 6. Memory-bus interface — the ocache

The OM commits through the **ocache**, a dedicated cluster-level
`VX_cache_cluster` (16 KB, 1 bank, 2 ways, 16 MSHRs by default;
`VX_CFG_NUM_OCACHES = max(1, ⌈NUM_OM_CORES/4⌉)`), with its own L2 input
port — disjoint from the socket trunks (the steer's deadlock argument) and
from the rcache/tcache.

- OM cores occupy the first `NUM_OM_CORES` ocache input groups.
- With early-Z enabled, the **raster engines' committed-depth read port** is
  an additional ocache requester group — reading depth through the same
  cache the OM writes is what makes early-Z coherent with late-Z by
  construction (no snoop, no mirror).
- The `OCACHE_TAG` carries `UUID + queue-index + batch-select`; the
  mem-scheduler's batch-select bits let a 2N-access request drain over a
  narrower bank set.

Fill-rate arithmetic: an RMW fragment is at least two word accesses (depth
and colour reads, then their writes) and a bank serves one word per cycle, so
the ocache drains at bank rate whatever the request width — which is why the
OM core is one fragment wide. **`NUM_OM_CORES × OCACHE_NUM_BANKS` is the
fill-rate lever** — transport and request width are already over-provisioned
relative to it.

---

## 7. Parallelism and scaling

| axis | mechanism | invariant |
|---|---|---|
| OM cores per cluster | `VX_CFG_NUM_OM_CORES = max(1, ⌈cores/8⌉)` | static trunk→core arb map ⇒ one pixel, one OM core |
| ingresses | one per socket→L2 trunk (`NUM_SOCKETS × L1_MEM_PORTS`) | per-trunk order preserved; pairs never split (fu_lock) |
| lanes | one fragment per om_bus request / OM pipe (`OM_CORE_LANES` = 1) | one bank cycle per word access downstream |
| ocache | banks (fill rate), `NUM_OCACHES` (OM-core groups) | early-Z shares the same cache ⇒ coherence |

The end-to-end **ordering chain** for blend correctness:
RASTER bin→core affinity (one pixel → one FS core) → packer same-pixel flush
(distinct warps) → per-core primitive-order merge (`vx_frag_order_wait` /
`release`, [rasterizer §9.5](rasterizer_architecture.md#95-primitive-order-merge--vx_frag_order))
→ posted stores on one trunk in issue order → static ingress→OM-core map → OM
same-pixel RMW interlock. No global reorder buffer
exists anywhere; every link is a static-routing or hold-until-commit
argument.

Scaling caveats, honestly stated: the OM does not reorder across *warps* —
two same-pixel fragments exported by different warps of the same core rely
on the primitive-order merge + interlock chain, not on an age check; and fill
rate scales with banks × OM cores, not with shader width.

---

## 8. DCR reference

[`VX_types.toml`](../../VX_types.toml) `[dcr_om]`, latched in
[`VX_om_dcr.sv`](../../hw/rtl/om/VX_om_dcr.sv). Broadcast to every OM core
(all decode identical values; the ingresses read the aperture fields from
core 0). The state that decides whether the OM touches memory resets — the
depth/stencil functions, ops and writemasks, the colour writemasks, the blend
modes and factors — as do `RT_SELECT`, `OCC_CTRL`, `DEPTH_FORMAT` (D24S8),
`CBUF_FORMAT` (A8R8G8B8) and `SAMPLES` (1); addresses, pitches, references,
the blend constant, the logic op and the aperture fields do not, so a draw
must program those it uses.

| addr | name | semantics |
|---|---|---|
| 0x080 | `CBUF_ADDR` | colour-buffer base (64-byte-block address) — per attachment |
| 0x081 | `CBUF_PITCH` | colour row pitch, bytes — per attachment |
| 0x082 | `CBUF_WRITEMASK` | per-byte colour write mask (RGBA channels) — per attachment |
| 0x083 | `ZBUF_ADDR` | depth/stencil base (64-byte-block address) |
| 0x084 | `ZBUF_PITCH` | depth row pitch, bytes |
| 0x085 | `DEPTH_FUNC` | 8 compare funcs; also **enables** depth (≠ ALWAYS or writemask) |
| 0x086 | `DEPTH_WRITEMASK` | 1-bit depth write enable |
| 0x087–0x08D | `STENCIL_*` | two-sided: `{back, front}` packed per register — func, zpass/zfail/fail ops, ref, mask, writemask |
| 0x08E | `BLEND_MODE` | `{a_mode, rgb_mode}` (ADD/SUB/REV_SUB/MIN/MAX/LOGICOP) — per attachment |
| 0x08F | `BLEND_FUNC` | `{dst_a, src_a, dst_rgb, src_rgb}` factor selects — per attachment |
| 0x090 | `BLEND_CONST` | constant blend colour — per attachment |
| 0x091 | `LOGIC_OP` | 16 GL logic ops — per attachment |
| 0x092 | `EARLYZ_SAFE` | per-draw gate arming RASTER early-Z (snooped by the raster DCR unit) |
| 0x093 | `APERTURE_XBITS` | `⌈log2(fb width)⌉` — aperture x field width |
| 0x094 | `APERTURE_YBITS` | `⌈log2(fb height)⌉` — aperture y field width |
| 0x095 | `APERTURE_RECORD_SHIFT` | 2 = one-word record, 3 = colour+depth pair |
| 0x096 | `APERTURE_DEPTH_ONLY` | disambiguates the two one-word modes |
| 0x097 | `RT_SELECT` | colour attachment the per-attachment registers write; resets to 0 |
| 0x098 | `DEPTH_FORMAT` | `D24S8`, `D16`, `D32F`, `S8`, `D32FS8` (§3.3); resets to D24S8 |
| 0x099 | `CBUF_FORMAT` | `A8R8G8B8`, `SRGB8A8`, `R8`, `RG8`, `R5G6B5`, `A1R5G5B5` (§3.3) — per attachment; resets to A8R8G8B8 |
| 0x09A | `OCC_CTRL` | bit 0 enables occlusion counting (§5.7) |
| 0x09B | `OCC_COUNT` | read-only: the cluster's passed-fragment count |
| 0x09C | `SAMPLES` | samples per pixel of every attachment: 1 or 4; resets to 1 |
| 0x09D | `ZBUF_SAMPLE_STRIDE` | bytes between the depth/stencil sample images (read under 4×) |
| 0x09E | `CBUF_SAMPLE_STRIDE` | bytes between the colour sample images — per attachment |

Registers marked *per attachment* land in the copy `RT_SELECT` names; every
other register in the block is shared by all attachments. A driver that never
writes `RT_SELECT` programs attachment 0 throughout.

The enable derivations in `VX_om_core`: depth/stencil participate when their
func/enables are non-trivial; `write_bypass` (no DS, no blend) skips the read
entirely; a colour read is issued for a DS-only draw as well, because the DS
`pass` result gates the colour write.

## 9. SimX model and performance counters

[`sim/simx/om/`](../../sim/simx/om/): the export is the hardware's: one
ordinary IO store per record word through the LSU, coalescer and D-cache
bypass; `OmSteer` peels the aperture stores off each socket->L2 trunk input and
holds that trunk's flush tokens until the OM has drained (`VX_om_steer`);
`OmCore` turns the stores back into one-lane fragments a word per cycle,
pairing colour and depth words (`VX_om_ingress`), and mirrors the cluster ROP: the same read → DS/blend → write flow against real
`MemReq`/`MemRsp` ocache traffic (each read or write walks its depth, colour
and stencil slots as `VX_mem_scheduler` batches, a cycle each, up to the last
live one), applying the shared reference primitives
(`graphics::DepthStencil`, `graphics::Blender` from
[`sw/common/`](../../sw/common/)) so SimX and RTL stay byte-exact on the
`graphics_parity` matrix.

Perf: MPM class `OM` (14) — `OM_READS` (0xB03), `OM_WRITES` (0xB04),
`OM_LAT` (0xB05), `OM_ST` (0xB06): framebuffer reads/writes, accumulated
outstanding-read latency, and om_bus back-pressure per OM core.

## 10. Configuration

| knob | default | meaning |
|---|---|---|
| `VX_CFG_EXT_OM_ENABLE` | false | the unit (misa 8) |
| `VX_CFG_EXT_OM_SRGB_ENABLE` | `= EXT_OM_ENABLE` | the merger's sRGB conversion (misa 18) |
| `VX_CFG_NUM_OM_CORES` | `max(1, ⌈cores/8⌉)` | OM cores per cluster |
| `VX_CFG_OM_MEM_QUEUE_SIZE` | 4 | mem-scheduler queue = outstanding-read credits |
| `VX_CFG_OCACHE_SIZE / NUM_BANKS / NUM_WAYS / MSHR_SIZE` | 16 KB / 1 / 2 / 16 | ocache geometry — banks are the fill-rate lever |
| `VX_CFG_NUM_OCACHES` | `max(1, ⌈NUM_OM_CORES/4⌉)` | ocache instances per cluster |
| `VX_MEM_OM_BASE_ADDR` | `0xE0000000` | aperture base (virtual; end = page-table base) |
| `VX_OM_MAX_RT` | 8 | colour attachments with their own state |

`NUM_LANES` of the OM pipe is `OM_CORE_LANES` = 1; the RTL is `XLEN`-clean
(`OM_ADDR_BITS` = 25/32 for 32/64-bit builds, 26 under 32-bit VM).
